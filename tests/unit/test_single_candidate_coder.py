"""Mock model, static precheck and fake-device integration only. NO GPU claims."""
import contextlib
import copy
import io
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from operator_agent import KernelDatabase
from operator_agent.execute import llm_client as lc
from operator_agent.core.artifact_store import ArtifactStore
from operator_agent.execute.budget import BudgetPlan
from operator_agent.core.kernel_db import FailureDatabase
from operator_agent.execute.llm_budget import LLMCallBudget, LLMCallLimits, LLMCallRefused
from operator_agent.execute.llm_client import LLMClient
from operator_agent.core.run_contract import code_hash, load_checkpoint, protocol_identity
from operator_agent.core.schemas import UnifiedSketch, VerificationLevel as Level, VerificationResult
from operator_agent.generate.single_candidate_coder import (SingleCandidateCoder, SingleCandidatePolicy,
                                                  audit_generation, input_metadata, precheck)
from tests.unit.test_workload_evidence import task, inputs, backend


CODE = '''import torch
import triton
import triton.language as tl

@triton.jit
def fixture_jit(X, Y, N: tl.constexpr):
    i = tl.arange(0, N)
    tl.store(Y+i, tl.load(X+i))

def kernel(A, B):
    return torch.empty_like(A)
'''
# The source is ONLY a static/mock fixture, not a correct matmul implementation.


def setup(tmp_path, min_speedup=10.):
    t = task(min_speedup=min_speedup)
    t.target.dsl = 'triton'
    xs = [inputs(16), inputs(32)]
    sketch = UnifiedSketch(algorithm='matmul', target_dsl='triton')
    budget = LLMCallBudget(LLMCallLimits(max_calls=1, max_output_tokens=4096,
        total_output_token_reservations=4096), tmp_path / 'calls')
    llm = LLMClient(base_url='https://fixture.invalid/v1', model='fixture', api_key='PRIVATE_KEY',
                    call_budget=budget)
    coder = SingleCandidateCoder(llm, t, sketch, xs)
    return coder, t, sketch, xs


def response(code=CODE, envelope=None):
    model = dict(code=code, rationale='static mock fixture; not real GPU correctness') if envelope is None else envelope
    return json.dumps(dict(model='fixture', choices=[dict(finish_reason='stop', message=dict(
        content=json.dumps(model)))], usage=dict(prompt_tokens=120, completion_tokens=150)))


def generate(coder, t, sketch, xs):
    return coder.run(sketch, t, test_inputs=xs)


def test_one_request_exact_model_source_frozen_context_and_offline_audit(tmp_path, monkeypatch):
    coder, t, sketch, xs = setup(tmp_path)
    send = Mock(return_value=response())
    monkeypatch.setattr(lc, 'bounded_dispatch', send)
    assert generate(coder, t, sketch, xs) == CODE
    assert coder.last_finalists == () and send.call_count == 1
    with pytest.raises(LLMCallRefused, match='already attempted'):
        generate(coder, t, sketch, xs)
    body = json.loads(send.call_args.args[0]['body_text'])
    context = json.loads(body['messages'][1]['content'])
    assert context['input_metadata'][0]['A']['shape'] == [16, 16]
    assert 'PRIVATE_KEY' not in json.dumps(coder.declaration())
    assert context['contract']['min_speedup'] == 10.
    root = coder.llm.call_budget.root
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    proof = coder.check_candidate(CODE)
    assert proof['completed'] and proof['model_authored_source']
    assert proof['gpu_measurements'] == 0 and not proof['restored_eligibility']
    assert before == {p.name: p.read_bytes() for p in root.iterdir()}
    assert (root / 'candidate.json').stat().st_mode & 0o777 == 0o444
    assert coder.last_generation['candidate_hash'] == code_hash(CODE)
    from operator_agent.generate.generation_context import validate_candidate_record
    record = json.loads((root / 'candidate-record.json').read_text())
    assert validate_candidate_record(record) == coder.last_candidate_record
    assert record['source_hash'] == code_hash(CODE)
    assert record['strategy'] == 'bounded-single'
    assert record['context']['knowledge']['skill'] is None
    assert record['correctness_proven'] is False
    assert (root / 'candidate-record.json').stat().st_mode & 0o777 == 0o444


@pytest.mark.parametrize('which', ('task', 'sketch', 'inputs', 'reference', 'disk', 'policy', 'in_memory', 'code_path'))
def test_frozen_context_drift_refused_before_request(tmp_path, monkeypatch, which):
    coder, t, sketch, xs = setup(tmp_path)
    if which == 'task': t.constraints.min_speedup = 1.
    if which == 'sketch': sketch.tiling.block_m += 16
    if which == 'inputs': xs[0] = inputs(64)
    if which == 'reference': t.source.reference_source = 'def reference(A,B): return A'
    if which == 'code_path': t.source.code_path = '/unapproved/reference.py'
    if which == 'policy': coder.policy = SingleCandidatePolicy(max_output_tokens=4000)
    if which == 'in_memory': coder._context['contract']['min_speedup'] = 1.
    if which == 'disk':
        path = coder.llm.call_budget.root / 'generation-context.json'
        path.chmod(0o600); path.write_text('{}')
    monkeypatch.setattr(lc, 'bounded_dispatch', lambda *a: pytest.fail('drift dispatched'))
    with pytest.raises(ValueError, match='drift'): generate(coder, t, sketch, xs)
    assert coder.llm.call_budget.summary()['reserved_calls'] == 0


@pytest.mark.parametrize('envelope', [dict(code=CODE, rationale='x', reference='changed'),
    dict(code=CODE, rationale=''), dict(code=CODE, rationale='x' * 1001),
    dict(code='```python\n'+CODE+'```', rationale='x'), dict(code=True, rationale='x'),
    dict(code='', rationale='x'), dict(code='x' * 32769, rationale='x')])
def test_bad_envelope_consumes_only_one_call_no_template_or_repair(tmp_path, monkeypatch, envelope):
    coder, t, sketch, xs = setup(tmp_path)
    send = Mock(return_value=response(envelope=envelope))
    monkeypatch.setattr(lc, 'bounded_dispatch', send)
    with pytest.raises(LLMCallRefused, match='no repair/retry/template'): generate(coder, t, sketch, xs)
    with pytest.raises(LLMCallRefused): generate(coder, t, sketch, xs)
    assert send.call_count == 1 and coder.last_generation['status'] == 'failed'
    assert coder.llm.call_budget.summary()['aborted'] == 'candidate_generation_failed'
    assert (coder.llm.call_budget.root / 'candidate.json').exists()


@pytest.mark.parametrize('code', [CODE.replace('def kernel(A, B):', 'def kernel(X):'),
    CODE.replace('@triton.jit', ''), CODE.replace('return torch.empty_like(A)', 'return torch.matmul(A, B)'),
    CODE + '\nimport os\n', CODE + '\nfrom subprocess import run\n',
    CODE + '\nx=eval("1")\n', CODE + '\nx=torch.__dict__\n',
    CODE.replace('import torch', 'import torch as t'), CODE + '\ndef kernel(A,B): return A\n',
    CODE + '\ninvalid python : :\n', CODE.replace('@triton.jit', '@triton.autotune(configs=[])\n@triton.jit'),
    CODE + '\ntriton.compile("arbitrary")\n'])
def test_invalid_model_code_is_retained_but_never_executed_or_repaired(tmp_path, monkeypatch, code):
    coder, t, sketch, xs = setup(tmp_path)
    send = Mock(return_value=response(code))
    monkeypatch.setattr(lc, 'bounded_dispatch', send)
    with pytest.raises(LLMCallRefused): generate(coder, t, sketch, xs)
    assert coder.last_generation['code'] == code
    assert coder.last_generation['candidate_hash'] == code_hash(code)
    assert coder.last_generation['status'] == 'failed' and send.call_count == 1


def test_disclosed_context_has_no_tensor_values_or_scalar_values():
    x = np.full((4, 4), 12345.678, dtype=np.float32)
    metadata = input_metadata({'X': x, 'epsilon': 987654.321})
    text = json.dumps(metadata)
    assert '12345' not in text and '987654' not in text
    assert metadata[0]['epsilon'] == {'scalar_type': 'float', 'value_disclosed': False}
    with pytest.raises(ValueError): input_metadata({'secret': object()})


def test_trusted_layernorm_template_is_inside_narrow_static_mode():
    # Static test only; use its source as an example, not a generated credential.
    from benchmarks.drivers.workload_llm_search_h20 import source
    assert precheck(source(8), [{'X': dict(shape=[8192, 15360], dtype='float16')}]) is None


@pytest.mark.parametrize('which', ('response', 'candidate', 'request', 'context', 'model', 'count', 'reserved', 'declared_repair'))
def test_readonly_audit_rejects_tampered_lineage(tmp_path, monkeypatch, which):
    coder, t, sketch, xs = setup(tmp_path)
    monkeypatch.setattr(lc, 'bounded_dispatch', lambda *a: response())
    generate(coder, t, sketch, xs)
    decl, budget, lineage = coder.declaration(), coder.llm.call_budget.summary(), copy.deepcopy(coder.last_generation)
    if which == 'response': budget['attempts'][0]['response_text'] += ' '
    if which == 'candidate': lineage['candidate_hash'] = 'f' * 64
    if which == 'request': budget['attempts'][0]['request']['messages'] = []
    if which == 'context': decl['context']['contract']['min_speedup'] = 1.
    if which == 'model': budget['identity']['model'] = 'other'
    if which == 'count': budget['reserved_calls'] = 2
    if which == 'reserved': budget['output_tokens_reserved'] = 0
    if which == 'declared_repair': decl['repairs'] = 1
    with pytest.raises((ValueError, KeyError)): audit_generation(decl, budget, lineage, CODE)











def test_same_client_cannot_refreeze_a_second_generation_context(tmp_path):
    coder, t, sketch, xs = setup(tmp_path)
    before = (coder.llm.call_budget.root / 'generation-context.json').read_bytes()
    t.constraints.min_speedup = 1.
    with pytest.raises(ValueError, match='already frozen'):
        SingleCandidateCoder(coder.llm, t, sketch, xs)
    assert (coder.llm.call_budget.root / 'generation-context.json').read_bytes() == before





def test_generation_sources_are_in_production_protocol_identity():
    files = protocol_identity()
    assert all('operator_agent/'+name in files for name in
        ('execute/llm_client.py', 'execute/llm_budget.py', 'execute/llm_transport.py', 'generate/single_candidate_coder.py'))
