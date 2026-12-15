"""Exercise the ordinary prepare/context path without a CUDA dependency."""
from dataclasses import replace
import json
import pytest

from operator_agent.app import hitl_tools as tools, mcp_server
from operator_agent.app.host_workflow import context, prepared_task
from operator_agent.decide.bench_cases import (SWIGLU_SAMPLES, BenchCaseError, BenchmarkCase,
                                                profile_case_spec, profile_input_matches)
from operator_agent.decide.input_fidelity import describe_inputs, PROTOCOL

DECL = dict(request='qwen3-swiglu-bf16-v1', operator='swiglu', precision='bf16', dsl='triton',
            shapes=[[1,128,6144]], hardware='h20', required_caps=['real_device'])


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setenv('OPERATOR_AGENT_QWEN_CASES', str(tmp_path))
    for i, (name, (_,m,n)) in enumerate(SWIGLU_SAMPLES.items()):
        with (tmp_path/(name+'.bf16')).open('wb') as f:
            f.truncate(m*n*4)
            f.write(bytes([i+1,0]))
            f.seek(m*n*2)
            f.write(b'\x80\x3f')
    return tmp_path


def test_host(inputs):
    run = inputs/'run'
    result = tools.prepare(DECL,run)
    _, task, contract = prepared_task(run)
    assert result['contract_hash'] == contract.hash
    assert contract.tolerance == dict(atol=0.0,rtol=0.0,rho=1.0)
    suite = task.constraints.correctness_suite.cases
    assert all(c.pattern == 'captured' for c in suite)
    assert {c.case_id for c in suite} == set(SWIGLU_SAMPLES)
    assert len({c.inputs.capture_sha256 for c in suite}) == 6
    assert 'kernel(gate, up)' in json.dumps(context(run,phase='generate',backend='ssh'))
    case, = contract.cases
    assert BenchmarkCase.from_dict(case.to_dict()) == case
    with pytest.raises(BenchCaseError):
        case.seed_spec()
    with pytest.raises(BenchCaseError):
        replace(case,tensors=case.tensors[::-1]).materialize()
    path = inputs/'swiglu-128-prefill.bf16'
    raw = path.read_bytes()
    path.write_bytes(raw[len(raw)//2:]+raw[:len(raw)//2])
    with pytest.raises(BenchCaseError):
        case.materialize()
    with pytest.raises(tools.ToolError):
        prepared_task(run)


def test_profile(inputs):
    from remote_scripts.run_kernel import _profile_capture
    tools.prepare(DECL,inputs/'run')
    case, = prepared_task(inputs/'run')[2].cases
    path = inputs/'inputs.bf16'
    path.write_bytes((inputs/'swiglu-128-prefill.bf16').read_bytes())
    spec = profile_case_spec(case)
    pair = _profile_capture(spec,inputs/'result.json')
    assert pair['gate'][0,0,0] == 1 and pair['up'][0,0,0] == 0x3f80
    readback = dict(protocol=PROTOCOL, observed=describe_inputs(pair),
                    tensor_devices=dict(gate='cuda:0',up='cuda:0'))
    row = dict(input_fidelity=readback, capture_sha256=case.capture_sha256,
               checksum=dict(dtype='torch.bfloat16',shape=[1,128,6144]))
    assert profile_input_matches(case,row)
    readback['tensor_devices']['up'] = 'cpu'
    assert not profile_input_matches(case,row)
    path.write_bytes(bytes(path.stat().st_size))
    with pytest.raises(ValueError):
        _profile_capture(spec,inputs/'result.json')


@pytest.mark.parametrize('bad', [dict(precision='fp16'),dict(request='not registered'),
    dict(shapes=[[1,1,6144]]),dict(shapes=[[2,128,6144]]),dict(shapes=[[1,128,4096]]),
    dict(hardware='mock_gpu'),dict(dsl='python')])
def test_scope(tmp_path,bad):
    with pytest.raises(tools.ToolError):
        tools.prepare(DECL|bad,tmp_path/'run')


def test_missing(inputs):
    (inputs/'swiglu-1024-decode.bf16').unlink()
    with pytest.raises(tools.ToolError):
        tools.prepare(DECL,inputs/'run')


def test_mcp_precision(monkeypatch):
    def choices():
        prepare = next(t for t in mcp_server._tool_definitions(True) if t['name']=='operator_prepare')
        return prepare['inputSchema']['properties']['precision']['enum']
    monkeypatch.delenv('OPERATOR_AGENT_QWEN_CASES', raising=False)
    before = choices()
    monkeypatch.setenv('OPERATOR_AGENT_QWEN_CASES','cases')
    assert before == choices() and 'bf16' in before


def test_conditional_precision():
    from operator_agent.core.task_declaration import field_state
    assert field_state(DECL)['ok']
    for other in (dict(operator='matmul'), dict(request='other'), dict(precision='fp16')):
        assert not field_state(DECL|other)['ok']


def test_receipt_integrity(tmp_path):
    from benchmarks.experiments.v014.audit import sha, verified_candidate
    source = tmp_path/'candidate.py'
    source.write_text('example')
    binding = dict(source_hash=sha(source))
    result = tmp_path/'result.json'
    result.write_text(json.dumps(dict(binding=binding,implementation_stable=True)))
    seal = dict(evidence_complete=True,binding=binding,
                files_sha256={p.name:sha(p) for p in (source,result)})
    (tmp_path/'complete.json').write_text(json.dumps(seal))
    assert verified_candidate(source)['binding'] == binding
    source.write_text('changed')
    with pytest.raises(ValueError,match='Changed evidence'):
        verified_candidate(source)


def test_precision_negative():
    torch = pytest.importorskip('torch')
    from remote_scripts.run_kernel import _reference_torch, _qwen_views
    gate = torch.linspace(-4, 4, 6144).bfloat16().reshape(1,1,-1)
    up = torch.full_like(gate,1.75)
    inputs = dict(gate=gate.view(torch.int16),up=up.view(torch.int16))
    ref, baseline = _reference_torch('swiglu',{k:v.numpy() for k,v in inputs.items()})
    assert baseline == 'pytorch_eager'
    assert torch.equal(ref().cpu(),torch.nn.functional.silu(gate)*up)
    assert not torch.equal(ref().cpu(),(torch.nn.functional.silu(gate.float())*up.float()).bfloat16())
    with pytest.raises(ValueError):
        _qwen_views(dict(inputs,up=inputs['up'][...,::2]))
