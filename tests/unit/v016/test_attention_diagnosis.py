import json
from pathlib import Path

import pytest

from operator_agent.app.hitl_tools import build_task
from operator_agent.core.contract import freeze_from_task
from operator_agent.core.schemas import VerificationLevel, VerificationResult
from operator_agent.core.task_declaration import DeclarationError, parse_declaration
from operator_agent.decide.correctness import as_suite
from operator_agent.decide.correctness_profiles import profile_check
from operator_agent.generate.repair_diagnoser import diagnose_candidate, validate_candidate_diagnosis

PACKAGE = Path(__file__).resolve().parents[3] / 'benchmarks/repro/attention_causal_20261109'
CASE = json.loads((PACKAGE / 'case.json').read_text())
SOURCE = (PACKAGE / 'candidate.py').read_text()


def evidence(tail=False):
    task = build_task(dict(CASE['declaration'], attention_tail=tail))
    suite = as_suite(task.constraints.correctness_suite)
    rows = []
    for case in suite.cases:
        length = case.inputs.tensors[0].shape[2]
        failed = length == 1537 if tail else case.inputs.scalars['causal'] and case.pattern == 'random'
        rows.append(dict(case_id=case.case_id, shape_key=case.inputs.key(), layout=case.layout,
                         pattern=case.pattern, dtypes=dict(K='fp16', Q='fp16', V='fp16'),
                         verdict='failed' if failed else 'passed',
                         metrics=dict(bad_elements=int(failed), compared_elements=length*2048,
                                      coverage=1, input_fidelity_verified=True, reference_nonfinite=0,
                                      max_error=0.002 if failed else 0, required_matched_ratio=1)))
    c = dict(cases=rows, profile=profile_check(task), suite_hash=suite.digest(),
             declared_cases=len(rows), verdict='failed')
    return task, [VerificationResult(level=VerificationLevel(level), passed=level == 'L1',
                  metrics={} if level == 'L1' else dict(correctness=c), message='')
                  for level in ('L1', 'L2')]


def test_tail_is_mandatory_for_new_tasks_and_bound():
    assert freeze_from_task(evidence()[0]).hash == freeze_from_task(evidence(True)[0]).hash
    assert freeze_from_task(evidence()[0]).hash != CASE['contract_hash']
    for override in [dict(attention_tail='false'), dict(operator='matmul', attention_tail=True)]:
        with pytest.raises(DeclarationError):
            parse_declaration(dict(CASE['declaration'], **override))


def test_precision_requires_source_and_verified_cases():
    task, results = evidence()
    d = diagnose_candidate(SOURCE, task, results)
    assert d['findings'][0]['kind'] == 'fp16_query_prescale_rounding'
    changed = SOURCE.replace('q = (q.to(tl.float32) * qk_scale).to(tl.float16)', 'q = q')
    assert diagnose_candidate(changed, task, results)['state'] == 'unknown'
    with pytest.raises(ValueError):
        validate_candidate_diagnosis(d, changed, task, results)
    c = results[1].metrics['correctness']
    c['cases'][0]['metrics']['input_fidelity_verified'] = False
    assert diagnose_candidate(SOURCE, task, results)['state'] == 'unknown'
    c['cases'][0]['metrics']['input_fidelity_verified'] = True
    c['cases'].pop()
    assert diagnose_candidate(SOURCE, task, results)['state'] == 'unknown'


def test_tail_requires_unmasked_reduction():
    task, results = evidence(True)
    src = SOURCE.replace('qk = tl.dot(q, tl.trans(k))', 'qk = tl.dot(q, tl.trans(k)) * qk_scale')
    d = diagnose_candidate(src, task, results)
    assert d['findings'][0]['kind'] == 'noncausal_tail_softmax_padding'
    masked = src.replace('        if STAGE == 2:', '''        if STAGE == 3:
            qk = tl.where((start_n + offs_n)[None, :] < N, qk, float("-inf"))
        if STAGE == 2:''')
    assert diagnose_candidate(masked, task, results)['state'] == 'unknown'
    results[1].metrics['correctness']['suite_hash'] = '0' * 64
    assert diagnose_candidate(src, task, results)['state'] == 'unknown'


def test_large_optimize_context_keeps_source_and_suite():
    from operator_agent.core.run_contract import code_hash, digest
    from operator_agent.generate.host_context import build_host_context, MAX_CONTEXT_BYTES

    task, _ = evidence(True)
    contract = freeze_from_task(task)
    src = SOURCE + '\n#' + 'a' * 3700
    result = dict(ok=True, source_hash=code_hash(src), contract_hash=contract.hash,
                  verdicts=[dict(level=l, passed=True, metrics={}) for l in ('L1', 'L2')])
    ctx = build_host_context(task, contract, phase='optimize', source=src, verification=result)
    assert len(json.dumps(ctx, ensure_ascii=False, separators=(',', ':')).encode()) <= MAX_CONTEXT_BYTES
    assert ctx['candidate']['source'] == src
    assert ctx['authoritative']['correctness_suite']['cases_total'] == 9
    assert ctx['diagnosis']['findings'] == []
    assert ctx['material_integrity']['skill_budget_per_role'] > 0
    assert ctx.pop('hash') == digest(ctx)
