"""Offline JIT and shape/layout evidence checks. No model or device calls."""
import json
from copy import deepcopy

import pytest

from operator_agent.decide.correctness_profiles import fused_ln_residual_suite
from operator_agent.decide.failure_route import classify
from operator_agent.decide.measurement import TRANSPORT_KEY, TRANSPORT_UNKNOWN
from operator_agent.generate.diagnostics.repair import repair_evidence
from tests.unit.test_candidate_compile_evidence import SOURCE, compiler, verifier_result


def test_jit_launch_error_uses_the_full_candidate_and_excludes_diagnostics_prose(compiler):
    result = verifier_result(compiler)
    route = classify([result], source=SOURCE)
    assert (route.kind, route.route) == ('compile', 'fix')
    assert not route.fix_not_rewrite and route.counts_as_iteration
    assert '第 7 行' in route.reason
    r = dict(round=1, route=route.as_dict(), levels=dict(L1=True, L2=False),
             verdicts=[dict(level='L2', metrics=result.metrics)])
    facts = repair_evidence(SOURCE, r, None)
    assert facts['source_span']['line'] == 7 and facts['source_span']['column'] == 12
    assert 'synthetic' not in json.dumps(facts) and 'PRIVATE' not in json.dumps(facts)
    assert repair_evidence(SOURCE+'# drift', r, None) is None
    assert classify([result], source=SOURCE+'# drift').kind != 'compile'
    result.metrics['candidate_compile_failure']['line'] = 1000
    assert classify([result], source=SOURCE).kind != 'compile'


def test_compiler_evidence_handles_late_suite_case_and_unknown_transport(compiler):
    result = verifier_result(compiler)
    m = result.metrics
    result.metrics = dict(correctness=dict(verdict='failed', cases=[dict(verdict='failed', metrics=m)]))
    assert classify([result], source=SOURCE).kind == 'compile'
    result.metrics[TRANSPORT_KEY] = TRANSPORT_UNKNOWN
    assert classify([result], source=SOURCE).route == 'hold'
    del result.metrics[TRANSPORT_KEY]
    result.metrics['correctness']['verdict'] = 'unknown'
    assert classify([result], source=SOURCE).route == 'hold'
    result.metrics['correctness']['verdict'] = 'failed'
    m['reference_error'] = True
    assert classify([result], source=SOURCE).kind != 'compile'


def failed_round(suite, number, failures):
    cases = []
    for c in suite.cases:
        failed = c.case_id in failures
        cases.append(dict(case_id=c.case_id, pattern=c.pattern, layout=c.layout,
                          shape_key=c.inputs.key(), verdict='failed' if failed else 'passed',
                          dtypes={t.name: t.dtype for t in c.inputs.tensors},
                          reason='untrusted text',
                          metrics=dict(input_fidelity_verified=True, coverage=1, reference_nonfinite=0,
                                       required_matched_ratio=1, bad_elements=int(failed),
                                       compared_elements=264, first_bad_index=0 if failed else None)))
    correctness = dict(suite_hash=suite.digest(), declared_cases=len(cases), verdict='failed', cases=cases)
    return dict(ok=True, round=number, contract_hash='same', backend='ssh', implementation_stable=True,
                evidence_complete=True, route=dict(kind='numeric', route='debug_fix'),
                levels=dict(L1=True, L2=False), binding=dict(pinned_target=dict(gpu='card')),
                verdicts=[dict(level='L2', passed=False, metrics=dict(correctness=correctness))])


def test_full_suite_layout_pairs_and_transitions_ignore_order_and_never_leak_text():
    suite = fused_ln_residual_suite()
    bad = 'fused-ln-residual-8x33-large_varying-strided'
    other = 'fused-ln-residual-8x33-near_constant-strided'
    before = failed_round(suite, 1, {bad, bad.replace('strided', 'contiguous')})
    after = failed_round(suite, 2, {bad, other})
    after['verdicts'][0]['metrics']['correctness']['cases'].reverse()
    f = repair_evidence('source', after, suite, before)
    assert f['by_layout']['strided'] == dict(passed=8, failed=2)
    assert f['strided_failed_contiguous_passed'] == 2
    assert f['changes'] == dict(passed_to_passed=29, passed_to_failed=1, failed_to_failed=1, failed_to_passed=1)
    assert f['examples']['strided']['first_bad'] == 0
    assert 'untrusted' not in json.dumps(f)
    assert repair_evidence('source', before, suite)['strided_failed_contiguous_passed'] == 0
    for change in (dict(contract_hash='drift'), dict(round=3), dict(binding={}), dict(backend='other'),
                   dict(implementation_stable=False), dict(cache_hit=True), dict(evidence_complete=False)):
        copy = deepcopy(before)
        copy.update(change)
        assert 'changes' not in repair_evidence('source', after, suite, copy)


@pytest.mark.parametrize('damage', [
    lambda c: c.update(suite_hash='wrong'),
    lambda c: c['cases'].pop(),
    lambda c: c['cases'].__setitem__(0, c['cases'][1]),
    lambda c: c['cases'][0].update(verdict='not_run'),
    lambda c: c['cases'][0].update(layout='bogus'),
    lambda c: c['cases'][0]['metrics'].update(input_fidelity_verified=False),
    lambda c: c['cases'][0]['metrics'].update(bad_elements=True),
    lambda c: c['cases'][0]['metrics'].update(reference_error='unknown'),
    lambda c: c['cases'][0]['metrics'].update({TRANSPORT_KEY: TRANSPORT_UNKNOWN}),
])
def test_unbound_or_unknown_cases_never_support_a_layout_contrast(damage):
    suite = fused_ln_residual_suite()
    row = failed_round(suite, 1, {suite.cases[-1].case_id})
    damage(row['verdicts'][0]['metrics']['correctness'])
    assert repair_evidence('source', row, suite) is None
