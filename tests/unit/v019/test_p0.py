"""Hand-labelled historical decisions, prefix isolation and failure controls for P0."""
from copy import deepcopy
from dataclasses import replace
import json

import pytest

from benchmarks.experiments.v019 import p0
from benchmarks.experiments.v019.decision import decisions


@pytest.fixture(scope='module')
def archive():
    return {name: (plan, row, points) for name, plan, row, points in p0.histories()}


def events(case):
    plan, row, points = case
    return plan, list(p0.observations(deepcopy(row['rounds']), points))


def test_snapshot_and_original_outcomes():
    report = p0.replay()
    assert report == json.loads(p0.REPORT.read_bytes())
    traces = report['traces']
    assert len(traces) == 18 and report['reservations'] == 134
    scores = {name: trace['historical'] for name, trace in traces.items()}
    assert sum(s['independent_l2'] for s in scores.values()) == 14
    assert sum(s['lower_latency'] for s in scores.values()) == 9
    assert not any(s['formal_gain'] for s in scores.values())
    for arm, count in [('standard', 2), ('operator', 1)]:
        assert sum(s['independent_l2'] for k, s in scores.items()
                   if k.startswith('p4/') and k.endswith('/' + arm)) == count
    assert scores['p4/attention/standard']['final_vs_seed_pct'] == 2.9248
    assert scores['p5/matmul/operator']['final_vs_seed_pct'] == 0.0341
    assert scores['incremental/matmul/operator']['final_vs_seed_pct'] == 4.7612
    assert scores['p4-large/rmsnorm/operator']['target_met']
    assert not scores['p4-large/rmsnorm/operator']['lower_latency']


def test_contract_and_public_supplement():
    data = json.loads(p0.EVIDENCE.read_bytes())
    assert data['contract_version'] == 37
    assert {op: len(f['cases']) for op, f in data['fixtures'].items()} == {
        'matmul': 15, 'attention': 9, 'rmsnorm': 16, 'rmsnorm-large': 17}
    assert 's1537-nocausal' in data['fixtures']['attention']['cases']
    for name, trace in data['traces'].items():
        assert trace['version'] == (34 if name.startswith('incremental/') else 33)
        for point in trace['observations']:
            assert set(point) <= {'n', 'elapsed_s', 'bound_used', 'clean', 'compile_failure'}
            assert all(type(v) in (int, bool) for v in point.values())


# Independent of the generated snapshot. Each label is the action immediately AFTER reservation n.
@pytest.mark.parametrize('case', json.loads(p0.CASES.read_bytes()),
                         ids=lambda c: f"{c['trace']}#{c['through']}")
def test_decision_cases(case):
    step = p0.prefix(case['trace'], case['through'])
    assert {k: step[k] for k in case['expect']} == case['expect']


def test_every_decision_is_prefix_invariant(archive):
    expected = json.loads(p0.REPORT.read_bytes())['traces']
    checked = 0
    for name, (plan, row, points) in archive.items():
        for k in range(1, len(points) + 1):
            # The next item would raise if a step tried to inspect its successor.
            def truncated():
                yield from p0.observations(row['rounds'][:k], points[:k])
                raise AssertionError('future round accessed')
            stream = decisions(plan, truncated())
            for _ in range(k):
                result = next(stream)
            assert result == expected[name]['steps'][k-1]
            checked += 1
    assert checked == 134


def test_labels_future_timings_and_end_of_session_cannot_steer_search(archive):
    name = 'p4/attention/standard'
    plan, row, points = deepcopy(archive[name])
    expected = p0.prefix(name, 3)
    row.update(selection_review=None, delivery=None, final=False, formal_gain=True, bound=2000)
    row['rounds'][2]['delta_vs_incumbent_pct'] = -999
    row['rounds'][3:] = [None, None]
    for part in row['sessions']:
        part['steps'] = None
    assert p0.plan_for(name, row, json.loads(p0.EVIDENCE.read_bytes())) == plan
    stream = decisions(plan, p0.observations(row['rounds'], points[:3]))
    assert [next(stream) for _ in range(3)][-1] == expected


def test_missing_coverage_and_real_remaining_capacity(archive):
    op = p0.prefix('p5/matmul/operator', 5)
    assert op['slots_left'] == op['gap'] == 6 and op['calls_left'] == 34
    assert op['vs_best_pct'] == -0.1773 and op['distinct'] == 4
    report = p0.replay()['traces']
    assert report['p5/matmul/operator']['historical']['findings'] == [
        dict(at=6, issue='incomplete_final', missing=6, feasible=True)]
    assert report['p5/matmul/standard']['historical']['findings'][-1] == dict(
        at=12, issue='incomplete_final', missing=2, feasible=False)
    for arm in ('standard', 'operator'):
        trace = report['p5-sweep/matmul/' + arm]
        assert trace['steps'][5]['next_file'] == trace['steps'][6]['next_file'] == 6
        assert trace['historical']['findings'][0] == dict(at=7, issue='out_of_order', expected=6, actual=7)
    # A failed reservation never counts as coverage, even if a later retry succeeds.
    plan, seq = events(archive['p5/matmul/standard'])
    steps = list(decisions(plan, seq))
    assert seq[7]['source'] == seq[8]['source']
    assert steps[6]['distinct'] == steps[7]['distinct'] == 5
    assert steps[8]['distinct'] == 6 and steps[-1]['distinct'] == 8


def test_attention_spends_remaining_requests_on_final_before_repair(archive):
    plan, seq = events(archive['p4/attention/operator'])
    assert len(seq[2]['failed']) == 5 and all('causal' in key for key in seq[2]['failed'])
    _, slow, fail = decisions(plan, seq)
    assert slow['vs_best_pct'] == -55.6397 and slow['calls_left'] == 3
    assert fail['calls_left'] == 2 and fail['slots_left'] == 1
    assert fail['action'] == 'finalize'
    seq[2]['bound_used'] -= 1
    assert list(decisions(plan, seq))[-1]['action'] == 'repair'


@pytest.mark.parametrize('field,value,action', [
    ('measurement_validity', 'degraded', 'retest'),
    ('measurement_can_persist', False, 'pause'),
    ('benchmark_contaminated', True, 'pause'),
    ('median_time_ms', float('nan'), 'pause'),
    ('median_time_ms', 0, 'pause'),
    ('speedup_vs_baseline', None, 'pause'),
])
def test_invalid_measurement_cannot_promote(archive, field, value, action):
    plan, seq = events(archive['p4/matmul/operator'])
    seq[1]['timing'].update(median_time_ms=0.01)
    seq[1]['timing'][field] = value
    step = list(decisions(plan, seq[:2]))[-1]
    assert step['action'] == action and step['best'] == 1 and step['distinct'] == 0


@pytest.mark.parametrize('fault', [dict(clean=None), dict(device=False), dict(suite='other'),
                                    dict(cases={'passed': 8}), dict(cache=True), dict(levels={})])
def test_missing_or_mismatched_evidence_is_unknown(archive, fault):
    plan, seq = events(archive['p4/attention/standard'])
    seq[2].update(fault)
    step = list(decisions(plan, seq[:3]))[-1]
    assert step['result'] == 'unknown' and step['best'] == 1 and step['action'] == 'pause'


def test_thresholds_and_duplicate_identity(archive):
    plan, seq = events(archive['p4/matmul/operator'])
    seed, child = seq[:2]
    seed['timing']['median_time_ms'] = 1
    child['timing'].update(speedup_vs_baseline=1.3, l3_passed=True)
    child['levels']['L3'] = True
    for ms, result, action in [(0.99, 'inside_band', 'redirect'), (1.01, 'inside_band', 'redirect'),
                               (0.975, 'improved', 'refine'), (0.97499, 'improved', 'finalize')]:
        child['timing']['median_time_ms'] = ms
        step = list(decisions(replace(plan, band=1), [seed, child]))[-1]
        assert (step['result'], step['action']) == (result, action)
    repeated = dict(child, n=3)
    third = list(decisions(plan, [seed, child, repeated]))[-1]
    assert third['result'] == 'duplicate' and third['distinct'] == 1 and third['best'] == 2


def test_budget_and_structure_guards(archive):
    plan, seq = events(archive['p4/matmul/operator'])
    second = seq[1]
    for elapsed, action in [(plan.seconds - 1079, 'finalize'), (plan.seconds - 599, 'blocked'),
                            (None, 'pause')]:
        second['elapsed_s'] = elapsed
        assert list(decisions(plan, seq[:2]))[-1]['action'] == action
    with pytest.raises(ValueError, match='prefix'):
        list(decisions(plan, [seq[0], seq[2]]))
    with pytest.raises(ValueError, match='prefix'):
        list(decisions(plan, seq + [dict(second, n=5)]))
    with pytest.raises(ValueError, match='prefix'):
        list(decisions(replace(plan, verifications=2), seq[:2]))
    with pytest.raises(ValueError, match='backwards'):
        list(p0.observations(seq[:2], [dict(n=1, bound_used=3), dict(n=2, bound_used=2)]))


def test_replayed_contract37_termination_reasons_are_labels_only():
    evidence = json.loads(p0.EVIDENCE.read_bytes())['traces']
    assert evidence['p5/matmul/operator']['contract37_final'] == {'5': 'noise_band_converged'}
    assert evidence['p4-large/rmsnorm/operator']['contract37_final']['1'] == 'correctness_only'
    assert not evidence['p4/attention/operator']['contract37_final']
    assert list(evidence['incremental/matmul/operator']['contract37_final']) == ['11']


def test_two_inside_band_trials_still_require_more_coverage(archive):
    plan, seq = events(archive['p5/matmul/operator'])
    seq[4]['timing']['median_time_ms'] = seq[2]['timing']['median_time_ms']
    steps = list(decisions(plan, seq[:5]))
    assert [s['result'] for s in steps[-2:]] == ['inside_band', 'inside_band']
    assert steps[-1]['action'] == 'redirect' and steps[-1]['gap'] == 6


def test_wrong_final_cannot_change_incumbent_or_inherit_earlier_improvement(archive):
    plan, seq = events(archive['incremental/matmul/operator'])
    seq[-1]['source'] = plan.seed
    last = list(decisions(plan, seq))[-1]
    assert last['best'] == 11 and last['result'] == 'unmatched_final'
    assert 'vs_seed_pct' not in last and last['distinct'] == 10


def test_failure_without_compile_or_numeric_evidence_stays_unknown(archive):
    plan, seq = events(archive['p4-large/rmsnorm/operator'])
    seq[2].pop('compile_failure')
    assert list(decisions(plan, seq[:3]))[-1]['result'] == 'unknown'
