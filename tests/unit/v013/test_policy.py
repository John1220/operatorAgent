"""A model policy must survive unseen timing, memory, precision and binding failures."""
import json
from pathlib import Path

import pytest

from operator_agent.decide.workloads.qwen import decide, plan

ROOT = Path(__file__).resolve().parents[3]/'docs/v013'


def read(name):
    return json.loads((ROOT/name).read_bytes())


def test_discovery_is_reproducible_and_uses_hotspots():
    ranking = read('ranking.json')
    evidence = read('swiglu/evidence.json')
    assert plan(ranking, evidence) == read('policy/plan.json')
    ranking['prefill']['agent']['ranked'] = []
    candidate = plan(ranking, evidence)
    assert all('prefill' not in r for r in candidate['routes'].values())
    evidence['final']['ok'] = False
    with pytest.raises(ValueError):
        plan(ranking, evidence)


def test_archived_decision():
    assert decide(read('policy/plan.json'), read('policy/trial.json')) == read('policy/decision.json')


@pytest.fixture
def good():
    policy, report = read('policy/plan.json'), read('policy/trial.json')
    for row in report['lengths'].values():
        for pair in row['pairs']:
            for phase in ('prefill', 'decode'):
                pair['candidate'][phase] = pair['base'][phase]*0.98
            pair['candidate']['peak_mib'] = pair['base']['peak_mib']
    assert decide(policy, report)['routes'] == policy['routes']
    return policy, report


@pytest.mark.parametrize('reason', ['numeric', 'memory', 'decode', 'prefill_regression'])
def test_partial_rollback(good, reason):
    policy, report = good
    row = report['lengths']['128']
    if reason == 'numeric':
        row['sdpa']['candidate']['different_tokens'] = 1
    elif reason == 'memory':
        row['pairs'][0]['candidate']['peak_mib'] += 17
    elif reason == 'decode':
        for pair in row['pairs'][::2]:
            pair['candidate']['decode'] = pair['base']['decode']*1.01
    else:
        for pair in row['pairs']:
            pair['candidate']['prefill'] = pair['base']['prefill']*1.02
    result = decide(policy, report)
    assert result['decisions']['128']['reasons'] == [reason]
    assert result['routes'] == policy['routes'] | {'128': {}}


@pytest.mark.parametrize('damage', ['gpu', 'policy', 'source_hash', 'rms_sha', 'missing', 'order', 'nan'])
def test_reject_incomplete_or_mismatched_trial(good, damage):
    policy, report = good
    rows = report['lengths']['4096']['pairs']
    if damage == 'missing':
        rows.pop()
    elif damage == 'order':
        rows.reverse()
    elif damage == 'nan':
        rows[0]['base']['decode'] = float('nan')
    else:
        report[damage] = 'different'
    with pytest.raises(ValueError):
        decide(policy, report)


def test_clean_checkout_sources(tmp_path):
    from benchmarks.experiments.v013.policy.experiment import KERNELS, prepare

    assert prepare(KERNELS/'candidate.py', KERNELS/'kernel.py') == read('policy/plan.json')
    (tmp_path/'kernel.py').write_text('changed')
    with pytest.raises(ValueError, match='source mismatch'):
        prepare(KERNELS/'candidate.py', tmp_path/'kernel.py')


def bound_evidence():
    evidence = read('swiglu/evidence.json')
    for receipt in [evidence['final'], *(t['verification'] for t in evidence['trials'])]:
        for name, case in receipt['cases'].items():
            case['capture_sha256'] = evidence['captures'][name]['digest']
    return evidence


@pytest.mark.parametrize('damage', ['empty', 'invented', 'holdout', 'digest', 'layer', 'trace',
                                    'source', 'selected', 'failed', 'gpu', 'kernel', 'totals'])
def test_invalid_discovery_does_not_generate_routes(damage):
    evidence = bound_evidence()
    ranking = read('ranking.json')
    assert plan(ranking, evidence)['routes'] == read('policy/plan.json')['routes']
    final = evidence['final']
    trial = evidence['trials'][0]
    counters = evidence['counters']['fusion']
    if damage == 'empty':
        final['cases'].clear()
    elif damage == 'invented':
        final['cases'] = {str(i): dict(bad_elements=0) for i in range(8)}
    elif damage == 'holdout':
        evidence['captures'].pop('1792-decode.pt')
    elif damage == 'digest':
        final['cases']['1792-decode.pt']['capture_sha256'] = '0'*64
    elif damage == 'layer':
        evidence['captures']['1792-prefill.pt']['layer'] = 0
    elif damage == 'trace':
        evidence['trials'].clear()
    elif damage == 'source':
        trial['code'] += ' '
    elif damage == 'selected':
        evidence['selected'] = '0'*64
    elif damage == 'failed':
        trial['verification']['ok'] = False
    elif damage == 'gpu':
        trial['verification']['gpu'] = 'another'
    elif damage == 'kernel':
        counters['kernels'][0]['Kernel Name'] = 'unrelated'
    else:
        counters['totals']['lts__t_bytes.sum'] += 1
    with pytest.raises(ValueError):
        plan(ranking, evidence)
