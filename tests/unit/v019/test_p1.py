"""P1 can be re-scored offline. Private H20 ledgers are needed only to re-extract receipts."""
from copy import deepcopy

import pytest

from benchmarks.experiments.v019 import p1, p1_audit
from benchmarks.experiments.v018.p1 import read
from operator_agent.decide.noise_preflight import run_preflight


@pytest.fixture(scope='module')
def published():
    return read(p1.DOCS / 'p1.json')


def test_p1_campaign(published):
    assert published['tool_version'] == 37 and published['model_calls'] == 0
    assert published['threshold_pct'] == 2.5 and published['device'] == 'NVIDIA H20'
    assert list(published['controls']) == list(p1.ORDER)
    assert published['passed'] == all(c['passed'] for c in published['controls'].values())


@pytest.mark.parametrize('name', p1.ORDER)
def test_replay_from_public_receipts(published, name):
    evidence = published['controls'][name]
    control = p1.plan()['controls'][name]
    frozen = read(p1.DOCS / 'p0-evidence.json')['fixtures'][control['declaration']['operator']]
    assert evidence['suite'] == frozen['suite'] and evidence['contract'] == frozen['contract']
    assert evidence['target'] == frozen['min_speedup']
    assert evidence['verified_inputs'] == 3 * (len(frozen['cases']) + 1)
    assert evidence['reference_receipts'] == (32 if name == 'attention' else 0)
    windows = evidence['windows']
    assert len(windows) <= 3 and all(w['action'] != 'start' for w in windows[:-1])
    samples = windows[-1]['samples_ms']
    assert len(samples) == 5
    reconstructed = run_preflight(iter(samples).__next__, reps=5, planned_effect_pct=5.)
    assert reconstructed['action'] == windows[-1]['action'] == 'start'
    assert reconstructed['effective_band_pct'] == evidence['band_pct']
    seed, probe, final = evidence['rounds']
    assert [r['purpose'] for r in evidence['rounds']] == ['explore', 'explore', 'final']
    assert seed['source'] == frozen['seed'] and probe['source'] == control['probe']
    assert final['source'] == evidence['recommended_source']
    for r in evidence['rounds']:
        if 'ms' in r:
            assert r['ms'] > 0 and r['reference_ms'] > 0
            assert r['speedup'] == pytest.approx(r['reference_ms'] / r['ms'], abs=0.00006)
    assert evidence['formal_gain'] == (evidence['independent_improvement'] and final['target_met'])
    assert all(evidence[k] == v for k, v in p1_audit.assess(name, evidence).items())


@pytest.mark.parametrize('key,value', [('cache', True), ('contaminated', True), ('validity', 'degraded'),
                                       ('usable', False), ('primary_passed', False), ('source', 'other')])
def test_invalid_final_never_gets_exploration_credit(published, key, value):
    control = deepcopy(published['controls']['positive'])
    control['rounds'][-1][key] = value
    result = p1_audit.assess('positive', control)
    assert not result['passed'] and not result['independent_improvement']


def test_both_exploration_and_independent_final_must_clear_the_band(published):
    c = deepcopy(published['controls']['positive'])
    c['rounds'][0]['ms'] = 1
    c['rounds'][1]['ms'] = c['rounds'][2]['ms'] = 0.975
    assert not p1_audit.assess('positive', c)['passed']
    c['rounds'][1]['ms'] = 0.97
    assert not p1_audit.assess('positive', c)['passed']
    c['rounds'][2]['ms'] = 0.97
    c['band_pct'] = 3
    assert not p1_audit.assess('positive', c)['passed']
    c['band_pct'] = 2.99
    assert p1_audit.assess('positive', c)['passed']
    c['pairs'][0]['formal_clean'] = False
    assert not p1_audit.assess('positive', c)['passed']


def test_retaining_a_slow_candidate_fails_rollback(published):
    c = deepcopy(published['controls']['negative'])
    c['recommended_source'] = c['rounds'][2]['source'] = c['rounds'][1]['source']
    c['recommended_round'] = 2
    assert not p1_audit.assess('negative', c)['passed']


def test_same_source_cannot_earn_improvement_even_with_a_fast_reading(published):
    c = deepcopy(published['controls']['same'])
    c['rounds'][-1]['ms'] *= .9
    assert not p1_audit.assess('same', c)['independent_improvement']
    c['formal_gain'] = True
    assert not p1_audit.assess('same', c)['passed']


@pytest.mark.parametrize('drift', [dict(failed=['s4096-causal']), dict(ms=1.0),
                                   dict(cases={'passed': 8}), dict(primary_passed=False)])
def test_attention_negative_control_is_specific_and_never_timed(published, drift):
    c = deepcopy(published['controls']['attention'])
    c['rounds'][1].update(drift)
    assert not p1_audit.assess('attention', c)['passed']
