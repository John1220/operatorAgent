"""No remote work. The public P3 reports must retain clean, independent denominators."""
from copy import deepcopy
import json
import re

import pytest

from benchmarks.experiments.v019 import p3, p3_audit, p3_score
from operator_agent.decide.noise_preflight import run_preflight
from tests.unit.host.test_v082_selection import rows, preflight_band


def sample(final=.96):
    records = rows(1., .94, final)
    records[-1].update(purpose='final', source_hash=records[1]['source_hash'])
    views = [dict(ms=record['performance']['median_time_ms'], usable=True, primary_passed=True,
                  failed=[], cache=False, contaminated=False, target_met=False, speedup=1.)
             for record in records]
    records[-1]['performance']['l3_passed'] = False
    return records, views


def test_original_protocol_and_hashes():
    frozen = json.loads((p3_audit.DOCS/'p3-plan.json').read_text())
    assert frozen == dict(p3.plan(), runtimes=frozen['runtimes'])
    assert frozen['order'] == ['ABC','CBA']
    assert [k for k, _ in p3.sequence()] == ['1-1','1-2','1-3','2-1','2-2','2-3']
    assert frozen['versions'] == {'A':37,'B':38,'C':38}
    assert (frozen['provider'], frozen['model'], frozen['effort'], frozen['thinking_budget']) == (
        'minimax-m-plan', 'DeepSeek-Flash', 'low', 2048)
    assert frozen['budget']['max_verifications'] == 5 and frozen['physical_call_limit'] == 23
    assert frozen['budget']['max_model_calls'] == 22
    assert frozen['configs'] == [[128,128,32,3,4],[128,64,64,3,4],[64,128,64,3,4]]


def test_no_final_no_credit():
    records, views = sample()
    row = p3_score.endpoints(records[:-1], views[:-1], preflight_band(), 1.2)
    assert not any(row[k] for k in 'DVEG')
    assert row['delta_pct'] is None


@pytest.mark.parametrize('ms,improved', [(1.01,False), (.975,False), (.97499999,True), (.96,True)])
def test_independent_latency_not_exploration_or_reference(ms, improved):
    records, views = sample(ms)
    result = p3_score.endpoints(records, views, preflight_band(), 1.2)
    assert result['D'] and result['V'] and result['E'] == improved
    assert not result['G']
    assert result['delta_pct'] == pytest.approx(100*(1-ms))


@pytest.mark.parametrize('fault', ['cache','wrong_source','dirty','late','wrong_card','stale','unusable'])
def test_invalid_confirmation_never_gets_exploration_credit(fault):
    records, views = sample()
    band = preflight_band()
    if fault == 'cache':
        views[-1]['cache'] = True
    elif fault == 'wrong_source':
        records[-1]['source_hash'] = records[0]['source_hash']
    elif fault == 'late':
        records[-1]['finished_after_deadline'] = True
    elif fault == 'wrong_card':
        records[-1]['performance']['gpu_uuid'] = 'GPU-different'
    elif fault == 'stale':
        band['created_epoch'] -= 7300
    elif fault == 'dirty':
        records[-1]['performance']['benchmark_contaminated'] = True
    else:
        views[-1]['usable'] = False
    result = p3_score.endpoints(records, views, band, 1.2)
    assert not result['V'] and not result['E'] and not result['G']
    assert result['delta_pct'] is None


def test_cross_arm_direction_denominator_and_equality():
    left, _ = sample(.975)
    right, _ = sample(1.)
    band, valid = preflight_band(), {'V':True}
    def compare(a, b):
        return p3_score.compare(valid, valid, a, b, band, deepcopy(band))['winner']
    assert compare(left, right) == 'unresolved'
    left[-1]['performance']['median_time_ms'] = .96
    assert compare(left, right) == 'B' and compare(right, left) == 'C'
    left[0]['performance']['sm_clock_mhz_before'] = 1800.
    assert compare(left, right) is None


@pytest.fixture(scope='module')
def published():
    return p3.read(p3_audit.DOCS/'p3.json')


def test_archived_plan_and_totals(published):
    frozen = p3.read(p3_audit.DOCS/'p3-plan.json')
    assert published['plan'] == p3.digest(frozen)
    assert published['same_gpu'] and published['gpu'] == 'NVIDIA H20'
    slots = published['slots']
    assert [(key, row['arm']) for key, row in slots.items()] == list(p3.sequence())
    for arm in 'ABC':
        items = [s for s in slots.values() if s['arm'] == arm]
        assert len(items) == 2 and p3_audit.aggregate(items) == published['groups'][arm]
    assert not re.search(r'GPU-[0-9a-f]{8}|/(?:Users|private|home|data3)/|api_key|Bearer ', json.dumps(published))


@pytest.mark.parametrize('name,arm', list(p3.sequence()))
def test_published_independent_score_and_costs(published, name, arm):
    slot = published['slots'][name]
    frozen = p3.read(p3_audit.DOCS/'p3-plan.json')
    assert slot['version'] == frozen['versions'][arm] and slot['stack'] == published['stack']
    samples = slot['windows'][-1]['samples_ms']
    window = run_preflight(iter(samples).__next__, reps=5, planned_effect_pct=5.)
    assert window['action'] == 'start' and window['effective_band_pct'] == slot['band_pct']
    records, cost = slot['rounds'], slot['costs']
    assert len(records) <= 5 and records[0]['source'] == frozen['seed']
    assert len(cost['steps']) == cost['calls'] <= 23
    assert not cost['missing_usage'] and not cost['retries']
    for field in (*p3_audit.METRICS, 'reasoning_tokens'):
        assert cost[field] == sum(step[field] for step in cost['steps'])
    assert cost['totalTokens'] == sum(cost[k] for k in p3_audit.results.PARTS)
    if arm == 'C':
        assert not cost['calls'] and not cost['totalTokens']
        assert [r['source'] for r in records[1:-1]] == frozen['variants']
    else:
        assert cost['returned_models'] == {frozen['model']: cost['calls']}
        assert cost['bound'] == cost['calls'] - 1 <= 22
        assert cost['final_attempts'] == 1
        assert cost['above_requested_budget'] == sum(s['reasoning_tokens'] > 2048 for s in cost['steps'])
    assert slot['D'] and slot['V']
    seed, final = records[0], records[-1]
    assert final['purpose'] == 'final' and not final['promoted']
    assert final['source'] == records[slot['best_round']-1]['source']
    assert all(r['primary_passed'] and r['cases'] == {'passed':15} and r['device']
               and not r['cache'] and r['usable'] and r['contaminated'] is False for r in (seed,final))
    delta = 100*(seed['ms']-final['ms'])/seed['ms']
    assert slot['delta_pct'] == pytest.approx(delta, abs=0.000001)
    assert slot['E'] == (delta > max(slot['band_pct'], 2.5) and final['source'] != seed['source'])
    assert slot['G'] == (slot['E'] and final['target_met'])


def test_feedback_and_rejected_dispatch(published):
    slot = published['slots']['1-2']
    rejected, = [t for t in slot['costs']['trace'] if t.get('error') == 'search_change']
    assert rejected['rejected_config']['num_warps'] == 8 and rejected['rejected_config']['BLOCK_N'] == 256
    seed, warp, k, tile, final = slot['rounds']
    assert rejected['experiment_id'] not in {r['decision']['experiment_id'] for r in slot['rounds']}
    assert 'BLOCK_K=128' in warp['experiment']['change_description']
    assert abs(warp['vs_seed_pct']) < slot['band_pct'] and not warp['promoted']
    assert k['decision']['action'] == 'redirect' and k['decision']['reason'] == 'inside_band'
    assert k['config'] == dict(seed['config'], BLOCK_K=128) and not k['promoted']
    assert tile['decision']['reason'] == 'slower' and tile['decision']['parent_round'] == 1
    assert final['source'] == tile['source'] and final['decision']['slots_left'] == 0


def test_second_feedback_and_fallback(published):
    slot = published['slots']['2-2']
    seed, stages, group, warp, final = slot['rounds']
    assert 'GROUP_SIZE_M=8' in stages['experiment']['change_description']
    assert stages['vs_seed_pct'] < -slot['band_pct']
    assert group['decision']['action'] == 'redirect' and group['decision']['parent_round'] == 1
    assert 'GROUP_SIZE_M=8' in group['experiment']['change_description']
    assert warp['decision']['reason'] == 'inside_band' and slot['first_gain'] is None
    assert slot['best_round'] == 1 and final['source'] == seed['source']
    assert slot['V'] and not slot['E'] and not slot['G']
    assert slot['final_reasons'] == ['seed_delivered']


def test_pairwise_cutoffs_use_independent_times(published):
    pairs = published['pairs']
    assert [p['winner'] for p in pairs] == ['unresolved', 'C']
    for repeat, pair in enumerate(pairs, 1):
        assert pair['comparable'] and pair['repeat'] == repeat
        a, b, c = (published['slots'][pair[arm]] for arm in 'ABC')
        assert pair['B_minus_A_delta_pp'] == pytest.approx(b['delta_pct'] - a['delta_pct'], abs=1e-6)
        bm, cm = (slot['rounds'][-1]['ms'] for slot in (b,c))
        assert pair['threshold_pct'] == max(2.5, b['band_pct'], c['band_pct'])
        assert pair['B_vs_C_pct'] == pytest.approx(100*(cm-bm)/cm, abs=1e-6)
        assert pair['C_vs_B_pct'] == pytest.approx(100*(bm-cm)/bm, abs=1e-6)
    # The nominal fastest C exploration fell within the second preflight band.
    c = published['slots'][pairs[1]['C']]
    assert c['best_round'] == 3 and 0 < c['rounds'][3]['vs_best_pct'] < c['band_pct']
    assert c['rounds'][-1]['source'] == c['rounds'][2]['source'] != c['rounds'][3]['source']
