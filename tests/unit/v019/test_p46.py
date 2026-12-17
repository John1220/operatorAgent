"""P4.6 uses sealed device receipts. These tests never dispatch a task."""

import pytest

from benchmarks.experiments.v018.p1 import read
from benchmarks.experiments.v019 import p44, p46, p46_audit as score
from operator_agent.core.run_contract import digest
from operator_agent.execute import host_task_budget as hb, shared_gpu as gpu

PLAN = read(p46.PLAN)
GATES = PLAN['acceptance']


def test_registered_calibration_has_no_optimizer_or_provider():
    amendment = read(p46.AMENDMENT)
    from benchmarks.experiments.v019 import p410
    from benchmarks.experiments.v018.p1 import sha
    assert amendment['original']==digest(PLAN)
    code = dict(PLAN['code'])
    code['benchmarks/experiments/v019/p46.py']=amendment['launcher']
    delta=read(p410.TARGET)
    for path, expected in code.items():
        assert delta['old'].get(path,expected)==expected
        assert sha(p410.current_path(path))==delta['new'].get(path,expected)
    assert amendment['waves']==[2,3,4] and amendment['updated']==digest(dict(PLAN,code=code))
    original = read(p44.TARGET)
    assert PLAN['parent']==digest(original)
    assert PLAN['strategy_version']==3 and PLAN['tool_version']==38
    assert PLAN['model_calls']==PLAN['tokens']==0
    assert PLAN['selection_samples']==gpu.PAIR_SAMPLES and PLAN['admission_samples']==gpu.VERIFY_SAMPLES
    assert PLAN['wait_timeout_s']==gpu.WAIT_SECONDS
    assert not PLAN['replace_failures'] and PLAN['preflight_windows']==1
    assert [r[0] for r in PLAN['order']]==['rmsnorm','attention','attention','rmsnorm']
    for task, cfg in PLAN['controls'].items():
        assert cfg['fixture']==original['tasks'][task]['fixture']
        limits = hb.HostTaskLimits.from_dict(cfg['budget'])
        assert limits.max_verifications==2 and limits.final_reserve==1
        assert not limits.attention_experiments


def window():
    call = dict(reserved=True, started=True, wait_s=7., contaminated=False, shared=True,
                usable=True,ms=1.)
    return dict(index=3, seconds=30, preflight='start', calls=[call,dict(call)],
                comparable=True, delta_pct=0., within_cutoff=True, within_band=True)


def test_count_failed_selections_and_non_dispatches():
    rows = [window() for _ in range(3)]
    rows.append(dict(index=None,seconds=120.,calls=[]))
    result = score.assess(rows,GATES)
    assert result['passed'] and result['selection']==dict(n=3,total=4,pct=75.)
    assert result['selection_s']['maximum']==120.
    rows[-1] = dict(index=2, seconds=32,preflight='start',calls=[
        dict(reserved=False,started=False,wait_s=59,event='gpu_busy')])
    result = score.assess(rows,GATES)
    assert result['attempts']==7 and result['reserved']==6
    assert result['started']['total']==6 and result['end_to_end_start']['total']==7
    assert result['admission_s']['maximum']==59 and result['contaminated']['total']==6


@pytest.mark.parametrize('failure', ['startup','contamination','delta','false_gain','wait','missing_wait'])
def test_failure_cannot_disappear_into_a_clean_subset(failure):
    rows = [window() for _ in range(4)]
    w = rows[-1]
    if failure=='startup':
        w['calls'][1] = dict(reserved=True, started=False, wait_s=7, event='runner_not_started')
        w['comparable'] = False
    elif failure=='contamination':
        w['calls'][1].update(contaminated=True,usable=False)
        w['comparable'] = False
    elif failure=='delta':
        w.update(delta_pct=2.51,within_cutoff=False)
    elif failure=='false_gain':
        w.update(formal_gain=True)
    elif failure=='missing_wait':
        w['calls'][1]['wait_s'] = None
    else:
        for r in rows:
            for c in r['calls']:
                c['wait_s'] = 16
    assert not score.assess(rows,GATES)['passed']


def test_no_denominators():
    result = score.assess([dict(index=None, seconds=120, calls=[])], GATES)
    assert not result['passed'] and result['started']['pct'] is None
    assert result['contaminated']['pct'] is None and result['abs_delta_pct'] is None


@pytest.mark.parametrize('ms,stable', [(1.025,True),(.975,True),(.97499999999,False),(1.03,False)])
def test_threshold_uses_unrounded_symmetric_drift(monkeypatch,ms,stable):
    monkeypatch.setattr(hb,'_pair_evidence',lambda *a: dict(comparable=True,formal_clean=True))
    calls = window()['calls']
    calls[1]['ms'] = ms
    pair = score.comparison([{},{}], calls, dict(pct=.1),2.5)
    assert pair['within_cutoff'] is stable and not pair['within_band']
    calls[1]['usable'] = False
    assert not score.comparison([{},{}], calls, dict(pct=.1),2.5)['comparable']


def test_usable_individually_is_not_enough():
    result = score.comparison([{},{}],window()['calls'],dict(pct=.1),2.5)
    assert not result['comparable'] and 'gpu_missing' in result['pair']['reasons']


def test_published_metrics_recompute_from_all_allocations():
    data = read(score.TARGET)
    assert data['plan']==digest(PLAN) and data['amendment']==digest(read(p46.AMENDMENT))
    assert data['model_calls']==data['tokens']==0 and data['passed'] is False
    assert set(data['windows'])=={'attention','rmsnorm'}
    for task,rows in data['windows'].items():
        assert [r['wave'] for r in rows]==[1,2,3,4]
        stats = score.assess(rows,GATES)
        assert stats==data['summary'][task]
        n = 4 if task=='attention' else 1
        assert stats['passed'] is (task=='attention')
        assert stats['comparable']==stats['selection']==score.rate(n,4)
        assert stats['started']==stats['usable']==score.rate(2*n,2*n)
        assert stats['contaminated']==score.rate(0,2*n)
        assert stats['within_band']==n and stats['false_gains']==0
        for r in rows:
            if r['error']:
                assert r['index'] is None and not r['calls'] and task=='rmsnorm'
                continue
            assert len(r['selection_samples'])==6 and r['index'] not in r['exclude']
            assert all(not gpu.pressure(f,u,gpu.minimum_mib(task)) for f,u in r['selection_samples'])
            assert len(r['preflight_ms'])==5
            assert [c['purpose'] for c in r['calls']]==['explore','final']
            assert all(c['execution']=='quiescent' and c['l2'] and c['shared'] and c['samples']==3
                       and c['cases']==dict(passed=len(PLAN['controls'][task]['fixture']['cases']))
                       for c in r['calls'])
            a,b = [c['ms'] for c in r['calls']]
            assert r['delta_pct']==pytest.approx(100*(b-a)/a,abs=1e-8)
    assert data['summary']['rmsnorm']['selection_failures']==dict(gpu_probe_timeout=1,gpu_no_window=2)
