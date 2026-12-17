"""P4.10. Reaped supervisor, device identity, incomplete receipts and budget protection."""
import json
import time

import pytest

from benchmarks.experiments.v018.p1 import read, sha
from benchmarks.experiments.v019 import p410, p48, p49
from operator_agent.app import hitl_tools as ht
from operator_agent.core.run_contract import digest
from operator_agent.execute import search_policy
from tests.unit.test_host_task_budget import rewrite_budget_state
from tests.unit.v019.test_search import K, SEED, TILE, open_task, register, simulate  # noqa: F401


def test_sealed_runtime_delta():
    before, now = read(p48.TARGET), read(p410.TARGET)
    original = {**before['schedule'], **before['treatment']}
    assert now['version']==search_policy.VERSION==before['policy_version']==3
    assert now['p49']==digest(read(p49.TARGET))
    assert now['old']=={p:original[p] for p in p410.CHANGED}
    assert {**original, **now['new']}=={p:sha(p410.current_path(p)) for p in original}
    assert set(now['new'])==set(p410.CHANGED)
    assert now['same_candidate']=='search_unstarted_repeat' and now['final']=='early_gain'
    assert not now['before']['can_finalize'] and now['after']['can_finalize']
    assert now['after']['best']==2 and now['reservations']==3 and not now['refunds']


@pytest.mark.parametrize('fault', ['gpu_busy','gpu_memory_low','missing','unknown','ready','wrong_owner',
                                   'gpu_probe_error','late','small_gain','coverage'])
def test_no_launch_guard(tmp_path, simulate, fault):
    policy = dict(mode='coverage', count=3) if fault=='coverage' else dict(mode='improve_seed')
    budget=open_task(tmp_path,policy,max_verifications=5)
    simulate(SEED)
    simulate(K, .99 if fault=='small_gain' else .90, speedup=1.,exp=register(tmp_path))
    owner='a'*32
    from benchmarks.experiments.v018.sweep import variant
    code=variant(64,128,32,3,4)
    record=budget.reserve(ht.code_hash(code),owner_invocation_id=owner,lease_host='fixture',
        backend='ssh',code=code,experiment_id=register(tmp_path,2),stop_after='L3')
    budget.finish(record['id'],outcome='failed')
    path=tmp_path/'tool-calls'/owner
    path.mkdir(parents=True)
    if fault!='missing':
        cleanup=dict(schema='operator-owned-cleanup-v1', invocation_id='b'*32 if fault=='wrong_owner' else owner,
                     remote_execution='unknown' if fault=='unknown' else 'not_started',
                     sessions_started=0,sessions_ready=0,backend_count=0,backends=[],completed_at=time.time())
        (path/'owned-cleanup.json').write_text(json.dumps(cleanup))
    if fault=='ready':
        (path/'owned-session-ready-1.json').touch()
    if fault=='late':
        rewrite_budget_state(tmp_path,lambda state:state.update(max_elapsed_s=state['max_elapsed_s']+3500))
    reason=fault if fault.startswith('gpu_') else 'gpu_busy'
    state=budget.confirm_unstarted(owner,reason)
    assert state['best_candidate']['round']==2 and state['reserved']==3
    assert state['remaining_exploration']==1
    if fault in ('missing','unknown','ready','wrong_owner','gpu_probe_error'):
        assert 'launch_refusal' not in state['records'][-1] and not state['can_reserve_final']
        return
    assert state['search']['result']=='device_unavailable'
    if fault in ('late','small_gain','coverage'):
        assert not state['search']['early_final_allowed']
        if fault=='coverage':
            assert state['search']['reason']=='coverage_unreachable' and state['search']['distinct']==1
        return
    assert state['can_reserve_final'] and state['search']['early_final_allowed']
    assert budget.confirm_unstarted(owner,reason)['reserved']==3
    with pytest.raises(ht.ToolError,match='search_unstarted_repeat'):
        simulate('# renamed\n'+code, exp=register(tmp_path,2))
    assert budget.snapshot()['reserved']==3
    assert simulate(final=True,ms=.91)['search']['result']=='confirmed'
