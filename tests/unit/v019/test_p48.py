"""P4.8 design checks. Never load provider configuration, start a model or call SSH."""
import pytest

from benchmarks.experiments.v018.p1 import read, sha
from benchmarks.experiments.v019 import p44, p48, p48_audit as audit, p4_score
from operator_agent.core.run_contract import digest


def test_frozen_protocol_and_shared_floor():
    before=read(p44.TARGET)
    plan=read(p48.TARGET)
    assert plan['parent']==digest(before)
    assert plan['order']==list(p4_score.ORDER)
    for k in ('treatment','search','control','versions','policy_version','policy','order','tasks',
              'provider','model','effort','thinking_budget','physical_call_limit','protocol',
              'cutoff','analysis','meter','recovery','scoring','endpoints'):
        assert plan[k]==before[k]
    assert plan['floors']=={'rmsnorm':12288,'attention':8192}
    assert plan['provider']=='minimax-m-plan' and plan['model']=='DeepSeek-Flash'
    assert plan['effort']=='low' and plan['thinking_budget']==2048 and not plan['fallback_provider']
    assert plan['versions']=={'A':37,'B':38} and plan['policy_version']==3
    assert all(plan['trees'][k]!=before['trees'][k] for k in ('1','2'))
    assert plan['launcher']==sha(p48.Path(p48.__file__))
    assert set(plan['schedule'])==set(p48.SCHED)
    assert all(cfg['budget']['max_verifications']==5 for cfg in plan['tasks'].values())


@pytest.mark.parametrize('change',[{'free_mib':12287},{'samples':2},{'elapsed_s':60.1},
                                   {'util_pct':6},{'minimum_mib':8192}])
def test_reject_invalid_admission(change):
    facts=dict(free_mib=12288,minimum_mib=12288,elapsed_s=60,samples=3,util_pct=5)
    assert audit.admission(facts,12288)==facts
    with pytest.raises(ValueError):
        audit.admission(dict(facts,**change),12288)


def test_pre_reservation_refusal_is_not_a_failed_launch():
    refused=dict(reserved=False,event='gpu_busy',execution='not_started')
    failed=dict(reserved=True,started=False,event='runner_not_started',execution='not_started')
    ok=dict(reserved=True,started=True,event=None,execution='quiescent',admission=dict(elapsed_s=7))
    data=audit.resources([dict(resource=dict(attempts=[refused,failed,ok]),
                               rounds=[{},dict(ms=.3,gpu_shared=True,contaminated=False)])])
    assert data['attempts']==3 and data['reserved']==2 and data['pre_reservation']==1
    assert data['execution']==dict(quiescent=1,not_started=1)
    assert data['timed']==data['shared']==1 and data['contaminated']==0
    assert data['wait_s']['median']==7


def test_only_exact_host_directory_refusal_counts_as_blocked(tmp_path):
    guard=audit.p3_audit.rejected_directory
    event=dict(tool='mcp__operator__operator_verify',input=dict(run_dir=str(tmp_path/'wrong')))
    result=dict(status='error',result='Error: 请保留当前任务目录；开始独立的新任务需用户直接输入 /op new。')
    assert guard(event,result)
    assert guard(dict(event,tool='mcp__operator__operator_status'),result)
    assert not guard(event,dict(result,status='completed'))
    assert not guard(event,dict(result,result='unrelated'))
    assert not guard(dict(event,tool='other__operator_verify'),result)


def test_never_replace_a_started_model(tmp_path):
    for name in ('requests.jsonl','events','usage.jsonl','meta.json','prompt.txt','finished.json'):
        (tmp_path/name).touch()
        with pytest.raises(ValueError,match='Never replace'):
            audit.p48_continue.loss(tmp_path,'gpu_busy')
        (tmp_path/name).unlink()
    assert audit.p48_continue.loss(tmp_path,'gpu_busy')['reserved']==0


def test_pre_model_startup_cost_does_not_disappear():
    plan=read(p48.TARGET)
    correction=read(audit.p48_queue.TARGET)
    assert correction['parent']==digest(plan)
    assert correction['initial']['reserved']==1
    assert correction['initial']['model_calls']==correction['initial']['tokens']==0
    assert correction['initial']['stage']=='launch' and correction['exclude']==[5]
    assert correction['launcher']==sha(p48.Path(audit.p48_queue.__file__))
    assert read(p48.p4.DOCS/'p48-continuation.json')['launcher']==sha(p48.Path(audit.p48_continue.__file__))


def test_published_session_denominators_and_results():
    plan=read(p48.TARGET)
    data=read(audit.TARGET)
    assert data['plan']==digest(plan) and data['complete']
    assert data['paired']==p4_score.tally(data['pairs']) and len(data['pairs'])==8
    assert data['initial_device']['index']==5 and data['devices']['rmsnorm-4']['index']!=5
    assert all(not e['tokens'] and not e['model_calls'] for e in data['startup_losses'])
    assert audit.p44_audit.strict_counts(data['tasks'],[e for e in data['startup_losses']
                        if e['reserved']])==data['original_allocations']
    rows=[]
    for task in p48.TASKS:
        slots=data['tasks'][task]['slots']
        assert {name:s['arm'] for name,s in slots.items()}==dict(p4_score.sequence())
        assert data['tasks'][task]['groups']==audit.groups(list(slots.values()))
        for key,s in slots.items():
            rows.append(s)
            device=data['devices'][task+'-'+key[0]]
            assert s['gpu_index']==device['index'] and device['error'] is None
            assert len(device['selection_samples'])==6 and all(
                f>=plan['floors'][task] and u<=5 for f,u in device['selection_samples'])
            assert s['policy_version']==(3 if s['arm']=='B' else None)
            assert 1<=len(s['rounds'])<=5 and s['rounds'][0]['source']==plan['tasks'][task]['fixture']['seed']
            cost=s['costs']
            assert 0<=cost['bound']<=22 and cost['calls']==len(cost['steps'])<=23
            assert cost['totalTokens']==sum(r['totalTokens'] for r in cost['steps'] if r['totalTokens'] is not None)
            assert cost['totalTokens']==sum(cost[k] for k in audit.p3_audit.results.PARTS)
            if s['D']:
                v=s['rounds'][-1]
                assert v['purpose']=='final' and v['passed'] and not v['cache']
                assert v['source']==s['rounds'][s['best_round']-1]['source']
                assert v['cases']=={'passed':len(plan['tasks'][task]['fixture']['cases'])}
            if s['V']:
                assert s['D'] and s['rounds'][-1]['validity']=='valid'
                assert s['delta_pct']==pytest.approx(100*(1-s['rounds'][-1]['ms']/s['rounds'][0]['ms']),abs=1e-6)
            assert not s['E'] or (s['V'] and s['delta_pct']>max(2.5,s['band_pct']))
            assert not s['G'] or (s['E'] and s['rounds'][-1]['target_met'])
    assert data['groups']==audit.groups(rows)
    for arm,value in data['groups'].items():
        assert value['n']==8 and value['resources']['reserved']==value['verifications']
