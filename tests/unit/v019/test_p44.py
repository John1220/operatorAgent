"""P4.4 ties recovery to model and device evidence. Tests are offline."""
from copy import deepcopy
import json

import pytest

from benchmarks.experiments.v018.p1 import read, sha
from benchmarks.experiments.v019 import p4, p4_score, p42, p44, p44_audit as audit
from operator_agent.core.run_contract import digest
from operator_agent.execute import host_task_budget as hb


def test_preserves_tasks_control_and_budgets():
    plan = read(p44.TARGET)
    prior = read(p4.DOCS/'p4-plan.json')
    assert plan['p4']==digest(prior) and plan['trees']['1']==prior['trees']['1']
    assert plan['trees']['2'] not in {prior['trees']['2'], read(p42.TARGET)['trees']['2']}
    assert plan['policy_version']==3 and plan['launcher']==sha(p4.HERE/'p44.py')
    assert plan['search']==plan['treatment']['operator_agent/execute/search_policy.py']
    assert 'operator_agent/generate/host_context.py' in plan['treatment']
    assert plan['tasks']=={k:prior['tasks'][k] for k in ('rmsnorm','attention')}
    assert plan['gpu_index']=={'rmsnorm':5,'attention':3}
    assert plan['order']==list(p4_score.ORDER)==['AB','BA','BA','AB']
    for k in ('policy','provider','model','effort','thinking_budget','versions','control',
              'runner','scoring','endpoints','physical_call_limit','meter','protocol','cutoff'):
        assert plan[k]==prior[k]
    assert plan['provider']=='minimax-m-plan' and plan['model']=='DeepSeek-Flash'
    assert plan['effort']=='low' and plan['thinking_budget']==2048
    assert plan['recovery']['max_per_task']==1 and plan['analysis']['pairs']==8
    assert plan['analysis']['full_p4_verdict'] is False


def recovered(tmp_path):
    (tmp_path/hb.MODEL_STATE).write_text(json.dumps(dict(records=[{},dict(finished_at=3000)])))
    (tmp_path/'contexts').mkdir()
    for name, epoch in [('before',1.),('after',3.1)]:
        (tmp_path/'contexts'/f'{name}.json').write_text(json.dumps(dict(phase='optimize',
            optimization=dict(experiment=dict(created_at=epoch)))))
    trace = [dict(step=1,tool='resume',status='completed'),
             dict(step=3,tool='resume',status='completed'),
             dict(step=4,tool='context',status='completed',phase='optimize'),
             dict(step=5,tool='verify',experiment_id='new')]
    rec = dict(id=2,reserved_epoch=4.,role='candidate',status='completed',purpose='explore',
               full_l2_passed=True,search=dict(experiment_id='new'))
    view = dict(levels=dict(L2=True),status='completed',device=True,cache=False,
                remote_execution='quiescent',vs_seed_pct=0.)
    costs = dict(calls=6,unbound=1,trace=trace)
    detail = dict(cut_requests=[2],dispatch=3,resumed=True,final_after=False,tokens_after=500)
    return dict(costs=costs,recovery=detail,rounds=[view],D=False,V=False,E=False,G=False),[rec]


@pytest.mark.parametrize('mode',['valid','failed','no_runner','cached','retest','final','earlier','rejected'])
def test_only_new_candidate_with_device_receipt_counts(tmp_path, mode):
    row,records = recovered(tmp_path)
    rec, = records
    view, = row['rounds']
    if mode=='failed':
        rec['status']=view['status']='failed'
    elif mode=='no_runner':
        view['remote_execution']='not_started'
    elif mode=='cached':
        view['cache']=True
    elif mode=='retest':
        rec['search']['retest_of']=1
    elif mode=='final':
        rec['purpose']='final'
    elif mode=='earlier':
        rec['reserved_epoch']=2.
    elif mode=='rejected':
        records.clear()
        row['rounds'].clear()
    audit.after_resume(tmp_path,row,records)
    summary = audit.recovery_summary([row])
    assert summary['resumed']==summary['registered_after']==1 and summary['D']==0
    assert summary['explored_after']==int(mode in ('valid','failed','no_runner','cached'))
    assert summary['completed_after']==summary['comparable_after']==int(mode=='valid')
    assert summary['final_after_resume']==int(mode=='final')
    assert summary['calls_after']==4 and summary['tokens_after']==500


def test_unconfirmed_recovery_cost_and_missing_evidence(tmp_path):
    row,records = recovered(tmp_path)
    row['recovery']['tokens_after']=None
    broken = deepcopy(row)
    broken['costs']['trace'].pop()
    with pytest.raises(ValueError,match='Missing model exploration'):
        audit.after_resume(tmp_path,broken,records)
    audit.after_resume(tmp_path,row,records)
    assert audit.recovery_summary([row])['tokens_after'] is None


def test_startup_loss_stays_in_original_denominator():
    task = dict(slots={'1-1':dict(arm='A', D=True,V=True,E=True,G=False,
                                 costs=dict(calls=4,totalTokens=42),rounds=[{}, {}, {}])})
    strict = audit.strict_counts(dict(attention=task),[dict(task='attention',name='1-1')])
    assert strict['A']==dict(n=1,model_sessions=0,model_calls=0,confirmed_tokens=0,verifications=1,
                             D=0,V=0,E=0,G=0)


def test_device_change_is_limited_to_unallocated_whole_pairs():
    change = read(audit.p44_devices.TARGET)
    assert change['plan']==digest(read(p44.TARGET))
    assert change['launcher']==sha(p4.HERE/'p44_devices.py')
    assert len(change['prior'])==6 and len(change['pending'])==10
    for task,first,index in [('rmsnorm',2,0),('attention',3,4)]:
        for k,arm in p4_score.sequence():
            key=task+'/'+k
            if int(k[0])>=first:
                assert key not in change['prior']
                assert change['pending'][key]==dict(arm=arm,gpu_index=index)
            else:
                assert key not in change['pending'] and change['prior'][key]['arm']==arm


def test_attempts_exclude_same_source_retests_and_count_unavailable_device():
    reserved = dict(purpose='explore',status='completed',device=True,cache=False,
                    remote_execution='quiescent',levels=dict(L2=True),passed=True)
    rows = [dict(rounds=[dict(reserved,contaminated=True),
                         dict(reserved,decision=dict(retest_of=1)),
                         dict(reserved,remote_execution='not_started',device=False,passed=False),
                         dict(reserved,vs_seed_pct=1.),dict(reserved,purpose='final')])]
    assert audit.activity(rows)==dict(scheduled=3,retests=1,new_reserved=2,device_results=1,
        full_l2=1,comparable=1,sessions_with_exploration=1,no_device=1,contaminated=1,affected_sessions=1)


def test_capacity_selection_cannot_overlap_attention_or_pick_an_undersized_card():
    from benchmarks.experiments.v019 import p44_rms
    change = read(p44_rms.TARGET)
    assert change['plan']==digest(read(p44.TARGET))
    assert change['devices']==digest(read(audit.p44_devices.TARGET))
    assert change['loss']['model_calls']==0 and change['loss']['verification_reserved']==1
    assert change['launcher']==sha(p4.HERE/'p44_rms.py')
    assert change['pairs']==[2,3,4] and change['task']=='rmsnorm'
    scans=[[[i,8669,0] for i in range(8)] for _ in range(6)]
    for sample in scans:
        sample[4]=[4,48000,0]
        sample[5]=[5,35000,2]
        sample[6]=[6,20000,4]
    assert p44_rms.select(scans)==5
    scans[2][5][2]=70
    assert p44_rms.select(scans)==6
    scans[5][6][1]=12000
    assert p44_rms.select(scans) is None
    with pytest.raises(ValueError,match='Missing'):
        p44_rms.select(scans[1:])


def test_archived_p44_sessions_match_their_assignment_and_budgets():
    plan = read(p44.TARGET)
    archive = read(audit.TARGET)
    assignment = read(audit.p44_devices.TARGET)
    cap = read(audit.p44_rms.TARGET)
    assert archive['plan']==digest(plan) and archive['amendment']==digest(assignment)
    assert archive['capacity']==digest(cap) and set(archive['tasks'])=={'attention','rmsnorm'}
    expected = dict(p4_score.sequence())
    sessions = []
    for task,group in archive['tasks'].items():
        slots = group['slots']
        assert [(k,r['arm']) for k,r in slots.items()]==list(expected.items())
        assert group['groups']==audit.groups_present(list(slots.values()))
        sessions.extend(slots.values())
        for n in range(1,5):
            first,second=slots[f'{n}-1'],slots[f'{n}-2']
            assert first['gpu_index']==second['gpu_index']
            index = plan['gpu_index'][task]
            if task=='rmsnorm' and n in cap['pairs']:
                move = archive['placements'][str(n)]
                assert move['capacity']==digest(cap)
                index = audit.p44_rms.select(move['samples'])
            elif task+f'/{n}-1' in assignment['pending']:
                index = assignment['pending'][task+f'/{n}-1']['gpu_index']
            assert index==first['gpu_index']
        for row in slots.values():
            costs,rounds = row['costs'],row['rounds']
            assert row['policy_version']==(3 if row['arm']=='B' else None)
            assert len(rounds)<=5 and rounds[0]['source']==plan['tasks'][task]['fixture']['seed']
            assert sum(t['purpose']=='explore' for t in rounds)<=4
            assert costs['calls']<=23 and costs['bound']<=22
            assert costs['returned_models']=={'DeepSeek-Flash':costs['calls']}
            assert costs['complete'] and not costs['missing_usage']
            assert costs['totalTokens']==sum(costs[k] for k in
                ['inputTokens','cacheReadTokens','cacheWriteTokens','outputTokens'])
            assert costs['totalTokens']==sum(st['totalTokens'] for st in costs['steps'])
            if row['D']:
                final = rounds[-1]
                assert final['purpose']=='final' and final['passed'] and not final['cache']
                assert final['primary_passed'] and final['cases']=={'passed':len(plan['tasks'][task]['fixture']['cases'])}
                assert final['source']==rounds[row['best_round']-1]['source']
                assert costs['final_attempts']>=1
            if row['E']:
                assert row['V'] and row['D'] and row['delta_pct']>max(2.5,row['band_pct'])
            if row['G']:
                assert row['E'] and rounds[-1]['target_met']
    assert len(sessions)==16 and len(archive['pairs'])==8
    assert archive['groups']==audit.groups_present(sessions)
    assert archive['paired']==p4_score.tally(archive['pairs'])
    assert archive['original_allocations']==audit.strict_counts(archive['tasks'],archive['startup_losses'])
    assert all(d['verification_reserved']==1 and d['model_calls']==0 for d in archive['startup_losses'])
    for arm in 'AB':
        rows=[s for s in sessions if s['arm']==arm]
        assert len(rows)==8 and archive['recovery']['all'][arm]==audit.recovery_summary(rows)
        for row in rows:
            rec=row['recovery']
            if rec['dispatch']:
                assert arm=='B' and rec['dispatch']==rec['cut_requests'][0]+1
                assert rec['tokens_after']==sum(s['totalTokens'] for s in row['costs']['steps'][rec['dispatch']-1:])
                assert set(rec['comparable_after'])<=set(rec['full_l2_after'])<=set(rec['completed_after'])<=set(rec['explored_after'])
                assert all(row['rounds'][i-1]['purpose']=='explore' and i>1 for i in rec['completed_after'])


def test_reported_recovery_funnel_cost_sensitivity_and_original_allocations():
    result = read(audit.TARGET)
    rows = [s for t in result['tasks'].values() for s in t['slots'].values()]
    assert sum(s['costs']['calls'] for s in rows)==136
    assert sum(s['costs']['totalTokens'] for s in rows)==9523376
    assert len(result['startup_losses'])==4
    assert len(result['preflight_delays'])==1
    assert sum(len(s['rounds']) for s in rows)==39
    for arm,expected in [('A',(1,1,1,1)),('B',(4,4,4,2))]:
        initial=result['original_allocations'][arm]
        actual=result['groups'][arm]
        assert initial['model_sessions']==7 and actual['n']==initial['n']==8
        for key,count in zip('DVEG',expected,strict=True):
            assert actual[key]==initial[key]==count
    assert sum(p['comparable'] for p in result['pairs'])==1
    recovered=result['recovery']['all']['B']
    assert [recovered[k] for k in ('truncated_slots','resumed','registered_after','completed_after',
                                   'comparable_after','final_after_resume','V','G')]==[3,3,2,2,2,3,3,2]
    assert recovered['tokens_after']==1348119
    assert result['tasks']['attention']['slots']['4-2']['recovery']['completed_after']==[]
    rms=result['tasks']['rmsnorm']['slots']
    assert all(rms[key]['recovery']['completed_after']==[2] for key in ['3-1','4-2'])
    a,b=(result['groups'][arm]['costs']['totalTokens'] for arm in 'AB')
    assert (a,b)==(5197701,4325675)
    assert b<a and b-rms['4-2']['costs']['totalTokens']>a-rms['4-1']['costs']['totalTokens']
