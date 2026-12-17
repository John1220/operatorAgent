"""P4.2 registration, bounded recovery and independent scoring checks."""
from copy import deepcopy

import pytest

from benchmarks.experiments.v018.p1 import read, sha
from benchmarks.experiments.v019 import p4, p4_audit, p4_score, p42, p42_audit, p42_continue
from operator_agent.core.run_contract import digest


def test_frozen_control_and_search_v2():
    frozen = read(p42.TARGET)
    prior = read(p4.DOCS/'p4-plan.json')
    assert frozen['p4']==digest(prior)
    assert frozen['trees']['1']==prior['trees']['1']
    assert frozen['trees']['2']!=prior['trees']['2']
    assert frozen['policy_version']==2 and frozen['policy']=={'mode':'improve_seed'}
    assert frozen['search']==frozen['treatment']['operator_agent/execute/search_policy.py']
    assert frozen['launcher']==sha(p4.HERE/'p42.py')
    for field in ('tasks','order','policy','provider','model','effort','thinking_budget',
                  'physical_call_limit','versions','control','meter','protocol','runner',
                  'scoring','endpoints','cutoff'):
        assert frozen[field]==prior[field]
    assert frozen['recovery']['max_per_task']==1


def synthetic():
    route = dict(provider='minimax-m-plan',model='DeepSeek-Flash',reasoning_effort='low',
                 session_id='same',lease_id='first',max_output_tokens_reserved=16000)
    first = dict(route,id=1, status='failed', finish_reason='max-tokens', finished_at=2000,
                 usage=dict(totalTokens=17000,outputTokens=16000))
    retry = dict(route,id=2,status='answered', recovery_of=1, reserved_at=2001,
                 usage=dict(totalTokens=1000,outputTokens=50))
    costs = dict(unbound=1, calls=3,
                 steps=[dict(totalTokens=n) for n in (100,17000,1000)],
                 trace=[dict(step=1,tool='resume',status='completed'),
                        dict(step=3,tool='resume',status='completed')])
    return dict(row=dict(arm='B', costs=costs), calls=[first,retry],
        receipts=[dict(call=2,truncated=True)],records=[dict(purpose='explore',reserved_epoch=1.)],
        turns=['max-tokens','completed'],limits=read(p42.TARGET)['tasks']['rmsnorm']['budget'])


def test_paid_recovery_is_not_delivery():
    args = synthetic()
    detail = p42_audit.recovery(**args)
    assert detail['dispatch']==3 and detail['resumed'] and detail['tokens_after']==1000
    assert not detail['final_after']
    s = dict(recovery=detail, D=False, V=False, E=False, G=False)
    assert p42_audit.summary([s]) == dict(truncated_slots=1, dispatched=1, resumed=1, final=0,
                                          D=0,V=0,E=0,G=0)


@pytest.mark.parametrize('fault', ['lease_id','session_id','reasoning_effort','provider',
                                   'model','recovery_of','max_output_tokens_reserved'])
def test_reject_recovery_scope_drift(fault):
    args = synthetic()
    args['calls'][1][fault] = 0
    with pytest.raises(ValueError):
        p42_audit.recovery(**args)


def test_no_truncation_no_recovery():
    original = synthetic()
    args = deepcopy(original)
    args['calls'][0].pop('finish_reason')
    args['calls'][1].pop('recovery_of')
    args.update(receipts=[], turns=['completed'])
    detail = p42_audit.recovery(**args)
    assert not detail['cut_requests'] and detail['dispatch'] is None and not detail['resumed']


def test_interrupted_checkpoint_preserves_failed_slots_and_omits_verdict():
    plan, archive = read(p42.TARGET), read(p42_audit.CHECKPOINT)
    assert archive['plan'] == digest(plan) and archive['verdict'] is None
    assert archive['pending'] == ['rmsnorm/4-1','rmsnorm/4-2']
    slots = []
    for task, group in archive['tasks'].items():
        expected = [(key,arm) for key,arm in p4_score.sequence() if task+'/'+key not in archive['pending']]
        assert [(key,row['arm']) for key,row in group['slots'].items()] == expected
        assert group['groups'] == p4_audit.totals(group['slots'].values())
        slots.extend(group['slots'].values())
    assert len(archive['pairs'])==11 and len(slots)==22
    assert archive['groups']==p4_audit.totals(slots)
    assert sum(s['costs']['calls'] for s in slots)==118
    assert sum(len(s['rounds']) for s in slots)==45
    assert sum(s.get('quota_error')==2056 for s in slots)==13
    assert sum(s.get('before_binding',False) for s in slots)==10
    for s in slots:
        assert s['costs']['bound']<=22 and s['costs']['calls']<=23 and len(s['rounds'])<=5
        assert s['policy_version']==(2 if s['arm']=='B' else None)
        if s.get('quota_error'):
            assert s['failure']=='http_429' and not s['D'] and not s['V']
            assert s['costs']['missing_usage']==1 and s['costs']['steps'][-1]['totalTokens'] is None
        if s['V']:
            assert s['D'] and s['rounds'][-1]['purpose']=='final'
            assert s['rounds'][-1]['source']==s['rounds'][s['best_round']-1]['source']
            assert s['rounds'][-1]['cases']=={'passed':len(plan['tasks'][s['task']]['fixture']['cases'])}
    assert sum(p['comparable'] for p in archive['pairs'])==1
    with pytest.raises(ValueError):
        p4_score.verdict(archive['groups'],archive['pairs'],hard_checks=False,complete_costs=False)


def test_real_cutoffs_restore_once_and_keep_second_cutoff():
    archive = read(p42_audit.CHECKPOINT)
    rms = archive['tasks']['rmsnorm']['slots']
    success, repeated = rms['1-2'], rms['2-1']
    assert success['recovery']['cut_requests']==[3] and success['recovery']['dispatch']==4
    assert success['recovery']['resumed'] and success['recovery']['final_after'] and success['G']
    assert repeated['recovery']['cut_requests']==[3,5] and repeated['recovery']['dispatch']==4
    assert repeated['recovery']['resumed'] and not repeated['recovery']['final_after']
    assert repeated['failure']=='output_limit' and not repeated['D']
    assert archive['recovery']['rmsnorm']['B']==dict(truncated_slots=2, dispatched=2, resumed=2,
                                                   final=1, D=1, V=1, E=1, G=1)
    attn = archive['tasks']['attention']['slots']
    assert attn['2-1']['rounds'][-1]['decision']['reason']=='early_gain'
    assert attn['2-1']['recovery']['dispatch']==7 and attn['2-1']['E']
    assert attn['1-2']['rounds'][-1]['shared_memory_bytes']==dict(required=425984,limit=232448)
    assert [x['step'] for x in attn['1-2']['refused_finals']]==[11,13]
    assert not attn['1-2']['D']


def test_provider_amendment_only_assigns_unstarted_pair():
    change = read(p42_continue.TARGET)
    assert change == p42_continue.transition()
    assert change['slots']=={'rmsnorm/4-1':'A', 'rmsnorm/4-2':'B'}
    assert change['provider']=='tokens-anywhere-deepseek' and change['model']=='deepseek-flash'
    assert change['require_same_returned_model'] and change['effort']=='low'
    assert change['meter']==sha(p4.HERE.parent/'v018/meter.cjs')
    assert change['checkpoint']==digest(read(p42_audit.CHECKPOINT))


def test_tokens_anywhere_reconciles_cache_and_does_not_impute_usage():
    request = dict(provider='tokens-anywhere-deepseek', origin='https://tokens-anywhere.cn',
                   model='deepseek-flash', thinking='enabled', effort='low')
    receipt = dict(call=1, status=200, model='deepseek-v4-1-flash-261214', cached=10,
                   prompt_tokens=100, completion_tokens=20, reasoning=11, total_tokens=120)
    step = dict(inputTokens=90, cacheReadTokens=10, cacheWriteTokens=0, outputTokens=20, totalTokens=120)
    result = p42_audit.anywhere_usage([request]*2,[receipt,dict(call=2,status=429)],
                                     [step,dict(totalTokens=None)],effort='low')
    assert result['returned_models']=={receipt['model']:1} and result['reasoning_tokens']==11
    assert result['failed_responses']==[dict(call=2,status=429,totalTokens=None)]
    assert result['unconfirmed_responses']==1 and 'above_requested_budget' not in result
    for invalid in (dict(request,effort='high'),dict(request,provider='minimax-m-plan'),
                    dict(request,model='DeepSeek-Flash'),dict(request,thinking='disabled')):
        with pytest.raises(ValueError):
            p42_audit.anywhere_usage([invalid],[receipt],[step],effort='low')
    for invalid in (dict(receipt,cached=9),dict(receipt,total_tokens=121),dict(receipt,reasoning=21)):
        with pytest.raises(ValueError):
            p42_audit.anywhere_usage([request],[invalid],[step],effort='low')


def test_complete_archive_keeps_the_interrupted_sessions_and_two_provider_totals():
    data, prior = read(p42_audit.TARGET), read(p42_audit.CHECKPOINT)
    assert data['plan']==prior['plan'] and data['transition']==digest(read(p42_continue.TARGET))
    rows = []
    for task in p4_score.TASKS:
        group = data['tasks'][task]
        slots = group['slots']
        assert [(k,s['arm']) for k,s in slots.items()] == list(p4_score.sequence())
        assert group['groups']==p4_audit.totals(slots.values())
        for key, record in prior['tasks'][task]['slots'].items():
            assert slots[key]==record
        rows.extend(slots.values())
        pairs = [p for p in data['pairs'] if p['task']==task]
        assert len(pairs)==4
        for n, pair in enumerate(pairs,1):
            assert pair==p4_score.pair(task,n,slots,pair['comparable'])
    assert len(rows)==24 and sum('quota_error' in s for s in rows)==13
    assert data['groups']==p4_audit.totals(rows)
    added = [data['tasks']['rmsnorm']['slots'][k] for k in ('4-1','4-2')]
    assert data['providers']=={'minimax-m-plan':prior['groups'],
                               'tokens-anywhere-deepseek':p4_audit.totals(added)}
    assert data['verdict']==p4_score.verdict(data['groups'],data['pairs'],
        hard_checks=not data['groups']['B']['violations'],complete_costs=all(s['costs']['complete'] for s in rows))
    assert not data['verdict']['passed'] and not data['verdict']['complete_costs']
    for arm in 'AB':
        assert data['recovery']['all'][arm]==p42_audit.summary(s for s in rows if s['arm']==arm)
    for row in added:
        cost, rounds = row['costs'], row['rounds']
        assert cost['returned_models']=={'deepseek-v4-1-flash-261214':cost['calls']}
        assert cost['complete'] and cost['calls']<=23 and cost['bound']<=22 and len(rounds)<=5
        assert row['policy_version']==(2 if row['arm']=='B' else None)
        assert cost['totalTokens']==sum(s['totalTokens'] for s in cost['steps'])
        if row['D']:
            assert rounds[-1]['purpose']=='final' and not rounds[-1]['cache']
            assert rounds[-1]['cases']=={'passed':17}
            assert rounds[-1]['source']==rounds[row['best_round']-1]['source']


def test_rmsnorm_recovery_restores_session_but_context_blocks_further_search():
    archive = read(p42_audit.TARGET)
    slots = archive['tasks']['rmsnorm']['slots']
    a,b = (slots[key] for key in ('4-1','4-2'))
    assert a['G'] and a['delta_pct']==10.887002 and a['costs']['totalTokens']==662805
    assert b['recovery']['cut_requests']==[7] and b['recovery']['dispatch']==8
    assert b['recovery']['resumed'] and b['recovery']['tokens_after']==1072961
    assert b['costs']['totalTokens']==1466623 and b['costs']['final_attempts']==3
    assert b['context_replay']==[dict(steps=[9,10,11,13],parent=2,source_bytes=8540,
        attempts_bytes=[48982,41910],limit_bytes=40960,excess_bytes=950)]
    assert [m['step'] for m in b['refused_finals']]==[14,15,16]
    assert all(not m['allowed'] and m['slots_left']==2 for m in b['refused_finals'])
    assert len(b['rounds'])==2 and not b['D'] and b['delta_pct'] is None
    assert archive['recovery']['rmsnorm']['B']==dict(truncated_slots=3, dispatched=3, resumed=3,
                                                    final=1, D=1, V=1, E=1, G=1)
