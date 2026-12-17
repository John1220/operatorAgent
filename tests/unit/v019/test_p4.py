"""Offline checks of P4 registration, denominators and thresholds."""
import re

import pytest

from benchmarks.experiments.v018.p1 import read, sha
from benchmarks.experiments.v019 import p3, p4, p4_audit, p4_score
from operator_agent.core.run_contract import code_hash, digest


def test_plan():
    data = read(p4.DOCS/'p4-plan.json')
    old = read(p4.DOCS/'p3-plan.json')
    assert data['p3'] == digest(old) and data['control'] == old['control']
    assert data['runtimes'] == old['runtimes'] and data['policy'] == {'mode':'improve_seed'}
    assert data['runner'] == sha(p4.HERE/'p4.py') and data['scoring'] == sha(p4.HERE/'p4_score.py')
    assert data['endpoints'] == sha(p4.HERE/'p3_score.py')
    assert data['protocol'] == sha(p4.DOCS/'acceptance.md')
    # P4 bound version 1. The raw audit also checks the file inside the sealed runtime.
    assert data['search'] == '1bf19b63dfe8e43c6ad726a34ba7b277f6358f22b5d948fc2e1333fd6c80924d'
    assert data['order'] == list(p4_score.ORDER) == ['AB','BA','BA','AB']
    assert ''.join(a for k,a in p4_score.sequence()) == 'ABBABAAB'
    assert (data['provider'],data['model'],data['effort'],data['thinking_budget']) == (
        'minimax-m-plan','DeepSeek-Flash','low',2048)
    assert data['physical_call_limit'] == 23
    expected = read(p4.DOCS/'p0-evidence.json')['fixtures']
    assert list(data['tasks']) == list(p4_score.TASKS)
    for task, size in zip(p4_score.TASKS,(15,9,17),strict=True):
        cfg = data['tasks'][task]
        fixture = cfg['fixture']
        assert fixture == expected[task if task!='rmsnorm' else 'rmsnorm-large']
        decl, src = p4.material(task)
        assert decl == cfg['declaration'] and code_hash(src)==fixture['seed']
        assert cfg['prompt'] == code_hash(p4.prompt(task))
        assert len(fixture['cases']) == size and f'{size} 例' in p4.prompt(task)
        assert cfg['budget'] == dict(old['budget'], **({'attention_experiments': True} if task=='attention' else {}))
    assert p4.prompt('matmul') == p3.PROMPT


def sample(only=('attention','rmsnorm')):
    groups = {a:dict(n=12,D=11,V=10,E=0,G=0,costs={'totalTokens':100 if a=='A' else 120}) for a in 'AB'}
    pairs = []
    for task in p4_score.TASKS:
        slots = {}
        for name,arm in p4_score.sequence():
            success = (arm=='B' and int(name[0]) <= only.count(task))
            groups[arm]['E'] += int(success)
            slots[name] = dict(arm=arm,V=True,E=success,G=False,delta_pct=3. if success else 0.)
        pairs.extend(p4_score.pair(task,n,slots,True) for n in range(1,5))
    return groups, pairs


@pytest.mark.parametrize('fault', ('delivery', 'valid', 'fewer_than_A', 'cost', 'missing', 'hard_checks',
                                   'one_task', 'one_gain', 'formal_loss'))
def test_thresholds(fault):
    groups,pairs = sample()
    def evaluate(hard=True, complete=True):
        return p4_score.verdict(groups,pairs,hard_checks=hard,complete_costs=complete)
    correct = evaluate()
    assert correct['passed'] and not correct['formal_expansion']
    if fault=='delivery':
        groups['B']['D'] = 10
    elif fault=='valid':
        groups['B']['V'] = 9
    elif fault=='fewer_than_A':
        groups['A']['D'] = 12
    elif fault=='cost':
        groups['B']['costs']['totalTokens'] += 1
    elif fault=='one_task':
        groups,pairs = sample(('rmsnorm','rmsnorm'))
    elif fault=='one_gain':
        groups,pairs = sample(('matmul',))
    elif fault=='formal_loss':
        groups['A']['G'] = 1
        pairs[0]['G'] = 'A_only'
    assert not evaluate(fault!='hard_checks',fault!='missing')['passed']


def test_preserve_denominators_order_and_unmatched_pairs():
    groups,pairs = sample()
    for invalid in (pairs[:-1], pairs[:-1]+pairs[:1]):
        with pytest.raises(ValueError):
            p4_score.verdict(groups,invalid,hard_checks=True,complete_costs=True)
    slots = {'2-1':dict(arm='B',V=True,delta_pct=4.,E=True,G=False),
             '2-2':dict(arm='A',V=False,delta_pct=None,E=False,G=False)}
    row = p4_score.pair('rmsnorm',2,slots,True)
    assert row['E']=='B_only' and row['G']=='neither'
    assert not row['comparable'] and row['B_minus_A_delta_pp'] is None
    slots['2-2'].update(V=True,delta_pct=5.,E=True,G=True)
    assert p4_score.pair('rmsnorm',2,slots,False)['B_minus_A_delta_pp'] is None
    row = p4_score.pair('rmsnorm',2,slots,True)
    assert row['E']=='both' and row['G']=='A_only' and row['B_minus_A_delta_pp']==-1.


def test_http_failure_stays_missing():
    req = dict(provider='minimax-m-plan', origin='https://api.minimax.cn',path='/anthropic/v1/messages',
               model='DeepSeek-Flash',effort='low',thinking='enabled',thinking_budget=2048)
    good = dict(call=1,model=req['model'],status=200,complete=True,input_tokens=128,output_tokens=16,total_tokens=144)
    step = dict(inputTokens=128,outputTokens=16,totalTokens=144,cacheReadTokens=0,cacheWriteTokens=0)
    receipts = [good,dict(call=2,status=529)]
    result = p4_audit.usage([req]*2,receipts,[step,dict(totalTokens=None)],effort='low')
    assert result['returned_models']=={'DeepSeek-Flash':1}
    assert result['unconfirmed_responses']==1
    assert result['failed_responses']==[dict(call=2,status=529,totalTokens=None)]
    with pytest.raises(ValueError):
        p4_audit.usage([req,dict(req,thinking_budget=4096)],receipts,[step,dict(totalTokens=None)],effort='low')
    with pytest.raises(ValueError):
        p4_audit.usage([req]*2,receipts,[step,step],effort='low')


def test_optional_docstring_replay_preserves_frozen_rule():
    seed = p4.material('matmul')[1]
    edited = seed.replace('num_stages=3)', 'num_stages=3, num_warps=8)')
    assert edited != seed
    import ast
    kernel = next(node for node in ast.parse(seed).body if isinstance(node,ast.FunctionDef))
    lines = edited.splitlines()
    lines.insert(kernel.body[0].lineno-1, '    """Explanation only."""')
    assert p4_audit.diagnostic_direction(seed,'\n'.join(lines)) == ('structure','num_warps')
    assert p4_audit.diagnostic_direction(seed,edited) == ('num_warps','num_warps')


@pytest.fixture(scope='module')
def published():
    return read(p4_audit.TARGET)


def test_archive_contains_all_allocations(published):
    plan = read(p4.DOCS/'p4-plan.json')
    assert published['plan']==digest(plan) and published['gpu']=='NVIDIA H20'
    slots = [s for task in published['tasks'].values() for s in task['slots'].values()]
    assert len(slots)==24 and published['groups']==p4_audit.totals(slots)
    for arm in 'AB':
        group = published['groups'][arm]
        assert group['n']==12 and group['costs']['calls']<=12*23
        assert group['costs']['bound']<=12*22 and group['verifications']<=60
        assert 0 <= group['G'] <= group['E'] <= group['V'] <= group['D'] <= 12
        for k in ('E','G'):
            expected = (group['costs']['totalTokens']/group[k]
                        if group[k] and not group['costs']['missing_usage'] else None)
            assert group['tokens_per_'+k]==expected
    verdict = p4_score.verdict(published['groups'],published['pairs'],
        hard_checks=not published['groups']['B']['violations'],
        complete_costs=all(s['costs']['complete'] for s in slots))
    assert published['verdict']==verdict
    assert not re.search(r'GPU-[a-f0-9]{8}|/(?:Users|home|data3|private|tmp)/|Bearer |api_key',
                         p4_audit.TARGET.read_text(),re.I)


@pytest.mark.parametrize('task',p4_score.TASKS)
def test_recompute_independent_pair_results(task,published):
    data = published['tasks'][task]
    slots = data['slots']
    assert [(k,s['arm']) for k,s in slots.items()]==list(p4_score.sequence())
    assert data['groups']==p4_audit.totals(slots.values())
    pairs = [p for p in published['pairs'] if p['task']==task]
    assert len(pairs)==4
    for n,pair in enumerate(pairs,1):
        assert p4_score.pair(task,n,slots,pair['comparable'])==pair
    fixture = read(p4.DOCS/'p4-plan.json')['tasks'][task]['fixture']
    for slot in slots.values():
        assert slot['task']==task
        rows = slot['rounds']
        seed, last = rows[0], rows[-1]
        assert 1<=len(rows)<=5 and seed['source']==fixture['seed']
        assert all(r['purpose']=='explore' for r in rows[:-1])
        assert len(slot['windows'][-1]['samples_ms'])==5
        if last['purpose']!='final':
            assert not any(slot[k] for k in 'DVEG') and slot['delta_pct'] is None
        if slot['D']:
            assert last['purpose']=='final' and last['primary_passed'] and not last['cache']
            assert last['source']==next(r['source'] for r in rows[:-1]
                                        if r.get('verification_round')==slot['best_round'])
            assert last['suite']==fixture['suite'] and last['cases']=={'passed':len(fixture['cases'])}
        if slot['V']:
            for r in (seed,last):
                assert r['usable'] and r['contaminated'] is False and r['validity']=='valid'
            pct=100*(seed['ms']-last['ms'])/seed['ms']
            assert slot['delta_pct']==pytest.approx(pct,abs=1e-6)
            assert slot['E']==(pct>max(2.5,slot['band_pct']) and seed['source']!=last['source'])
            assert slot['G']==(slot['E'] and last['target_met'])
        costs=slot['costs']
        assert costs['calls']==len(costs['steps'])<=23 and costs['bound']<=22
        known=[s for s in costs['steps'] if s['totalTokens'] is not None]
        assert costs['calls']-len(known)==costs['missing_usage']==len(costs['failed_responses'])
        assert costs['complete']==(len(known)==costs['calls'])
        assert costs['totalTokens']==sum(s['totalTokens'] for s in known)
        assert costs['reasoning_tokens']==sum(s['reasoning_tokens'] or 0 for s in known)
        assert costs['above_requested_budget']==sum((s['reasoning_tokens'] or 0)>2048 for s in known)
        for step in known:
            assert step['totalTokens']==sum(step[k] for k in p4_audit.p3_audit.results.PARTS)
            assert 0 <= (step['reasoning_tokens'] or 0) <= step['outputTokens'] <= 16000


def test_guard_must_prevent_directory_change():
    event = dict(tool='mcp__operator__operator_context', input={'run_dir':'run'})
    result = dict(status='error', result='Error: 请保留当前任务目录；开始独立的新任务需用户直接输入 /op new。')
    guard = p4_audit.p3_audit.rejected_directory
    assert guard(event,result)
    assert not guard(event,dict(result,status='completed'))
    assert not guard(event,dict(result,result='other error'))
    assert not guard(dict(event,input={'run_dir':'another'}),result)


def test_reserved_final_and_failed_correctness(published):
    slots = published['tasks']['attention']['slots']
    recovery = slots['3-1']
    bad, final = recovery['rounds'][-2:]
    assert bad['primary_bad_elements']==0 and bad['primary_compared']>0
    assert bad['cases']=={'passed':4,'failed':4,'unknown':1}
    assert not bad['passed'] and not bad['promoted'] and 'ms' not in bad
    assert final['source']==recovery['rounds'][2]['source'] and recovery['E']
    assert slots['3-2']['rounds'][3]['repair_of']==3
    last=slots['4-2']
    refusal,=last['refused_finals']
    assert refusal['step']==19 and not refusal['allowed'] and refusal['calls_left']==4
    assert last['costs']['calls']==23 and last['costs']['final_attempts']==2
    assert len(last['rounds'])==4 and last['rounds'][-1]['decision']['reason']=='report_reserved'
    assert last['V'] and last['E']


def test_no_credit_for_incomplete_sessions(published):
    a,b=(published['groups'][arm] for arm in 'AB')
    assert a['undelivered']=={'output_limit':3,'missing_stop_reason':1}
    assert b['undelivered']=={'output_limit':5,'http_529':1}
    assert a['costs']['missing_usage']==0 and b['costs']['missing_usage']==1
    assert not published['verdict']['complete_costs'] and not published['verdict']['passed']
    assert a['violations']=={'missed_final':4} and b['violations']=={'missed_final':6}
    assert published['tasks']['rmsnorm']['slots']['2-2']['G']
    pairs = [p for p in published['pairs'] if p['comparable']]
    assert len(pairs)==6 and {p['task'] for p in pairs}=={'matmul','attention'}
