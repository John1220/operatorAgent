"""P4.3 exercises actual host admission with synthetic device receipts and sealed replay data."""
from pathlib import Path

import pytest

from benchmarks.experiments.v018.p1 import read
from benchmarks.experiments.v019 import p42_audit, p43
from operator_agent.app import hitl_tools as ht, host_workflow as hw
from operator_agent.core.run_contract import digest
from operator_agent.execute import host_task_budget as hb, search_policy
from operator_agent.generate import host_context
from tests.unit.v019.test_search import GPU, SEED, K, TILE, open_task, register, simulate


def test_large_parent_preserves_complete_source_and_confirms_only_best(tmp_path, simulate):
    budget = open_task(tmp_path)
    simulate(SEED)
    code = K + '\n#' + '较长的源码' * 3400
    state = simulate(code, .99, exp=register(tmp_path))
    assert state['search']['best']==2 and not state['can_reserve_final']
    before = list((tmp_path/'experiments').iterdir())
    for _ in range(2):
        with pytest.raises(ht.ToolError, match='context_refused') as failure:
            register(tmp_path,2)
        assert failure.value.extra['next_action']=='final_verify'
        assert failure.value.extra['verification_reserved'] is False
        assert hw.resume(tmp_path)['next_action']=='final_verify'
        current = budget.snapshot()
        assert current['can_reserve_final'] and current['reserved']==2
        assert current['search']['reason']=='optimization_context_exhausted'
        assert not current['can_reserve_exploration']
        assert list((tmp_path/'experiments').iterdir())==before
    with pytest.raises(ht.ToolError,match='search_final'):
        ht.verify(tmp_path, SEED, verification_purpose='final', backend='ssh',host='fixture',
                  override_reason='wrong parent')
    with pytest.raises(ht.ToolError,match='search_closed'):
        simulate(TILE)
    assert budget.snapshot()['reserved']==2
    final = simulate(final=True,ms=.99)
    assert final['reserved']==3 and final['phase']=='final_complete'
    assert not final['formal_delivery']['gain']
    assert (tmp_path/'verify-3/candidate.py').read_text()==code


def test_irreducible_inline_overflow_can_confirm_seed(tmp_path, simulate, monkeypatch):
    budget = open_task(tmp_path)
    simulate(SEED)
    with monkeypatch.context() as patch:
        patch.setattr(hw,'CONTEXT_REPLY_LIMIT',100)
        with pytest.raises(ht.ToolError,match='context_too_large') as failure:
            register(tmp_path)
    assert failure.value.extra['next_action']=='final_verify'
    assert budget.snapshot()['reserved']==1 and not (tmp_path/'experiments').exists()
    assert not simulate(final=True)['formal_delivery']['gain']


def test_reply_only_pressure_reselects_guidance_before_closing_search(tmp_path, simulate):
    budget = open_task(tmp_path)
    simulate(SEED)
    code = K + '\n#' + 'a'*9000
    simulate(code, .99, exp=register(tmp_path))
    payload = hw.context(tmp_path,phase='optimize',verification_round=2,hypothesis='a'*700,
                         expected_metric_change='b'*700,change_description='c'*700)
    material = payload['context']
    assert material['candidate']['source']==code and hw.reply_size(payload)<=hw.CONTEXT_REPLY_LIMIT
    assert material['material_integrity']['skill_budget_per_role']==1
    assert any('1' in s['sections'] for s in material['materials']['skills'] if s['role']=='coder')
    assert all(ht.code_hash(s['text'])==s['sha256'] for s in material['materials']['skills'])
    assert read(Path(payload['evidence']))['optimization']['experiment']==material['optimization']['experiment']
    assert budget.snapshot()['can_reserve_exploration']


def test_caller_cannot_force_final_by_padding_fields(tmp_path, simulate):
    budget = open_task(tmp_path)
    simulate(SEED)
    simulate(K + '\n#' + 'a'*13500,.99,exp=register(tmp_path))
    before = list((tmp_path/'experiments').iterdir())
    with pytest.raises(ht.ToolError,match='context_too_large') as failure:
        hw.context(tmp_path,phase='optimize',verification_round=2,hypothesis='😀'*1000,
                   expected_metric_change='😀'*1000,change_description='😀'*1000)
    assert not failure.value.extra and not budget.snapshot()['can_reserve_final']
    assert list((tmp_path/'experiments').iterdir())==before
    assert register(tmp_path,2)


@pytest.mark.parametrize('failure', ['size', 'resource'])
def test_frozen_v2_task_keeps_prior_admission_on_resume(tmp_path, simulate, monkeypatch, failure):
    monkeypatch.setenv('OPERATOR_AGENT_REQUIRED_GPU_UUID',GPU)
    monkeypatch.setenv('OPERATOR_AGENT_GPU_LEASE_DIR',str(tmp_path/'lease'))
    with monkeypatch.context() as patch:
        patch.setattr(search_policy, 'VERSION', 2)
        budget = open_task(tmp_path)
    simulate(SEED)
    if failure == 'size':
        simulate(K + '\n#' + 'a'*18000, .99, exp=register(tmp_path))
        with pytest.raises(ht.ToolError, match='context_refused') as error:
            register(tmp_path, 2)
        assert not error.value.extra
    else:
        simulate(K, failure='resource', exp=register(tmp_path))
    state = budget.snapshot()
    assert state['search']['version'] == 2 and state['reserved'] == 2
    assert state['search']['action'] == ('refine' if failure=='size' else 'pause')
    assert not state['can_reserve_final']
    assert hw.resume(tmp_path)['next_action'] != 'final_verify'


@pytest.mark.parametrize('mode', ['coverage','unknown','stale','untrusted','in_flight','wrong_parent'])
def test_refuse_unsafe_context_exit(tmp_path, simulate, mode):
    budget = (open_task(tmp_path,dict(mode='coverage',count=2)) if mode=='coverage'
              else open_task(tmp_path))
    simulate(SEED)
    parent, count = 1,1
    if mode=='unknown':
        (tmp_path/hb.MODEL_STATE).write_text('{}')
    elif mode=='in_flight':
        budget.reserve(ht.code_hash(K),code=K,backend='ssh',experiment_id=register(tmp_path))
        count = 2
    elif mode=='untrusted':
        simulate(TILE, .9, dirty=True, exp=register(tmp_path))
        count = 2
    elif mode=='stale':
        simulate(TILE,1.1,exp=register(tmp_path))
    elif mode=='wrong_parent':
        parent = 2
    assert budget.context_exhausted(parent,ht.code_hash(SEED),count) is None
    assert not budget.snapshot()['can_reserve_final']
    if mode=='in_flight':
        budget.finish(2,outcome='cancelled')


@pytest.mark.parametrize('remaining',[0,1])
def test_shared_memory_limit_preserves_prior_best(tmp_path, simulate, monkeypatch, remaining):
    monkeypatch.setenv('OPERATOR_AGENT_REQUIRED_GPU_UUID',GPU)
    monkeypatch.setenv('OPERATOR_AGENT_GPU_LEASE_DIR',str(tmp_path/'lease'))
    budget = open_task(tmp_path,max_verifications=4+remaining)
    simulate(SEED)
    simulate(K,.93,exp=register(tmp_path),speedup=1.)
    from benchmarks.experiments.v018.sweep import variant
    state = simulate(variant(128,128,32,3,8),failure='resource',exp=register(tmp_path,2))
    assert state['search']['result']=='resource' and state['search']['best']==2
    assert state['search']['action']==('redirect' if remaining else 'finalize')
    assert state['can_reserve_final'] and state['reserved']==3
    snapshot = budget.snapshot()
    assert not snapshot['records'][-1]['full_l2_passed'] and not snapshot['candidates'][-1]['eligible']
    assert state['search']['distinct']==1
    assert budget.snapshot()['can_reserve_exploration']==bool(remaining)
    final = simulate(final=True,ms=.94)
    assert final['final_selection']['recommended_round']==2
    assert final['formal_delivery']['gain']
    assert (tmp_path/'verify-4/candidate.py').read_text()==K


@pytest.mark.parametrize('fault', ['wrong_gpu','unbound','mismatch','oom','untrusted','no_ref',
                                   'wrong_limit','mixed','wrong_suite','cache','legacy'])
def test_resource_evidence_must_be_specific_and_trusted(tmp_path, simulate, monkeypatch, fault):
    monkeypatch.setenv('OPERATOR_AGENT_REQUIRED_GPU_UUID',GPU)
    monkeypatch.setenv('OPERATOR_AGENT_GPU_LEASE_DIR',str(tmp_path/'lease'))
    budget = open_task(tmp_path)
    simulate(SEED)
    simulate(K,failure='resource',exp=register(tmp_path))
    rec = budget.snapshot()['records'][-1]
    evidence = read(tmp_path/'verify-2/result.json')
    l2 = evidence['verdicts'][-1]
    fields = l2['metrics']
    ids = read(tmp_path/hb.POLICY)['required_case_ids']
    version = 3
    if fault=='wrong_gpu':
        rec['gpu_lease_key']='other|'+GPU
    elif fault=='unbound':
        evidence['binding'].pop('pinned_target')
    elif fault=='mismatch':
        evidence['binding']['environment']={}
    elif fault=='oom':
        l2['error_log']='CUDA out of memory'
    elif fault=='untrusted':
        fields['input_fidelity_verified']=False
    elif fault=='no_ref':
        fields['reference_error']='missing'
    elif fault=='wrong_limit':
        l2['error_log']=l2['error_log'].replace('262144','32768')
    elif fault=='mixed':
        fields['correctness']['cases'][0]['verdict']='unknown'
    elif fault=='wrong_suite':
        ids.pop()
    elif fault=='cache':
        evidence['cache_hit']=True
    else:
        version = 2
    assert search_policy.evidence_kind(evidence,version=version,record=rec,case_ids=ids)=='unknown'


def test_replay_preserves_all_24_original_outcomes_and_validates_both_context_limits():
    prior = read(p42_audit.TARGET)
    replay = read(p43.TARGET)
    assert replay['source']==digest(prior) and replay['version']==3
    rows = replay['slots']
    assert len(rows)==24 and sum(r['calls'] for r in rows.values())==145
    assert sum(r['verifications'] for r in rows.values())==50
    assert sum(r['failure']=='http_429' for r in rows.values())==13
    for key, row in rows.items():
        task, slot = key.split('/')
        original = prior['tasks'][task]['slots'][slot]
        assert row['actual']=={k:original[k] for k in 'DVEG'}
        assert row['failure']==original['failure'] and row['calls']==original['costs']['calls']
        assert row['verifications']==len(original['rounds'])
        trace = original['costs']['trace']
        assert [c['step'] for c in row['contexts']]==[e['step'] for e in trace if e.get('phase')=='optimize']
        if row['arm']=='B':
            assert [p['step'] for p in row['proposals']]==[e['step'] for e in trace if e['tool']=='verify']
        for c in row['contexts']:
            if c['gate']=='admit':
                assert c['base_bytes']<=host_context.MAX_CONTEXT_BYTES and c['inline']<=hw.CONTEXT_REPLY_LIMIT
    assert replay['summary']['contexts']=={
        'admit -> admit':32,'context_too_large -> admit':5,'context_refused -> admit':4,
        'metric_prediction_invalid -> metric_prediction_invalid':3,
        'verification_required -> verification_required':1,'unclassified -> invalid_arguments':1}
    assert replay['summary']['gates']=={
        'admit -> admit':14,'search_final -> admit':2,'search_final -> search_final':3,
        'search_change -> search_change':3,'search_experiment -> search_experiment':1}


def test_replayed_admission_is_not_delivery():
    rows = read(p43.TARGET)['slots']
    rms = rows['rmsnorm/4-2']
    fixed = [c for c in rms['contexts'] if c['original']=='context_refused']
    assert [c['step'] for c in fixed]==[9,10,11,13]
    assert all(c['base_bytes']==36849 and c['gate']=='admit' and c['reservations']==2 for c in fixed)
    assert all(p['gate']=='search_final' for p in rms['proposals'] if p['purpose']=='final')
    attention = rows['attention/1-2']
    assert attention['evidence_changes']==[dict(round=4,original='unknown',revised='resource')]
    finals = [p for p in attention['proposals'] if p['purpose']=='final']
    assert [f['step'] for f in finals]==[11,13]
    assert all(f['parent']==3 and f['gate']=='admit' and f['reservations']==4 for f in finals)
    assert not attention['actual']['D'] and not rms['actual']['D']
