"""Exercise the host ledger, sealed files and MCP wire, without a GPU or model."""
import json
from pathlib import Path

import pytest

from operator_agent.app import hitl_tools as ht, mcp_server as mcp
from operator_agent.app.host_workflow import resume, resume_preview
from operator_agent.core.run_contract import code_hash
from operator_agent.execute import host_task_budget as hb
from tests.unit.test_host_resume import DECL, CORRECT, WRONG


def plan(tmp_path, sources=(CORRECT, CORRECT+'# second\n'), level='L2'):
    paths = []
    for i, source in enumerate(sources, 1):
        file = tmp_path/f'{i:02}.py'
        file.write_text(source)
        paths.append(str(file.resolve()))
    return dict(files=paths, level=level)


def call(tool, run, **args):
    reply = mcp._call_tool('operator_'+tool, dict(run_dir=str(run), **args))
    return json.loads(reply['content'][0]['text'])


def test_fixed_plan_rejects_wrong_order_and_recovers_after_failed_reservation(tmp_path):
    run = tmp_path/'run'
    sweep = plan(tmp_path)
    first, second = sweep['files']
    task = call('prepare', run, **DECL, host_budget=dict(max_verifications=5), candidate_plan=sweep)
    budget = hb.HostTaskBudget(run, task['contract_hash'])
    check = dict(backend='fake', stop_after='L2')
    with pytest.raises(ht.ToolError, match='candidate_plan_order'):
        call('verify', run, code_file=second, **check)
    with pytest.raises(ht.ToolError, match='candidate_plan_level'):
        call('verify', run, code_file=first, backend='fake', stop_after='L1')
    assert budget.snapshot()['reserved']==0
    slot = budget.reserve(code_hash(CORRECT))
    with pytest.raises(hb.HostTaskBudgetError, match='pending candidate'):
        budget.reserve(code_hash(CORRECT))
    budget.finish(slot['id'], outcome='failed')
    body = call('verify', run, code_file=first, **check)
    state = body['host_task']
    assert state['reserved']==2 and body['round']==1
    assert not state['final_recommended'] and not state['can_reserve_final']
    assert state['candidate_progress']['completed']==1
    assert state['candidate_progress']['last_completed']['verification_round']==1
    assert state['candidate_progress']['last_completed']['code_file']==first
    before = (run/'journal.jsonl').read_bytes()
    with pytest.raises(ht.ToolError, match='candidate_plan_incomplete'):
        call('verify', run, verification_purpose='final', **check)
    with pytest.raises(ht.ToolError, match='candidate_plan_order'):
        call('verify', run, code_file=first, **check)
    pending = call('resume', run, backend='fake')
    assert pending['next_action']=='verify_candidate'
    assert pending['next_context']['code_file']==second
    assert 'candidates' not in pending['host_task']
    assert (run/'journal.jsonl').read_bytes()==before
    result = call('verify', run, **{k:v for k,v in pending['next_context'].items() if k!='run_dir'})
    assert result['host_task']['candidate_progress']['remaining']==0
    assert result['host_task']['can_reserve_final'] and not result['host_task']['can_reserve_exploration']
    assert resume(run, backend='fake')['next_action']=='final_verify'
    final = call('verify', run, backend='fake', verification_purpose='final')
    assert final['host_task']['phase']=='final_complete'
    assert final['round']==3 and final['source_hash']==result['source_hash']
    assert final['final_selection']['submitted_source'] is None
    assert final['final_selection']['recommended_round']==2
    assert final['evidence']!=result['evidence'] and not final.get('cache_hit')


def test_plan_is_bound_to_contents_and_budget(tmp_path):
    run = tmp_path/'run'
    budget = dict(max_verifications=3)
    sweep = plan(tmp_path)
    with pytest.raises(ht.ToolError, match='candidate_plan_budget'):
        ht.prepare(DECL, run, host_budget=budget, candidate_plan=sweep, seed_source=WRONG)
    with pytest.raises(ht.ToolError, match='candidate_plan_duplicate'):
        ht.prepare(DECL, run, host_budget=budget, candidate_plan=plan(tmp_path,(CORRECT,CORRECT)))
    sweep = plan(tmp_path)
    ht.prepare(DECL, run, host_budget=budget, candidate_plan=sweep)
    Path(sweep['files'][0]).write_text(WRONG)
    with pytest.raises(ht.ToolError, match='host_task_binding'):
        ht.prepare(DECL, run, host_budget=budget, candidate_plan=sweep)
    with pytest.raises(ht.ToolError, match='candidate_plan_order'):
        call('verify', run, backend='fake', code_file=sweep['files'][0])
    assert resume(run,backend='fake')['host_task']['reserved']==0


def test_failed_or_ineligible_measurements_do_not_complete_a_plan(tmp_path):
    entries = [dict(code_file='01.py', source_hash=code_hash(CORRECT))]
    progress = lambda rows: hb._candidate_progress(dict(entries=entries, level='L3'), rows)
    base = dict(purpose='explore', status='completed', source_hash=code_hash(CORRECT),
                full_l2_passed=True, finished_after_deadline=False)
    good = dict(base, performance=dict(measurement_validity='valid', measurement_can_persist=True,
                                       median_time_ms=0.5, l3_passed=False))
    assert progress([base, dict(good, accepted_by_supervisor=False), dict(good, finished_after_deadline=True),
                     dict(good, purpose='final'), dict(good, full_l2_passed=False)])['remaining']==1
    assert progress([good, good])['completed']==1
    run = tmp_path/'run'
    ht.prepare(DECL, run, host_budget=dict(max_verifications=2), candidate_plan=plan(tmp_path,(WRONG,)))
    result = ht.verify(run, WRONG, backend='fake', stop_after='L2')
    assert result['host_task']['stop_reason']=='candidate_plan_incomplete'
    assert not result['host_task']['can_reserve_final']


def test_implicit_final_validates_seals_backend_source_and_explicit_overrides(tmp_path):
    run=tmp_path/'run'
    ht.prepare(DECL, run, host_budget={})
    with pytest.raises(ht.ToolError, match='code_source_ambiguous'):
        call('verify', run, backend='fake')
    with pytest.raises(ht.ToolError, match='host_required'):
        call('verify', run, backend='ssh', code=CORRECT)
    with pytest.raises(ht.ToolError, match='host_final_source'):
        call('verify', run, backend='fake', verification_purpose='final')
    body=call('verify', run, backend='fake', code=CORRECT, stop_after='L2')
    for extra in (dict(override_reason='other'), dict(code=CORRECT, code_file=body['source']),
                  dict(code=''), dict(code_file='')):
        with pytest.raises(ht.ToolError):
            call('verify', run, backend='fake', verification_purpose='final', **extra)
    with pytest.raises(ht.ToolError, match='verification_refused'):
        call('verify', run, backend='mock', verification_purpose='final')
    file=Path(body['source'])
    file.chmod(0o600)
    file.write_text(WRONG)
    with pytest.raises(ht.ToolError, match='verification_refused'):
        call('verify', run, backend='fake', verification_purpose='final')
    assert hb.HostTaskBudget(run,body['contract_hash']).snapshot()['reserved']==1


def test_resume_preview_does_not_duplicate_full_timing_history():
    rows = [dict(id=i, performance=dict(raw='large'),source_hash=str(i)) for i in range(50)]
    data = dict(resumed=True, candidates=rows, best_candidate=rows[0])
    view = resume_preview(data)
    assert view['candidates_total']==50 and view['candidates_truncated']
    assert [x['id'] for x in view['candidates']]==list(range(30,50))
    assert 'performance' not in view['candidates'][0]
    assert view['best_candidate']==rows[0] and len(data['candidates'])==50


def test_generate_rejects_profile_paging_without_writing_or_advancing_plan(tmp_path):
    description = next(t['description'] for t in mcp._tool_definitions(host_mode=True)
                       if t['name']=='operator_context')
    assert 'profile_detail' in description
    run = tmp_path/'run'
    call('prepare', run, **DECL, host_budget=dict(max_verifications=3), candidate_plan=plan(tmp_path))
    for field in ('offset', 'limit'):
        assert field in description
        with pytest.raises(ht.ToolError, match='profile_page_invalid'):
            call('context', run, backend='fake', phase='generate', **{field: 1})
    assert not list((run/'contexts').glob('*.json'))
    reply = call('context', run, backend='fake', phase='generate')
    assert reply['host_task']['candidate_progress']['completed']==0
    assert reply['host_task']['reserved']==0
    assert len(list((run/'contexts').glob('*.json')))==1
