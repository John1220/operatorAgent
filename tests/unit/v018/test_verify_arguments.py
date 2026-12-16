"""P7.4: malformed verification requests must not spend exploration or final credit."""
import json
from pathlib import Path

import pytest

from operator_agent.app import hitl_tools as ht, mcp_server as mcp, tool_calls
from operator_agent.execute.host_task_budget import HostTaskBudget
from tests.unit.test_host_resume import CORRECT, DECL
from tests.unit.test_mcp_server import conversation


@pytest.fixture
def task(tmp_path, monkeypatch):
    monkeypatch.setenv('OPERATOR_AGENT_WORKFLOW', 'host')
    run = tmp_path/'run'
    body = ht.prepare(DECL, run, host_budget=dict(max_verifications=2), stop_after='L2')
    return run, HostTaskBudget(run, body['contract_hash'])


def request(run, **options):
    args = dict(run_dir=str(run), backend='fake') | options
    return dict(jsonrpc='2.0', method='tools/call', id=7, params=dict(name='operator_verify', arguments=args))


def response(reply, *, error=False):
    result = reply['result']
    assert result.get('isError', False) is error
    return json.loads(result['content'][0]['text'])


def untouched(run, budget, journal):
    state = budget.snapshot(readonly=True)
    assert state['remaining_exploration'] == 1 and state['remaining_verifications'] == 2
    assert not state['records'] and not state['unfinished']
    assert (run/'journal.jsonl').read_bytes() == journal
    assert not (run/'tool-calls').exists() and not (run/'gpu-lease.json').exists()
    assert not list(run.glob('verify-*'))


@pytest.mark.parametrize('wait', [True, False])
def test_p74_unknown_option_rejected_before_any_worker_or_file_read(task, monkeypatch, wait):
    run, budget = task
    journal = (run/'journal.jsonl').read_bytes()
    message = request(run, code_file=str(run/'missing.py'), wait=wait, max_output_tokens=16000,
                      private_option='do-not-echo-this', candidate_origin='outer')
    monkeypatch.setattr(tool_calls.ToolCall, '_launch', lambda *_: pytest.fail('unexpected worker'))
    wire, pong = conversation([message, dict(jsonrpc='2.0', id=8, method='ping')])
    assert pong['result'] == {}
    for reply in (wire, mcp.handle_message(message)):
        body = response(reply, error=True)
        assert body['error'] == 'invalid_verify_arguments'
        assert body['unexpected_fields'] == ['max_output_tokens', 'private_option']
        assert body['verification_reserved'] is False
        assert 'invocation_id' not in body and 'submitted' not in body
        assert not any(v in str(body) for v in ('16000', 'do-not-echo-this', 'missing.py'))
    untouched(run, budget, journal)


@pytest.mark.parametrize('bad', [
    dict(wait='false'), dict(now=1), dict(timeout=True), dict(timeout=0), dict(port=65536),
    dict(port=0), dict(persistent=1), dict(target_gflops=False), dict(target_gflops='123'),
    dict(backend='auto'), dict(user=None), dict(host=42), dict(candidate_origin='unknown'),
    dict(stop_after='L4'), dict(verification_purpose='retry'), dict(override_reason='why'),
    dict(experiment_id='x'*65), dict(work_dir=[]), dict(code='  '), dict(code_file='both.py'),
    dict(backend_override='fake'), dict(backend='ssh', host='   '),
])
def test_malformed_wire_fields_leave_budget_and_journal_untouched(task, bad):
    run, budget = task
    journal = (run/'journal.jsonl').read_bytes()
    msg = request(run, **(dict(code=CORRECT) | bad))
    body = response(conversation([msg])[0], error=True)
    assert body['ok'] is False and 'invocation_id' not in body
    untouched(run, budget, journal)


def test_invalid_explore_and_final_can_both_be_corrected_in_the_same_task(task):
    run, budget = task
    source = run.parent/'candidate.py'
    source.write_text(CORRECT)
    args = dict(code_file=str(source), candidate_origin='outer', stop_after='L2')
    failed = request(run, **args, max_output_tokens=16000)
    assert response(mcp.handle_message(failed), error=True)['error'] == 'invalid_verify_arguments'
    verified = response(conversation([request(run, **args)])[0])
    assert verified['levels']['L2'] and verified['round'] == 1
    before = (run/'journal.jsonl').read_bytes()
    final = dict(verification_purpose='final')
    for invalid in [dict(max_output_tokens=16000), dict(override_reason='without source'), dict(wait=0)]:
        response(conversation([request(run, **final, **invalid)])[0], error=True)
    assert (run/'journal.jsonl').read_bytes() == before
    state = budget.snapshot(readonly=True)
    assert state['remaining_verifications'] == 1 and state['can_reserve_final']
    done = response(conversation([request(run, **final)])[0])
    assert done['round'] == 2 and done['levels']['L2'] and done['source_hash'] == verified['source_hash']
    records = budget.snapshot(readonly=True)['records']
    assert [(r['purpose'], r['status']) for r in records] == [('explore', 'completed'), ('final', 'completed')]


def test_python_api_rejects_bad_options_but_counts_execution_failures(task, monkeypatch):
    run, budget = task
    before = (run/'journal.jsonl').read_bytes()
    for bad in (dict(max_output_tokens=None), dict(candidate_origin='other'), dict(timeout=-1),
                dict(target_gflops=float('nan')), dict(target_gflops=float('inf')),
                dict(target_gflops=10**400), dict(persistent='false'), dict(code_file=Path('other'))):
        with pytest.raises(ht.ToolError):
            ht.verify(run, CORRECT, backend='fake', **bad)
    untouched(run, budget, before)

    def fail(*args, **kwargs):
        raise RuntimeError('failure after admission')
    monkeypatch.setattr(ht, '_verify_candidate', fail)
    with pytest.raises(RuntimeError, match='after admission'):
        ht.verify(run, CORRECT, backend='fake', stop_after=ht.VerificationLevel.L2_FUNCTION)
    state = budget.snapshot(readonly=True)
    assert state['remaining_exploration'] == 0 and state['records'][0]['status'] == 'failed'
