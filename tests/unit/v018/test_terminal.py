import io
import json
from copy import deepcopy

import pytest

from benchmarks.experiments.v018 import terminal
from benchmarks.experiments.v018.p1 import PLUGIN
from benchmarks.experiments.v018.transport import StatusRecorder


def test_control_restores_old_hint_and_preserves_resume_generate_and_verify():
    source = (PLUGIN/'operator-preset.mjs').read_text()
    old = terminal.control(source)
    assert 'const text = extra?.text ?? hints[step];' in old
    assert 'terminalStatus(' not in old and 'finalNotice(' not in old
    for hook in ('planResume(exec, payload(result)', 'planGenerate(exec, payload(result)',
                 'const receipt = planReceipt(', 'extra = await repairEvidence('):
        assert old.count(hook) == source.count(hook) == 1
    with pytest.raises(ValueError, match='hook'):
        terminal.control(old)


def test_terminal_cost_includes_status_calls_and_reports():
    rows = [dict(totalTokens=100, tools=['resume']), dict(totalTokens=150, tools=['verify/final']),
            dict(totalTokens=120, tools=['status']), dict(totalTokens=180, tools=[])]
    assert terminal.final_cost(rows) == dict(through_final=250, after_final=300, after_final_calls=2,
                                             after_final_tools=['status'])
    assert terminal.final_cost(rows[:2]+rows[3:])['after_final'] == 180
    with pytest.raises(ValueError):
        terminal.final_cost(rows+rows)


def test_status_capture_orders_task_replies_without_overwriting_or_mutating_rpc(tmp_path):
    stream = io.StringIO()
    recorder = StatusRecorder(stream, tmp_path)
    def wrap(text):
        return dict(result=dict(content=[dict(type='text', text=text)]))
    a = json.dumps(dict(workflow='host', calls=[], latest_verification=dict(id=1)))
    b = a.replace('"id": 1', '"id": 2')
    rows = [wrap('other'), wrap(json.dumps(dict(latest_verification=None))),
            [wrap(a), wrap(json.dumps(dict(workflow='host', latest_verification=None)))], wrap(b)]
    for row in rows:
        recorder.write(json.dumps(row)+'\n')
        recorder.flush()
    assert stream.getvalue() == ''.join(json.dumps(row)+'\n' for row in rows)
    assert [p.read_text() for p in sorted(tmp_path.iterdir())] == [a, b]


def test_projected_status_checks_terminal_measurement_source_and_coverage():
    record = dict(owner_invocation_id='call', performance=dict(median_time_ms=1, l3_passed=False))
    common = dict(ok=True, workflow='host', phase='final_complete', run_dir='/run',
                  latest_verification=dict(id=12), final_selection=dict(actual_source='source'),
                  formal_delivery=dict(gain=False))
    task = dict(task_id='t', run_dir='/run', contract_hash='c', candidate_progress=dict(completed=10),
                phase='final_complete', stop_reason='independent_final_completed', terminal=True,
                terminal_deferred=None, terminal_scope='task', final_verification=dict(id=12), unfinished=0,
                deadline_epoch=5, remaining_verifications=0, remaining_exploration=0, remaining_final=0,
                can_reserve_final=False, can_reserve_exploration=False, selection={}, remaining_s=1, reserved=12)
    raw = dict(common, host_task=dict(task, records=[record], model_budget=dict(
        calls=dict(unfinished=0), tokens={}, receipt_verified=True)))
    view = dict(common, view='terminal_status', measurement=record['performance'], invocation_id='call',
                host_task=dict(task, model_calls=dict(unfinished=0), model_tokens={}, receipt_verified=True))
    terminal.check_status(view, raw)
    for scope, key in [(None, 'measurement'), (None, 'formal_delivery'), (None, 'final_selection'),
                       ('host_task', 'candidate_progress'), ('host_task', 'model_tokens'),
                       ('host_task', 'final_verification'), ('host_task', 'contract_hash')]:
        bad = deepcopy(view)
        (bad[scope] if scope else bad)[key] = 'changed'
        with pytest.raises(ValueError, match='differ'):
            terminal.check_status(bad, raw)


def test_batched_capabilities_remain_in_the_first_request_and_all_later_costs():
    resume = dict(bytes=3713, projected=True, sha256='resume')
    capabilities = dict(bytes=4225, projected=False, sha256='capabilities')
    generate = dict(bytes=5942, projected=True, sha256='generate')
    steps = [dict(tools=tools, inputTokens=100, cacheReadTokens=0, cacheWriteTokens=0)
             for tools in (['resume', 'capabilities'], ['context/generate'], [])]
    requests = [dict(tool_sizes=sizes) for sizes in ([], [resume, capabilities], [resume, capabilities, generate])]
    groups = terminal.incremental.traffic(steps, requests)
    assert groups['capabilities'] == dict(first_bytes=4225, replay_bytes=4225, replies=1, projected=0)
    assert groups['resume']['replay_bytes'] == 3713
    requests[2]['tool_sizes'][1] = dict(capabilities, bytes=0)
    with pytest.raises(ValueError, match='attribute'):
        terminal.incremental.traffic(steps, requests)
