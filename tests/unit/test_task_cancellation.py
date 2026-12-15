"""S2: local workers/fake HTTP only; no SSH, provider or device claims."""
import io
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

# 进程/截止/取消时序敏感: 并行运行时抖动, 用 -m serial 单独串行跑。
pytestmark = pytest.mark.serial

from operator_agent.execute.task_clock import monotonic
from operator_agent.app import hitl_tools as ht
from operator_agent.core import task_journal
from operator_agent.execute import exec_guard
from operator_agent.execute import worker_supervision as supervision
from operator_agent.execute.task_cancellation import (cancellation, launch_identity, publish_json,
                                             request_cancel, stop_event)

DECL = dict(operator='matmul', precision='fp32', request='matmul fp32', dsl='python', shapes=[[8, 8, 8]], min_speedup=0)
REPO = Path(__file__).resolve().parents[2]


def test_task_clock_has_the_same_epoch_in_independent_processes():
    before = monotonic()
    child = subprocess.run([sys.executable, '-c',
        'from operator_agent.execute.task_clock import monotonic;print(monotonic())'],
        cwd=str(REPO), check=True, capture_output=True, text=True, timeout=10)
    assert before <= float(child.stdout) <= monotonic()


def wait_for(predicate, timeout=15):
    end = time.monotonic()+timeout
    while time.monotonic() < end:
        value = predicate()
        if value:
            return value
        time.sleep(.02)
    pytest.fail('local fixture did not become ready')


def run_identity(tmp_path, **budget):
    run = tmp_path/'run'
    run.mkdir()
    identity = 'a'*32
    launch_identity(run, identity, kind='autonomous')
    (run/'autonomous.json').write_text(json.dumps(dict(invocation_id=identity,
        task_budget=dict(wall_clock_s=10, **budget))))
    # 这个目录的账本由 prepare 建立；这里只要一次运行的现场，所以直接落一条。
    task_journal.append(run, 'task_prepared', task_id='fixture-task')
    return run, identity


def test_cancel_identity_idempotence_and_terminal_no_signal(tmp_path, monkeypatch):
    run, identity = run_identity(tmp_path)
    monkeypatch.setattr(os, 'kill', lambda *a: pytest.fail('cancel must not signal a PID'))
    monkeypatch.setattr(os, 'killpg', lambda *a: pytest.fail('cancel must not signal a PGID'))
    with pytest.raises(ht.ToolError, match='cancellation_refused'):
        ht.cancel_task(run, 'b'*32)
    with pytest.raises(ValueError):
        request_cancel(run, '../../other')
    first = request_cancel(run, identity)
    original = (run/'cancel-request.json').read_bytes()
    assert request_cancel(run, identity)['requested_at'] == first['requested_at']
    assert (run/'cancel-request.json').read_bytes() == original
    task_journal.append(run, 'task_activated', invocation=identity, pid=None)
    task_journal.append(run, 'task_closed', invocation=identity, outcome='completed')
    # 账本里的 reason 是字符串：没写原因就是空串，不是一个缺键。
    assert request_cancel(run, identity) == dict(ok=True, accepted=False, phase='done',
        invocation_id=identity, run_dir=str(run), reason='already_terminal', cleanup=None,
        stopped_reason='')
    legacy = tmp_path/'legacy'
    legacy.mkdir()
    with pytest.raises(ValueError, match='legacy'):
        request_cancel(legacy, identity)








def test_deadline_cancel_order_and_bad_marker(tmp_path):
    run, identity = run_identity(tmp_path)
    requested = request_cancel(run, identity)
    stamp = cancellation(run, identity)['requested_monotonic']
    assert requested['accepted']
    assert stop_event(run, identity, stamp+.1) == ('user_cancelled', stamp)
    assert stop_event(run, identity, stamp-.1) == ('budget_wall_clock', stamp-.1)
    assert cancellation(run, 'b'*32) is None


def test_stale_pgid_identity_is_not_signalled(monkeypatch):
    observed = supervision.OwnedGroups([11, 22])
    observed.identities = {11: 'worker-start', 22: 'old-start'}
    current = supervision.OwnedGroups([11])
    current.identities = {11: 'worker-start'}
    monkeypatch.setattr(supervision, '_process_rows', lambda: [
        (11, 1, 11, 'worker-start'), (22, 1, 22, 'unrelated-new-start')])
    killed = []
    monkeypatch.setattr(os, 'killpg', lambda group, sig: killed.append(group))
    class Process:
        pid = 11
        exited = False
        def poll(self): return 0 if self.exited else None
        def wait(self, **kw): self.exited = True
    result = supervision.stop_task_worker(Process(), observed, discover=lambda pid: (current, True))
    assert killed == [11]
    assert result['stale_groups_skipped'] == 1 and result['worker_reaped']


def test_lost_owner_and_reused_status_pid_are_explicit_unknown(tmp_path, monkeypatch):
    run, identity = run_identity(tmp_path)
    task_journal.append(run, 'task_activated', invocation=identity, pid=os.getpid(),
                        pid_identity='old-owner-start')
    monkeypatch.setattr(supervision, 'process_identity', lambda pid: 'different-process-start')
    monkeypatch.setattr(os, 'killpg', lambda *a: pytest.fail('unrelated process must survive'))
    response = request_cancel(run, identity)
    assert response['phase'] == 'lost' and not response['accepted']
    assert response['reason'] == 'owner_unavailable'
    status = ht.autonomous_status(run, identity)
    assert status['phase'] == 'lost' and status['cleanup']['status'] == 'cleanup_unknown'
    assert not (run/'cancel-request.json').exists()


def test_a_tool_call_owner_is_read_from_the_task_journal(tmp_path, monkeypatch):
    """tool-call 目录没有状态文件了：owner 与相位必须从任务账本读出来。

    这一条钉的是「换了一个来源，判据没变」：账本说 running + 监督者 PID 已换人
    ⇒ 仍然是 `lost`，不是「还在跑」。
    """
    run = tmp_path/'run'
    run.mkdir()
    identity = 'b'*32
    call = run/'tool-calls'/identity
    call.mkdir(parents=True)
    launch_identity(call, identity, kind='tool_call', tool='operator_verify')
    task_journal.append(run, 'task_prepared', task_id='fixture-task')
    task_journal.append(run, 'task_activated')
    task_journal.append(run, 'job_queued', job_id=identity, invocation=identity,
                        operation='verify', pid=os.getpid(), pid_identity='old-owner-start')
    task_journal.append(run, 'job_started', job_id=identity, invocation=identity,
                        operation='verify', worker_pid=4242)
    monkeypatch.setattr(supervision, 'process_identity', lambda pid: 'different-process-start')
    response = request_cancel(call, identity)
    assert response['phase'] == 'lost' and not response['accepted']
    assert response['reason'] == 'owner_unavailable'
    assert not (call/'cancel-request.json').exists()


def test_cleanup_signal_failure_and_failed_discovery_remain_unknown(monkeypatch):
    class Process:
        pid = 1234
        def poll(self): return None
        def wait(self, **kw): raise subprocess.TimeoutExpired('fixture', 2)
    groups = supervision.OwnedGroups([1234])
    groups.discovery_complete = False
    groups.identities = {1234: 'owned-start'}
    monkeypatch.setattr(supervision, '_process_rows', lambda: [(1234, 1, 1234, 'owned-start')])
    def refuse(*args):
        raise PermissionError('fixture cannot signal')
    monkeypatch.setattr(os, 'killpg', refuse)
    result = supervision.stop_task_worker(Process(), groups, discover=lambda pid: (groups, True))
    assert result['status'] == 'cleanup_unknown' and not result['worker_reaped']
    assert result['all_descendants_proven'] is False


# A trusted deliberately blocked dispatcher: isolates protocol/process lifecycle
# from candidate safety gates. Real verify dispatch is covered by test_mcp_server.
def controlled_worker_patch():
    return '''
import sys
from operator_agent.app import tool_calls
from operator_agent.execute import worker_supervision as supervision
def start(directory):
    code = "from pathlib import Path;import time;Path("+repr(str(directory/'ready'))+").touch();print('worker noise',flush=True);time.sleep(60)"
    return supervision.start_task_worker([sys.executable,'-c',code],cwd=str(directory),log_path=directory/'execution.log')
tool_calls._start_call_worker = start
'''


# 2026-12-08：`operator_repair` / `operator_bench` 随旧内层循环退役，只剩 verify。
@pytest.mark.parametrize('tool', ['operator_verify'])
def test_mcp_cancellation_notification_is_live_and_correlated(tmp_path, tool):
    run = tmp_path/'run'
    ht.prepare(DECL, run, host_budget=dict(max_verifications=6, wall_clock_s=60))
    script = controlled_worker_patch()+'\nfrom operator_agent.app.mcp_server import main\nmain()\n'
    proc = subprocess.Popen([sys.executable, '-c', script], cwd=str(REPO),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    replies = queue.Queue()
    threading.Thread(target=lambda: [replies.put(json.loads(line)) for line in proc.stdout], daemon=True).start()
    def send(value):
        proc.stdin.write(json.dumps(value)+'\n')
        proc.stdin.flush()
    try:
        send(dict(jsonrpc='2.0', id='active', method='tools/call',
            params=dict(name=tool, arguments=dict(run_dir=str(run), code='def kernel(A,B): return A@B'))))
        ready = wait_for(lambda: list((run/'tool-calls').glob('*/ready')))
        invocation = ready[0].parent.name
        send(dict(jsonrpc='2.0', id='ping', method='ping'))
        assert replies.get(timeout=5)['id'] == 'ping'  # worker still blocked
        status = ht.autonomous_status(run)
        assert status['calls'][0]['invocation_id'] == invocation
        send(dict(jsonrpc='2.0', method='notifications/cancelled', params=dict(requestId='active')))
        reply = replies.get(timeout=5)
        assert reply['id'] == 'active' and reply['result']['isError']
        body = json.loads(reply['result']['content'][0]['text'])
        assert body['phase'] == 'cancelled' and body['invocation_id'] == invocation
        assert body['cleanup']['worker_reaped']
        assert ht.autonomous_status(run, invocation)['phase'] == 'cancelled'
        assert 'worker noise' in (ready[0].parent/'execution.log').read_text()
        proc.stdin.close()
        assert proc.wait(timeout=5) == 0
        assert replies.empty()  # no response to the notification
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)


@pytest.mark.parametrize('sig', [signal.SIGINT, signal.SIGTERM])
def test_cli_interrupt_is_acknowledged_after_cleanup(tmp_path, sig):
    run = tmp_path/'run'
    ht.prepare(DECL, run, host_budget=dict(max_verifications=6, wall_clock_s=60))
    script = controlled_worker_patch()+'\nfrom operator_agent.app.cli import main\nsys.exit(main())\n'
    proc = subprocess.Popen([sys.executable, '-c', script, 'verify', '--run-dir', str(run),
        '--code', 'def kernel(A,B): return A@B'], cwd=str(REPO),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        ready = wait_for(lambda: list((run/'tool-calls').glob('*/ready')))
        proc.send_signal(sig)
        out, err = proc.communicate(timeout=5)
        body = json.loads(out)
        assert proc.returncode == 130, err
        assert body['phase'] == 'cancelled' and body['cleanup']['worker_reaped']
        assert (ready[0].parent/'result.json').is_file()
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)


def test_mcp_transport_termination_cleans_foreground_call(tmp_path):
    run = tmp_path/'run'
    ht.prepare(DECL, run, host_budget=dict(max_verifications=6, wall_clock_s=60))
    script = controlled_worker_patch()+'\nfrom operator_agent.app.mcp_server import main\nsys.exit(main())\n'
    proc = subprocess.Popen([sys.executable, '-c', script], cwd=str(REPO),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        proc.stdin.write(json.dumps(dict(jsonrpc='2.0', id=1, method='tools/call', params=dict(
            name='operator_verify', arguments=dict(run_dir=str(run), code='def kernel(A,B): return A@B'))))+'\n')
        proc.stdin.flush()
        ready = wait_for(lambda: list((run/'tool-calls').glob('*/ready')))
        proc.terminate()
        out, err = proc.communicate(timeout=5)
        assert proc.returncode == 130, err
        status = ht.autonomous_status(run, ready[0].parent.name)
        assert status['phase'] == 'cancelled' and status['cleanup']['worker_reaped']
        assert not out.strip()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_explicit_mcp_cancel_and_status_use_the_same_invocation(tmp_path):
    from operator_agent.app import mcp_server
    run, identity = run_identity(tmp_path)
    result = mcp_server._call_tool('operator_cancel', dict(run_dir=str(run), invocation_id=identity))
    assert json.loads(result['content'][0]['text'])['accepted']
    task_journal.append(run, 'task_activated', invocation=identity, pid=None)
    task_journal.append(run, 'task_closed', invocation=identity, outcome='cancelled')
    status = mcp_server._call_tool('operator_status', dict(run_dir=str(run), invocation_id=identity))
    assert json.loads(status['content'][0]['text'])['phase'] == 'cancelled'
    with pytest.raises(ht.ToolError, match='cancellation_refused'):
        mcp_server._call_tool('operator_cancel', dict(run_dir=str(run)))




