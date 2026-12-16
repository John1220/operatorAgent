"""Production cleanup defaults with real local workers; no SSH or GPU execution."""
import json
import os
from pathlib import Path
import signal
import sys
import time

import pytest

from operator_agent.app import tool_calls
from operator_agent.core import task_journal
from operator_agent.execute import backend_ownership as ownership
from operator_agent.execute import worker_supervision as supervision

ROOT = Path(__file__).resolve().parents[2]
INVOCATION = 'a' * 32


def seed_task(run):
    """这条目录的任务账本由 prepare 建立；这里只要一次调用的现场，所以直接落一条。

    不再写 `run-status.json`：它已经不是任何东西的权威，写一份在那里只会让
    「这次调用到底怎么结束的」有两个答案。
    """
    task_journal.append(run, 'task_prepared', task_id='fixture-task')
    return run


def call_facts(run, invocation):
    """这次调用在账本里的终态记录。"""
    return task_journal.invocation_view(run/'tool-calls'/invocation, invocation)

# Runs inside the actual production worker entry point. Only the trusted work
# dispatcher and owned backend are doubles; process signalling and receipts are real.
WORKER = '''
import signal,sys,time
from pathlib import Path
from operator_agent.execute import backend_ownership as ownership

def block(directory):
    class Backend:
        def close(self, grace=10):
            assert grace <= 10
            assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
            Path(directory, 'backend-closed').touch()
            return {'quiescent': True}
    ownership.register_backend(Backend(), persistent=True)
    ownership.session_starting()
    ownership.session_ready({'pid': 123, 'uid': 1000, 'start_ticks': '123',
                             'script': '/tmp/runner_server.py'})
    Path(directory, 'ready').touch()
    while True:
        time.sleep(.02)
'''


def wait_for(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(.02)
    pytest.fail('owned local worker did not reach the expected state')


def start(script, *args, log_path=None):
    return supervision.start_task_worker([sys.executable, '-c', script, *map(str, args)],
                                      cwd=str(ROOT), log_path=log_path)


def test_foreground_defaults_close_owned_sessions_before_terminal_result(
        tmp_path, monkeypatch):
    """前台验证被取消时，**它自己占着的远端会话必须先关掉**，再落终态。

    2026-12-08：旧内层循环退役后，只剩 `operator_verify` 这一条前台长工具
    （`operator_bench` / `operator_repair` 随旧循环一并退役）。
    """
    monkeypatch.delenv('OPERATOR_AGENT_S4_GRACEFUL_CLEANUP', raising=False)
    (tmp_path / 'declaration.json').write_text('{}')
    seed_task(tmp_path)
    script = WORKER + '''
from operator_agent.app import mcp_server, tool_calls
mcp_server.handle_message = lambda request: block(Path(sys.argv[1]))
sys.exit(tool_calls.main([sys.argv[1]]))
'''
    monkeypatch.setattr(tool_calls, '_start_call_worker', lambda directory:
        start(script, directory, log_path=directory / 'execution.log'))
    call = tool_calls.ToolCall('operator_verify',
        dict(run_dir=str(tmp_path), code='def kernel(X): return X',
             backend='ssh', host='local-fixture', persistent=True))
    try:
        wait_for((call.directory / 'ready').exists)
        assert call.graceful_remote is True
        assert call.cancel()['accepted']
        response = wait_for(call.poll)
        body = json.loads(response['content'][0]['text'])
        status = call_facts(tmp_path, call.invocation_id)
        assert status['stopped_reason'] == 'user_cancelled'
        assert status['cleanup']['worker_reaped'] is True
        assert status['cleanup']['remote_execution'] == 'quiescent'
        assert status['cleanup']['provider_call'] == 'unknown'
        assert status['cleanup']['all_descendants_proven'] is False
        # 终态必须写清「结果回来了没有」：这是被外部停掉的调用，不是失败的调用。
        assert (status['outcome'], status['result']) == ('cancelled', 'unknown')
        assert status['result_reason'] == 'stopped_before_receipt'
        assert not (call.directory / 'run-status.json').exists()
        assert (call.directory / 'backend-closed').is_file()
        assert not (call.directory / 'worker-result.json').exists()
        assert body['error'] == 'task_cancelled'
    finally:
        call.close()
        if call.process.poll() is None:
            call.process.kill()
            call.process.wait()


@pytest.mark.parametrize('options', [
    dict(backend='ssh', persistent=False),
    dict(backend='ssh'),
    dict(backend='mock', persistent=True),
    dict(backend='local', persistent=True),
])
def test_nonpersistent_or_other_backends_do_not_claim_owned_ssh_cleanup(options):
    assert ownership.owned_persistent_ssh(options) is False


def test_cleanup_failure_does_not_abandon_other_owned_sessions(tmp_path):
    closed = []
    class Interrupted:
        def close(self, grace=10):
            raise SystemExit(7)
    class Other:
        def close(self, grace=10):
            closed.append(True)
            return {'quiescent': True}
    ownership.begin_scope(tmp_path, INVOCATION)
    ownership.register_backend(Interrupted(), persistent=True)
    ownership.register_backend(Other(), persistent=True)
    ownership.session_starting()
    ownership.session_ready(dict(pid=123, uid=1000, start_ticks='123', script='/tmp/runner_server.py'))
    receipt = ownership.finish_scope()
    assert closed == [True]
    assert receipt['remote_execution'] == 'unknown'
    assert receipt['backends'] == [dict(persistent=True, quiescent=None),
                                  dict(persistent=True, quiescent=True)]


def test_worker_body_exit_survives_cleanup_and_repeated_signals(tmp_path):
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    class Backend:
        def close(self, grace=10):
            os.kill(os.getpid(), signal.SIGINT)
            os.kill(os.getpid(), signal.SIGTERM)
            return {'quiescent': True}
    with pytest.raises(SystemExit) as error:
        with ownership.owned_worker_scope(tmp_path, INVOCATION):
            ownership.register_backend(Backend(), persistent=True)
            ownership.session_starting()
            ownership.session_ready(dict(pid=123, uid=1000, start_ticks='123',
                                         script='/tmp/runner_server.py'))
            raise SystemExit(7)
    assert error.value.code == 7
    assert ownership.cleanup_state(tmp_path, INVOCATION) == 'quiescent'
    assert {sig: signal.getsignal(sig) for sig in previous} == previous
