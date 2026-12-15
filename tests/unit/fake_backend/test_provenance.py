"""Fake provenance survives compact foreground replies and interrupted calls."""
import json
import os
from types import SimpleNamespace

import pytest

from operator_agent.app import hitl_tools as ht, tool_calls
from operator_agent.execute import exec_guard
from operator_agent.execute import worker_supervision as supervision, task_cancellation
from pathlib import Path
from operator_agent.execute import task_budget
from operator_agent.execute.fake_backend.config import tool_context
from operator_agent.core import task_journal

CODE = 'import numpy as np\ndef kernel(X):\n    return np.maximum(X, 0)\n'
DECL = dict(operator='relu', precision='fp32', request='relu', shapes=[[4, 8]], dsl='python', min_speedup=0.)


def assert_context(value, model='not_used'):
    context = value['execution_context']
    assert context['test_only'] is True
    assert context['gpu_acceptance'] is False
    assert context['performance_evidence'] is False
    assert context['model_mode'] == model






@pytest.mark.parametrize('outcome', ['cancel', 'budget', 'worker_error', 'start_error'])
def test_supervised_foreground_terminal_replies_and_status_are_marked(
        tmp_path, monkeypatch, outcome):
    """前台调用的终态回包与状态里，fake 边界必须还在。

    2026-12-08：`operator_repair` 随旧内层循环退役 —— 前台工具里**再没有用模型的那个**了
    （只有修复会在本层发模型请求）。所以 `model_mode` 恒为 `not_used`：验证不调模型，
    写核在外层模型那边。
    """
    ht.prepare(DECL, tmp_path, host_budget=dict(max_verifications=6, wall_clock_s=60))
    clock = [1000.]
    monkeypatch.setattr(tool_calls, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(task_cancellation, 'monotonic', lambda: clock[0])
    from operator_agent.execute import task_budget
    monkeypatch.setattr(task_budget, 'monotonic', lambda: clock[0])
    process = SimpleNamespace(pid=999999, returncode=None)
    process.poll = lambda: process.returncode
    def start(directory):
        if outcome == 'start_error':
            raise OSError('fixture start failure')
        return process
    monkeypatch.setattr(tool_calls, '_start_call_worker', start)
    monkeypatch.setattr(tool_calls.exec_guard, 'task_process_groups',
        lambda pid: (tool_calls.exec_guard.OwnedGroups(), True))
    monkeypatch.setattr(tool_calls.exec_guard, 'stop_task_worker',
        lambda *a, **kw: dict(worker_reaped=True, status='fixture_cleanup'))
    call = tool_calls.ToolCall('operator_verify', dict(run_dir=str(tmp_path),
        code=CODE, backend='fake', wall_clock_s=1))
    assert_context(ht.autonomous_status(tmp_path, call.invocation_id))
    if outcome == 'cancel':
        assert_context(call.cancel())
    elif outcome == 'budget':
        # 2026-12-08：前台调用的墙钟上限不再来自工具参数（旧 `operator_repair` 的
        # `wall_clock_s` 随它一起退役），而是**host 任务的剩余时间**。把钟推过它，
        # 这条调用就该按 `budget_wall_clock` 收工。
        clock[0] += 120
    elif outcome == 'worker_error':
        process.returncode = 1
    body = json.loads(call.poll()['content'][0]['text'])
    assert body['error'] == dict(cancel='task_cancelled', budget='task_budget_exhausted',
        worker_error='worker_failed', start_error='worker_start_failed')[outcome]
    assert_context(body)
    assert_context(ht.autonomous_status(tmp_path, call.invocation_id))
    assert_context(call.cancel())  # terminal acknowledgement
    stored = json.loads((call.directory/'result.json').read_text())
    assert_context(json.loads(stored['content'][0]['text']))


def test_cancel_lost_owner_retains_launch_provenance(tmp_path, monkeypatch):
    from operator_agent.execute.fake_backend.config import tool_context
    identity = 'a'*32
    context = tool_context('fake')
    task_cancellation.launch_identity(tmp_path, identity, kind='tool_call', **context)
    from operator_agent.core import task_journal
    task_journal.append(tmp_path, 'task_prepared', task_id='fixture-task')
    task_journal.append(tmp_path, 'task_activated')
    task_journal.append(tmp_path, 'job_queued', job_id=identity, invocation=identity,
                        operation='verify', pid=os.getpid())
    monkeypatch.setattr(supervision, 'pid_alive', lambda pid: False)
    result = task_cancellation.request_cancel(tmp_path, identity)
    assert result['reason'] == 'owner_unavailable'
    assert_context(result)
