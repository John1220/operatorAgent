"""预算与停因只从任务账本读；没有冻结的预算策略就不报预算。

2026-12-08：旧内层循环退役，`operator_run` 及其 `task_budget` 入口（`wall_clock_s`
/ `max_llm_calls` / `oracle_total`）一并退役。宿主路径的预算改由 `host_budget`
（`max_verifications` / `wall_clock_s`）承担，见 `operator_prepare`。
本文件剩下的用例守的是**读**的那一侧：状态面不许拿默认值凑一个看起来完整的读数。
"""
import json

import pytest

from operator_agent.app import hitl_tools as ht
from operator_agent.core import task_journal
from types import SimpleNamespace
from unittest.mock import Mock
from operator_agent.app import cli, mcp_server
from operator_agent.execute import exec_guard
from operator_agent.execute import worker_supervision as supervision


EXPLICIT = dict(wall_clock_s=12.5, max_llm_calls=7, oracle_total=11)


@pytest.mark.parametrize('owner', ['task_closed', 'summary'])
def test_status_returns_budget_usage_and_stop_reason(tmp_path, owner):
    """预算用量与停因来自**账本**；`conductor.json` 只是同一件事的摘要副本。"""
    budget = dict(reserved_calls=7, remaining_calls=0, oracle_spent=2)
    audit = dict(task_budget=EXPLICIT, budget=budget)
    task_journal.append(tmp_path, 'task_prepared', task_id='fixture-task')
    task_journal.append(tmp_path, 'task_activated', invocation='a' * 32, pid=12345)
    if owner == 'task_closed':
        task_journal.append(tmp_path, 'task_closed', invocation='a' * 32, outcome='completed',
                            reason='budget_llm_calls', **audit)
    else:
        task_journal.append(tmp_path, 'task_closed', invocation='a' * 32, outcome='completed',
                            reason='budget_llm_calls')
        (tmp_path/'conductor.json').write_text(json.dumps(
            dict(phase='done', stopped_reason='budget_llm_calls', **audit)))
    result = ht.autonomous_status(tmp_path)
    assert result['phase'] == 'done'
    assert result['task_budget'] == EXPLICIT and result['budget'] == budget
    assert result['stopped_reason'] == 'budget_llm_calls'


def test_a_task_without_budget_facts_does_not_invent_limits(tmp_path):
    """账本没记预算就不报预算 —— 不拿默认值凑一个看起来完整的读数。"""
    task_journal.append(tmp_path, 'task_prepared', task_id='fixture-task')
    task_journal.append(tmp_path, 'task_activated', invocation='a' * 32, pid=12345)
    task_journal.append(tmp_path, 'task_closed', invocation='a' * 32, outcome='completed')
    result = ht.autonomous_status(tmp_path)
    assert result['task_budget'] is None
    assert result['stopped_reason'] is None      # 没写停因 = 没记录，不是空字符串
    assert result['budget'] is None              # 没有冻结的预算策略就不报预算
