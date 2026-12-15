"""host 工作流是**默认**路径，所以它必须有自己的一条命令行回归。

为什么这个文件存在：默认工作流从 legacy 翻到 host 的那一刻，`prepare` 之后的第一次
`verify` 会以 `host_task_required` 被拒 —— 回执说「请先 prepare 一个受限任务」，
而调用方刚刚 prepare 过。原因不是判定坏了，是 `prepare` 只在 `host_budget` 显式给出时
才冻结预算账，而文档写的是「省略即默认」。

当时没有任何用例覆盖「默认配置下 CLI 跑完一条 host 任务」这条路：`test_hitl_tools`
那一片测的是 legacy 内层工具面（已显式声明），host 面只有 MCP 侧的用例。
所以这里补两件事：默认路径的 CLI 闭环，以及 selftest 报出的工具面就是 host 面。

运行: python3 -m pytest tests/unit/host/test_host_cli_entry.py -q
"""
import contextlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from operator_agent.app import cli
from operator_agent.app import mcp_server

CORRECT = "import numpy as np\ndef kernel(A, B):\n    return A @ B\n"


def _run(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cli.main(argv)
    return code, buf.getvalue()


@pytest.fixture
def default_workflow(monkeypatch):
    """清掉环境变量 = 走**默认**工作流（不是显式 host）。"""
    monkeypatch.delenv("OPERATOR_AGENT_WORKFLOW", raising=False)
    yield


def test_default_workflow_is_host():
    from operator_agent.app import host_workflow
    assert host_workflow.DEFAULT_WORKFLOW == "host"


def test_cli_prepare_freezes_the_default_host_task(default_workflow, tmp_path):
    """省略 `host_budget` ≠ 不建任务：文档承诺的默认额度必须真的被冻结。"""
    run = tmp_path / "run"
    code, out = _run(["prepare", "--request", "把 64x64x64 的 fp32 矩阵乘法写成算子",
                      "--shapes", "64,64,64", "--run-dir", str(run), "--min-speedup", "0.5"])
    assert code == 0, out
    payload = json.loads(out)
    assert payload["workflow"] == "host"
    task = payload["host_task"]
    assert task["limits"]["wall_clock_s"] == 600
    assert task["limits"]["max_verifications"] == 6
    assert task["limits"]["final_reserve"] == 1
    assert (run / "host-task-policy.json").exists()


def test_cli_prepare_then_verify_lands_in_the_host_task(default_workflow, tmp_path):
    """默认路径的闭环：prepare → verify(L2) 必须是同一条受限任务，而不是被拒。"""
    run = tmp_path / "run"
    code, out = _run(["prepare", "--request", "把 64x64x64 的 fp32 矩阵乘法写成算子",
                      "--shapes", "64,64,64", "--run-dir", str(run), "--min-speedup", "0.5"])
    assert code == 0, out

    candidate = tmp_path / "candidate.py"
    candidate.write_text(CORRECT, encoding="utf-8")
    code, out = _run(["verify", "--run-dir", str(run), "--code-file", str(candidate),
                      "--stop-after", "L2"])
    assert code == 0, out
    payload = json.loads(out)
    assert payload["levels"] == {"L1": True, "L2": True}
    # 预算真的被扣了一次 —— 否则「verify 走了 host 账」只是嘴上说说。
    from operator_agent.execute.host_task_budget import HostTaskBudget
    contract_hash = json.loads((run / "contract.json").read_text())["hash"]
    assert HostTaskBudget(run, contract_hash).snapshot()["reserved"] == 1


def test_the_selftest_reports_the_host_surface_by_default(default_workflow):
    """`--selftest` 是「装上了会发生什么」的答案，它必须报正式路径的工具面。

    用子进程跑：本进程里其他模块可能已经改过 `OPERATOR_AGENT_WORKFLOW`，
    而 selftest 要答的正是**干净启动**下的样子。
    """
    env = {k: v for k, v in os.environ.items() if k != "OPERATOR_AGENT_WORKFLOW"}
    done = subprocess.run([sys.executable, "-m", "operator_agent.app.mcp_server", "--selftest"],
                          capture_output=True, text=True, env=env, timeout=120)
    assert done.returncode == 0, done.stderr
    assert "tools=" in done.stdout, done.stdout
    listed = done.stdout.split("tools=", 1)[1].split("\n", 1)[0]
    assert "operator_prepare" in listed
    assert "operator_verify" in listed
    for legacy in mcp_server.LEGACY_ONLY_TOOLS:
        assert legacy not in listed, f"selftest 在默认路径上暴露了 {legacy}"


def test_legacy_says_out_loud_that_it_is_not_the_main_path(monkeypatch):
    """显式回退不是错，但必须自报家门 —— 否则用户以为自己在用 host。"""
    env = {k: v for k, v in os.environ.items() if k != "OPERATOR_AGENT_WORKFLOW"}
    env["OPERATOR_AGENT_WORKFLOW"] = "legacy"
    done = subprocess.run([sys.executable, "-m", "operator_agent.app.mcp_server", "--selftest"],
                          capture_output=True, text=True, env=env, timeout=120)
    assert done.returncode == 0, done.stderr
    assert "legacy" in done.stderr and "非正式路径" in done.stderr, done.stderr