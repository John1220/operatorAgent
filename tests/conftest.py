"""让单元测试不改动仓库状态。

两个曾经真实发生过的污染:

1. `Conductor.run()` 无条件走 `capture_execution()`, 而它会
   (a) 往 `<repo>/logs/` 写一个文件, (b) 顺带触发 `cleanup_old_logs(keep_count=10)`。
   于是**跑一次测试集 = 往 logs/ 灌十几个 mock 现场, 并把真实跑出来的现场轮掉**。
   这不是假想病: `docs/research/35` 第九节给 C1 重测方案挑的素材就是「logs/ 里真实
   修 3 轮仍失败的 case」, 而那些文件已经被测试批次删掉了 (2026-09-26 核实: 现存 11 个
   日志全部带 `LLM: <MagicMock ...>` 头)。

2. `ArtifactStore` 无条件写 `<repo>/output/`, `KernelDatabase` 现在也会追加 JSONL。
   同一型问题的另一面, 而且已经量到了后果 (2026-09-26 盘点): 仓库里 5326 份
   `execution_snapshot.json` 有 **5316 份**、2872 份 `result.json` 有 **2822 份** 是
   mock_gpu 跑出来的单元测试现场 —— 「历史语料」这个概念在仓库里原本不成立
   (docs/research/43 第三节)。

对策: 测试期内把目录指到 tmp (`OPERATOR_AGENT_LOG_DIR` / `OPERATOR_AGENT_OUTPUT_DIR`)，
或由本文件启用进程内 harness 控制后关闭经验库 (`OPERATOR_AGENT_KERNEL_DB` /
`OPERATOR_AGENT_FAILURE_DB` = off)。真实运行不能仅靠环境变量关闭这些副作用。
"""
import os
import tempfile

import pytest

from operator_agent.core import kernel_db
from operator_agent.core._harness_controls import enable_for_harness

# Side-effect suppression and oversized heartbeat values are harness-only controls;
# they are enabled by this process-local hook, never by an environment variable.
enable_for_harness()

# 整个测试会话共享临时目录; 用 env 而不是 monkeypatch, 因为它们必须在任何 Conductor /
# ArtifactStore 被构造之前就生效。
_SESSION_LOG_DIR = tempfile.mkdtemp(prefix="operator_agent_tests_logs_")
_SESSION_OUTPUT_DIR = tempfile.mkdtemp(prefix="operator_agent_tests_output_")

# configure 之后真正生效的目录; 守卫比这个, 而不是 import 时创建的临时目录
# (xdist worker 会继承主进程的 env, 两者本来就可能不同)。
_EXPECTED = {}


def pytest_configure(config):
    os.environ.setdefault("OPERATOR_AGENT_LOG_DIR", _SESSION_LOG_DIR)
    # 长周期实验里 keep=10 会删掉要复查的现场; 测试会话里干脆放宽 (目录本就是 tmp)
    os.environ.setdefault("OPERATOR_AGENT_LOG_KEEP", "10000")
    os.environ.setdefault("OPERATOR_AGENT_OUTPUT_DIR", _SESSION_OUTPUT_DIR)
    # 经验库是「跨运行的记忆」: 单元测试既不该共享它, 也不该往仓库写 JSONL。
    # 真要测持久化的用例自己传 jsonl_path=<tmp>。
    os.environ.setdefault("OPERATOR_AGENT_KERNEL_DB", "off")
    # 负样本库同一条纪律 (doc 45)。它比正样本库更危险: 每条失败都写, 不做入库门,
    # 一次测试批次就能把语料灌满 mock 的假失败。
    os.environ.setdefault("OPERATOR_AGENT_FAILURE_DB", "off")
    # pytest-xdist 的 worker 会继承主进程已设的 env, 而每个进程在 import 时都建过自己的
    # 临时目录 —— 所以守卫要比的是「本进程 configure 后真正生效的值」, 不是 import 时的变量。
    _EXPECTED.update(log=os.environ["OPERATOR_AGENT_LOG_DIR"],
                     output=os.environ["OPERATOR_AGENT_OUTPUT_DIR"])


@pytest.fixture(autouse=True)
def _failure_corpus_starts_empty():
    """负样本库是**进程级单例** (`core/kernel_db.failure_db`): 不重置的话, 一个用例
    记下的失败会漏进后面用例的**读侧** —— 而读侧 (教训面 / 近失资产面) 会把它们
    **发布出去** (进工具回包、进宿主上下文)。

    「每个用例从空语料开始」是 `core/kernel_db.reset_failure_db` 自己的说法, 这里把它
    变成真的: 语料跨用例串味会让读侧的结果**取决于测试顺序**, 而那正是「静默失效」
    那一族 (断言照样绿, 但结论已经换了)。
    """
    kernel_db.reset_failure_db()
    yield
    kernel_db.reset_failure_db()


@pytest.fixture
def host_workflow(monkeypatch):
    """显式进入 **host 工作流**：宿主生成、插件只冻结与判定。

    2026-12-08：旧内层循环退役，`legacy` 工作流模式随之退役，所以**只剩这一条路**
    —— 这个 fixture 现在只是把「默认就是 host」写成显式声明，防止以后默认值又漂。
    """
    monkeypatch.setenv("OPERATOR_AGENT_WORKFLOW", "host")
    yield


@pytest.fixture(scope="session", autouse=True)
def _assert_side_effects_are_redirectable():
    """守住这条机制本身: 变量若被改掉, 测试又会开始写仓库的 logs/ 与 output/。"""
    assert os.environ.get("OPERATOR_AGENT_LOG_DIR") == _EXPECTED["log"], (
        "OPERATOR_AGENT_LOG_DIR 没生效 —— 单元测试会重新污染仓库的 logs/ 目录")
    assert os.environ.get("OPERATOR_AGENT_OUTPUT_DIR") == _EXPECTED["output"], (
        "OPERATOR_AGENT_OUTPUT_DIR 没生效 —— 单元测试会重新往仓库 output/ 灌 mock 现场")
    yield
