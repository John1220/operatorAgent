"""算子开发Agent v0.7
支持 Triton DSL: 矩阵乘法/Softmax/Attention 等 GPU 算子
模块结构（2026-10-31 分五层，全量归属见 docs/design/repo-slimming-20261031.md §5）:
  core/       词汇与产物  - schemas / contract / run_contract / candidates / kernel_db /
                            artifact_store / run_layout / report / human_ledger
  decide/     判定        - verifier (L1/L2/L3 + Roofline) / measurement / eligibility /
                            correctness* / anticheat / reference* / failure_route / quality_*
  execute/    执行与预算  - remote_executor / exec_guard / backend_* / mock_gpu /
                            task_budget / task_cancellation / llm_*
  generate/   生成与修复  - single_candidate_coder / repair_* / prompt_manager /
                            generation_spec / generation_context / host_context
  app/        入口与编排  - cli / mcp_server / hitl_tools / intent_parser / tool_calls /
                            host_workflow
  ops/ prompts/ skills/   内嵌子包与资源目录（SKILL 规范 + Prompt 模板）
包根按需加载公开导出，例如 `from operator_agent import Verifier`。
`python -m operator_agent` 由包根 __main__.py 委托。

2026-12-08：旧内层循环退役 —— `app/conductor.py`、`app/autonomous.py` 与
`generate/` 里的 planner / coder_pipeline / agents / fixer / repair_loop / bandit /
selection / optimization_planner / triton_opt_rules / agent_runtime / agent_logger
一并物理删除。写核回到**外层模型**（裸写），本包冻结契约、给材料、判定、执行、记账。
决策与影响面见 docs/architecture/legacy-loop-retirement-20261208.md。
"""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING as _TYPE_CHECKING

__version__ = "0.7.2"

if _TYPE_CHECKING:
    from . import app, core, decide, execute, generate
    from .app.intent_parser import IntentParser, TestInputGenerator
    from .core.artifact_store import ArtifactStore
    from .core.kernel_db import KernelDatabase, KernelRecord
    from .core.schemas import (
        TaskSchema, SourceSpec, TargetSpec, ConstraintSpec,
        TaskType, TaskState, TaskComplexity, RouteType, DSLEnum, TritonCompileConfig,
        Precision, VerificationLevel, VerificationResult,
        UnifiedSketch, TilingStrategy, MemoryPlan, PipelineStage, KernelArtifact,
    )
    from .decide.correctness import CorrectnessCase, CorrectnessSuite
    from .decide.correctness_boundaries import (
        BoundaryAxis, TensorAxes, BoundaryPolicy, generate_correctness_suite, lint_coverage,
    )
    from .decide.correctness_profiles import with_default_correctness
    from .decide.verifier import Verifier
    from .execute.fake_backend import FakeBackend
    from .execute.llm_client import LLMClient
    from .execute.mock_gpu import MockGPU, ExecutionResult
    from .execute.remote_executor import RemoteExecutor, RemoteExecutionResult, SSHExecutor
    from .generate.prompt_manager import PromptManager

_EXPORTS = {
    name: module
    for module, names in {
        ".core.schemas": (
            "TaskSchema", "SourceSpec", "TargetSpec", "ConstraintSpec",
            "TaskType", "TaskState", "TaskComplexity", "RouteType", "DSLEnum", "TritonCompileConfig",
            "Precision", "VerificationLevel", "VerificationResult",
            "UnifiedSketch", "TilingStrategy", "MemoryPlan", "PipelineStage", "KernelArtifact",
        ),
        ".core.kernel_db": ("KernelDatabase", "KernelRecord"),
        ".execute.mock_gpu": ("MockGPU", "ExecutionResult"),
        ".execute.fake_backend": ("FakeBackend",),
        ".execute.remote_executor": ("RemoteExecutor", "RemoteExecutionResult", "SSHExecutor"),
        ".execute.llm_client": ("LLMClient",),
        ".generate.prompt_manager": ("PromptManager",),
        ".core.artifact_store": ("ArtifactStore",),
        ".decide.verifier": ("Verifier",),
        ".decide.correctness": ("CorrectnessCase", "CorrectnessSuite"),
        ".decide.correctness_boundaries": (
            "BoundaryAxis", "TensorAxes", "BoundaryPolicy", "generate_correctness_suite", "lint_coverage",
        ),
        ".decide.correctness_profiles": ("with_default_correctness",),
        ".app.intent_parser": ("IntentParser", "TestInputGenerator"),
    }.items()
    for name in names
}

# 保留此前由包根导入带出的子包名，包括 import * 的用法。
_SUBPACKAGES = ("app", "core", "decide", "execute", "generate")
__all__ = [*_EXPORTS, *_SUBPACKAGES]


def __getattr__(name: str):
    if name in _SUBPACKAGES:
        value = _import_module(f".{name}", __name__)
    elif name in _EXPORTS:
        value = getattr(_import_module(_EXPORTS[name], __name__), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
