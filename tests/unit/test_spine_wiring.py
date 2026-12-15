"""脊柱接入 Conductor 的离线标定 (设计 §10.5-4)

入库门 = persist_decision  ∧  资格位 can_persist  ∧  **两次独立重测**。
第三道门是设计 §3.5 的**不变量**, 不是开关: 没有重测就**拒绝入库** ——
不是「没有就当过了」, 也不是「今天没要求就当过了」(CHECKLOG I79)。

消融 (§14-9 的「关掉这道门会怎样」那一臂) **只能在 harness 侧 patch**:
见 `TestTheDoubleConfirmationIsAnInvariant` 里那条把生产者换成空实现的用例 ——
§3.5 规则 3: 一个能一键关安全门的环境变量就是那把尺子。
"""
import contextlib
import dataclasses
import io
import re as _RE
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from operator_agent.core.confirm import ConfirmRecord
from operator_agent.core.kernel_db import KernelDatabase
from operator_agent.execute.mock_gpu import MockGPU
from operator_agent.core.schemas import (ConstraintSpec, KernelArtifact, Precision,
                                    SourceSpec, TargetSpec, TaskComplexity, TaskSchema,
                                    TaskType)
from tests.backend_fakes import fake_backend
from tests.unit.test_measurement_validity import LaunchDominatedGPU, NET_MS_MATMUL_4096


def _disk_db(case):
    # "Persisted" tests must exercise disk, not the harness's disabled store.
    tmp = tempfile.TemporaryDirectory()
    case.addCleanup(tmp.cleanup)
    return KernelDatabase(str(Path(tmp.name) / "corpus.jsonl"))


def _task():
    return TaskSchema(
        task_type=TaskType.OPERATOR_GENERATION,
        source=SourceSpec(kernel_type="matmul"),
        target=TargetSpec(hardware="mock_gpu", dsl="python"),
        constraints=ConstraintSpec(precision=Precision.FP32, min_speedup=1.0, max_error=1e-4),
    )


def _artifact(metrics, code="def kernel(A, B):\n    return A @ B\n"):
    return KernelArtifact(
        kernel_id="k-test",
        code=code,
        verification_results=[],
        benchmark_data=metrics,
    )


def _good_metrics(**extra):
    m = {
        "speedup_vs_baseline": 1.25,
        "measurement_validity": "valid",
        "measurement_can_gate": True,
        "backend_real_device": True,
        "gflops": 10.0,
    }
    m.update(extra)
    return m










CODE = """import numpy as np

def kernel(A, B):
    C = A
    for _ in range(20):
        C = A @ B
    return C
"""

SKETCH = {"algorithm": "matmul", "tiling": {"block_m": 64, "block_n": 64, "block_k": 32},
          "memory_plan": {}, "pipeline": [], "optimization_hints": []}


class _ScriptedLLM:
    def chat(self, messages, **kw):
        return CODE

    def chat_json(self, messages, **kw):
        return dict(SKETCH)


class _PinnedTimerGPU(MockGPU):
    """计时通道**坏了**的假件: 快核慢核报同一个数 —— 尺子分不出快慢。"""

    def benchmark(self, kernel_code, inputs, warmup=3, repeat=10):
        result = super().benchmark(kernel_code, inputs, warmup, repeat)
        for key in ("min_time_ms", "median_time_ms", "avg_time_ms", "max_time_ms"):
            result[key] = 1.0
        return result






# 2026-12-08：`TestCorrectnessCredentialWiring` 整族删除。
#
# 它守的是「`verify_l3_only` 的两个生产调用点都必须带 `correctness_verified=` 凭据」。
# 旧内层循环退役后，`Verifier.verify_l3_only`（`decide/verifier.py`）**没有生产调用点**
# 了 —— 晋级层那次「绕过 L2 的重测确认」在宿主路径上没有落点。
#
# 这不是「守卫变绿了」，是**落点没了**：三态里 `None` = 没观测 = 不改判，而「忘了接」
# 与「验过了」在产物里长得一样 —— 正好是这条守卫当初要防的失效形态。
# 覆盖缺口记在 `docs/architecture/legacy-loop-retirement-20261208.md`。


class _SketchLlm:
    """只答 sketch 的最小替身 (设计器要求 LLM; 生成侧用 `use_coder_pipeline=False`)"""

    def chat(self, messages, **kw):
        return "import numpy as np\n\ndef kernel(A, B):\n    return A @ B\n"

    def chat_json(self, messages, **kw):
        return {"algorithm": "matmul",
                "tiling": {"block_m": 64, "block_n": 64, "block_k": 32},
                "memory_plan": {}, "pipeline": [], "optimization_hints": []}




if __name__ == "__main__":
    unittest.main()
