"""分母的原料: 每轮 roofline 的轴与输入形状必须穿过落盘边界 (缺口 3 的「先补分母」)

为什么单独有这一组: doc 42 量出「可达上界是按 shape 索引的一条曲线」, doc 49 §八 第 14 条
把顺序钉死成「先补分母再动排序」。而分母要能被离线复盘, 前提是血缘里有
`(shape, 算术强度) -> 本轮达到的速率` 这些点。Verifier 每轮其实都算过算术强度、脊点、
两侧达成率、峰值出处与 `peak_trusted` —— 它们只是从没离开过内存: `result.json` 里既没有
`benchmark_data`, 也没有 `verification_results` 的 metrics。

三条设计纪律各自对应一个已经犯过的错:

* **不挑键**: 整块复制 `roofline_analysis`。doc 48 那次给落盘键做了白名单 (只挑 7 个),
  于是 Conductor 算好的血缘键在落盘前被丢掉, 那一批真机数据的重复基率永久没了、只能重跑。
  白名单的问题不是漏了哪几个键, 而是「每加一个键都要记得来这里加一次, 而忘记的代价是静默的」。
  ⇒ 下面有一条用例专门喂一个 `roofline_analysis` 里**本文件从没听说过的键**进去。
* **缺键 ≠ 空块**: 这一轮没走到 L3 就不写 `roofline` 键。写成空块等于把「没测过」说成
  「测了, 值是空」(doc 47 / doc 49 §7.9 同一条纪律)。
* **绝对锚点**: `算术强度` 的两个数不是从代码里读出来的, 是**外部独立算出来**的 ——
  matmul 1024×1024×4096 声明 FP16 时 AI = 1365.3333 (doc 48 §6.5 那次 2 倍口径错误的
  正确侧), layernorm 1024×512 FP32 时 AI = 0.875 (doc 50 §7.2 真机产物里读回来的)。
  只配差分守卫是不够的: 两侧可以一起漂 (trap #13)。

运行: PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest tests/unit/test_lineage_axes.py -q
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from operator_agent.core.kernel_db import KernelDatabase
from operator_agent.execute.mock_gpu import MockGPU
from operator_agent.core.schemas import (ConstraintSpec, Precision, SourceSpec, TargetSpec,
                                    TaskComplexity, TaskSchema, TaskType,
                                    VerificationLevel, VerificationResult)
from operator_agent.decide.verifier import Verifier

AI_OF = Verifier._compute_arithmetic_intensity


def _task(kernel_type, precision, hardware="mock_gpu", dsl="python"):
    return TaskSchema(
        task_id="axes-case",
        task_type=TaskType.OPERATOR_GENERATION,
        source=SourceSpec(kernel_type=kernel_type, complexity=TaskComplexity.MEDIUM),
        target=TargetSpec(hardware=hardware, dsl=dsl),
        constraints=ConstraintSpec(precision=precision, min_speedup=5.0, max_error=1e-3),
    )


def _l3(metrics):
    return VerificationResult(level=VerificationLevel.L3_PERFORMANCE,
                              passed=bool(metrics), metrics=metrics)








if __name__ == "__main__":
    unittest.main(verbosity=2)
