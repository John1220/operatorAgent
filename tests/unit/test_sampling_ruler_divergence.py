"""采样窗口那条 L2 用的是另一把尺 —— 把它量出来 (#80 第 1 片，只观测)

诊断 (缺口 1 的这条尾巴，读代码核实过，不是推断)：L2 有**三条**比对路，只有两条走同一把尺。

| 路 | 判据 | 报哪些尺键 |
|---|---|---|
| 全量 (`Cap.FULL_OUTPUT_TENSOR` 在场) | `tolerance.effective_atol` + AND 形式 + ρ | `atol`/`rtol`/`required_matched_ratio` |
| 真机 (`remote_scripts/run_kernel.py`) | 同一个 `tolerance` 模块 | 同上三键 (逐键透传) |
| **采样窗口** (`FULL_OUTPUT_TENSOR` 不在) | `max_error <= task.constraints.max_error` | **一个都不报** |

两个缺陷叠在一起：

1. **这把尺只会同松或更松**：`effective_atol` 取的是 `min(表, 任务自带值)`，所以 AND 那条的
   绝对阈 **≤** 采样这条的；采样这条还没有相对项、没有 ρ。一个整体缩放 0.997 的候选在
   `max_error=1e-2` 的 fp32 任务上能从采样窗口放过去，而全量那条会拦 —— 正是 doc 12 立
   `tolerance.py` 时要拦的那一类 (「允许整体缩小 14.93%」的孪生)。
2. **它一个尺键都不报** ⇒ `single_ruler`（轮级）与 `l2_ruler_reading` / `cross_round_ruler`
   （运行级）在混用两条路时只能读成「这一轮没报尺」。`RULER_UNREPORTED` 与「这一轮的尺与
   别轮不同」是两件事，前者的修法在查部署，后者的修法在查口径 —— 把它们读成同一件，#87 那条
   守卫就等于没生效。

这一片**不改判决**（换尺要带真机 A/B，挂号在下面），只做观测：如实发布这一窗真正用过的
`atol`，把同一条 AND 判据套在同一窗上的第二个读数发布成 `and_form_*`，并在逐组与聚合两层
message 里说出一致/分歧。判定式仍只有 `tolerance` 那一份 —— 这里不调形状，只多问它一次。

实跑读数 (`benchmarks/probes/probe_l2_sampling_gate.py` 臂 4, 2026-09-30 控制机): 一份常数偏移
3e-3 的候选配大幅值参考 —— 纯绝对那条 `atol=5.00e-01` 判 **PASS**, AND 那条 `atol=1.00e-04`
判 **FAIL**。同一个探针的臂 2 在参考幅值 0.1 与 0.01 两档上给的是同一个方向。所以「这条尺只会
同松或更松」不是推论, 是探针今天就能印出来的两列。

变异标定 (每条只改一处, 跑完立刻逐字节复原并断言。2026-09-30 实跑,
**行为分母 10/10 + 结构分母 1/1 全拦下**；表在 `benchmarks/mut_specs/sampling_ruler_divergence.py`):
    S1  采样那条不发布自己用过的 atol (退回本片之前)     → 4 条红
    S2  发布的 atol 用表值而不是这一窗真正用的值          → 2 条红
    S3  把缺席的 rtol 补成值 (造证据)                    → 2 条红
    S4  第二个读数整个不算                               → 17 条红
    S5  [结构] 判定式自己写、不问那个模块                 → 1 条红 (ρ=1.0 时行为不可区分)
    S6  tolerance 的 min() 翻成 max() (任务能放宽判据)    → 14 条红
    S7  聚合里点名用了哪几组时把数写成死字 0              → **2 条红 (第一版逃逸)**
    S8  分歧收集条件反过来                               → 3 条红
    S9  一致时也照样印分歧                               → 2 条红
    S10 顺手把判决换成那把紧尺 (本片明说没做的事)          → 15 条红
    S11 聚合不再发布 `absolute_only_sets`                → 3 条红

⚠️ **S7 第一版是逃逸的** (0 红)，而且它撞的东西与本文件上面那段诊断是同一族的第三种形状:
那条用例写的是 `assertIn("纯绝对", agg.message)` —— 词在哪都会印, 而**数字**才是读数。改成
`assertIn("⚠️ 1/1 组比的是采样窗口那把", …)` 之后 S7 才有牙齿。同一次还把「日志那句」与
「metrics 那两个名单」拆成两个方法, 否则 S7 与 S8 的红名单逐条相同 (标定报的粒度是方法名)。

挂号 (这一片刻意不做的事)：① 把采样那条换成同一把尺 —— 只会**收紧**，但会改真机通过率，
要 A/B；② 反作弊侧对「采样窗口」这一路该用更严的 ρ 而不是 1.0（窗口小，一个坏点就占 1/N），
那与 #84 同一片地；③ 容差表尚未在 H20 上用已知正确的核标定过 (`tolerance.py` 自己写着)。

运行: python3 -m pytest tests/unit/test_sampling_ruler_divergence.py -q
"""
from __future__ import annotations

import ast
import contextlib
import io
import sys
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from operator_agent import Verifier  # noqa: E402
from operator_agent.decide.measurement import (  # noqa: E402
    LINEAGE_RULER_KEY, RULER_REPORTED, RULER_UNREPORTED, cross_round_ruler, l2_ruler_reading,
)
from operator_agent.core.backend_caps import Cap  # noqa: E402
from operator_agent.execute.mock_gpu import ExecutionResult  # noqa: E402
from operator_agent.execute.remote_executor import RemoteExecutionResult  # noqa: E402
from operator_agent.core.schemas import (  # noqa: E402
    ConstraintSpec, Precision, SourceSpec, TargetSpec, TaskComplexity, TaskSchema,
    TaskType,
)
from tests.backend_fakes import DeclaredFakeBackend  # noqa: E402
from benchmarks.probes.probe_l2_sampling_gate import branch_of

#: 8×8、幅值刻意取 1.0 附近, 这样「整体缩放 k」的绝对误差就是 (1-k) 而相对误差也是 (1-k)
REF = np.full((8, 8), 1.0, dtype=np.float32)
CODE = "import numpy as np\n\ndef kernel(A, B):\n    return A @ B\n"


def _task(max_error=1e-2, precision=Precision.FP32):
    return TaskSchema(task_id="t-samp-ruler", task_type=TaskType.OPERATOR_GENERATION,
                      source=SourceSpec(kernel_type="matmul", complexity=TaskComplexity.LOW),
                      target=TargetSpec(hardware="mock_gpu", dsl="python"),
                      constraints=ConstraintSpec(precision=precision, min_speedup=0.0,
                                                 max_error=max_error))






















if __name__ == "__main__":
    unittest.main()
