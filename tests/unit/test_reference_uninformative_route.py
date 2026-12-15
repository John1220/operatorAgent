"""「本级判不出」从归因接到判决 (#94 第 2 片)

外部一手 (arXiv:2609.33074v1, 行 143-148, KernelZero 的 Numerical Stability 那一段):
一个自己会产 NaN/Inf 的实现**根本不进池子**, 于是它的失败不会被算成候选的失败。第 1 片把
这件事落成了 L2 的**归因** —— 采样窗口与全量比对都显式算「比得上几个元素」, 一个都没有时
那句 message 写「本级判不出, 这不是候选错; 该查 reference_source / 内建参考」。

第 1 片之后归因是对的, 判决一侧原样不变, 于是那句话在下游被当成一条候选失败处理了三件事:
  ① Fixer 拿到的是 `_L2_RETREAT` —— 「correctness 优先于性能, 撤销可疑的激进改动, 回到最
     保守的正确写法」。这一轮没有不一致可修, 照它改就是把唯一一份还没被否证过的实现换掉。
  ② 归因前言 `_ATTRIBUTION` 断言「下面每一条都是…实测到的现象」, 而这一轮的现象是**没有
     发生任何一次判定**; 处方兜底那句 («只依据上面的执行侧原话定位根因») 更直接 —— 它要求
     模型在自己代码里找一个并不存在的根因。
  ③ 两条写库路径 (`_record_failure` 的兜底与循环内的 Reflexion) 把这份指向错误对象的教训
     沉淀下来, 而同任务的后续轮次会把它当「同类错误的修复经验」检索回 prompt。

那三件事各有一个读者, 所以本文件的用例也分四层: 分类器认得出 (词表与门文案是两份字面量)
→ 取向分得到 (分流条件) → 错误段不再给处方 → 语料不写 + 挡掉的量看得见。另有两条结构守卫
钉住「两个写库点问的是同一个分类器」与「反思那次调用真在那道守卫后面」。

变异标定 (每条只改一处, 跑完立刻逐字节复原并断言 sha256 一致。2026-09-30 实跑,
**行为分母 12/12 + 结构分母 2/2 全拦下, 0 逃逸**):
    M1  词表里那条 marker 删掉                    → 8 条红
    M2  门改措辞 (词表与文案脱钩)                  → 11 条红
    M3  分流条件恒假                              → 2 条红
    M4  分流条件恒真 (一切失败都算判不出)           → 16 条红
    M5  第四路整条不存在                           → 2 条红
    M6  hold 轮仍然印归因前言                      → 2 条红
    M7  hold 轮仍然好处方                          → 1 条红
    M8  无 hold 的轮次也印 hold 注解               → 1 条红
    M9  `_record_failure` 那道门恒假               → 2 条红
    M10 循环里那次 Reflexion 不再被挡              → 2 条红
    M11 结尾那行账把轮数写死成 0                   → 1 条红
    M12 排除集合退回只挡 infra                     → 1 条红
    M13 [结构] 只改桶名的值 (改名)                  → 1 条红
    M14 [结构] 写库侧换成自己正则看文案             → 1 条红

⚠️ 这张表**第一版有两条假绿, 都是同一个形状** (CHECKLOG I32 的第 3、4 次):
  · `assertIn("参考侧判不出", log)` 是永真断言 —— 结尾那行账**每次都印**这四个字, 印的还是
    「0 轮」。第一次跑反向对照 (`assertNotIn` 那半) 就红了, 才看见它俩其实在抢同一个串。
    修法是把断言打在**紧邻的轮数**上 (`参考侧判不出 1 轮` / `0 轮`), M11 因此才有牙齿。
  · M6/M7 与 M12/M13 各自的红名单**逐条相同** —— 标定报的是用例名, 两条断言挤在同一个方法
    里时看不出是谁杀的。拆成两个方法之后 M6 变 2 条红、M7 仍是 1 条, 归属才分得开。

跑: python3 -B -m benchmarks.calibration.mutation_calibrate --spec benchmarks/mut_specs/reference_uninformative_route.py

⚠️ 两件不在这一片的事写在 doc 58 §4.2, 这里不假装做全了:
  · 控制流仍然照常调 Fixer —— 「省掉这一轮的 LLM 调用」要带 A/B 才能改, 另片;
  · 远程那一路 (`remote_scripts/run_kernel.py`) 还没有第 1 片那个掩码, 所以它今天产不出
    「本级判不出」这句话, 这条分流在远程路径上是**空转的** (不是失效, 是无输入)。

运行: python3 -m pytest tests/unit/test_reference_uninformative_route.py -q
"""
from __future__ import annotations

import ast
import contextlib
import io
import os
import sys
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from operator_agent.core.kernel_db import (  # noqa: E402
    FAILURE_CLASS_INTERFACE, FAILURE_CLASS_REFERENCE, FailureDatabase, FailureRecord,
    KernelDatabase, failure_class_of, failure_signature, is_promotable_failure,
)
from operator_agent.execute.mock_gpu import MockGPU  # noqa: E402
from operator_agent.core.schemas import (  # noqa: E402
    ConstraintSpec, Precision, SourceSpec, TargetSpec, TaskComplexity, TaskSchema,
    TaskType, VerificationLevel, VerificationResult,
)
from operator_agent.decide.verifier import Verifier  # noqa: E402

L1 = VerificationLevel.L1_COMPILE
L2 = VerificationLevel.L2_FUNCTION
L3 = VerificationLevel.L3_PERFORMANCE

#: 一条**真的**超容差失败: 反向对照用它, 用来证明那些「不许出现」不是永真断言
_NUM_MESSAGE = ("功能验证失败: 60/240 个可比元素同时超 atol=1.0e-04 与 rtol=1.0e-04, "
                "最大误差=3.1e-02")

BROKEN = "import numpy as np\n\ndef kernel(A, B:\n    return A @ B\n"
FIXED = "import numpy as np\n\ndef kernel(A, B):\n    return A @ B\n"




def _res(level, msg):
    return VerificationResult(level=level, passed=False, message=msg, error_log=msg)


def _task(min_speedup=0.0):
    return TaskSchema(task_id="t-ref-hold", task_type=TaskType.OPERATOR_GENERATION,
                      source=SourceSpec(kernel_type="matmul", complexity=TaskComplexity.LOW),
                      target=TargetSpec(hardware="mock_gpu", dsl="python"),
                      constraints=ConstraintSpec(precision=Precision.FP32,
                                                 min_speedup=min_speedup, max_error=1e-4))


class _LLM:
    def __init__(self):
        self.prompts: list[str] = []

    def chat(self, messages, **kw):
        self.prompts.append(messages[-1]["content"])
        return f"```python\n{FIXED}```"

    def chat_json(self, messages, **kw):
        self.prompts.append(messages[-1]["content"])
        return {}
















class _ScriptedVerifier:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def verify(self, **kwargs):
        r = self._responses[min(self.calls, len(self._responses) - 1)]
        self.calls += 1
        return r




if __name__ == "__main__":
    unittest.main()
