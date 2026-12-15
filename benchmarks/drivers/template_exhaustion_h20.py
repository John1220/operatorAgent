"""§10.4/§13.5 停止出口的真机观测：穷尽 + 两条件停滞第一次 fire（H20）

I72 的边界明记：48 点空间 3 轮跑不满，§10.4「有希望的区域已穷尽」从未在真机上
fire 过；§13.5 收敛出口同理。这一跑回答三件事：

  O1  explore 相位里 stagnation 会不会先掐死循环？—— 预期**不会**：阈值到了但
      覆盖判据说 unexplored ⇒ declined 留痕继续跑（§10.4 的设计点）, 这将是它
      第一次在真机上被观测到「拒绝只因轮数停止」
  O2  全部点试完 + K 轮无改善（verdict 非 FAST, 带噪声带）⇒ 两条件停滞出口
      fire, 停机理由点名「已穷尽 (N/N)」
  O3  §13.5 天花板出口预计**不** fire（最优模板点 ~36% of 参考下界, 远低于阈值）——
      不 fire 也是读数, 如实记

做法: smem 上界压到 32 KiB 把空间缩到 **12 点**（1×1×2×3×2 —— 缩格是
`param_space()` 的真实机制, 不是旁路）; min_speedup=0.5（实测点位 0.32~0.37x
必不过 ⇒ 循环只能靠设计的出口停）; max_rounds=18（12 轮探完 + 余量）;
heartbeat_interval 调大（隔离观测变量 —— 心跳自身的真机观测另开一片；仅 harness 可放宽）。
不经 LLM（chat 被调即炸: 升级门评估点是纯判据, 若它调 LLM 那本身就是读数）。

跑法: python3 benchmarks/drivers/template_exhaustion_h20.py [--rounds 18]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from operator_agent.core._harness_controls import enable_for_harness
enable_for_harness()
os.environ.setdefault("OPERATOR_AGENT_KERNEL_DB", "off")
os.environ.setdefault("OPERATOR_AGENT_FAILURE_DB", "off")
os.environ.setdefault("OPERATOR_AGENT_LOG_KEEP", "100")

import numpy as np  # noqa: E402

from operator_agent.execute.remote_executor import RemoteExecutor  # noqa: E402
from operator_agent.core.schemas import (ConstraintSpec, Precision, SourceSpec,  # noqa: E402
                                    TaskSchema, TaskComplexity, TaskType, TargetSpec)
from benchmarks.templates.triton_matmul_template import TritonTemplateSSHExecutor  # noqa: E402

#: 32 KiB ⇒ BM=BN=64 (128 的 tile 放不下), BK 32/64 都留 ⇒ 1×1×2×3×2 = 12 点
SMEM_LIMIT = 32 * 1024


class _DesignerOnlyLLM:
    """与 template_e2e_h20 同一款桩: 只供 Designer 一次 sketch; chat 被调即炸。"""

    def __init__(self):
        self.chat_calls = 0

    def chat(self, *a, **k):
        self.chat_calls += 1
        raise AssertionError("观测跑不许调 LLM chat (Coder/Fixer/Search/升级门未被跳过)")

    def chat_json(self, *a, **k):
        return {"algorithm": "matmul",
                "tiling": {"block_m": 64, "block_n": 64, "block_k": 32},
                "memory_plan": {}, "pipeline": [], "optimization_hints": []}
from benchmarks._retired import LegacyInnerLoopRetired


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rounds", type=int, default=18)
    args = ap.parse_args()

    backend = TritonTemplateSSHExecutor(RemoteExecutor(mode="ssh"),
                                        smem_limit_bytes=SMEM_LIMIT, elem_bytes=4)
    space_size = backend.param_space().size()
    print(f"空间: {space_size} 点 (smem 上界 {SMEM_LIMIT // 1024} KiB 缩格)", flush=True)
    assert space_size == 12, f"缩格口径变了: 预期 12 点, 实得 {space_size} —— 先改断言再跑"

    llm = _DesignerOnlyLLM()
    task = TaskSchema(task_id="tmpl-exhaustion",
                      task_type=TaskType.OPERATOR_GENERATION,
                      source=SourceSpec(kernel_type="matmul",
                                        complexity=TaskComplexity.MEDIUM),
                      target=TargetSpec(hardware="nvidia_gpu", dsl="triton"),
                      constraints=ConstraintSpec(precision=Precision.FP32,
                                                 min_speedup=0.5, max_error=1e-2))
    rng = np.random.default_rng(11)
    inputs = {"A": rng.standard_normal((4096, 4096)).astype(np.float32),
              "B": rng.standard_normal((4096, 4096)).astype(np.float32)}

    # 2026-12-08：旧内层循环退役 —— 这里原来是一句 `Conductor(...)` 加
    # `conductor.execute(...)`。主循环（生成 / 多轮 / 修复 / 决赛选择）**没有**替代
    # 实现：host 路径是产品面的替代，但它不是这个驱动能直接复用的编排层。于是显式
    # 停下，而不是静默换一条路 —— 一个真机 harness 在无人察觉的情况下换了实验对象，
    # 比当场停下更坏。见 benchmarks/_retired.py。
    raise LegacyInnerLoopRetired("template_exhaustion_h20")


if __name__ == "__main__":
    sys.exit(main())
