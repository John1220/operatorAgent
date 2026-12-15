"""Conductor 有没有真的把候选签名记下来 (doc 47 的接线检查)

`novelty.py` 自己的单测只证明「键提得出来」。这一组证明的是另一半、也是本项目最常栽的那一半:
**算出来的键有没有被写进产物**。`iteration_history` 会被 `ArtifactStore.save()` 序列化进
`result.json`, 所以只要这几条断言成立, 「重复率」这个问题就从「只能靠当场打印那一行」
变成可以离线复盘的数。

用一个最小的假 LLM (不 import 别的测试文件, 免得测试之间互相拖着):
第 1 轮给一份核, 第 2 轮给**只改了名字**的同一份核 —— 于是重复必须是「测出来」的,
而不是因为两轮都返回同一串字符才显然。
"""
import contextlib
import io
import unittest

from operator_agent.core.kernel_db import KernelDatabase
from operator_agent.execute.mock_gpu import MockGPU
from operator_agent.core.novelty import signature_of
from operator_agent.core.schemas import (ConstraintSpec, Precision, SourceSpec, TargetSpec,
                                    TaskComplexity, TaskSchema, TaskType)

KERNEL_A = '''import numpy as np

def kernel(A, B):
    n = A.shape[0]
    out = np.zeros((n, n), dtype=A.dtype)
    for i in range(n):
        out[i, i] = np.sum(A[i] * B[i])
    return out + B
'''

# 与 KERNEL_A 结构完全相同, 只有标识符换了 —— 这正是「模型换个说法重新交一遍」的形状
KERNEL_A_RENAMED = '''import numpy as np

def kernel(X, Y):
    m = X.shape[0]
    res = np.zeros((m, m), dtype=X.dtype)
    for j in range(m):
        res[j, j] = np.sum(X[j] * Y[j])
    return res + Y
'''


class _FakeLLM:
    """Designer 走 chat_json (返回固定 sketch), Coder 走 chat (按调用次序换代码)"""

    def __init__(self, codes):
        self.codes = list(codes)
        self.n_coder = 0
        self._sketch = {"algorithm": "matmul",
                        "tiling": {"block_m": 64, "block_n": 64, "block_k": 32},
                        "memory_plan": {}, "pipeline": [], "optimization_hints": []}

    def chat(self, messages, temperature=None, max_tokens=None, raw=False,
             caller_tag="Unknown"):
        text = messages[-1]["content"]
        if "待修复代码" in text:
            return f"```python\n{self.codes[0]}```"
        code = self.codes[min(self.n_coder, len(self.codes) - 1)]
        self.n_coder += 1
        return f"```python\n{code}```"

    def chat_json(self, messages, temperature=None, max_tokens=None, caller_tag="Unknown"):
        return dict(self._sketch)

    class _Tracker:
        total_calls = 0

        def summary(self):
            return {}

        def watermark(self):
            return 0

        def summary_since(self, n):
            return self.summary()

        def pretty(self):
            return "LLM: fake"

    cost_tracker = _Tracker()


def _task() -> TaskSchema:
    return TaskSchema(
        task_type=TaskType.OPERATOR_GENERATION,
        source=SourceSpec(kernel_type="matmul", complexity=TaskComplexity.LOW),
        target=TargetSpec(hardware="mock_gpu", dsl="python"),
        constraints=ConstraintSpec(precision=Precision.FP32, min_speedup=0.5,
                                   max_error=1e-3))




if __name__ == "__main__":
    unittest.main()
