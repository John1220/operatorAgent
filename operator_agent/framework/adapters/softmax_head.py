"""第二个调用点：分类头里的 softmax（`logits → probs → 加权输出`）。

存在的理由不是"再多一个算子"，而是**检验可复用性**：如果调度、验证、回执、回退与
采用决定都只在注意力上成立，那它们就不是框架，只是那一个算子的脚本。这个适配器和
`sdpa_mha.py` 实现同一份契约（`kernel` / `forward` / `synchronize` / `compare` /
`set_implementation` / `call_counts` / `identity` / `kernel_quality`），
驱动、判据、回执格式、决策链一行都不改。

调用点是真的：`forward` 走完整个头（线性投影 → softmax → 输出投影），`kernel` 只走
softmax 那一步，所以单核与整层分别计时。两侧共用同一份 logits，只在 softmax 分叉：

    reference → `F.softmax(x, dim=-1)`
    candidate → 注入的候选入口 `candidate(x) -> Tensor`

`CANDIDATE_SLOTS` 声明候选入口该收哪些语义槽。注意力是 `q/k/v/causal`，这里是单张量
`x` —— 绑定层按这份声明去校验形参名，不靠位置猜。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .compare import compare_arrays


class SoftmaxHead:
    #: 候选入口的语义槽：softmax 只吃一张张量。
    CANDIDATE_SLOTS = ("x",)

    def __init__(self, implementation, manifest, candidate=None):
        if implementation not in ("reference", "candidate"):
            raise ValueError("implementation must be reference or candidate")
        spec = manifest["model"]
        self.implementation = implementation
        self.atol = float(manifest.get("atol", 1e-2))
        self.rtol = float(manifest.get("rtol", 1e-2))
        self.device = torch.device(spec.get("device", "cuda"))
        self.dtype = getattr(torch, spec.get("dtype", "float32"))
        self.embed = int(spec["embed_dim"])
        self.classes = int(spec["classes"])
        self._candidate_override = candidate
        #: **整层前向**里两侧 softmax 的命中次数；`kernel()` 不计。
        self._calls = {"candidate": 0, "reference": 0}
        self._logits_cache = {}
        torch.manual_seed(int(spec.get("seed", 0)))
        self.proj = nn.Linear(self.embed, self.classes, device=self.device,
                              dtype=self.dtype).eval()
        self.value = nn.Parameter(
            torch.randn(self.classes, self.embed, device=self.device,
                        dtype=self.dtype) * 0.1)

    def _project(self, batch):
        """投影本身 —— **每次调用都真的算**。

        2026-12-07 修：`forward` 之前复用 `_logits` 的缓存，而缓存是单核阶段填的，
        于是「整层前向」那 6~14 次计时里输入投影一次都没跑（实测：一次成对测量里
        forward 调了 14 次、投影只执行 2 次）。两臂都少算同一项，比值还能看，但
        `forward_p50` 这个名字就是错的 —— 它不是整层。
        """
        x = torch.as_tensor(batch["x"], device=self.device, dtype=self.dtype)
        return self.proj(x)

    def _logits(self, batch):
        """**单核计时专用**：投影只算一次，之后复用，于是软测只量到 softmax。"""
        key = id(batch)
        cached = self._logits_cache.get(key)
        if cached is not None:
            return cached
        x = torch.as_tensor(batch["x"], device=self.device, dtype=self.dtype)
        # **保留输入的秩**：算子级契约验的是二维 (rows, classes) 的 softmax，
        # 调用点若擅自加一维 (1, rows, classes)，候选拿到的就不是被验过的那份形状。
        # 形状保真是「同一组输入」的一部分，不该由适配器顺手改掉。
        logits = self.proj(x)
        self._logits_cache[key] = logits
        return logits

    def _candidate_entry(self):
        if self._candidate_override is None:
            raise RuntimeError(
                "candidate implementation needs an injected softmax entry "
                "(仓库里没有 softmax 的历史候选核可作缺省)")
        return self._candidate_override

    def _softmax(self, logits):
        """候选与参考**唯一**的分叉点。"""
        if self.implementation == "candidate":
            self._calls["candidate"] += 1
            return self._candidate_entry()(logits)
        self._calls["reference"] += 1
        return F.softmax(logits, dim=-1)

    def kernel(self, batch):
        """只走 softmax。不计入 call_counts —— 它测的是核，不是调用点。"""
        return self._softmax(self._logits(batch))

    def forward(self, batch):
        """整层：投影 → softmax（在此分叉）→ 输出投影。**不改变输入的秩**。

        投影走 `_project`（每次真算），不走 `_logits` 的缓存。
        """
        probs = self._softmax(self._project(batch))
        return probs @ self.value

    def call_counts(self):
        return dict(self._calls)

    def compare(self, expected, actual):
        return compare_arrays(expected, actual, atol=self.atol, rtol=self.rtol)

    def kernel_quality(self, batch):
        logits = self._logits(batch)
        expected = F.softmax(logits, dim=-1)
        return self.compare(expected, self._candidate_entry()(logits))

    def set_implementation(self, name):
        if name not in ("reference", "candidate"):
            raise ValueError("implementation must be reference or candidate")
        self.implementation = name

    def synchronize(self):
        # **带上自己的设备**：`torch.cuda.synchronize()` 不带参数同步的是**进程当前**设备，
        # 与这个适配器跑在哪张卡上是两件事。多卡可见时（适配器声明 cuda:1、进程 current 是 0）
        # 不带参数就等于在同步另一张卡 —— 计时会读到没跑完的工作。
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def identity(self):
        return {"torch": torch.__version__, "device": str(self.device),
                "dtype": str(self.dtype), "embed_dim": self.embed,
                "classes": self.classes, "implementation": self.implementation,
                "call_counts": dict(self._calls),
                "call_site": ("torch.nn.Linear head + softmax; attention entry = %s" % (
                    "injected candidate" if self.implementation == "candidate"
                    else "torch.nn.functional.softmax")),
                "candidate_kernel": ("injected candidate" if self.implementation == "candidate"
                                     else "torch.nn.functional.softmax")}

    def close(self):
        self.proj = None


def make(implementation, manifest, candidate=None):
    return SoftmaxHead(implementation, manifest, candidate=candidate)