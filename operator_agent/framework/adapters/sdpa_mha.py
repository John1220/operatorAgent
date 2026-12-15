"""真实框架调用点：`torch.nn.MultiheadAttention` 的注意力路径（PyTorch 原生 SDPA）。

这是 v0.9 的业务接入适配器（不是合成用例）：`forward` 走完整的 `MultiheadAttention`
模块（含投影、reshape、softmax、输出投影），`kernel` 只走其中的
`F.scaled_dot_product_attention` —— 两者分开计时，端到端开销因此不被 kernel 数掩盖。

`implementation` 记录这一侧用的是哪个实现。**两侧走同一条整层前向**（同一份权重、
同一份投影、同一个掩码、同一个输出投影），只在 attention 那一步分叉：

    reference → `F.scaled_dot_product_attention`
    candidate → 注入的候选入口（缺省是仓库内那份已验证的 triton 核）

这样「整层输出不同」只可能由候选核引起，而不是由拆解方式不同引起。`call_counts()`
分别记录两侧在**整层前向**里的命中次数 —— 「候选配了却一次没被调用」由此变成一个
可判失败的事实，而不是一个看不见的假设。

候选入口可注入（构造参数 `candidate`）：签名 `candidate(q, k, v, causal) -> Tensor`。
注入口是给 CPU 回归用的（故意错误的核、返回 NaN 的核），也是给新算子接第二个调用点用的。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .compare import compare_arrays


class Adapter:
    #: 候选入口的语义槽：多头注意力要 Q/K/V 与 causal。
    CANDIDATE_SLOTS = ("q", "k", "v", "causal")

    def __init__(self, implementation, manifest, candidate=None):
        if implementation not in ("reference", "candidate"):
            raise ValueError("implementation must be reference or candidate")
        spec = manifest["model"]
        #: 注入的候选 attention 入口 `(q, k, v, causal) -> Tensor`。None = 用仓库内那份。
        self._candidate_override = candidate
        #: **整层前向**里两侧 attention 的命中次数。kernel() 不计 —— 它本来就是单核路径，
        #: 算进来会让「候选没进调用点」这个缺陷重新变得看不见。
        self._calls = {"candidate": 0, "reference": 0}
        self.implementation = implementation
        self.atol = float(manifest.get("atol", 1e-2))
        self.rtol = float(manifest.get("rtol", 1e-2))
        self.device = torch.device(spec.get("device", "cuda"))
        self.dtype = getattr(torch, spec.get("dtype", "float32"))
        self.heads = int(spec["heads"])
        self.causal = bool(spec.get("causal", True))
        self._flash = None
        self._qkv_cache = {}
        self.embed = int(spec["embed_dim"])
        torch.manual_seed(int(spec.get("seed", 0)))
        self.mha = nn.MultiheadAttention(self.embed, self.heads, batch_first=True,
                                         device=self.device, dtype=self.dtype).eval()
        self._fallback = implementation == "reference"

    def _project_qkv(self, batch):
        """Q/K/V 投影（含 bias）—— **每次调用都真的算**，整层计时必须包含它。

        2026-12-07 修：`forward` 之前复用 `_qkv` 的缓存，缓存是单核阶段填的，于是整层
        前向那几次计时里输入投影一次都没跑。与 softmax 适配器同一个缺陷。
        """
        x = torch.as_tensor(batch["x"], device=self.device, dtype=self.dtype).unsqueeze(0)
        weight = self.mha.in_proj_weight
        bias = self.mha.in_proj_bias
        chunks = []
        for index, slice_ in enumerate((slice(0, self.embed),
                                        slice(self.embed, 2 * self.embed),
                                        slice(2 * self.embed, None))):
            part = x @ weight[slice_].t()
            if bias is not None:
                part = part + bias[slice_]
            chunks.append(part.view(1, x.shape[1], self.heads, -1).transpose(1, 2))
        q, k, v = chunks
        return q, k, v

    def _qkv(self, batch):
        """**单核计时专用**：投影只算一次，之后复用，于是软测只量到 attention。"""
        key = id(batch)
        cached = self._qkv_cache.get(key)
        if cached is not None:
            return cached
        self._qkv_cache[key] = self._project_qkv(batch)
        return self._qkv_cache[key]

    def _candidate_entry(self):
        """候选 attention 入口。注入优先；否则用仓库内那份已验证的 triton 核。

        注意参数顺序：`historical_fix.kernel(K, Q, V, causal)`，所以这里按它的形参名对位。
        """
        if self._candidate_override is not None:
            return self._candidate_override
        if self._flash is None:
            from benchmarks.repro.attention_causal_20261109 import historical_fix
            self._flash = historical_fix
        return lambda q, k, v, causal: self._flash.kernel(k, q, v, causal)

    def _attention(self, q, k, v):
        """候选与参考**唯一**的分叉点。返回 `(B, H, S, D)`。"""
        if self.implementation == "candidate":
            self._calls["candidate"] += 1
            return self._candidate_entry()(q, k, v, self.causal)
        self._calls["reference"] += 1
        # `is_causal` 与 MHA 的 `attn_mask=triu(...,1)` 是同一个语义（上三角屏蔽）。
        # ⚠️ 别把 MHA 的布尔掩码直接传给 SDPA：那边 True 表示**保留**，语义正好相反。
        return F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)

    def kernel(self, batch):
        """只走注意力。**不计入 call_counts** —— 它测的是核本身，不是调用点。"""
        q, k, v = self._qkv(batch)
        return self._attention(q, k, v)

    def forward(self, batch):
        """整层：投影 → attention（候选/参考在此分叉）→ 输出投影。

        投影走 `_project_qkv`（每次真算），不走 `_qkv` 的缓存。
        """
        q, k, v = self._project_qkv(batch)
        attended = self._attention(q, k, v)
        out = attended.transpose(1, 2).reshape(1, q.shape[2], self.embed)
        return self.mha.out_proj(out).squeeze(0)

    def call_counts(self):
        """整层前向里两侧各被调用了几次。候选配了却为 0 ⇒ 候选没进调用点。"""
        return dict(self._calls)

    def synchronize(self):
        # **带上自己的设备**：`torch.cuda.synchronize()` 不带参数同步的是**进程当前**设备，
        # 与这个适配器跑在哪张卡上是两件事。多卡可见时（适配器声明 cuda:1、进程 current 是 0）
        # 不带参数就等于在同步另一张卡 —— 计时会读到没跑完的工作。
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def compare(self, expected, actual):
        """整层比对。判据在 `adapters/compare.py`（两个调用点共用一份）。

        此前这里只做 `(diff > atol) & (rel > rtol)`：NaN 参与任何比较都是 False，
        于是「参考有限、候选 NaN」被判成 `passed=True, bad_elements=0`。
        """
        return compare_arrays(expected, actual, atol=self.atol, rtol=self.rtol)

    def kernel_quality(self, batch):
        """候选核与 SDPA 在同一 Q/K/V 上的比对 —— forward 比对抓不到核的错。

        走**同一个**候选入口（注入优先），否则注入了错误候选的调用点会在这里拿仓库内
        那份真核来做质量判定，红绿都不说明问题。
        """
        q, k, v = self._qkv(batch)
        expected = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        actual = self._candidate_entry()(q, k, v, self.causal)
        return self.compare(expected, actual)

    def set_implementation(self, name):
        if name not in ("reference", "candidate"):
            raise ValueError("implementation must be reference or candidate")
        self.implementation = name
        self._fallback = name == "reference"

    def identity(self):
        return {"torch": torch.__version__, "device": str(self.device),
                "call_counts": dict(self._calls),
                "dtype": str(self.dtype), "heads": self.heads, "embed_dim": self.embed,
                "implementation": self.implementation,
                # 整层现在走「MHA 权重 + 拆解前向 + 可替换 attention」：调用点仍是
                # `nn.MultiheadAttention` 的权重与输出投影，但 attention 那一步是可换的。
                "call_site": ("torch.nn.MultiheadAttention weights, decomposed forward; "
                              "attention entry = %s" % (
                                  "injected candidate" if self.implementation == "candidate"
                                  else "F.scaled_dot_product_attention")),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "candidate_kernel": ("benchmarks.repro.attention_causal_20261109.historical_fix"
                                     if self.implementation == "candidate"
                                     else "torch.nn.functional.scaled_dot_product_attention"),
                "causal": self.causal}

    def close(self):
        self.mha = None


def make(implementation, manifest, candidate=None):
    """驱动入口。`candidate` 由 `v09_from_run` 从证据里绑好后传进来。"""
    return Adapter(implementation, manifest, candidate=candidate)
