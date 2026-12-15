"""候选核的适用边界：同一 Q/K/V 上比 SDPA 与 triton 核，按 N 扫描。

这不是验收量具，是**找边界**的探针：验收要的是"接入点是否回退"，边界探针回答"在哪些
形状上还有机会"。两者的计时口径一致（只计注意力本体、fp16、同 device、同 seed）。
"""
from __future__ import annotations

import json
import statistics
import sys
import time

import torch
import torch.nn.functional as F

from benchmarks.repro.attention_causal_20261109 import historical_fix


def _pair_time(a, b, *, warmup=5, repeat=30):
    """交错测两条路，各取各自样本的中位数。

    为什么必须交错：这台机器是共享的，同一条路连续跑 30 次会和别人的负载同步移动 ——
    同一形状两侧都读到 2.4ms、换个形状又差 8 倍，那是别人的任务，不是核。
    """
    for _ in range(warmup):
        a(); b()
    torch.cuda.synchronize()
    sa, sb = [], []
    for _ in range(repeat):
        start = time.perf_counter(); a(); torch.cuda.synchronize(); sa.append((time.perf_counter() - start) * 1000)
        start = time.perf_counter(); b(); torch.cuda.synchronize(); sb.append((time.perf_counter() - start) * 1000)
    return statistics.median(sa), statistics.median(sb)


def _time(fn, *, warmup=5, repeat=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    heads, dim = 8, 64
    shapes = [int(v) for v in (argv or ["128", "512", "1024", "2048"])]
    rows = []
    for n in shapes:
        torch.manual_seed(7)
        q = torch.randn(1, heads, n, dim, device="cuda", dtype=torch.float16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        sdpa, cand = _pair_time(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True),
                                lambda: historical_fix.kernel(k, q, v, True))
        expected = F.scaled_dot_product_attention(q, k, v, is_causal=True).float()
        actual = historical_fix.kernel(k, q, v, True).float()
        diff = (actual - expected).abs()
        bad = (diff > 1e-2) & (diff / (expected.abs() + 1e-12) > 1e-2)
        rows.append({"N": n, "sdpa_ms": round(sdpa, 3), "candidate_ms": round(cand, 3),
                     "ratio": round(cand / sdpa, 2) if sdpa else None,
                     "max_abs_error": float(diff.max()), "bad_elements": int(bad.sum())})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
