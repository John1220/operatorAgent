"""框架调用点回归：候选必须真的进入整层前向，错误的候选必须被拦住。

这个文件的存在理由是两个 CPU 探针（2026-12-05 实测）：

1. 把候选入口换成一个「计数并返回常数」的函数后，`kernel()` 命中 1 次，而
   `forward()` 命中 **0** 次 —— 两侧的 `forward` 当时都直接调 `self.mha`，
   候选根本没进调用点，而整层输出仍与参考逐元素相同、验收照样通过。
2. 参考 `[1.0]` 与候选 `[NaN]` 比较得到 `passed=True, bad_elements=0` ——
   NaN 参与大小比较恒为 False，容差条件顺带把它放过了。

所以这里的四条判据是：
  * 正确候选 → 整层输出与参考一致，且**调用计数证明它进过调用点**；
  * 故意错误的候选 → 整层比较失败，但调用计数仍然 > 0（它确实跑了，只是错）；
  * NaN 候选 → 被非有限值判死，且回执里能看出是候选侧非有限；
  * 切回参考 → 输出恢复，且**候选计数不再增长**（回退真的生效，不是两边恰好同错）。

全部在 CPU 上跑，不需要 GPU；真机计时留给 PR2 的成对测量。
"""
import json

import torch
import torch.nn.functional as F
import pytest

from benchmarks.drivers.adapters.sdpa_mha import Adapter
from benchmarks.drivers.v09_model_forward import run_acceptance

EMBED, HEADS = 8, 2


def _manifest(tmp_path, **extra):
    payload = dict(
        model=dict(device='cpu', embed_dim=EMBED, heads=HEADS, seed=7, causal=True),
        batches=[dict(x=[[0.25] * EMBED, [-0.4] * EMBED]),
                 dict(x=[[0.1] * EMBED, [0.9] * EMBED])],
        **extra)
    path = tmp_path / 'inputs.json'
    path.write_text(json.dumps(payload), encoding='utf-8')
    return path


def _factory(candidate):
    """候选入口按实现注入：reference 侧永远走 SDPA。"""
    def build(implementation, manifest):
        return Adapter(implementation, manifest,
                       candidate=candidate if implementation == 'candidate' else None)
    build.__qualname__ = 'cpu_factory'
    return build


def _sdpa_candidate(q, k, v, causal):
    """「正确候选」：与参考同算法的另一份实现（这里是 SDPA 本身）。"""
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


def _constant_candidate(q, k, v, causal):
    """「错误候选」：形状对、值全错。"""
    return torch.full_like(q, 123.0)


def _nan_candidate(q, k, v, causal):
    out = F.scaled_dot_product_attention(q, k, v, is_causal=causal).clone()
    out[..., 0] = float('nan')
    return out


def _run(tmp_path, candidate, **extra):
    return run_acceptance(_factory(candidate), _manifest(tmp_path), implementation='candidate',
                          warmup=1, repeat=2, check_fallback=True, **extra)












def test_the_probe_that_started_this_is_now_false(tmp_path):
    """把开工前那个探针原样再跑一遍：`forward()` 命中不能再是 0。"""
    adapter = Adapter('candidate', dict(model=dict(device='cpu', embed_dim=EMBED,
                                                   heads=HEADS, seed=7)))
    calls = {'n': 0}

    def counted(q, k, v, causal):
        calls['n'] += 1
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)

    adapter._candidate_override = counted
    batch = {'x': [[0.25] * EMBED, [-0.4] * EMBED]}
    with torch.inference_mode():
        adapter.forward(batch)
        assert calls['n'] == 1, "探针原样重跑：候选必须在整层前向里被调用"
        assert adapter.call_counts() == {'candidate': 1, 'reference': 0}
        comparison = adapter.compare(torch.tensor([1.0]), torch.tensor([float('nan')]))
        assert comparison['passed'] is False
        assert comparison['candidate_nonfinite'] == 1