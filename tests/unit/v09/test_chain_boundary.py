"""整条链在 CPU 上能走到哪里、为什么恰好停在那里 —— 把边界写成可复跑的用例。

链：`prepare → verify（真工具产证据）→ load_candidate → 绑定 → 框架验收 → 决策`。

CPU 上实测的结论：走到**绑定之后、整层前向之前**就停，原因是运行时不同：

* 算子级候选在 CPU 上必须是 **numpy**（`backend=mock` 与 `local` 都把 numpy 数组交给
  kernel；实测同一份 softmax，numpy 版 L2 通过、torch 版不通过）；
* 模型调用点是 **torch**（`nn.Linear` 的投影、`nn.MultiheadAttention` 的权重）。

所以 `probe_entry` 会在接缝处拒（`candidate_runtime_mismatch`），而不是让整层跑到一半
炸一个 torch 内部类型错误。**这不是缺陷**：在 H20 上算子候选与调用点都是 triton/torch，
接缝天然一致；CPU 受限的是算子级参考实现的运行时。

把它写成用例，是为了让"CPU 能验到哪一步"是可复跑的结论，而不是一句口头说明。
"""
import json

import pytest

from benchmarks.drivers.adapters.softmax_head import SoftmaxHead
from benchmarks.drivers.framework import v09_from_run as from_run
from benchmarks.drivers.v09_model_forward import run_acceptance
from operator_agent.app import hitl_tools as ht

#: CPU 上能通过 L2 的那一份（numpy）。同一算法的 torch 版本在 mock/local 上 L2 不通过。
NUMPY_SOFTMAX = ("import numpy as np\n"
                 "def kernel(X):\n"
                 "    e = np.exp(X - X.max(axis=-1, keepdims=True))\n"
                 "    return e / e.sum(axis=-1, keepdims=True)\n")

DECL = dict(operator='softmax', precision='fp32', request='softmax fp32',
            shapes=[[8, 5]], min_speedup=0.1)


def _evidence(tmp_path):
    """用**真工具**产出一份证据（不是手搭的目录）。"""
    run = tmp_path / 'run'
    ht.prepare(dict(DECL), run, host_budget=dict(max_verifications=3, wall_clock_s=120))
    ht.verify(run, NUMPY_SOFTMAX, backend='mock', stop_after='L2')
    return run


def _manifest(tmp_path):
    path = tmp_path / 'inputs.json'
    path.write_text(json.dumps(dict(
        model=dict(device='cpu', embed_dim=8, classes=5, seed=3),
        batches=[dict(x=[[0.25] * 8, [-0.4] * 8])])), encoding='utf-8')
    return path


def test_the_chain_reaches_the_bound_candidate_on_cpu(tmp_path):
    run = _evidence(tmp_path)
    source = from_run.load_candidate(run, 1)
    assert source.levels['L2'] is True
    assert 'def kernel' in source.source
    # 绑定这一步在 CPU 上是成立的：源码能被解析、形参名对得上单张量槽集。
    entry = from_run.bind_candidate(source.source, slots=('x',))
    assert callable(entry)


def test_the_chain_stops_at_the_runtime_seam_and_says_so(tmp_path):
    """CPU 的算子级参考是 numpy，调用点是 torch —— 接缝处拒绝，而不是跑到一半炸。"""
    run = _evidence(tmp_path)
    source = from_run.load_candidate(run, 1)
    factory = from_run.factory_from_source(source, adapter_factory=SoftmaxHead)
    with pytest.raises(from_run.CandidateLoadError) as caught:
        factory('candidate', json.loads(_manifest(tmp_path).read_text()))
    assert caught.value.code == 'candidate_runtime_mismatch'
    assert '运行时' in caught.value.detail


def test_the_adapter_half_is_independently_proven(tmp_path):
    """接缝另一侧的整段已经验过：把候选换成 torch 实现，整条验收照常跑完。

    两段合起来的缺口只有「同一份源码同时满足两侧运行时」，那是 CPU 的限制，
    不是框架的缺口 —— H20 上两侧都是 triton。
    """
    import torch.nn.functional as F

    def factory(implementation, manifest):
        return SoftmaxHead(implementation, manifest,
                           candidate=(lambda x: F.softmax(x, dim=-1))
                           if implementation == 'candidate' else None)

    result = run_acceptance(factory, _manifest(tmp_path), implementation='candidate',
                            warmup=1, repeat=2, check_fallback=True)
    assert result['ok'] is True
    assert result['call_site']['reached'] is True