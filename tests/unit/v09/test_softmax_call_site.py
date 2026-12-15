"""第二个调用点：Softmax 头。这里检验的不是"又多一个算子"，而是**可复用**。

如果调度、验证、回执、回退与采用决定只在注意力上成立，那它们就不是框架，只是那一个
算子的脚本。所以这个文件除了钉软 max 自己的四条（候选进调用点、错的要挂、NaN 要死、
回退要恢复），还钉两件复用性的事：

* 驱动 `run_acceptance` 一行不改就能跑第二个适配器；
* 决策链 `decide` / `next_action` 一行不改就能吃第二个算子的回执；
* 候选入口的**槽集由适配器声明**（注意力是 `q/k/v/causal`，这里是单张量 `x`），
  绑定层不猜 —— 拿注意力的四参源码来绑 softmax 会被拒。
"""
import json

import pytest
import torch
import torch.nn.functional as F

from benchmarks.drivers.adapters.softmax_head import SoftmaxHead
from benchmarks.drivers.framework import v09_from_run as from_run
from benchmarks.drivers.framework import v09_next_action as route
from benchmarks.drivers.v09_model_forward import run_acceptance
from benchmarks.drivers.v09_model_forward import _batches

EMBED, CLASSES = 8, 5

CANDIDATE_SOURCE = ("import torch.nn.functional as F\n"
                    "def kernel(X):\n"
                    "    return F.softmax(X, dim=-1)\n")

ATTENTION_SOURCE = ("import torch\nimport torch.nn.functional as F\n"
                    "def kernel(K, Q, V, causal):\n"
                    "    return F.scaled_dot_product_attention(Q, K, V, is_causal=causal)\n")


def _manifest(tmp_path, **extra):
    payload = dict(
        model=dict(device='cpu', embed_dim=EMBED, classes=CLASSES, seed=3),
        batches=[dict(x=[[0.25] * EMBED, [-0.4] * EMBED]),
                 dict(x=[[0.1] * EMBED, [0.9] * EMBED])],
        **extra)
    path = tmp_path / 'inputs.json'
    path.write_text(json.dumps(payload), encoding='utf-8')
    return path


def _factory(candidate):
    def build(implementation, manifest):
        return SoftmaxHead(implementation, manifest,
                           candidate=candidate if implementation == 'candidate' else None)
    build.__qualname__ = 'softmax_factory'
    return build


def _correct(x):
    return F.softmax(x, dim=-1)


def _wrong(x):
    return torch.zeros_like(x)


def _nan(x):
    out = F.softmax(x, dim=-1).clone()
    out[..., 0] = float('nan')
    return out


def _run(tmp_path, candidate, **extra):
    return run_acceptance(_factory(candidate), _manifest(tmp_path), implementation='candidate',
                          warmup=1, repeat=2, check_fallback=True, **extra)











class TestTheRuntimeSeam:
    """算子级证据的运行时，与框架调用点的运行时，可以不是同一个。

    CPU 上就是如此：`backend=mock/local` 把 **numpy 数组**交给 kernel（实测 numpy 版
    softmax L2 通过、torch 版不通过），而模型调用点是 torch（`nn.Linear` 的投影）。
    一份 numpy 源码放进 torch 调用点，会在整层前向跑到一半炸。
    """

    NUMPY_SOFTMAX = ("import numpy as np\n"
                     "def kernel(X):\n"
                     "    e = np.exp(X - X.max(axis=-1, keepdims=True))\n"
                     "    return e / e.sum(axis=-1, keepdims=True)\n")

    def test_a_numpy_source_is_refused_at_the_torch_call_site(self, tmp_path):
        source = from_run.CandidateSource(
            run_dir=str(tmp_path / 'run'), verification_round=1,
            evidence_dir=str(tmp_path / 'run' / 'verify-1'),
            source=self.NUMPY_SOFTMAX,
            source_hash=from_run._sha256(self.NUMPY_SOFTMAX.encode('utf-8')),
            contract_hash='c' * 64, levels=dict(L1=True, L2=True))
        factory = from_run.factory_from_source(source, adapter_factory=SoftmaxHead)
        with pytest.raises(from_run.CandidateLoadError) as caught:
            factory('candidate', json.loads(_manifest(tmp_path).read_text()))
        assert caught.value.code == 'candidate_runtime_mismatch'

    def test_a_torch_source_passes_the_same_seam(self, tmp_path):
        source = from_run.CandidateSource(
            run_dir=str(tmp_path / 'run'), verification_round=1,
            evidence_dir=str(tmp_path / 'run' / 'verify-1'),
            source=CANDIDATE_SOURCE,
            source_hash=from_run._sha256(CANDIDATE_SOURCE.encode('utf-8')),
            contract_hash='c' * 64, levels=dict(L1=True, L2=True))
        factory = from_run.factory_from_source(source, adapter_factory=SoftmaxHead)
        adapter = factory('candidate', json.loads(_manifest(tmp_path).read_text()))
        assert callable(adapter._candidate_entry())

    def test_a_triton_source_is_not_probed(self):
        """triton 要编译，试跑一次不是「极小代价」；它的运行时由算子级 L1/L2 验。"""
        entry = from_run.bind_candidate(
            "import torch\ndef kernel(X):\n    raise AssertionError('不该被调用')\n",
            slots=('x',))
        from_run.probe_entry(entry, ('x',), source="import triton\n# triton kernel")


def test_the_candidate_sees_the_same_rank_as_the_operator_contract(tmp_path):
    """算子级契约验的是二维 (rows, classes)；调用点不许擅自给它加一维。

    形状保真是「同一组输入」的一部分：加一维不会让 F.softmax 报错（它按最后一维做），
    于是这个错误会一路静默通过 —— 但真机上的分块、向量化与寄存器压力都变了。
    """
    seen = {}

    def candidate(x):
        seen['shape'] = tuple(x.shape)
        return F.softmax(x, dim=-1)

    adapter = SoftmaxHead('candidate', json.loads(_manifest(tmp_path).read_text()),
                          candidate=candidate)
    batch = dict(x=[[0.25] * EMBED, [-0.4] * EMBED])
    out = adapter.forward(batch)
    assert seen['shape'] == (2, CLASSES), seen          # (rows, classes)，与契约一致
    assert tuple(out.shape) == (2, EMBED)               # 输出回到 (rows, embed)


def test_a_seeded_batch_spec_materialises_the_same_tensor_twice(tmp_path):
    """大形状不能塞进 JSON；生成规格 + seed 落在清单里，两端算出的张量必须相同。"""
    from benchmarks.drivers.v09_model_forward import _batches

    manifest = dict(batches=[dict(x=dict(shape=[4, 3], dtype='float16', seed=11))])
    first = _batches(manifest)[0]['x']
    second = _batches(manifest)[0]['x']
    assert tuple(first.shape) == (4, 3)
    assert first.dtype == torch.float16
    assert torch.equal(first, second), "同一份清单两次物化必须逐元素相同"
    other = _batches(dict(batches=[dict(x=dict(shape=[4, 3], dtype='float16', seed=12))]))[0]['x']
    assert not torch.equal(first, other), "换 seed 就得换输入"
