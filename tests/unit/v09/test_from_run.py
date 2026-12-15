"""框架验收的第二段：候选必须是**那一份**被验过的源码，采用决定要能被证据推翻。

PR1 让候选进了调用点；这一段管的是「进的是不是 run 目录里那一条证据对应的源码」。
判据三条，缺一条就拒绝加载（不是「近似可用」）：

1. 完整性 —— `complete.json` 的 schema 与 `evidence_complete`；
2. 内容 —— `candidate.py` 的 sha256 等于 `complete.json` 记的那个；
3. 判据 —— `result.json` 的 `contract_hash` 等于 run 的契约 hash，且 L2 通过。

外加两件：候选入口的形参必须能对上 Q/K/V/causal（认不出就拒，不按位置猜），
以及采用决定的三态（采用 / 保留参考 / 证据不足）不许互相冒充。
"""
import hashlib
import json
import shutil
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from benchmarks.drivers.framework import v09_from_run as from_run
from benchmarks.drivers.adapters.sdpa_mha import Adapter
from benchmarks.drivers.v09_model_forward import run_acceptance
from operator_agent.app import hitl_tools as ht

DECL = dict(operator='relu', precision='fp32', request='relu', shapes=[[8, 8]], min_speedup=0.1)
GOOD = 'import numpy as np\ndef kernel(X):\n    return np.maximum(X, 0)\n'
BAD = 'import numpy as np\ndef kernel(X):\n    return np.maximum(X, 0) * 0.5\n'

ATTENTION_CANDIDATE = (
    "import torch\nimport torch.nn.functional as F\n"
    "def kernel(K, Q, V, causal):\n"
    "    return F.scaled_dot_product_attention(Q, K, V, is_causal=bool(causal))\n")


def _run(tmp_path, code=GOOD, *, name='run'):
    run = tmp_path / name
    ht.prepare(DECL, run, host_budget=dict(max_verifications=3, wall_clock_s=120))
    ht.verify(run, code, backend='mock', stop_after='L2')
    return run


def _writable_copy(tmp_path, run, name='copy'):
    """证据文件是只读的（`write_once`）；要测「被改过」必须先复制一份再放开权限。"""
    target = tmp_path / name
    shutil.copytree(run, target)
    for path in target.rglob('*'):
        if path.is_file():
            path.chmod(0o600)
    return target














class TestBindingTheCandidateEntry:
    def test_short_names_map_by_meaning_not_by_position(self):
        entry = from_run.bind_candidate_entry(ATTENTION_CANDIDATE)
        q = torch.randn(1, 2, 4, 3)
        k = torch.randn(1, 2, 4, 3)
        v = torch.randn(1, 2, 4, 3)
        expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        assert torch.allclose(entry(q, k, v, True), expected)

    def test_long_names_work_too(self):
        source = ("import torch.nn.functional as F\n"
                  "def kernel(query, key, value, is_causal):\n"
                  "    return F.scaled_dot_product_attention(query, key, value, is_causal=is_causal)\n")
        entry = from_run.bind_candidate_entry(source)
        q, k, v = (torch.randn(1, 1, 2, 2) for _ in range(3))
        assert entry(q, k, v, False).shape == q.shape

    def test_an_unrecognised_argument_name_is_refused(self):
        source = "def kernel(a, b, c, causal):\n    return a\n"
        with pytest.raises(from_run.CandidateLoadError) as caught:
            from_run.bind_candidate_entry(source)
        assert caught.value.code == 'unsupported_candidate_signature'

    def test_a_source_without_kernel_is_refused(self):
        with pytest.raises(from_run.CandidateLoadError) as caught:
            from_run.bind_candidate_entry("x = 1\n")
        assert caught.value.code == 'candidate_kernel_missing'

    def test_the_source_is_materialised_onto_a_real_file(self):
        """绑定层把源码落在真文件上，内容逐字节相同 —— 否则 Triton 读回的是别的东西。"""
        source = "def kernel(x):\n    return x\n"
        path = Path(from_run._materialise_source(source))
        assert path.is_file()
        assert path.suffix == '.py'
        assert path.read_text(encoding='utf-8') == source
        # 内容寻址：同一份源码恒定同一个文件，不随加载次数增长。
        assert from_run._materialise_source(source) == str(path)

    def test_a_triton_candidate_loads_from_a_real_file(self):
        """`@triton.jit` 在装饰期要 `inspect.getsourcelines` —— 假文件名会让整条链断在这里。

        这是 2026-12-07 H20 上真卡跑 softmax 终评证据时实际撞到的那一堵墙：证据、契约、
        L2 都对，候选装载却抛 `candidate_unloadable: @jit functions should be defined
        in a Python file`。判据没问题，是绑定层把源码 exec 在一个不存在的文件上。
        """
        pytest.importorskip('triton.language')   # 本仓 dev venv 里的 triton 是桩，真机上才有
        source = ("import triton\n"
                  "import triton.language as tl\n"
                  "@triton.jit\n"
                  "def _add_one(X, n, BLOCK: tl.constexpr):\n"
                  "    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)\n"
                  "    mask = offs < n\n"
                  "    tl.store(X + offs, tl.load(X + offs, mask=mask) + 1.0, mask=mask)\n"
                  "def kernel(X):\n"
                  "    _add_one[(1,)](X, X.numel(), BLOCK=8)\n"
                  "    return X\n")
        assert callable(from_run.bind_candidate(source, slots=('x',)))

    def test_the_materialised_name_does_not_collide_across_sources(self):
        first = from_run._materialise_source("def kernel(x):\n    return x\n")
        second = from_run._materialise_source("def kernel(x):\n    return x + 1\n")
        assert first != second


class TestTheDecisionCannotPretend:
    REFERENCE = dict(ok=True, forward_ms=dict(p50=10.0), kernel_ms=dict(p50=1.0),
                     call_site=dict(reached=None))
    CANDIDATE = dict(ok=True, forward_ms=dict(p50=9.0), kernel_ms=dict(p50=0.8),
                     call_site=dict(reached=True), quality=[dict(passed=True)],
                     kernel_quality=[dict(passed=True)], fallback=dict(passed=True))

    def test_a_reached_and_faster_candidate_is_adopted(self):
        result = from_run.decide(self.CANDIDATE, self.REFERENCE, min_forward_gain_pct=1.0)
        assert result['decision'] == from_run.DECISION_ADOPT
        assert result['forward_gain_pct'] == pytest.approx(10.0)

    def test_a_faster_kernel_without_layer_gain_keeps_the_reference(self):
        """kernel 更快、整层没变 —— 这正是「不能由 kernel 加速比外推端到端」的那一格。"""
        candidate = dict(self.CANDIDATE, forward_ms=dict(p50=10.0))
        result = from_run.decide(candidate, self.REFERENCE)
        assert result['decision'] == from_run.DECISION_KEEP
        assert result['reasons'] == ['no_forward_gain']

    def test_a_candidate_that_never_reached_the_call_site_is_not_a_verdict(self):
        candidate = dict(self.CANDIDATE, call_site=dict(reached=False))
        result = from_run.decide(candidate, self.REFERENCE)
        assert result['decision'] == from_run.DECISION_INSUFFICIENT
        assert result['reasons'] == ['candidate_not_reached']

    def test_a_missing_reference_receipt_is_insufficient_not_keep(self):
        result = from_run.decide(self.CANDIDATE, None)
        assert result['decision'] == from_run.DECISION_INSUFFICIENT
        assert 'reference_receipt_missing' in result['reasons']

    def test_a_slower_candidate_is_a_regression_not_an_absence_of_gain(self):
        """「没收益」与「更慢」是两件事。

        真机实测（H20，2026-12-05）：候选整层 0.0969 ms、参考 0.0639 ms，即 **-51.6%**。
        早先把两者塞进同一个 `no_forward_gain`，下游就会把一半的倒退说成
        「没有可分辨改善」—— 于是宿主既不会回退，也不会去查为什么慢。
        """
        slower = dict(self.CANDIDATE, forward_ms=dict(p50=12.0))
        result = from_run.decide(slower, self.REFERENCE)
        assert result['decision'] == from_run.DECISION_KEEP
        assert result['reasons'] == ['forward_regression']
        assert '变慢' in result['detail']
        assert result['forward_gain_pct'] < 0

    def test_a_tiny_gain_stays_no_forward_gain(self):
        """没到门槛但**没倒退**：仍然记 `no_forward_gain`，别升级成回归。"""
        flat = dict(self.CANDIDATE, forward_ms=dict(p50=9.98))
        result = from_run.decide(flat, self.REFERENCE, min_forward_gain_pct=1.0)
        assert result['reasons'] == ['no_forward_gain']
        assert result['forward_gain_pct'] > 0

    def test_a_failed_layer_quality_keeps_the_reference(self):
        candidate = dict(self.CANDIDATE, ok=False, quality=[dict(passed=False)])
        result = from_run.decide(candidate, self.REFERENCE)
        assert result['decision'] == from_run.DECISION_KEEP
        assert result['reasons'] == ['layer_quality']


def test_the_whole_chain_runs_on_cpu_with_a_real_adapter(tmp_path):
    """证据 → 绑定 → 适配器 → 成对测量 → 决定。CPU 上只验流程与判据，不验设备计时。"""
    source = from_run.CandidateSource(
        run_dir=str(tmp_path / 'run'), verification_round=1,
        evidence_dir=str(tmp_path / 'run' / 'verify-1'),
        source=ATTENTION_CANDIDATE,
        source_hash=from_run._sha256(ATTENTION_CANDIDATE.encode('utf-8')),
        contract_hash='c' * 64, levels=dict(L1=True, L2=True))
    manifest = tmp_path / 'inputs.json'
    manifest.write_text(json.dumps(dict(
        model=dict(device='cpu', embed_dim=8, heads=2, seed=7, causal=True),
        batches=[dict(x=[[0.25] * 8, [-0.4] * 8])])), encoding='utf-8')
    factory = from_run.factory_from_source(source, adapter_factory=Adapter)

    candidate = run_acceptance(factory, manifest, implementation='candidate',
                               warmup=1, repeat=2, check_fallback=True)
    reference = run_acceptance(factory, manifest, implementation='reference',
                               warmup=1, repeat=2)
    assert candidate['ok'] is True, candidate['quality']
    assert candidate['call_site']['reached'] is True
    # 同算法候选在 CPU 上不会凭空变快 —— 结论应当落在「保留参考」，且理由是可读的。
    decision = from_run.decide(candidate, reference, min_forward_gain_pct=5.0)
    assert decision['decision'] in (from_run.DECISION_KEEP, from_run.DECISION_ADOPT)
    if decision['decision'] == from_run.DECISION_KEEP:
        # 同算法候选在 CPU 上可能刚好慢一点点（多一层 lambda 的调用开销），
        # 于是它落在 `forward_regression` 而不是 `no_forward_gain` —— 两种都合法，
        # 要钉的是「没到门槛就保留参考」这条不变式。
        assert decision['reasons'] in (['no_forward_gain'], ['forward_regression'])
        assert decision['forward_gain_pct'] < 5.0



def test_budget_facts_say_unknown_when_there_is_no_host_ledger(tmp_path):
    """没有 host 预算账 ⇒ `None`（未确立），不是「还有额度」。"""
    assert from_run.budget_facts(tmp_path / 'nowhere', 'c' * 64) is None


class TestTheFrameworkInputsAreInTheRepo:
    """框架输入清单是**判据的一部分**，不是随手放的测试数据。

    `contract.json` 的 `framework_accept.inputs_sha256` 记的就是这份文件的字节哈希，
    而它进契约 hash（`0f06d2ed…`）。所以「清单不在仓库里」不是整洁问题：拿到回执的人
    没法复算 `accept`，那份证据就成了不可复现的读数。2026-12-07 之前 softmax 这一条
    正是这样 —— 清单只活在证据目录里。
    """

    #: 冻结契约 `0f06d2ed…` 声明的 `inputs_sha256`。改清单 = 换判据。
    FROZEN = '947bf16e9eec9107046e67cc2b631aac0401390a4565bc7697863cf21da62934'
    PATH = Path(__file__).resolve().parents[3] / 'benchmarks' / 'drivers' / 'adapters' / 'softmax_head-inputs.json'

    def test_it_exists_and_still_hashes_to_the_frozen_value(self):
        assert self.PATH.is_file(), (
            '框架输入清单不在仓库里：回执记录了它的哈希，却没有那份文件，别人复现不了')
        assert hashlib.sha256(self.PATH.read_bytes()).hexdigest() == self.FROZEN

    def test_it_matches_the_shape_the_softmax_head_adapter_expects(self):
        manifest = json.loads(self.PATH.read_text(encoding='utf-8'))
        assert manifest['model']['device'] in ('cuda', 'cpu')
        assert manifest['model']['dtype'] == 'float16'
        assert manifest['model']['classes'] == 1024 and manifest['model']['embed_dim'] == 512
        assert manifest['batches'], '框架验收至少要一批输入'
