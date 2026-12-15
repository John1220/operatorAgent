"""框架层的成对交错测量与测量有效性。

此前框架层两臂顺序测：共享卡上的邻居插队只落进其中一臂，整层 p50 比值带一个
方向固定、不随样本数收敛的偏置（docs/research/36）。这里钉住三件事：

1. 两臂在**同一扇窗**里按块交错，候选块与参考块用同一段输入序列；
2. 有效性判据复用算子 L3 的权威（`operator_agent.decide.measurement.assess`），
   不在这里另写一套阈值；
3. `decide()` 消费它：UNINFORMATIVE 只能给 `insufficient_evidence`（下一步是
   retest，不是改源码）；DEGRADED 仍可判，但回执里带着「精度不够」。
"""
import json

import pytest
import torch
import torch.nn.functional as F

from benchmarks.drivers import v09_model_forward as forward
from benchmarks.drivers.adapters.sdpa_mha import Adapter
from benchmarks.drivers.framework import v09_from_run as from_run

CANDIDATE = dict(ok=True, forward_ms=dict(p50=9.0), kernel_ms=dict(p50=0.8),
                 call_site=dict(reached=True), quality=[dict(passed=True)],
                 kernel_quality=[dict(passed=True)], fallback=dict(passed=True))
REFERENCE = dict(ok=True, forward_ms=dict(p50=10.0), kernel_ms=dict(p50=1.0),
                 call_site=dict(reached=None))


def _measurement(validity, can_gate, reasons):
    return dict(schema='operator-v09-framework-measurement-v1',
                protocol='block_interleaved', window='w1', samples=20,
                block_samples=1, overall_validity=validity,
                overall_can_gate=can_gate, overall_reasons=reasons,
                device_match=True,
                gauges_not_established=['launch_floor', 'gpu_util_contamination',
                                        'sm_clock_drift', 'noise_preflight'])


class TestDecideConsumesValidity:
    def test_uninformative_measurement_is_insufficient_not_keep(self):
        """共享卡干扰/样本在抖 ⇒ 先重测，不许把噪声读成「候选更慢」。"""
        block = _measurement('uninformative', False,
                             ['candidate_measurement_uninformative'])
        candidate = dict(CANDIDATE, measurement=block)
        decision = from_run.decide(candidate, REFERENCE)
        assert decision['decision'] == from_run.DECISION_INSUFFICIENT
        assert decision['reasons'] == ['candidate_measurement_uninformative']
        assert decision['measurement']['can_gate'] is False
        action = from_run.next_action_module.next_action(dict(decision=decision))
        assert action['action'] == 'retest'

    def test_degraded_measurement_still_decides_but_is_recorded(self):
        """DEGRADED 的语义是「判定可用、精度不够」，与算子 L3 的 can_gate 一致。"""
        block = _measurement('degraded', True, ['candidate_measurement_degraded'])
        candidate = dict(CANDIDATE, measurement=block)
        decision = from_run.decide(candidate, REFERENCE, min_forward_gain_pct=1.0)
        assert decision['decision'] == from_run.DECISION_ADOPT
        assert decision['measurement']['overall_validity'] == 'degraded'
        assert decision['measurement']['gauges_not_established']

    def test_old_receipts_without_a_measurement_block_keep_their_verdict(self):
        """老回执没有测量块 ⇒ 不追认「检查过」，也不因此拒判。"""
        decision = from_run.decide(CANDIDATE, REFERENCE, min_forward_gain_pct=1.0)
        assert decision['decision'] == from_run.DECISION_ADOPT
        assert decision['measurement'] is None

    def test_quality_failure_beats_measurement_invalidity(self):
        """算错的源码要改，不能因为机器同时在抖就被说成「先重测」。"""
        block = _measurement('uninformative', False,
                             ['candidate_measurement_uninformative'])
        candidate = dict(CANDIDATE, ok=False, quality=[dict(passed=False)],
                         measurement=block)
        decision = from_run.decide(candidate, REFERENCE)
        assert decision['decision'] == from_run.DECISION_KEEP
        assert decision['reasons'] == ['layer_quality']


class RecordingAdapter:
    """只记录「哪一臂、哪个输入、第几次」，不关心真实时间。"""

    def __init__(self, name, log=None):
        self.name = name
        self.records = []
        self.log = log if log is not None else []

    def synchronize(self):
        pass

    def forward(self, batch):
        self.records.append((self.name, batch))
        self.log.append((self.name, batch))
        return batch

    def identity(self):
        return dict(device='cpu', gpu='cpu', torch='test')


def test_measure_pair_interleaves_blocks_and_reuses_the_same_input_order():
    log = []
    left = RecordingAdapter('candidate', log)
    right = RecordingAdapter('reference', log)
    batches = ['a', 'b']
    warmup, repeat = 0, 25          # n = 50 ⇒ block = 2（至少 20 块，每块 ≤ 10）
    left_stats, right_stats, paired = forward._measure_pair(
        left, right, batches, 'forward', warmup, repeat)

    assert left_stats['n'] == right_stats['n'] == 50
    assert paired['samples'] == 50
    assert paired['block_samples'] == 2
    assert paired['blocks'] == 25
    assert paired['window'] == paired['arm_windows']['candidate'] == \
        paired['arm_windows']['reference']
    # CPU 上没有卡可观测 ⇒ `device_match is None`（没观测，不是「一致」）。
    # 声称「同卡」必须有一条观测在背后，这条纪律来自 placement 的 SCOPE_UNOBSERVED。
    assert paired['device_match'] is None
    assert paired['pairing']['device_scope'] == 'unobserved'
    assert paired['pairing']['observed'] is False

    # `warmup=0` ⇒ **一次暖机都不跑**（2026-12-07 修：以前 `max(1, 0)` 会偷偷跑 1 次，
    # 回执里写的和实际做的不是一回事）。所以整条 log 就是「每块候选、再一块参考」。
    pattern = [name for name, _ in log]
    expected = []
    for _ in range(25):
        expected.extend(['candidate', 'candidate', 'reference', 'reference'])
    assert pattern == expected
    candidate_inputs = [batch for name, batch in left.records if name == 'candidate']
    reference_inputs = [batch for name, batch in right.records if name == 'reference']
    assert candidate_inputs == reference_inputs == batches * 25


def test_the_warmup_count_is_the_declared_number_of_passes():
    """`warmup` 是**遍数**：声明 5、2 个 batch ⇒ 每臂 10 次；声明 0 ⇒ 0 次。

    以前是 `batches[:max(1, warmup)]`：2 个 batch 上声明 5 只暖 2 次，声明 0 还暖 1 次 ——
    回执里写的协议和实际做的不是一回事。
    """
    measured = 4 * 2                                     # repeat=4，两个 batch
    for declared, warm_calls in ((0, 0), (1, 2), (5, 10)):
        log = []
        left = RecordingAdapter('candidate', log)
        right = RecordingAdapter('reference', log)
        forward._measure_pair(left, right, ['a', 'b'], 'forward', declared, 4)
        assert len(left.records) == warm_calls + measured, f'warmup={declared} 时暖机次数不对'
        assert len(right.records) == warm_calls + measured
        # 暖机是**每臂先跑完自己的所有 batch**，再轮到另一臂。
        assert [name for name, _ in log[:2 * warm_calls]] == (
            ['candidate'] * warm_calls + ['reference'] * warm_calls)


def test_paired_acceptance_carries_validity_and_missing_gauges(tmp_path):
    def candidate(q, k, v, causal):
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)

    def factory(implementation, manifest):
        return Adapter(implementation, manifest,
                       candidate=candidate if implementation == 'candidate' else None)

    manifest = tmp_path / 'inputs.json'
    manifest.write_text(json.dumps(dict(
        model=dict(device='cpu', embed_dim=8, heads=2, seed=7, causal=True),
        batches=[dict(x=[[0.25] * 8, [-0.4] * 8]),
                 dict(x=[[0.1] * 8, [0.9] * 8])])), encoding='utf-8')

    cand, ref, measurement = forward.run_paired_acceptance(
        factory, manifest, warmup=1, repeat=10)

    assert cand['measurement'] is measurement
    assert ref['measurement'] is measurement
    assert measurement['protocol'] == 'block_interleaved'
    assert measurement['decision_metric'] == 'forward_ms'
    assert measurement['samples'] == 20
    assert measurement['arm_windows']['candidate'] == \
        measurement['arm_windows']['reference']
    # CPU 探针：两臂都在同一进程里，但**没有卡可观测** ⇒ 不声称同卡。
    assert measurement['device_match'] is None
    assert measurement['pairing']['device_scope'] == 'unobserved'
    assert measurement['gauges_not_established'] == [
        'launch_floor', 'gpu_util_contamination', 'sm_clock_drift',
        'noise_preflight']
    # 可分辨带宽也来自 measurement 的判据表，且与档位对得上。
    from operator_agent.decide.measurement import Validity, noise_band_for
    assert measurement['noise_band'] == noise_band_for(
        Validity(measurement['overall_validity']))
    # 阈值来自 measurement.assess，而不是本驱动另写的一份表。
    assert measurement['arms']['candidate']['validity'] in (
        'valid', 'degraded', 'uninformative')
    assert 'dispersion' in measurement['arms']['candidate']
    assert cand['ok'] is True and cand['call_site']['reached'] is True


def test_run_from_source_uses_the_paired_window(tmp_path):
    source = from_run.CandidateSource(
        run_dir=str(tmp_path / 'run'), verification_round=1,
        evidence_dir=str(tmp_path / 'run' / 'verify-1'),
        source=("import torch\nimport torch.nn.functional as F\n"
                "def kernel(K, Q, V, causal):\n"
                "    return F.scaled_dot_product_attention(Q, K, V, is_causal=bool(causal))\n"),
        source_hash=from_run._sha256(b'cpu-source'), contract_hash='c' * 64,
        levels=dict(L1=True, L2=True))
    manifest = tmp_path / 'inputs.json'
    manifest.write_text(json.dumps(dict(
        model=dict(device='cpu', embed_dim=8, heads=2, seed=7, causal=True),
        batches=[dict(x=[[0.25] * 8, [-0.4] * 8])])), encoding='utf-8')

    receipt = from_run.run_from_source(
        source, manifest, adapter='benchmarks.drivers.adapters.sdpa_mha:make',
        warmup=1, repeat=10)

    assert receipt['schema'] == 'operator-v09-framework-decision-v1'
    assert receipt['measurement']['protocol'] == 'block_interleaved'
    assert receipt['candidate']['measurement'] is receipt['measurement']
    assert receipt['reference']['measurement'] is receipt['measurement']
    assert receipt['decision']['measurement']['protocol'] == 'block_interleaved'
    assert receipt['decision']['decision'] in (
        from_run.DECISION_ADOPT, from_run.DECISION_KEEP,
        from_run.DECISION_INSUFFICIENT)

class TestDistinguishableGain:
    """带宽决定「差多少才算差」——判据表在 `measurement.NOISE_BAND`，不在这里。

    没有这一层时，一次 −0.2% 会被写成「候选把整层拖慢了」，宿主于是去解释一个
    在这台机器上根本不存在的回归。带上的档位一变（valid 0.1% / degraded 0.4%），
    同一条读数会落到不同的结论上 —— 这正是「测量质量决定能说多大的话」。
    """

    def _candidate(self, forward_p50, block):
        return dict(CANDIDATE, forward_ms=dict(p50=forward_p50), measurement=block)

    def test_regression_inside_the_degraded_band_is_not_a_regression(self):
        block = _measurement('degraded', True, ['candidate_measurement_degraded'])
        block['noise_band'] = 0.004                       # degraded 档的带宽是 0.4%
        decision = from_run.decide(self._candidate(10.02, block), REFERENCE)
        assert decision['decision'] == from_run.DECISION_KEEP
        assert decision['reasons'] == ['no_forward_gain']
        assert decision['distinguishable'] is False
        assert decision['measurable_gain_pct'] == pytest.approx(0.4)
        assert '带宽' in decision['detail']
        # 下一步不该被劝去解释一个不存在的回归：optimize 的措辞是「没有可分辨改善」。
        action = from_run.next_action_module.next_action(dict(decision=decision))
        assert action['action'] == 'optimize'
        assert 'forward_gain_pct' in action['trigger']

    def test_regression_beyond_the_band_still_is_a_regression(self):
        block = _measurement('valid', True, [])
        block['noise_band'] = 0.001                       # valid 档的带宽是 0.1%
        decision = from_run.decide(self._candidate(10.2, block), REFERENCE)
        assert decision['reasons'] == ['forward_regression']
        assert decision['distinguishable'] is True

    def test_band_is_derived_from_the_tier_when_the_receipt_omits_it(self):
        """块里没抄带宽（别的版本产的）：按档位现算，而不是当成「没有带宽」。"""
        block = _measurement('degraded', True, ['candidate_measurement_degraded'])
        assert 'noise_band' not in block
        decision = from_run.decide(self._candidate(10.02, block), REFERENCE)
        assert decision['reasons'] == ['no_forward_gain']
        assert decision['measurable_gain_pct'] == pytest.approx(0.4)

    def test_small_gain_under_a_loose_contract_threshold_is_not_adopted(self):
        """契约门槛允许 0.01%，但 valid 档只分辨到 0.1% ⇒ 这个「改善」不许采用。"""
        block = _measurement('valid', True, [])
        block['noise_band'] = 0.001
        decision = from_run.decide(self._candidate(9.995, block), REFERENCE,
                                   min_forward_gain_pct=0.01)
        assert decision['decision'] == from_run.DECISION_KEEP
        assert decision['reasons'] == ['no_forward_gain']

    def test_old_receipts_keep_todays_label(self):
        """老回执没有测量块 ⇒ 没有带宽可用 ⇒ 与改动前逐字相同（不追签一条带宽）。"""
        decision = from_run.decide(self._candidate(10.02, None) | {'measurement': None},
                                   REFERENCE)
        assert decision['reasons'] == ['forward_regression']
        assert decision['distinguishable'] is True


class TestReceiptPairing:
    """两臂回执必须是**同一扇窗**的产物 —— 框架侧的 `pairing_conflict`。"""

    def test_receipts_from_different_windows_are_insufficient(self):
        block = _measurement('valid', True, [])
        candidate = dict(CANDIDATE, measurement=block)          # 10% 改善
        reference = dict(REFERENCE, measurement=dict(block, window='w2'))
        decision = from_run.decide(candidate, reference)
        assert decision['decision'] == from_run.DECISION_INSUFFICIENT
        assert any(row.startswith('pairing_conflict') for row in decision['reasons'])
        action = from_run.next_action_module.next_action(dict(decision=decision))
        assert action['action'] == 'retest'

    def test_unknown_validity_without_can_gate_fails_closed(self):
        """档位不在词表里 = 这份块不是本仓产的：不许兜出 can_gate=True。"""
        block = dict(_measurement('valid', True, []),
                     overall_validity='mostly-fine', overall_can_gate=None)
        decision = from_run.decide(dict(CANDIDATE, measurement=block), REFERENCE)
        assert decision['decision'] == from_run.DECISION_INSUFFICIENT
        assert decision['measurement']['can_gate'] is False

    def test_device_scope_is_carried_into_the_decision(self):
        block = dict(_measurement('valid', True, []),
                     device_match=False,
                     pairing=dict(observed=True, device_scope='cross_device_refused',
                                  pairing_reason='候选与基线不在同一张卡'))
        decision = from_run.decide(dict(CANDIDATE, measurement=block), REFERENCE)
        assert decision['measurement']['device_scope'] == 'cross_device_refused'
        assert decision['measurement']['device_match'] is False


def test_arm_identity_coerces_cuda_attributes_to_text(monkeypatch):
    """真机抓到的：`device_properties.uuid` 不是 str，回执 `json.dumps` 直接炸。

    CPU 探针上 uuid 恒为 None，所以这条只能在**非 str** 的替身上钉住。
    """
    class Props:
        name = 'NVIDIA H20'
        uuid = object()                      # 模拟 torch 的 `_CUuuid`

    class Adapter:
        @staticmethod
        def identity():
            return {'device': 'cuda:7', 'gpu': 'NVIDIA H20', 'torch': '2.13.0+cu130'}

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 7)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 8)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda index: Props)

    identity = forward._arm_identity(Adapter())
    assert identity['name'] == 'NVIDIA H20' and isinstance(identity['uuid'], str)
    assert identity['visible_index'] == 7
    json.dumps(identity)                      # 回执要落盘：这里必须可序列化
