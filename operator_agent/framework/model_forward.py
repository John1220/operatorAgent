"""Real-model forward acceptance for a manually integrated candidate kernel.

The adapter is supplied by the engineer who owns the model. It must expose:
``kernel(batch)``, ``forward(batch)``, ``synchronize()``, ``compare(expected, actual)``,
``set_implementation(name)``, ``call_counts()`` and ``identity()``. The harness keeps kernel and end-to-end timing separate,
checks output quality on every declared batch, and verifies the reference fallback.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import time
import uuid


def _percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def _summary(values):
    """Sample statistics, including the two facts validity is judged on.

    ``dispersion_iqr_over_median`` and ``max_over_median`` are computed here once;
    ``operator_agent.decide.measurement.assess`` consumes them rather than the
    framework driver inventing a second set of thresholds.
    """
    ordered = sorted(values)
    median = statistics.median(ordered)
    p25 = _percentile(ordered, 0.25)
    p75 = _percentile(ordered, 0.75)
    return dict(n=len(ordered), p25=p25, p50=median, p75=p75,
                p95=_percentile(ordered, 0.95), min=min(ordered), max=max(ordered),
                dispersion_iqr_over_median=((p75 - p25) / median
                                            if median > 0 else None),
                max_over_median=(max(ordered) / median if median > 0 else None))


def _load_factory(spec):
    module_name, separator, attribute = spec.partition(':')
    if not separator or not module_name or not attribute:
        raise ValueError('adapter must be module:function')
    module = importlib.import_module(module_name)
    factory = getattr(module, attribute)
    if not callable(factory):
        raise ValueError('adapter factory is not callable')
    return factory


def _materialise(spec, *, device='cpu', dtype=None):
    """批次里的 `x` 可以是字面量，也可以是 `{shape, dtype, seed}` 的确定性生成器。

    为什么需要后者：框架调用的形状要和算子级契约**同一个**（softmax 的
    `(8192, 1024)` 写成 JSON 是几十 MB），而「同一组输入」的底线是**可复算**。
    生成规格连同 seed 一起落在清单里 ⇒ 清单哈希覆盖了它，两端算出来的张量相同。
    """
    import torch

    if not isinstance(spec, dict) or 'shape' not in spec:
        # 字面量批次：一样落到目标设备上，别让计时窗口里出现 H2D 拷贝。
        if isinstance(spec, (list, tuple)) and device != 'cpu':
            import torch
            return torch.as_tensor(spec, dtype=getattr(torch, str(dtype or 'float32')),
                                   device=device)
        return spec
    shape = [int(value) for value in spec['shape']]
    # **直接在目标设备上造**。2026-12-07 实测：在 CPU 上造、适配器每次 `as_tensor(device=cuda)`
    # 搬一遍 —— 512×1024 fp16 每次调用约 9 ms，而那一层真正的计算只有几十微秒。以前这个
    # 开销被单核阶段的投影缓存挡住了，修掉缓存之后它立刻主导了整层读数（−73% → −1% 之外，
    # 绝对值也全错）。输入的**搬运**不该落进计时窗口：两臂量的是同一份驻留输入。
    dtype = getattr(torch, str(spec.get('dtype') or dtype or 'float32'))
    generator = torch.Generator().manual_seed(int(spec.get('seed', 0)))
    values = torch.randn(*shape, generator=generator, dtype=torch.float32)
    return (values * float(spec.get('scale', 0.5))).to(dtype).to(device)


def _batches(manifest):
    value = manifest.get('batches')
    if type(value) is not list or not value:
        raise ValueError('input manifest requires a non-empty batches list')
    model = manifest.get('model') or {}
    device = str(model.get('device') or 'cpu')
    dtype = str(model['dtype']) if model.get('dtype') else None
    return [{key: _materialise(item, device=device, dtype=dtype) for key, item in batch.items()}
            if isinstance(batch, dict) else batch
            for batch in value]


def _measure(adapter, batches, operation, warmup, repeat):
    samples = []
    adapter.synchronize()
    for batch in batches[:max(1, warmup)]:
        getattr(adapter, operation)(batch)
        adapter.synchronize()
    for _ in range(repeat):
        for batch in batches:
            adapter.synchronize()
            started = time.perf_counter()
            getattr(adapter, operation)(batch)
            adapter.synchronize()
            samples.append((time.perf_counter() - started) * 1000.0)
    return _summary(samples)


def _text(value):
    """CUDA 属性统一成 `str`：回执要落盘，而 torch 2.13 的 `device_properties.uuid`
    是 `_CUuuid` 对象，不是字符串 —— 真机上第一版直接 `json.dumps` 就炸了
    （2026-12-06 H20 实测）。缺值保持 `None`：**没观测**不是空串。"""
    return None if value is None else str(value)


def _declared_gpu_index(identity):
    """适配器**自己声明**的 GPU 索引（`"cuda:1"` → `1`）；说不清就 None。

    为什么问适配器而不是 `torch.cuda.current_device()`：后者是**进程**的当前设备，跟这个臂
    实际跑在哪张卡上是两件事。多卡可见时（适配器声明 `cuda:1`、进程 current 还是 0）两者
    不一致，而回执里「两臂同卡」恰恰读这一格 —— 拿错了，就是拿别人的卡给自己的读数作证。
    """
    declared = (identity or {}).get('device')
    if not isinstance(declared, str):
        return None
    text = declared.strip()
    if not text.startswith('cuda') or ':' not in text:
        return None
    tail = text.rsplit(':', 1)[1]
    return int(tail) if tail.isdigit() else None


def _declared_device_kind(identity):
    """适配器声明的设备类别：`cuda` / `cpu` / `unknown`。

    为什么要单独问一句：GPU 主机上跑一个**声明 CPU** 的适配器时，进程的
    `torch.cuda.current_device()` 照样能读出一个 GPU 号 —— 把它记到这个臂头上，
    回执就会说「这个 CPU 臂在卡 0 上」，而两臂「同卡」的判定恰恰读这一格。
    """
    declared = (_text((identity or {}).get('device')) or '')
    if declared.startswith('cuda'):
        return 'cuda'
    if declared.startswith('cpu'):
        return 'cpu'
    return 'unknown'


def _arm_identity(adapter):
    """Observed identity of the device this arm is on **at measurement time**.

    Identity is read per arm and once more after the last block: a device switch
    between the two arms then shows up as a mismatch instead of looking like a
    clean pair. ``uuid`` is absent on old torch builds — record ``None``, do not
    guess an identity.
    """
    import torch

    identity = {}
    getter = getattr(adapter, 'identity', None)
    if callable(getter):
        try:
            identity = getter() or {}
        except Exception:                             # noqa: BLE001 — identity is evidence, not a gate
            identity = {}
    info = dict(adapter_device=_text(identity.get('device')), gpu=_text(identity.get('gpu')),
                torch=_text(identity.get('torch')))
    kind = _declared_device_kind(identity)
    try:
        # 适配器明明声明的是 CPU（GPU 主机上跑 CPU 适配器）时，别把进程的当前 GPU 记到它头上。
        if torch.cuda.is_available() and kind != 'cpu':
            declared = _declared_gpu_index(identity)
            index = declared if declared is not None else int(torch.cuda.current_device())
            props = torch.cuda.get_device_properties(index)
            info.update(visible_index=index,
                        # 索引从哪来也进回执：适配器声明 vs 进程当前，两者的可信度不同。
                        index_source='adapter' if declared is not None else 'process_current',
                        declared_device=_text(identity.get('device')),
                        name=_text(getattr(props, 'name', 'unknown')),
                        uuid=_text(getattr(props, 'uuid', None)),
                        count=int(torch.cuda.device_count()),
                        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES', ''))
        else:
            info.update(visible_index=-1, name='cpu', uuid=None, count=0,
                        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES', ''))
    except Exception as error:                        # noqa: BLE001 — say it was unreadable
        info.update(visible_index=None,
                    name=f'读取失败: {type(error).__name__}', uuid=None, count=None,
                    cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES', ''))
    return info


def _observed_device(identity):
    """逐臂身份里**真的观测到一块卡**的那一份；CPU（`visible_index=-1`）⇒ None。

    `visible_index=-1` 是本驱动在「没有 CUDA」时写的哨兵值。把它当 index 交给
    `device_label` 会造出一个 `cuda:-1 cpu` 的标签，于是两臂「同卡」在**没有卡**的
    机器上也被声称成立 —— 那正是 `SCOPE_UNOBSERVED` 要防的形状（缺观测 ≠ 一致）。
    """
    if not isinstance(identity, dict):
        return None
    index = identity.get('visible_index')
    return identity if isinstance(index, int) and index >= 0 else None


def _pairing_facts(left, right, after):
    """两臂「同卡」的**观测复核** —— 判据只认 `operator_agent.execute.placement`。

    为什么不在这里再写一遍 dict 比较：算子 L3 已经把「同卡」压成
    `observed_pairing`（逐臂身份 → 可比较标签）与 `pairing_conflict`（拒绝理由）两处，
    两边各写一套 `==` 会让同一个结论有两个口径 —— 而这两个口径将来一定会分开演
    （doc 63 那次「index 0 被当成卡号」就是两个口径分叉的形状）。

    三态，不许压成布尔：`device_match is None` = **没观测**（远端/旧 torch 读不到身份、
    或 `visible_index` 缺失），既不是「一致」也不是「不同」；`True` = 观测到同一张卡；
    `False` = 观测到换卡（附 `pairing_conflict` 给的那句话）。

    `torch` 版本不再参与比较：两臂在**同一个进程**里先后计时，运行时不可能中途换版本 ——
    版本漂移是**跨运行**的问题，归 `measurement.assess(environment_drift=...)`，不归这里。
    """
    from operator_agent.execute.placement import (SCOPE_CROSS, SCOPE_UNOBSERVED,
                                                  observed_pairing, pairing_conflict)

    cand, ref, scope = observed_pairing(_observed_device(left), _observed_device(right))
    later, _, after_scope = observed_pairing(_observed_device(left),
                                             _observed_device(after))
    reasons = []
    if scope == SCOPE_CROSS:
        reasons.append(pairing_conflict(cand, ref))
    if after_scope == SCOPE_CROSS:
        # 窗口**中途**换卡：两臂标签本身相等，但复读那一侧已经不在同一张卡上了。
        reasons.append('测量窗口内换卡: ' + pairing_conflict(cand, later))
    observed = SCOPE_UNOBSERVED not in (scope, after_scope)
    reason = " | ".join(row for row in reasons if row)
    return dict(observed=observed, device_scope=scope, after_scope=after_scope,
                labels=dict(candidate=cand, reference=ref, after=later),
                device_match=(False if reason else (True if observed else None)),
                pairing_reason=reason)


#: 本层**能**观测的量具。不在这个集合里的，回执必须如实写「未确立」，不许当成干净。
GAUGE_NAMES = ('launch_floor', 'gpu_util_contamination', 'sm_clock_drift', 'noise_preflight')

#: 未确立的量具各自缺什么 —— 一句话说清「为什么这一格是空的」，读者不必猜。
GAUGE_GAPS = {
    'launch_floor': '没有可用的设备时钟/设备索引（CPU 运行或设备索引未知）',
    'gpu_util_contamination': 'nvidia-smi 不可用或设备索引未知',
    'sm_clock_drift': 'nvidia-smi 不可用或设备索引未知',
    'noise_preflight': '本层不做独立 preflight：它用同窗成对离散度回答「这扇窗里能分辨多少」，'
                       '而不是「这台机器平时多吵」——两个问题，别拿一个冒充另一个',
}


def _physical_gpu_index():
    """`CUDA_VISIBLE_DEVICES` 指到的那**一个**物理卡号；指不到就 None。

    nvidia-smi 不认 `CUDA_VISIBLE_DEVICES`，而 torch 的 `current_device()` 报的是逻辑号。
    单卡可见（本仓真机跑法就是 `CUDA_VISIBLE_DEVICES=7`）时两者能对上；多卡可见或没设时
    不去猜 —— 猜错会拿别人的读数当自己的。
    """
    raw = (os.environ.get('CUDA_VISIBLE_DEVICES') or '').strip()
    if not raw or ',' in raw:
        return None
    return raw if raw.isdigit() else None


def _nvidia_smi(fields, index):
    """一行 `nvidia-smi --query-gpu=...`；拿不到就 None（**不抛**：量具缺席不是测量失败）。"""
    import subprocess
    try:
        out = subprocess.run(
            ['nvidia-smi', f'--query-gpu={fields}', '--format=csv,noheader,nounits',
             '-i', str(index)],
            capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    row = out.stdout.strip().splitlines()[0] if out.stdout.strip() else ''
    values = [part.strip() for part in row.split(',')]
    return values if values and values[0] else None


def _launch_floor_us(device):
    """一次最小 CUDA op 的派发地板（微秒）。CPU / 无 CUDA 时 None。

    为什么需要它：小形状上「测得快」可能是派发开销的读数，而不是核的质量
    （2026-12-07 的 softmax L3：1.51×，但 launch 地板占 73.7%）。这里量的是
    **摊薄后**的地板 —— 排 200 次极小 copy 再同步一次，除以次数，避开逐次同步的延迟。

    与算子级那套（远端 runner 里按真核标定）不是同一个量具，所以回执里记 `source`：
    「in_process_torch_min_op」是可复算的来源，不是一个来历不明的数字。
    """
    import torch
    if not torch.cuda.is_available() or torch.device(device).type != 'cuda':
        return None
    try:
        x = torch.zeros(1, device=device)
        y = torch.zeros(1, device=device)
        for _ in range(20):
            y.copy_(x)
        torch.cuda.synchronize()
        rounds, attempts = 200, []
        for _ in range(3):
            started = time.perf_counter()
            for _ in range(rounds):
                y.copy_(x)
            torch.cuda.synchronize()
            attempts.append((time.perf_counter() - started) / rounds * 1e6)
        return round(min(attempts), 3)
    except Exception:                                        # noqa: BLE001 — 量具缺席不是失败
        return None


def sample_gauges(device='cuda'):
    """在测量窗口**之前**采一次设备侧量具。拿不到的项留 None，不猜、也不抛。

    回执里的 `gauges_not_established` 由 `gauges_not_established(values)` 从**实际采到的
    值**推出来，所以「没采到」与「采到了但正常」在回执里是两件不同的事。
    """
    values = dict(launch_floor_us=_launch_floor_us(device),
                  gpu_util_pct=None, sm_clock_mhz=None,
                  launch_floor_source='in_process_torch_min_op')
    index = _physical_gpu_index()
    if index is not None:
        row = _nvidia_smi('utilization.gpu,clocks.sm', index)
        if row and len(row) >= 2:
            try:
                values['gpu_util_pct'] = float(row[0])
                values['sm_clock_mhz'] = float(row[1])
            except ValueError:
                pass
    values['gpu_index'] = index
    return values


def sm_clock_after(device='cuda'):
    """窗口之后再采一次 SM 时钟，用来算漂移。拿不到就 None。"""
    index = _physical_gpu_index()
    if index is None:
        return None
    row = _nvidia_smi('clocks.sm', index)
    try:
        return float(row[0]) if row else None
    except (TypeError, ValueError):
        return None


def gauges_not_established(values):
    """**只有真的没采到的**才进这张表 —— 名单由观测推出，不是写死的四元组。"""
    values = values or {}
    missing = []
    if values.get('launch_floor_us') is None:
        missing.append('launch_floor')
    if values.get('gpu_util_pct') is None:
        missing.append('gpu_util_contamination')
    if values.get('sm_clock_mhz') is None or values.get('sm_clock_mhz_after') is None:
        missing.append('sm_clock_drift')
    # 这一项不是「没采到」而是「本层不采」：问题不同，理由写在 GAUGE_GAPS 里。
    missing.append('noise_preflight')
    return missing


def _worse_validity(left, right):
    order = {'valid': 0, 'degraded': 1, 'uninformative': 2}
    return left if order.get(left, 2) >= order.get(right, 2) else right


def _assess_summary(summary, gauges=None):
    """Judge one sample set with the **operator's** validity authority.

    The thresholds live in ``operator_agent.decide.measurement``; this driver only
    supplies ``iqr/median``, ``max/median`` and whatever **gauges it actually
    observed** (launch floor / util contamination — ``None`` when unavailable).
    Fewer than two samples is explicitly uninformative — a p50 with no second
    observation is not a reading.
    """
    if not isinstance(summary, dict) or int(summary.get('n') or 0) < 2:
        return dict(validity='uninformative', reasons=['sample_count_below_two'],
                    can_gate=False, dispersion=None, dispersion_exceeded=None,
                    max_over_median=None)
    from operator_agent.decide.measurement import assess
    observed = gauges or {}
    metrics = assess(median_time_ms=summary.get('p50'),
                     launch_floor_us=observed.get('launch_floor_us'),
                     gpu_util_pct=observed.get('gpu_util_pct'),
                     dispersion=summary.get('dispersion_iqr_over_median'),
                     max_over_median=summary.get('max_over_median')).as_metrics()
    return dict(validity=metrics.get('measurement_validity'),
                reasons=list(metrics.get('measurement_validity_reasons') or []),
                can_gate=metrics.get('measurement_can_gate'),
                dispersion=metrics.get('dispersion_iqr_over_median'),
                dispersion_exceeded=metrics.get('dispersion_exceeded'),
                max_over_median=metrics.get('dispersion_max_over_median'))


def _measure_pair(left, right, batches, operation, warmup, repeat):
    """Measure two arms **block-interleaved** in one window.

    Ordering the arms sequentially gives a fixed-direction bias on a shared host:
    a neighbour's contention lands in one arm only, and adding samples narrows the
    distribution around the bias instead of moving it (docs/research/36: A→B vs
    B→A differed by 7.7% on a long kernel and 10^4× on a launch-dominated one).
    Blocks are at most 10 samples and at least 20 blocks, the block length the
    same experiment found stable.
    """
    for adapter in (left, right):
        adapter.synchronize()
        # `warmup` 是**遍数**，不是「取几个 batch」：声明 5 就该每臂跑满 5 遍，
        # 声明 0 就一次都不跑。以前 `batches[:max(1, warmup)]` 在 2 个 batch 上永远只暖
        # 2 次、在 warmup=0 时还偷偷暖 1 次 —— 回执里写的和实际做的不是一回事。
        for _ in range(warmup):
            for batch in batches:
                getattr(adapter, operation)(batch)
            adapter.synchronize()

    samples = repeat * len(batches)
    block = max(1, min(10, samples // 20))
    slots = [index for _ in range(repeat) for index in range(len(batches))]
    window = uuid.uuid4().hex[:12]
    left_times, right_times, block_sizes = [], [], []
    left_identity = right_identity = None
    position = 0
    while position < samples:
        size = min(block, samples - position)
        block_sizes.append(size)
        # Read each arm's identity **between** its blocks, not both at the top:
        # that is where a device switch would actually happen.
        if left_identity is None:
            left_identity = _arm_identity(left)
        for index in slots[position:position + size]:
            batch = batches[index]
            left.synchronize()
            started = time.perf_counter()
            getattr(left, operation)(batch)
            left.synchronize()
            left_times.append((time.perf_counter() - started) * 1000.0)
        if right_identity is None:
            right_identity = _arm_identity(right)
        for index in slots[position:position + size]:
            batch = batches[index]
            right.synchronize()
            started = time.perf_counter()
            getattr(right, operation)(batch)
            right.synchronize()
            right_times.append((time.perf_counter() - started) * 1000.0)
        position += size

    after_identity = _arm_identity(right)
    ratios = [base / candidate for candidate, base in zip(left_times, right_times)
              if candidate > 0]
    ratio_summary = _summary(ratios) if ratios else dict(n=0)
    block_ratios, offset = [], 0
    for size in block_sizes:
        segment = [base / candidate
                   for candidate, base in zip(left_times[offset:offset + size],
                                              right_times[offset:offset + size])
                   if candidate > 0]
        offset += size
        if segment:
            block_ratios.append(round(statistics.median(segment), 5))

    pairing = _pairing_facts(left_identity, right_identity, after_identity)
    paired = dict(
        schema='operator-v09-framework-paired-v1',
        window=window, samples=samples, block_samples=block, blocks=len(block_sizes),
        order='candidate_then_reference_per_block',
        arm_windows={'candidate': window, 'reference': window},
        device={'candidate': left_identity, 'reference': right_identity,
                'after': after_identity},
        pairing=pairing, device_match=pairing['device_match'],
        speedup_paired_median=ratio_summary.get('p50'),
        speedup_paired_dispersion=ratio_summary.get('dispersion_iqr_over_median'),
        block_ratio_medians=block_ratios, ratio_summary=ratio_summary)
    return _summary(left_times), _summary(right_times), paired


def _measurement_block(forward_pair, candidate_stats, reference_stats,
                       kernel_pair, kernel_candidate, kernel_reference, gauges=None):
    """The validity receipt both arms carry: how this comparison was measured.

    Three authorities are **reused, not re-implemented**: dispersion and the
    degraded/uninformative thresholds come from `operator_agent.decide.measurement`,
    the same-device check from `operator_agent.execute.placement.pairing_conflict`,
    and the distinguishable-gain band from `measurement.NOISE_BAND`. Gauges the
    operator L3 has and this layer does not (launch floor, GPU util contamination,
    SM clocks, noise preflight) are named as **not established** rather than
    silently treated as clean. Dispersion is the one signal this layer can
    observe, and it is enough to refuse a verdict when the machine is visibly
    shaking.
    """
    arms = {'candidate': _assess_summary(candidate_stats, gauges),
            'reference': _assess_summary(reference_stats, gauges)}
    paired = _assess_summary(forward_pair.get('ratio_summary'))
    kernel = {'candidate': _assess_summary(kernel_candidate, gauges),
              'reference': _assess_summary(kernel_reference, gauges),
              'paired': _assess_summary(kernel_pair.get('ratio_summary'))}

    # 只拿**两臂各自**的离散度做门。逐样本比值的离散度 (paired) 更敏感、
    # 两臂抖动不相消时会比单臂更大（docs/research/36 第五节），它进回执作诊断，
    # 但不单独否决 —— 否则一次正常抖动就会把整场验收推成「重测」。
    overall = 'valid'
    reasons = []
    for name, assessment in (('candidate', arms['candidate']),
                             ('reference', arms['reference'])):
        validity = assessment.get('validity') or 'uninformative'
        if validity != 'valid':
            overall = _worse_validity(overall, validity)
            reasons.append(f'{name}_measurement_{validity}')
    if forward_pair.get('device_match') is False:
        pairing = forward_pair.get('pairing') or {}
        overall = 'uninformative'
        reasons.append('pairing_conflict:' + (pairing.get('pairing_reason') or 'unknown'))

    return dict(
        schema='operator-v09-framework-measurement-v1',
        protocol='block_interleaved', decision_metric='forward_ms',
        window=forward_pair.get('window'), samples=forward_pair.get('samples'),
        block_samples=forward_pair.get('block_samples'),
        blocks=forward_pair.get('blocks'), order=forward_pair.get('order'),
        arm_windows=forward_pair.get('arm_windows'),
        device=forward_pair.get('device'),
        pairing=forward_pair.get('pairing'),
        device_match=forward_pair.get('device_match'),
        arms=arms,
        paired=dict(validity=paired.get('validity'),
                    validity_reasons=list(paired.get('reasons') or []),
                    median_speedup=forward_pair.get('speedup_paired_median'),
                    dispersion=forward_pair.get('speedup_paired_dispersion'),
                    block_ratio_medians=forward_pair.get('block_ratio_medians')),
        kernel=kernel,
        overall_validity=overall,
        # 与 `measurement.MeasurementAssessment.can_gate` 同一条：UNINFORMATIVE
        # 不足以判定，DEGRADED 仍可判（但回执必须带着它，宿主知道精度不够）。
        overall_can_gate=overall != 'uninformative',
        overall_reasons=list(dict.fromkeys(reasons)),
        # 「多大的差异才可分辨」也必须是**判据的产物**，不是读回执的人自己猜：
        # 带宽表在 `measurement.NOISE_BAND`，这里把本轮档位对应的那条抄进回执，
        # 于是「0.2% 的差别算不算数」在回执里就有答案。
        noise_band=_noise_band(overall),
        # 名单由**实际采到的值**推出：采到的不写，没采到的带一句为什么。
        # 2026-12-07 之前这里是写死的四元组 —— 无论采到什么都说「未确立」，
        # 于是「没采」与「采了但正常」在回执里分不开。
        gauges=dict(gauges or {}),
        gauges_not_established=gauges_not_established(gauges),
        gauges_not_established_reasons={name: GAUGE_GAPS.get(name, '')
                                        for name in gauges_not_established(gauges)})


def _noise_band(validity):
    """档位 → 这条读数能分辨的最小差异（比率，不是百分数）。判据表只有一处。"""
    from operator_agent.decide.measurement import Validity, noise_band_for
    try:
        return noise_band_for(Validity(validity))
    except (ValueError, TypeError):
        # 认不出的档位（别的版本写的回执）—— 不猜一条带宽出来。
        return None


def _call_site_evidence(counts, before=None):
    """把「候选到底进没进整层调用点」变成回执里的一格事实。

    没有这一格，`ok=True` 可以同时表示「候选跑得很好」和「候选一次都没被调用」——
    2026-12-05 的 CPU 探针实测过后者：`forward()` 命中 0 次，整层输出与参考逐元素相同，
    验收照样通过。
    """
    def number(name):
        value = (counts or {}).get(name)
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    candidate = number('candidate')
    reference = number('reference')
    evidence = dict(reported=counts is not None, candidate_calls=candidate,
                    reference_calls=reference,
                    reached=None if candidate is None else candidate > 0)
    if before is not None:
        previous = _call_site_evidence(before)
        evidence['candidate_calls_before'] = previous['candidate_calls']
        if evidence['candidate_calls'] is not None and previous['candidate_calls'] is not None:
            evidence['candidate_calls_delta'] = (evidence['candidate_calls']
                                                 - previous['candidate_calls'])
    return evidence


def _quality_rows(adapter, reference, batches):
    quality = []
    for index, batch in enumerate(batches):
        expected = reference.forward(batch)
        actual = adapter.forward(batch)
        row = adapter.compare(expected, actual)
        if type(row) is not dict or type(row.get('passed')) is not bool:
            raise ValueError('adapter.compare must return a mapping with boolean passed')
        quality.append(dict(batch=index, **row))
    return quality


def _candidate_evidence(adapter, reference, batches, *, implementation, check_fallback):
    # 「候选核本身对不对」只在候选臂上有意义：参考臂没有候选核，问它就是让适配器
    # 去加载一个它没有的入口（真机上是多跑一次 triton 核，CPU 上直接导入失败）。
    kernel_quality = []
    if implementation == 'candidate' and callable(getattr(adapter, 'kernel_quality', None)):
        for index, batch in enumerate(batches):
            kernel_quality.append(dict(batch=index, **adapter.kernel_quality(batch)))
    # 调用点证据：候选侧必须**证明**自己被整层前向调用过。缺这个方法是拒绝，
    # 不是放行 —— 「适配器没报」与「报了一次都没调用」都不足以支撑采用决定。
    call_site = None
    if implementation == 'candidate':
        counter = getattr(adapter, 'call_counts', None)
        if not callable(counter):
            raise ValueError(
                'adapter.call_counts is required for candidate acceptance: '
                'otherwise a candidate that never reaches the call site looks fine')
        call_site = _call_site_evidence(counter())
    fallback = None
    if check_fallback:
        if not callable(getattr(adapter, 'set_implementation', None)):
            raise ValueError('adapter.set_implementation is required for fallback checks')
        before_switch = (adapter.call_counts()
                         if callable(getattr(adapter, 'call_counts', None)) else None)
        adapter.set_implementation('reference')
        try:
            restored = adapter.forward(batches[0])
            baseline = reference.forward(batches[0])
            comparison = adapter.compare(baseline, restored)
        finally:
            adapter.set_implementation(implementation)
        after_switch = (adapter.call_counts()
                        if callable(getattr(adapter, 'call_counts', None)) else None)
        fallback = dict(available=True, passed=comparison.get('passed') is True,
                        comparison=comparison, restored_implementation='reference')
        if after_switch is not None:
            # 「切回参考后候选命中为零」是回退生效的直接证据：只看输出相等，
            # 可能只是两边恰好都错成一样。
            delta = _call_site_evidence(after_switch, before_switch)
            fallback['call_site'] = delta
            fallback['candidate_not_called_after_switch'] = (
                delta.get('candidate_calls_delta') == 0)
    return kernel_quality, call_site, fallback


def _limits(manifest, kernel_ms, forward_ms):
    limits = dict(kernel_p95_max_ms=manifest.get('kernel_p95_max_ms'),
                  forward_p95_max_ms=manifest.get('forward_p95_max_ms'))
    limit_failures = []
    for name, measured in (('kernel_p95_max_ms', kernel_ms['p95']),
                           ('forward_p95_max_ms', forward_ms['p95'])):
        limit = limits[name]
        if type(limit) in (int, float) and measured > limit:
            limit_failures.append(dict(limit=name, actual_p95_ms=measured, allowed=limit))
    return limits, limit_failures


def _receipt(*, adapter, factory, implementation, inputs, raw, batches, kernel_ms,
             forward_ms, quality, kernel_quality, call_site, fallback, limits,
             limit_failures, measurement=None):
    quality_ok = all(row['passed'] for row in quality) and all(
        row['passed'] for row in kernel_quality)
    fallback_ok = fallback is None or fallback['passed'] is True
    if fallback is not None and 'candidate_not_called_after_switch' in fallback:
        fallback_ok = fallback_ok and fallback['candidate_not_called_after_switch'] is True
    call_site_ok = call_site is None or call_site['reached'] is True
    result = dict(
        schema='operator-v09-forward-acceptance-v1',
        ok=quality_ok and fallback_ok and call_site_ok and not limit_failures,
        implementation=implementation, inputs=str(inputs.resolve()),
        inputs_sha256=hashlib.sha256(raw).hexdigest(), batches=len(batches),
        adapter=dict(module=getattr(factory, '__module__', None),
                     function=getattr(factory, '__qualname__', None),
                     identity=adapter.identity()),
        environment=dict(platform=platform.platform(), python=platform.python_version()),
        kernel_ms=kernel_ms, forward_ms=forward_ms, quality=quality,
        kernel_quality=kernel_quality, fallback=fallback, call_site=call_site,
        limits=limits, limit_failures=limit_failures,
        note='Kernel and forward timings are separate; NCU replay time is not forward latency.')
    if measurement is not None:
        result['measurement'] = measurement
    return result


def run_acceptance(factory, inputs, *, implementation='candidate', warmup=3,
                   repeat=20, check_fallback=False):
    if implementation not in ('reference', 'candidate'):
        raise ValueError('implementation must be reference or candidate')
    if type(warmup) is not int or warmup < 0 or type(repeat) is not int or repeat < 1:
        raise ValueError('warmup must be non-negative and repeat must be positive')
    inputs = Path(inputs)
    raw = inputs.read_bytes()
    manifest = json.loads(raw)
    batches = _batches(manifest)
    adapter = factory(implementation, manifest)
    reference = factory('reference', manifest)
    try:
        kernel_ms = _measure(adapter, batches, 'kernel', warmup, repeat)
        forward_ms = _measure(adapter, batches, 'forward', warmup, repeat)
        quality = _quality_rows(adapter, reference, batches)
        kernel_quality, call_site, fallback = _candidate_evidence(
            adapter, reference, batches, implementation=implementation,
            check_fallback=check_fallback)
        limits, limit_failures = _limits(manifest, kernel_ms, forward_ms)
        return _receipt(adapter=adapter, factory=factory,
                        implementation=implementation, inputs=inputs, raw=raw,
                        batches=batches, kernel_ms=kernel_ms, forward_ms=forward_ms,
                        quality=quality, kernel_quality=kernel_quality,
                        call_site=call_site, fallback=fallback, limits=limits,
                        limit_failures=limit_failures)
    finally:
        adapter.close()
        reference.close()


def run_paired_acceptance(factory, inputs, *, warmup=3, repeat=20,
                          check_fallback=True, inputs_bytes=None):
    """Both arms measured **once, block-interleaved**, with a validity receipt.

    Returns ``(candidate_receipt, reference_receipt, measurement)``. This is the
    entry the framework decision uses: the two receipts come from one window, so
    a shared-host drift cannot land in only one arm. ``run_acceptance`` remains
    for the single-arm CLI shape and for older callers.
    """
    if type(warmup) is not int or warmup < 0 or type(repeat) is not int or repeat < 1:
        raise ValueError('warmup must be non-negative and repeat must be positive')
    inputs = Path(inputs)
    # 给了字节就用给的：校验方与测量方必须看同一份（TOCTOU，见 framework_accept）。
    raw = inputs_bytes if inputs_bytes is not None else inputs.read_bytes()
    manifest = json.loads(raw)
    batches = _batches(manifest)
    candidate = factory('candidate', manifest)
    reference = factory('reference', manifest)
    # 量具在**窗口之前**采一次（util 污染问的正是「进来时卡干不干净」）。
    gauges = sample_gauges(getattr(candidate, 'device', None) or
                           (manifest.get('model') or {}).get('device') or 'cuda')
    try:
        kernel_c, kernel_r, kernel_pair = _measure_pair(
            candidate, reference, batches, 'kernel', warmup, repeat)
        forward_c, forward_r, forward_pair = _measure_pair(
            candidate, reference, batches, 'forward', warmup, repeat)
        gauges['sm_clock_mhz_after'] = sm_clock_after(
            getattr(candidate, 'device', None) or 'cuda')
        measurement = _measurement_block(
            forward_pair, candidate_stats=forward_c, reference_stats=forward_r,
            kernel_pair=kernel_pair, kernel_candidate=kernel_c,
            kernel_reference=kernel_r, gauges=gauges)

        quality = _quality_rows(candidate, reference, batches)
        kernel_quality, call_site, fallback = _candidate_evidence(
            candidate, reference, batches, implementation='candidate',
            check_fallback=check_fallback)
        candidate_limits, candidate_failures = _limits(manifest, kernel_c, forward_c)
        candidate_receipt = _receipt(
            adapter=candidate, factory=factory, implementation='candidate',
            inputs=inputs, raw=raw, batches=batches, kernel_ms=kernel_c,
            forward_ms=forward_c, quality=quality, kernel_quality=kernel_quality,
            call_site=call_site, fallback=fallback, limits=candidate_limits,
            limit_failures=candidate_failures, measurement=measurement)

        reference_quality = _quality_rows(reference, reference, batches)
        reference_limits, reference_failures = _limits(manifest, kernel_r, forward_r)
        reference_receipt = _receipt(
            adapter=reference, factory=factory, implementation='reference',
            inputs=inputs, raw=raw, batches=batches, kernel_ms=kernel_r,
            forward_ms=forward_r, quality=reference_quality, kernel_quality=[],
            call_site=None, fallback=None, limits=reference_limits,
            limit_failures=reference_failures, measurement=measurement)
        return candidate_receipt, reference_receipt, measurement
    finally:
        candidate.close()
        reference.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', required=True, help='engineer adapter module:function')
    parser.add_argument('--inputs', required=True, help='JSON manifest with batches and limits')
    parser.add_argument('--impl', choices=('reference', 'candidate'), default='candidate')
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeat', type=int, default=20)
    parser.add_argument('--check-fallback', action='store_true')
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    result = run_acceptance(_load_factory(args.adapter), args.inputs,
                            implementation=args.impl, warmup=args.warmup,
                            repeat=args.repeat, check_fallback=args.check_fallback)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(ok=result['ok'], kernel_ms=result['kernel_ms'],
                          forward_ms=result['forward_ms'], fallback=result['fallback']),
                     ensure_ascii=False))
    return 0 if result['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
