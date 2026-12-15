"""框架层成对交错测量的**真机**复跑：两臂同窗、按块交替、带有效性回执。

为什么需要这个探针：`tests/unit/v09/test_paired_measurement.py` 只在 CPU 上证明判据与账本
接线，证明不了「共享卡上的邻居插队被真正挡住」。这个脚本把同一套代码（
`v09_model_forward.run_paired_acceptance` + `v09_from_run.decide`）放到**真卡**上跑一次，
把回执（含 `measurement` 块）落盘。

为什么单独写、不走 `--cli`：softmax 调用点需要注入候选入口，而驱动 CLI 没有注入形状；
这里自带一个 Triton softmax 作为候选，其余一行不改（调度/判据/回执/决定都走产品代码）。

跑法（远端 GPU 机，仓库树内）：

    CUDA_VISIBLE_DEVICES=7 python3 -m benchmarks.probes.probe_framework_paired \\
        --out /tmp/paired-softmax.json --rows 512 --embed 512 --classes 1024

CPU 也能跑（`--device cpu --rows 64`），只是读数不是性能证据。
"""
from __future__ import annotations

import argparse
import json
import platform
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmarks.drivers import v09_model_forward as forward
from benchmarks.drivers.adapters.softmax_head import SoftmaxHead
from benchmarks.drivers.framework import v09_from_run as from_run


def triton_softmax_entry():
    """候选入口：单行一个 program 的 fp32 归约 softmax，尾块掩码。"""
    import triton
    import triton.language as tl

    @triton.jit
    def _softmax_kernel(x_ptr, y_ptr, n_cols, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < n_cols
        x = tl.load(x_ptr + row * n_cols + offs, mask=mask, other=-float('inf'))
        x = x.to(tl.float32)
        x = x - tl.max(x)
        num = tl.exp(x)
        y = num / tl.sum(num)
        tl.store(y_ptr + row * n_cols + offs, y.to(tl.float16), mask=mask)

    def entry(logits):
        rows, cols = logits.shape
        block = triton.next_power_of_2(int(cols))
        out = torch.empty_like(logits)
        _softmax_kernel[(rows,)](logits, out, cols, BLOCK=block)
        return out

    return entry


def build_manifest(path, *, device, dtype, rows, embed, classes, seed, batches):
    generator = torch.Generator(device='cpu').manual_seed(seed)
    payload = []
    for _ in range(batches):
        x = torch.randn(rows, embed, generator=generator).tolist()
        payload.append({'x': x})
    manifest = {
        'model': {'device': device, 'dtype': dtype, 'embed_dim': embed,
                  'classes': classes, 'seed': seed},
        'atol': 2e-2, 'rtol': 2e-2,
        'kernel_p95_max_ms': 50.0, 'forward_p95_max_ms': 80.0,
        'batches': payload,
    }
    Path(path).write_text(json.dumps(manifest))
    return Path(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--dtype', default='float16')
    parser.add_argument('--rows', type=int, default=512)
    parser.add_argument('--embed', type=int, default=512)
    parser.add_argument('--classes', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--batches', type=int, default=2)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeat', type=int, default=30)
    parser.add_argument('--candidate', choices=('triton', 'torch'), default='triton',
                        help='triton = 真候选核；torch 只用于本地 CPU 冒烟（不是性能证据）')
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)

    entry = (triton_softmax_entry() if args.candidate == 'triton'
             else (lambda logits: F.softmax(logits, dim=-1)))

    def factory(implementation, manifest):
        return SoftmaxHead(implementation, manifest,
                           candidate=entry if implementation == 'candidate' else None)

    with tempfile.TemporaryDirectory() as tmp:
        manifest = build_manifest(Path(tmp) / 'inputs.json', device=args.device,
                                  dtype=args.dtype, rows=args.rows, embed=args.embed,
                                  classes=args.classes, seed=args.seed,
                                  batches=args.batches)
        candidate, reference, measurement = forward.run_paired_acceptance(
            factory, manifest, warmup=args.warmup, repeat=args.repeat,
            check_fallback=True)

    # 输入清单是按参数**生成**的临时文件，把它的路径写进回执等于写一条死后就失效的指针。
    # 换成自描述标记（参数 + 清单 sha 仍留在 `inputs_sha256`），回执因此可复算、可对账。
    marker = ('<generated:rows=%d,embed=%d,classes=%d,seed=%d,batches=%d,dtype=%s>'
              % (args.rows, args.embed, args.classes, args.seed, args.batches, args.dtype))
    for receipt in (candidate, reference):
        receipt['inputs'] = marker
        receipt['inputs_generated'] = True

    decision = from_run.decide(candidate, reference)
    receipt = dict(
        schema='operator-v09-framework-decision-v1',
        candidate_source={'run_dir': '<probe>', 'verification_round': 0,
                          'evidence_dir': '<probe>', 'source_hash': None,
                          'contract_hash': None,
                          'levels': {'L1': None, 'L2': None, 'L3': None}},
        decision=decision, next_action=from_run.next_action_module.next_action(
            dict(decision=decision, candidate=candidate, reference=reference)),
        candidate=candidate, reference=reference, measurement=measurement,
        environment=dict(platform=platform.platform(), python=platform.python_version(),
                         torch=torch.__version__,
                         gpu=(torch.cuda.get_device_name(0) if args.device == 'cuda'
                              else 'cpu'),
                         shape=dict(rows=args.rows, embed=args.embed,
                                    classes=args.classes, dtype=args.dtype),
                         # 输入清单是探针按这些参数**生成**的（不随仓库发行）：
                         # 没有 seed 与采样参数，这份回执就无法复算。
                         seed=args.seed, batches=args.batches, warmup=args.warmup,
                         repeat=args.repeat, candidate=args.candidate),
        note=('真机复跑：框架层成对交错测量。候选是探针自带的 Triton softmax，'
              '不经证据绑定 —— 这份回执证明测量栈，不构成算子交付。'))
    Path(args.out).write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')

    print(json.dumps(dict(
        decision=decision['decision'], reasons=decision.get('reasons'),
        gain_pct=decision.get('forward_gain_pct'),
        distinguishable=decision.get('distinguishable'),
        validity=measurement['overall_validity'],
        noise_band=measurement.get('noise_band'),
        pairing=measurement['pairing']['device_scope'],
        device_match=measurement['device_match'],
        forward_ms=dict(candidate=candidate['forward_ms']['p50'],
                        reference=reference['forward_ms']['p50']),
        kernel_ms=dict(candidate=candidate['kernel_ms']['p50'],
                       reference=reference['kernel_ms']['p50']),
        call_site=candidate['call_site'],
        arms={name: dict(validity=row['validity'], dispersion=row['dispersion'])
              for name, row in measurement['arms'].items()},
    ), ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
