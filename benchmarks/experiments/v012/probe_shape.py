"""Measure the production L3 timing budget per candidate shape on H20.

Run on the card, next to a copy of `remote_scripts/run_kernel.py` and the candidate
source under test. Writes `shape-probe.json` in the working directory.

Uses the runner's own `_timed_runs` / `_resolve_counts` so the numbers carry the
same口径 as production L3 (CUDA events + 256 MiB L2 flush, time-budgeted counts).
`dominance_legacy` is the column production reads: the H20 `launch_floor_us`
constant (20.24 us, idle-GPU event window, no flush) from `hardware_caps`. The
floor measured here is informational only — production L3 reads the constant
unless a versioned CUDA ruler profile is explicitly enabled.
"""
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'remote_scripts'))
from run_kernel import _resolve_counts, _timed_runs  # noqa: E402

FLOOR_LEGACY_US = 20.24
SHAPES = [(1, 2048), (1024, 2048), (8192, 2048), (16384, 2048), (32768, 2048)]


def eager(x, w, eps):
    v = x.float()
    return w * (v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def measure(fn, args):
    warmup, repeat = _resolve_counts(lambda: fn(*args), 10, 30, True)
    times = _timed_runs(lambda: fn(*args), repeat, True, flush_l2=True)
    times.sort()
    median = statistics.median(times)
    return dict(median_ms=median, median_us=median * 1000.0,
                p25_us=times[len(times) // 4] * 1000.0,
                p95_us=times[int(len(times) * 0.95)] * 1000.0,
                runs=len(times), warmup=warmup, repeat=repeat,
                dispersion_iqr_over_median=(times[int(len(times) * 0.75)] - times[len(times) // 4])
                / median if median else None,
                max_over_median=times[-1] / median if median else None)


def floors():
    """Both口径 of the dispatch floor, for reference only."""
    x = torch.zeros(1, device='cuda')
    y = torch.zeros(1, device='cuda')
    for _ in range(20):
        y.copy_(x)
    torch.cuda.synchronize()
    samples = []
    for _ in range(200):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        y.copy_(x)
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)
    samples.sort()
    no_flush = dict(median_us=statistics.median(samples), min_us=samples[0],
                    p95_us=samples[int(len(samples) * 0.95)])
    flushed = []
    for _ in range(200):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        y.copy_(x)
        end.record()
        torch.cuda.synchronize()
        flushed.append(start.elapsed_time(end) * 1000.0)
    flushed.sort()
    return dict(no_flush=no_flush, flush=dict(median_us=statistics.median(flushed),
                                              min_us=flushed[0],
                                              p95_us=flushed[int(len(flushed) * 0.95)]))


def dominance(net_us, floor_us):
    return floor_us / (floor_us + net_us)


def main(candidate_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location('agent_candidate', candidate_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.set_num_threads(1)
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  floors=floors(), shapes=[])
    for m, n in SHAPES:
        x = torch.randn(m, n, device='cuda', dtype=torch.bfloat16)
        w = torch.randn(n, device='cuda', dtype=torch.bfloat16)
        with torch.no_grad():
            got = module.kernel(x, w)
            want = eager(x, w, 1e-6)
            max_abs = float((got.float() - want.float()).abs().max())
            agent = measure(module.kernel, (x, w))
            base = measure(lambda a, b: eager(a, b, 1e-6), (x, w))
        row = dict(shape=[m, n], agent=agent, eager=base,
                   speedup=base['median_ms'] / agent['median_ms'],
                   max_abs=max_abs,
                   dominance_legacy=dominance(agent['median_us'], FLOOR_LEGACY_US),
                   dominance_flush=dominance(agent['median_us'], report['floors']['flush']['p95_us']))
        report['shapes'].append(row)
        print(json.dumps(row), flush=True)
        del x, w, got, want
        torch.cuda.empty_cache()
    print(json.dumps(report, indent=2))
    with open('shape-probe.json', 'w') as f:
        json.dump(report, f, indent=2)


if __name__ == '__main__':
    main(sys.argv[1])
