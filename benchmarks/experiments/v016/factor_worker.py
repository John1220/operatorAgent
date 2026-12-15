"""Remote isolated comparison: each variant alternates directly with P3.5."""
import argparse
import importlib.util
import json
from pathlib import Path
import statistics
import time

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.inference_mode()
def run(n, causal, modules, profile, *, single=False, flush=False, seed=1640):
    torch.manual_seed(seed)
    q, k, v = [torch.randn((1, 16, n, 128), dtype=torch.float16, device='cuda') for _ in range(3)]
    ref = sdpa(q, k, v, is_causal=causal)
    calls = {name: (lambda m=m: m.kernel(Q=q, K=k, V=v, causal=causal)) for name, m in modules.items()}
    for fn in calls.values():
        torch.testing.assert_close(fn(), ref, atol=3e-4, rtol=1e-2)
        for _ in range(20):
            fn()
    torch.cuda.synchronize()
    if profile:
        torch.cuda.cudart().cudaProfilerStart()
        for fn in calls.values():
            fn()
            torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return
    repeat = 1 if single else 32768 // n
    scratch = torch.empty(256 << 20, device='cuda', dtype=torch.uint8) if flush else None
    start = time.monotonic()
    pairs = {}
    for key in list(calls)[1:]:
        rows = []
        for i in range(20):
            order = 'ABBA' if i % 2 == 0 else 'BAAB'
            times = []
            for x in order:
                if scratch is not None:
                    scratch.zero_()
                times.append(timer.batch(calls['base' if x == 'A' else key], repeat))
            a, b = [statistics.mean(t for t, x in zip(times, order) if x == label) for label in 'AB']
            rows.append(dict(order=order, us=times, base_us=a, candidate_us=b, ratio=a/b))
        pairs[key] = rows
    return dict(length=n, causal=causal, repeat=repeat, pairs=pairs, seed=seed, timing_s=time.monotonic()-start)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--profile', action='store_true')
    p.add_argument('--causal', action='store_true')
    p.add_argument('names', nargs='+')
    p.add_argument('--cache-pair', action='store_true')
    p.add_argument('--primary', action='store_true')
    p.add_argument('--seed', type=int, default=1640)
    args = p.parse_args()
    timer = load('baseline_worker')
    kernels = {name: load(name) for name in args.names}
    if args.primary:
        print(json.dumps([run(4096, args.causal, kernels, False, seed=args.seed)]))
    elif args.cache_pair:
        print(json.dumps([run(4096, False, kernels, False, single=True, flush=f) for f in (False, True)]))
    elif args.profile:
        run(4096, args.causal, kernels, True)
    else:
        print(json.dumps([run(n, c, kernels, False) for n in (4096, 2048, 1024) for c in (False, True)]))
