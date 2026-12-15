"""H20 worker for paired CUDA-event timing or a separate one-launch NCU capture."""
import argparse
import importlib.util
import json
import statistics
from pathlib import Path

import torch
import triton
from torch.nn.functional import scaled_dot_product_attention as sdpa


def batch(fn, repeat):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeat):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / repeat


@torch.inference_mode()
def run(length, causal, target):
    torch.manual_seed(1640)
    shape = (1, 16, length, 128)
    q, k, v = [torch.randn(shape, dtype=torch.float16, device='cuda') for _ in range(3)]
    calls = dict(A=lambda: sdpa(q, k, v, is_causal=causal),
                 B=lambda: candidate.kernel(Q=q, K=k, V=v, causal=causal))
    ref, out = calls['A'](), calls['B']()
    assert out.shape == ref.shape and out.dtype == ref.dtype
    torch.testing.assert_close(out, ref, atol=3e-4, rtol=1e-2)
    for _ in range(20):
        calls['A']()
        calls['B']()
    torch.cuda.synchronize()
    if target:
        torch.cuda.cudart().cudaProfilerStart()
        calls[target]()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return
    repeat = max(8, 32768 // length)
    rounds = []
    for i in range(20):
        order = 'ABBA' if i % 2 == 0 else 'BAAB'
        values = [batch(calls[name], repeat) for name in order]
        a, b = [statistics.mean(t for t, name in zip(values, order) if name == which) for which in 'AB']
        rounds.append(dict(order=order, us=values, sdpa_us=a, triton_us=b, ratio=a/b))
    return dict(length=length, causal=causal, repeat=repeat, rounds=rounds,
                max_abs=(out-ref).abs().max().item())


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--target', choices=['A', 'B'])
    p.add_argument('--causal', action='store_true')
    args = p.parse_args()
    spec = importlib.util.spec_from_file_location('candidate', Path(__file__).with_name('candidate.py'))
    candidate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(candidate)
    if args.target:
        run(4096, args.causal, args.target)
    else:
        print(json.dumps(dict(torch=torch.__version__, triton=triton.__version__,
                              gpu=torch.cuda.get_device_name(), seed=1640,
                              cases=[run(n, c, None) for n in (4096, 2048, 1024)
                                     for c in (False, True)])))
