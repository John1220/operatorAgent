"""Remote secondary check on a sealed prefill candidate, outside host acceptance."""
import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


def measure(kernel, length, causal, *, stress=False):
    shape = (1, 16, length, 128)
    q, k, v = [torch.randn(shape, device='cuda', dtype=torch.float16) for _ in range(3)]
    if stress:
        q.fill_(4)
        k.fill_(-4)
        v.fill_(1)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    if stress and not torch.allclose(ref, torch.ones_like(ref), atol=3e-4, rtol=1e-2):
        raise RuntimeError('Unexpected SDPA reference')
    kernel(K=k, Q=q, V=v, causal=causal)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = kernel(K=k, Q=q, V=v, causal=causal)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    assert out.shape == ref.shape and out.dtype == ref.dtype
    close = torch.isclose(out.float(), ref.float(), atol=3e-4, rtol=1e-2)
    nonfinite = int((~torch.isfinite(out)).sum())
    return dict(nonfinite=nonfinite, length=length, causal=causal, peak_extra_bytes=peak,
                dense_fp16_bytes=16*length**2*2, output_bytes=out.numel()*out.element_size(),
                mismatches=int((~close).sum()), max_abs=None if nonfinite else float((out.float()-ref.float()).abs().max()))


if __name__ == '__main__':
    spec = importlib.util.spec_from_file_location('candidate', Path(__file__).with_name('candidate.py'))
    candidate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(candidate)
    if sys.argv[1:] == ['--stress']:
        print(json.dumps([measure(candidate.kernel, n, False, stress=True) for n in (1024, 1025)]))
        raise SystemExit(0)
    seed, lengths = {
        (): (1601, (1024, 1537, 4096)),
        ('--holdout',): (1603, (1025, 1984, 3072)),
        ('--fresh',): (1635, (1001, 2049, 3584)),
    }[tuple(sys.argv[1:])]
    torch.manual_seed(seed)
    print(json.dumps([measure(candidate.kernel, length, causal)
                      for length in lengths for causal in (False, True)]))
