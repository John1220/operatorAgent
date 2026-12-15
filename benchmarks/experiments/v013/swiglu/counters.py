"""Bracket exactly one real activation for ncu --profile-from-start off."""
import json
import sys
from pathlib import Path

import torch

from replay import digest


@torch.inference_mode()
def run(sha, arm):
    file = '4096-prefill.pt'
    spec = json.loads(Path('captures.json').read_bytes())[file]
    if digest(file) != spec['digest'] or digest('kernel.py') != sha:
        raise ValueError('Source or capture drift')
    from kernel import kernel
    gate, up = torch.load(file, weights_only=True, map_location='cuda')
    fn = kernel if arm == 'fusion' else lambda g, u: torch.nn.functional.silu(g)*u
    for _ in range(4):
        fn(gate, up)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    out = fn(gate, up)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    assert torch.equal(out, torch.nn.functional.silu(gate)*up)


if __name__ == '__main__':
    run(*sys.argv[1:])
