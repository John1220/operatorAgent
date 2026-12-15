import torch
import triton
import triton.language as tl


@triton.jit
def fused(G, U, Y, n, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    g = tl.load(G + idx, mask, 0.).to(tl.float32)
    u = tl.load(U + idx, mask, 0.).to(tl.float32)
    y = (((tl.sigmoid(g) * g)).to(tl.bfloat16).to(tl.float32) * u)
    tl.store(Y + idx, y.to(tl.bfloat16), mask)


def kernel(gate, up):
    y = torch.empty_like(gate)
    n = gate.numel()
    fused[(triton.cdiv(n, 1024),)](gate, up, y, n, BLOCK=1024, num_warps=4)
    return y
