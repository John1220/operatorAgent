import torch
import triton
import triton.language as tl

@triton.jit
def _relu_kernel(X, Y, n_elem, M, N, sx0, sx1, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    r = offs // N
    c = offs % N
    x = tl.load(X + r * sx0 + c * sx1, mask=mask, other=0.0)
    y = tl.maximum(x, 0.0)
    tl.store(Y + offs, y, mask=mask)

def kernel(X):
    Y = torch.empty_like(X)
    M, N = X.shape[0], X.shape[1]
    n_elem = M * N
    BLOCK = 1024
    grid = (triton.cdiv(n_elem, BLOCK),)
    _relu_kernel[grid](X, Y, n_elem, M, N, X.stride(0), X.stride(1), BLOCK=BLOCK)
    return Y

import torch as _kb_torch
class ModelNew(_kb_torch.nn.Module):
    def forward(self, x):
        return kernel(x)
