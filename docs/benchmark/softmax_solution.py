import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Out, n_cols, sx0, sx1, so0, so1, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    xp = X + row * sx0
    op = Out + row * so0
    offs = tl.arange(0, BLOCK)
    m = -float("inf")
    for c0 in range(0, n_cols, BLOCK):
        idx = c0 + offs
        v = tl.load(xp + idx * sx1, mask=idx < n_cols, other=-float("inf"))
        m = tl.maximum(m, tl.max(v, axis=0))
    s = 0.0
    for c0 in range(0, n_cols, BLOCK):
        idx = c0 + offs
        v = tl.load(xp + idx * sx1, mask=idx < n_cols, other=-float("inf"))
        s += tl.sum(tl.exp(v - m), axis=0)
    for c0 in range(0, n_cols, BLOCK):
        idx = c0 + offs
        mask = idx < n_cols
        v = tl.load(xp + idx * sx1, mask=mask, other=-float("inf"))
        tl.store(op + idx * so1, tl.exp(v - m) / s, mask=mask)


def kernel(X):
    assert X.dim() == 2
    Xc = X if X.is_contiguous() else X.contiguous()
    M, N = Xc.shape
    out = torch.empty_like(Xc)
    if M == 0 or N == 0:
        return out
    BLOCK = 1024
    if N < BLOCK:
        BLOCK = max(triton.next_power_of_2(N), 16)
    _softmax_kernel[(M,)](Xc, out, N, Xc.stride(0), Xc.stride(1), out.stride(0), out.stride(1), BLOCK=BLOCK)
    return out


import torch as _kb_torch
class ModelNew(_kb_torch.nn.Module):
    def forward(self, x):
        return kernel(x)
