import torch
import triton
import triton.language as tl


@triton.jit
def _log_softmax_row(
    X, Y,
    stride_xm, stride_ym,
    N, BLOCK: tl.constexpr, ITERS: tl.constexpr,
):
    row = tl.program_id(0)
    xp = X + row.to(tl.int64) * stride_xm
    yp = Y + row.to(tl.int64) * stride_ym

    m = tl.full((BLOCK,), float("-inf"), tl.float32)
    for i in range(0, ITERS):
        cols = i * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(xp + cols, mask=cols < N, other=float("-inf")).to(tl.float32)
        m = tl.maximum(m, x)
    row_max = tl.max(m, axis=0)

    s = tl.zeros((BLOCK,), tl.float32)
    for i in range(0, ITERS):
        cols = i * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(xp + cols, mask=cols < N, other=0.0).to(tl.float32)
        e = tl.where(cols < N, tl.exp(x - row_max), 0.0)
        s += e
    row_sum = tl.sum(s, axis=0)
    log_sum = tl.log(row_sum)

    for i in range(0, ITERS):
        cols = i * BLOCK + tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(xp + cols, mask=mask, other=0.0).to(tl.float32)
        y = tl.where(mask, x - row_max - log_sum, 0.0)
        tl.store(yp + cols, y, mask=mask)


def kernel(X):
    X = X.contiguous()
    Y = torch.empty_like(X)
    N = X.shape[-1]
    M = X.numel() // N if N > 0 else 0
    if M == 0:
        return Y
    BLOCK = 1024
    ITERS = max(1, triton.cdiv(N, BLOCK))
    _log_softmax_row[(M,)](
        X, Y,
        X.stride(-2) if X.dim() > 1 else 0,
        Y.stride(-2) if Y.dim() > 1 else 0,
        N, BLOCK=BLOCK, ITERS=ITERS, num_warps=8,
    )
    return Y


import torch as _kb_torch
class ModelNew(_kb_torch.nn.Module):
    def forward(self, *args):
        return kernel(*args)
