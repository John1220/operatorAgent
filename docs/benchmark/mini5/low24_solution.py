import torch
import triton
import triton.language as tl


@triton.jit
def _log_softmax_last_dim_kernel(
    X,
    Y,
    row_offsets,
    row_stride,
    N,
    x_stride_n,
    y_stride_row,
    y_stride_n,
    USE_OFFSETS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)

    if USE_OFFSETS:
        row_off = tl.load(row_offsets + row)
    else:
        row_off = row.to(tl.int64) * row_stride

    offsets = tl.arange(0, BLOCK)

    m_i = -float("inf")
    s_i = 0.0

    for start in range(0, N, BLOCK):
        cols = start + offsets
        mask = cols < N
        x = tl.load(
            X + row_off + cols.to(tl.int64) * x_stride_n,
            mask=mask,
            other=-float("inf"),
        )
        m_new = tl.maximum(m_i, tl.max(x, axis=0))
        s_i = s_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m_i = m_new

    lse = m_i + tl.log(s_i)

    y_row = row.to(tl.int64) * y_stride_row
    for start in range(0, N, BLOCK):
        cols = start + offsets
        mask = cols < N
        x = tl.load(
            X + row_off + cols.to(tl.int64) * x_stride_n,
            mask=mask,
            other=0.0,
        )
        tl.store(
            Y + y_row + cols.to(tl.int64) * y_stride_n,
            x - lse,
            mask=mask,
        )


def kernel(X):
    if X.numel() == 0:
        return torch.empty_like(X)

    N = X.shape[-1]
    M = X.numel() // N
    Y = torch.empty(X.shape, dtype=X.dtype, device=X.device)

    if X.is_contiguous():
        use_offsets = False
        row_stride = N
        row_offsets = X
    elif X.dim() == 2:
        use_offsets = False
        row_stride = X.stride(0)
        row_offsets = X
    else:
        use_offsets = True
        row_stride = 0
        idx = torch.arange(M, dtype=torch.int64, device=X.device)
        row_offsets = torch.zeros(M, dtype=torch.int64, device=X.device)
        for d in range(X.dim() - 2, -1, -1):
            size = X.shape[d]
            if size != 1:
                row_offsets += (idx % size) * X.stride(d)
                idx //= size

    BLOCK = min(4096, triton.next_power_of_2(N))
    num_warps = 4 if BLOCK <= 1024 else 8

    _log_softmax_last_dim_kernel[(M,)](
        X,
        Y,
        row_offsets,
        row_stride,
        N,
        X.stride(-1),
        N,
        1,
        USE_OFFSETS=use_offsets,
        BLOCK=BLOCK,
        num_warps=num_warps,
    )
    return Y


import torch as _torch
class ModelNew(_torch.nn.Module):
    def forward(self, *args):
        return kernel(*args)
