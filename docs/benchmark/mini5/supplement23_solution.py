import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(
    x_ptr,
    out_ptr,
    N,
    stride_xm,
    stride_xn,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)

    x_row = x_ptr + row * stride_xm
    out_row = out_ptr + row * N

    offsets = tl.arange(0, BLOCK_SIZE)

    row_max = -float("inf")
    row_sum = 0.0

    for start in range(0, N, BLOCK_SIZE):
        cols = start + offsets
        mask = cols < N
        x = tl.load(x_row + cols * stride_xn, mask=mask, other=-float("inf"))

        chunk_max = tl.max(x, axis=0)
        new_max = tl.maximum(row_max, chunk_max)

        row_sum = row_sum * tl.exp(row_max - new_max)
        row_sum += tl.sum(tl.exp(x - new_max), axis=0)
        row_max = new_max

    inv_sum = 1.0 / row_sum

    for start in range(0, N, BLOCK_SIZE):
        cols = start + offsets
        mask = cols < N
        x = tl.load(x_row + cols * stride_xn, mask=mask, other=-float("inf"))
        y = tl.exp(x - row_max) * inv_sum
        tl.store(out_row + cols, y, mask=mask)


def kernel(X):
    M, N = X.shape
    out = torch.empty((M, N), device=X.device, dtype=torch.float32)
    _softmax_kernel[(M,)](
        X,
        out,
        N,
        X.stride(0),
        X.stride(1),
        BLOCK_SIZE=4096,
        num_warps=8,
    )
    return out


import torch as _torch
class ModelNew(_torch.nn.Module):
    def forward(self, *args):
        return kernel(*args)
