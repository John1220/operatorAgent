import torch
import triton
import triton.language as tl


@triton.jit
def _relu_contiguous_kernel(
    X,
    Y,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask, other=0.0)
    y = tl.maximum(x, 0.0)
    tl.store(Y + offsets, y, mask=mask)


@triton.jit
def _relu_strided_2d_kernel(
    X,
    Y,
    n_cols,
    stride_row,
    stride_col,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements

    rows = offsets // n_cols
    cols = offsets - rows * n_cols

    input_offsets = rows.to(tl.int64) * stride_row + cols.to(tl.int64) * stride_col

    x = tl.load(X + input_offsets, mask=mask, other=0.0)
    y = tl.maximum(x, 0.0)
    tl.store(Y + offsets, y, mask=mask)


def kernel(X):
    output = torch.empty(
        X.shape,
        dtype=X.dtype,
        device=X.device,
    )

    n_elements = X.numel()
    if n_elements == 0:
        return output

    block = 4096
    grid = (triton.cdiv(n_elements, block),)

    if X.is_contiguous():
        _relu_contiguous_kernel[grid](
            X,
            output,
            n_elements,
            BLOCK=block,
            num_warps=8,
        )
    elif X.dim() == 2:
        _relu_strided_2d_kernel[grid](
            X,
            output,
            X.shape[1],
            X.stride(0),
            X.stride(1),
            n_elements,
            BLOCK=block,
            num_warps=8,
        )
    else:
        contiguous_x = X.contiguous()
        _relu_contiguous_kernel[grid](
            contiguous_x,
            output,
            n_elements,
            BLOCK=block,
            num_warps=8,
        )

    return output


import torch as _torch
class ModelNew(_torch.nn.Module):
    def forward(self, *args):
        return kernel(*args)
