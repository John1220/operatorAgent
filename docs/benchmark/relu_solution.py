import torch
import triton
import triton.language as tl

@triton.jit
def _relu_flat(x_ptr, y_ptr, total, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = off < total
    x = tl.load(x_ptr + off, mask=m, other=0.0)
    tl.store(y_ptr + off, tl.maximum(x, 0.0), mask=m)

@triton.jit
def _relu_kernel(x_ptr, y_ptr, n_rows, n_cols, sxn, sxc, syn, syc, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK + tl.arange(0, BLOCK)
    rmask = rows < n_rows
    cols = tl.arange(0, BLOCK)
    for c0 in range(0, n_cols, BLOCK):
        cc = c0 + cols
        m = rmask[:, None] & (cc < n_cols)[None, :]
        x = tl.load(x_ptr + rows[:, None] * sxn + cc[None, :] * sxc, mask=m, other=0.0)
        tl.store(y_ptr + rows[:, None] * syn + cc[None, :] * syc, tl.maximum(x, 0.0), mask=m)

def kernel(X):
    out = torch.empty(X.shape, dtype=X.dtype, device=X.device)
    n = X.numel()
    if n == 0:
        return out
    if X.is_contiguous() and out.is_contiguous():
        _relu_flat[(triton.cdiv(n, 32768),)](X, out, n, BLOCK=32768)
    else:
        r, c = X.shape
        _relu_kernel[(triton.cdiv(r, 32),)](X, out, r, c, X.stride(0), X.stride(1), out.stride(0), out.stride(1), BLOCK=32)
    return out


import torch as _kb_torch
class ModelNew(_kb_torch.nn.Module):
    def forward(self, x):
        return kernel(x)
