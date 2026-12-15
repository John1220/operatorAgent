import torch
import triton
import triton.language as tl


@triton.jit
def _swiglu_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    g = tl.load(gate_ptr + offs, mask=mask).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask).to(tl.float32)
    # SiLU in fp32, round to BF16 first, then multiply
    s = g * tl.sigmoid(g)
    s = s.to(tl.bfloat16).to(tl.float32)
    y = (s * u).to(tl.bfloat16)
    tl.store(out_ptr + offs, y, mask=mask)


def kernel(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    assert gate.shape == up.shape
    out = torch.empty_like(gate)
    n_elements = gate.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK']),)
    _swiglu_kernel[grid](gate, up, out, n_elements, BLOCK=1024)
    return out
