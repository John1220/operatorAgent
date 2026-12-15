import triton
import triton.language as tl
import torch


@triton.jit
def _swiglu_bf16_kernel(
    gate_ptr, up_ptr, out_ptr,
    numel,
    stride_g_row, stride_u_row, stride_o_row,  # 元素单位步长，按运行时张量独立读取
    N: tl.constexpr,          # 每行元素数（6144）
    BLOCK: tl.constexpr,
):
    # 算法：逐元素 SwiGLU。FP32 计算 SiLU(gate)，先舍入为 BF16，再与 up 相乘，输出 BF16。
    pid = tl.program_id(axis=0)
    row = pid // tl.cdiv(N, BLOCK)          # 行号（batch*seq 平铺）
    col0 = (pid % tl.cdiv(N, BLOCK)) * BLOCK
    offs = col0 + tl.arange(0, BLOCK)
    mask = offs < N
    # ptr/stride 初始化：输入输出各自 stride，支持非连续布局
    g_ptrs = gate_ptr + row * stride_g_row + offs
    u_ptrs = up_ptr + row * stride_u_row + offs
    o_ptrs = out_ptr + row * stride_o_row + offs

    g = tl.load(g_ptrs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(u_ptrs, mask=mask, other=0.0)
    # FP32 SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    silu = g / (1.0 + tl.exp(-g))
    # 先舍入到 BF16（冻结语义：舍入发生在乘 up 之前），再在 FP32 中与 up 相乘
    silu_bf16 = silu.to(tl.bfloat16)
    out = (silu_bf16.to(tl.float32) * u.to(tl.float32)).to(tl.bfloat16)
    tl.store(o_ptrs, out, mask=mask)


def kernel(gate, up):
    """SwiGLU: silu(gate)*up, BF16 输入输出，FP32 计算并按契约先舍入后乘。"""
    assert gate.shape == up.shape
    M = gate.shape[0] * gate.shape[1]
    N = gate.shape[2]
    numel = M * N
    out = torch.empty_like(gate)
    # grid 与 stride 传递：按实际 .stride() 读取，元素单位
    sgr = gate.stride(1)
    sur = up.stride(1)
    sor = out.stride(1)
    BLOCK = 2048
    grid = (M * triton.cdiv(N, BLOCK),)
    _swiglu_bf16_kernel[grid](
        gate, up, out,
        numel,
        sgr, sur, sor,
        N=N,
        BLOCK=BLOCK,
    )
    return out
