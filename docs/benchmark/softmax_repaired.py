import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Out, n_cols, sx0, sx1, so0, so1, BLOCK: tl.constexpr):
    """Row-wise stable softmax along the last axis.

    X: (M, N) fp32, reduce over N. Padded lanes are excluded from max/sum
    and never stored. Multi-pass over N-sized chunks with FP32 accumulation.
    """
    row = tl.program_id(0)
    # 每行的起点：输入与输出各自按自己的行 stride 推进
    xp = X + row * sx0
    op = Out + row * so0
    offs = tl.arange(0, BLOCK)
    # 第一趟：逐块求全局最大值，初始为 -inf（max 的归约单位元）
    m = tl.full((1,), float("-inf"), tl.float32)
    for c0 in range(0, n_cols, BLOCK):
        idx = c0 + offs
        v = tl.load(xp + idx * sx1, mask=idx < n_cols, other=-float("inf"))
        m = tl.maximum(m, tl.max(v, axis=0))
    # 第二趟：累加各块 exp(x - max)；修复点：跨块必须累加，原实现每块覆盖 s
    s = tl.zeros((1,), tl.float32)
    for c0 in range(0, n_cols, BLOCK):
        idx = c0 + offs
        v = tl.load(xp + idx * sx1, mask=idx < n_cols, other=-float("inf"))
        s += tl.sum(tl.exp(v - m), axis=0)
    # 第三趟：归一化写回，按输出列 stride 存到独立的输出指针
    for c0 in range(0, n_cols, BLOCK):
        idx = c0 + offs
        mask = idx < n_cols
        v = tl.load(xp + idx * sx1, mask=mask, other=-float("inf"))
        tl.store(op + idx * so1, tl.exp(v - m) / s, mask=mask)


def kernel(X):
    assert X.dim() == 2
    M, N = X.shape
    # 输出与输入同 shape/dtype/device；输入非连续时按 stride 直读，不拷贝语义
    out = torch.empty_like(X)
    if M == 0 or N == 0:
        return out
    BLOCK = 1024
    if N < BLOCK:
        BLOCK = max(triton.next_power_of_2(N), 16)
    _softmax_kernel[(M,)](
        X, out, N,
        X.stride(0), X.stride(1),
        out.stride(0), out.stride(1),
        BLOCK=BLOCK,
    )
    return out