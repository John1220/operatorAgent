import triton
import triton.language as tl
import torch

@triton.jit
def _rmsnorm_row(x_ptr, w_ptr, y_ptr, row, stride_xm, stride_ym,
                 N, eps, CHUNK: tl.constexpr):
    # 复刻 torch RMSNorm FP32 mean(x^2) 的归约顺序, 保证逐位一致:
    # 128 个位置跨段顺序累加平方 -> 连续四元组从左到右 -> 32 项 warp 树形归约
    base = row * stride_xm
    lanes = tl.arange(0, 128)
    acc = tl.zeros((128,), dtype=tl.float32)
    nseg = tl.cdiv(N, 128)
    for k in range(nseg):
        # 位置 j 负责元素 j + k*128, 与 torch 跨段顺序分配一致; 掩码补 0 不改变部分和
        idx = k * 128 + lanes
        m = idx < N
        x = tl.load(x_ptr + base + idx, mask=m, other=0.0).to(tl.float32)
        acc = acc + x * x  # 段间顺序累加

    # 连续四元组从左到右相加: 组 g = ((a[4g]+a[4g+1])+a[4g+2])+a[4g+3]
    q = tl.reshape(acc, (32, 2, 2))
    e0, e1 = tl.split(q)        # e0 = a[4g], a[4g+2];  e1 = a[4g+1], a[4g+3]
    a0, a2 = tl.split(e0)
    a1, a3 = tl.split(e1)
    g = ((a0 + a1) + a2) + a3   # 连续四元组从左到右
    total = tl.sum(g, axis=0)   # 32 项 warp 树形归约

    ms = total / tl.cast(N, tl.float32)
    rstd = tl.rsqrt(ms + eps)
    cols = tl.arange(0, CHUNK)
    cmask = cols < N
    x = tl.load(x_ptr + base + cols, mask=cmask, other=0.0).to(tl.float32)
    xn = (x * rstd).to(tl.bfloat16)          # 归一化后先转 BF16
    w = tl.load(w_ptr + cols, mask=cmask, other=0.0)
    y = (xn.to(tl.float32) * w.to(tl.float32)).to(tl.bfloat16)
    tl.store(y_ptr + row * stride_ym + cols, y, mask=cmask)

@triton.jit
def _rmsnorm_kernel(x_ptr, w_ptr, y_ptr, M, stride_xm, stride_ym,
                    N, eps, CHUNK: tl.constexpr, ROWS: tl.constexpr):
    # 每块处理 ROWS 个独立行: 行间互不依赖, 增加 per-thread 在途 load (ILP);
    # 每行内部归约顺序与单行版逐位一致
    pid = tl.program_id(0)
    for i in tl.static_range(ROWS):
        row = pid * ROWS + i
        if row < M:
            _rmsnorm_row(x_ptr, w_ptr, y_ptr, row, stride_xm, stride_ym,
                         N, eps, CHUNK)

def kernel(X: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    M, N = X.shape
    Y = torch.empty_like(X)
    BLOCK = triton.next_power_of_2(N)
    ROWS: tl.constexpr = 2
    # 逐个读取运行时张量步长（元素单位），不假设连续
    _rmsnorm_kernel[(triton.cdiv(M, 2),)](X, weight, Y, M, X.stride(0), Y.stride(0),
                                          N, 1e-6, CHUNK=BLOCK, ROWS=ROWS, num_warps=4)
    return Y
