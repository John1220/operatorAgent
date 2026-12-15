import torch
import triton
import triton.language as tl


@triton.jit
def _mm(A, B, C, M, N, K,
        sa_m, sa_k, sb_k, sb_n, sc_m, sc_n,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    ng = GM * num_n
    gid = pid // ng
    first_m = gid * GM
    gsize = min(num_m - first_m, GM)
    pid_m = first_m + ((pid % ng) % gsize)
    pid_n = (pid % ng) // gsize

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptrs = A + rm[:, None] * sa_m + rk[None, :] * sa_k
    b_ptrs = B + rk[:, None] * sb_k + rn[None, :] * sb_n
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        ko = k * BK
        a = tl.load(a_ptrs, mask=(rm[:, None] < M) & (rk[None, :] + ko < K), other=0.0)
        b = tl.load(b_ptrs, mask=(rk[:, None] + ko < K) & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a, b, input_precision="ieee")
        a_ptrs += BK * sa_k
        b_ptrs += BK * sb_k
    c_ptrs = C + rm[:, None] * sc_m + rn[None, :] * sc_n
    tl.store(c_ptrs, acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


def kernel(A, B):
    assert A.dim() == 2 and B.dim() == 2 and A.shape[1] == B.shape[0]
    M, K = A.shape
    N = B.shape[1]
    C = torch.empty((M, N), device=A.device, dtype=torch.float32)
    BM, BN, BK, GM = 128, 128, 32, 8
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _mm[grid](A, B, C, M, N, K,
              A.stride(0), A.stride(1), B.stride(0), B.stride(1), C.stride(0), C.stride(1),
              BM=BM, BN=BN, BK=BK, GM=GM, num_warps=8, num_stages=3)
    return C


import torch as _kb_torch
class ModelNew(_kb_torch.nn.Module):
    def forward(self, *args):
        return kernel(*args)
