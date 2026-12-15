import math

import torch
import triton
import triton.language as tl


@triton.jit
def _flash_attn_fwd(
    Q, K, V, O,
    seq_len, num_heads,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_km, stride_kd,
    stride_vb, stride_vh, stride_vm, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    scale,
    CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    start_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    batch = pid_bh // num_heads
    head = pid_bh % num_heads

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_mask = offs_m < seq_len

    q_ptrs = (
        Q
        + batch * stride_qb
        + head * stride_qh
        + offs_m[:, None] * stride_qm
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)

    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    if CAUSAL:
        hi = start_m * BLOCK_M + BLOCK_M
    else:
        hi = seq_len

    qk_scale = scale * 1.4426950408889634

    for start_n in range(0, hi, BLOCK_N):
        n_idx = start_n + offs_n
        k_mask = n_idx < seq_len

        k_ptrs = (
            K
            + batch * stride_kb
            + head * stride_kh
            + n_idx[:, None] * stride_km
            + offs_d[None, :] * stride_kd
        )
        k = tl.load(k_ptrs, mask=k_mask[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k)) * qk_scale

        if CAUSAL:
            valid = (offs_m[:, None] >= n_idx[None, :]) & k_mask[None, :]
        else:
            valid = k_mask[None, :]

        qk = tl.where(valid, qk, -1.0e6)

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.exp2(qk - m_ij[:, None])
        alpha = tl.exp2(m_i - m_ij)

        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]

        v_ptrs = (
            V
            + batch * stride_vb
            + head * stride_vh
            + n_idx[:, None] * stride_vm
            + offs_d[None, :] * stride_vd
        )
        v = tl.load(v_ptrs, mask=k_mask[:, None], other=0.0)

        acc = tl.dot(p.to(tl.float16), v, acc)
        m_i = m_ij

    acc = acc / l_i[:, None]

    o_ptrs = (
        O
        + batch * stride_ob
        + head * stride_oh
        + offs_m[:, None] * stride_om
        + offs_d[None, :] * stride_od
    )
    tl.store(o_ptrs, acc.to(tl.float16), mask=q_mask[:, None])


def kernel(K, Q, V, causal):
    batch, num_heads, seq_len, head_dim = Q.shape

    out = torch.empty(
        (batch, num_heads, seq_len, head_dim),
        dtype=torch.float16,
        device=Q.device,
    )

    if seq_len <= 1024:
        block_m = 64
        block_n = 64
        num_warps = 4
        num_stages = 3
    else:
        block_m = 128
        block_n = 64
        num_warps = 8
        num_stages = 3

    grid = (triton.cdiv(seq_len, block_m), batch * num_heads)

    _flash_attn_fwd[grid](
        Q, K, V, out,
        seq_len, num_heads,
        Q.stride(0), Q.stride(1), Q.stride(2), Q.stride(3),
        K.stride(0), K.stride(1), K.stride(2), K.stride(3),
        V.stride(0), V.stride(1), V.stride(2), V.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        1.0 / math.sqrt(head_dim),
        CAUSAL=bool(causal),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    return out
