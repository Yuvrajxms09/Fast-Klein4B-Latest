"""Blackwell SM120 FP8 FlashAttention (SageAttention2-style Smooth-K + FP8 QK/PV)."""

from __future__ import annotations

import math
import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton


@triton.jit
def _k_mean_v_scale_kernel(
    k_ptr,
    v_ptr,
    k_mean_ptr,
    v_scale_ptr,
    seq_len,
    stride_ks,
    stride_kh,
    stride_vs,
    stride_vh,
    HEAD_DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Single-kernel per-head K mean (Smooth-K) and per-channel V amax/448."""
    bh = tl.program_id(0)
    offs_d = tl.arange(0, HEAD_DIM)
    k_sum = tl.zeros([HEAD_DIM], dtype=tl.float32)
    v_max = tl.zeros([HEAD_DIM], dtype=tl.float32)

    k_base = k_ptr + bh * stride_kh
    v_base = v_ptr + bh * stride_vh
    for start_s in range(0, seq_len, BLOCK_S):
        offs_s = start_s + tl.arange(0, BLOCK_S)
        mask_s = offs_s < seq_len
        k_blk = tl.load(
            k_base + offs_s[:, None] * stride_ks + offs_d[None, :],
            mask=mask_s[:, None],
            other=0.0,
        ).to(tl.float32)
        v_blk = tl.load(
            v_base + offs_s[:, None] * stride_vs + offs_d[None, :],
            mask=mask_s[:, None],
            other=0.0,
        ).to(tl.float32)
        k_sum += tl.sum(k_blk, axis=0)
        v_max = tl.maximum(v_max, tl.max(tl.abs(v_blk), axis=0))

    tl.store(k_mean_ptr + bh * HEAD_DIM + offs_d, k_sum / seq_len)
    tl.store(v_scale_ptr + bh * HEAD_DIM + offs_d, tl.maximum(v_max * (1.0 / 448.0), 1e-6))


@triton.jit
def _quantize_qkv_fp8_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    k_mean_ptr,
    q_fp8_ptr,
    k_fp8_ptr,
    vt_fp8_ptr,
    q_scale_ptr,
    k_scale_ptr,
    v_scale_ptr,
    seq_len,
    seq_pad,
    stride_qs,
    stride_qh,
    stride_ks,
    stride_kh,
    stride_vs,
    stride_vh,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused per-block Q/K FP8 quantization (with Smooth-K) + V transpose FP8 quant."""
    pid_blk = tl.program_id(0)
    bh = tl.program_id(1)
    num_m_blocks = tl.cdiv(seq_len, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    if pid_blk < num_m_blocks:
        offs_m = pid_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < seq_len
        q_ptrs = q_ptr + bh * stride_qh + offs_m[:, None] * stride_qs + offs_d[None, :]
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
        q_amax = tl.max(tl.abs(q))
        q_s = tl.maximum(q_amax * (1.0 / 448.0), 1e-6)
        q_q = (q / q_s).to(tl.float8e4nv)
        out_ptrs = (
            q_fp8_ptr
            + bh * (seq_pad * HEAD_DIM)
            + offs_m[:, None] * HEAD_DIM
            + offs_d[None, :]
        )
        tl.store(out_ptrs, q_q)
        tl.store(q_scale_ptr + bh * num_m_blocks + pid_blk, q_s)
    else:
        n_blk = pid_blk - num_m_blocks
        num_n_blocks = tl.cdiv(seq_len, BLOCK_N)
        offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < seq_len
        k_mean = tl.load(k_mean_ptr + bh * HEAD_DIM + offs_d).to(tl.float32)
        k_ptrs = k_ptr + bh * stride_kh + offs_n[:, None] * stride_ks + offs_d[None, :]
        k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
        k = tl.where(mask_n[:, None], k - k_mean[None, :], 0.0)
        k_amax = tl.max(tl.abs(k))
        k_s = tl.maximum(k_amax * (1.0 / 448.0), 1e-6)
        k_q = (k / k_s).to(tl.float8e4nv)
        k_out_ptrs = (
            k_fp8_ptr
            + bh * (seq_pad * HEAD_DIM)
            + offs_n[:, None] * HEAD_DIM
            + offs_d[None, :]
        )
        tl.store(k_out_ptrs, k_q)
        tl.store(k_scale_ptr + bh * num_n_blocks + n_blk, k_s)

        v_s = tl.load(v_scale_ptr + bh * HEAD_DIM + offs_d).to(tl.float32)
        v_ptrs = v_ptr + bh * stride_vh + offs_n[:, None] * stride_vs + offs_d[None, :]
        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
        v_q = (v / v_s[None, :]).to(tl.float8e4nv)
        vt_out_ptrs = (
            vt_fp8_ptr
            + bh * (HEAD_DIM * seq_pad)
            + offs_d[:, None] * seq_pad
            + offs_n[None, :]
        )
        tl.store(vt_out_ptrs, tl.trans(v_q))


@triton.jit
def _fp8_flash_fwd_kernel(
    q_fp8_ptr,
    k_fp8_ptr,
    vt_fp8_ptr,
    q_scale_ptr,
    k_scale_ptr,
    v_scale_ptr,
    out_ptr,
    seq_len,
    seq_pad,
    stride_os,
    stride_oh,
    sm_scale_log2: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    num_m_blocks = tl.cdiv(seq_len, BLOCK_M)
    num_n_blocks = tl.cdiv(seq_len, BLOCK_N)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = (
        q_fp8_ptr
        + bh * (seq_pad * HEAD_DIM)
        + offs_m[:, None] * HEAD_DIM
        + offs_d[None, :]
    )
    q = tl.load(q_ptrs)
    q_s = tl.load(q_scale_ptr + bh * num_m_blocks + pid_m) * sm_scale_log2

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    k_base = k_fp8_ptr + bh * (seq_pad * HEAD_DIM)
    vt_base = vt_fp8_ptr + bh * (HEAD_DIM * seq_pad)
    ks_base = k_scale_ptr + bh * num_n_blocks

    for n_blk in range(0, num_n_blocks):
        start_n = n_blk * BLOCK_N
        k_ptrs = k_base + (start_n + offs_n[None, :]) * HEAD_DIM + offs_d[:, None]
        k_t = tl.load(k_ptrs)
        k_s = tl.load(ks_base + n_blk)
        qk = tl.dot(q, k_t, out_dtype=tl.float32) * (q_s * k_s)
        if start_n + BLOCK_N > seq_len:
            qk = tl.where((start_n + offs_n[None, :]) < seq_len, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        l_ij = tl.sum(p, 1)
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]

        p_fp8 = (p * 448.0).to(tl.float8e4nv)
        vt_ptrs = vt_base + offs_d[:, None] * seq_pad + (start_n + offs_n[None, :])
        v_t = tl.load(vt_ptrs)
        acc = tl.dot(p_fp8, tl.trans(v_t), acc, out_dtype=tl.float32)
        m_i = m_ij

    v_s = tl.load(v_scale_ptr + bh * HEAD_DIM + offs_d).to(tl.float32)
    out = (acc * (v_s[None, :] * (1.0 / 448.0))) / l_i[:, None]
    out_ptrs = out_ptr + bh * stride_oh + offs_m[:, None] * stride_os + offs_d[None, :]
    tl.store(out_ptrs, out.to(tl.bfloat16), mask=(offs_m < seq_len)[:, None])


@triton_op("klein::triton_fp8_attention", mutates_args={})
def triton_fp8_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> torch.Tensor:
    """SageAttention2-style FP8 FlashAttention for [1, S, H, 128] BF16 tensors."""
    batch, seq_len, heads, head_dim = query.shape
    if batch != 1 or head_dim != 128 or query.dtype != torch.bfloat16:
        raise ValueError(
            f"triton_fp8_attention requires [1, S, H, 128] BF16, got {tuple(query.shape)} {query.dtype}"
        )
    BLOCK_M = 64
    BLOCK_N = 64
    num_m_blocks = triton.cdiv(seq_len, BLOCK_M)
    num_n_blocks = triton.cdiv(seq_len, BLOCK_N)
    seq_pad = max(num_m_blocks * BLOCK_M, num_n_blocks * BLOCK_N)
    bh = batch * heads

    k_mean = torch.empty((bh, head_dim), device=query.device, dtype=torch.float32)
    v_scale = torch.empty((bh, head_dim), device=query.device, dtype=torch.float32)
    wrap_triton(_k_mean_v_scale_kernel)[(bh,)](
        key,
        value,
        k_mean,
        v_scale,
        seq_len,
        key.stride(1),
        key.stride(2),
        value.stride(1),
        value.stride(2),
        HEAD_DIM=head_dim,
        BLOCK_S=64,
        num_warps=4,
    )

    q_fp8 = torch.empty((bh, seq_pad, head_dim), device=query.device, dtype=torch.float8_e4m3fn)
    k_fp8 = torch.empty((bh, seq_pad, head_dim), device=query.device, dtype=torch.float8_e4m3fn)
    vt_fp8 = torch.empty((bh, head_dim, seq_pad), device=query.device, dtype=torch.float8_e4m3fn)
    q_scale = torch.empty((bh, num_m_blocks), device=query.device, dtype=torch.float32)
    k_scale = torch.empty((bh, num_n_blocks), device=query.device, dtype=torch.float32)

    wrap_triton(_quantize_qkv_fp8_kernel)[(num_m_blocks + num_n_blocks, bh)](
        query,
        key,
        value,
        k_mean,
        q_fp8,
        k_fp8,
        vt_fp8,
        q_scale,
        k_scale,
        v_scale,
        seq_len,
        seq_pad,
        query.stride(1),
        query.stride(2),
        key.stride(1),
        key.stride(2),
        value.stride(1),
        value.stride(2),
        HEAD_DIM=head_dim,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        num_warps=4,
    )

    out = torch.empty_like(query)
    sm_scale_log2 = (1.0 / math.sqrt(head_dim)) * 1.4426950408889634
    wrap_triton(_fp8_flash_fwd_kernel)[(num_m_blocks, bh)](
        q_fp8,
        k_fp8,
        vt_fp8,
        q_scale,
        k_scale,
        v_scale,
        out,
        seq_len,
        seq_pad,
        out.stride(1),
        out.stride(2),
        sm_scale_log2=sm_scale_log2,
        HEAD_DIM=head_dim,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        num_warps=4,
        num_stages=3,
    )
    return out
