"""Fused Triton Q/K/V preparation kernels for Mistral-4 Multi-Head Latent Attention (MLA): folds interleaved or
rotate-half YaRN RoPE, the llama-4 logarithmic query scale, KV split/broadcast-concat and ``[B, S, H, D]`` flash
layout into two zero-saved-activation, 2D-tiled kernels (one for Q, one for K/V) with atomic-free backward passes."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_HEADS_PER_PROGRAM = 8


@triton.jit
def _llama4_scale(pos, beta, orig_max_pos, OUT_DTYPE: tl.constexpr):
    # Matches ``(1 + beta * torch.log(1 + torch.floor(pos / orig_max_pos))).to(out_dtype)``.
    scale = 1.0 + beta * tl.math.log(1.0 + tl.math.floor(pos.to(tl.float32) / orig_max_pos))
    return scale.to(OUT_DTYPE).to(tl.float32)


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "seq_len",
        "n_heads",
        "q_b_stride",
        "q_s_stride",
        "q_h_stride",
        "cos_b_stride",
        "cos_s_stride",
        "sin_b_stride",
        "sin_s_stride",
        "pos_b_stride",
        "pos_s_stride",
    ]
)
def _mla_q_prep_fwd_kernel(
    q_raw_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    q_out_ptr,
    n_tokens,
    seq_len,
    n_heads,
    q_b_stride,
    q_s_stride,
    q_h_stride,
    cos_b_stride,
    cos_s_stride,
    sin_b_stride,
    sin_s_stride,
    pos_b_stride,
    pos_s_stride,
    beta,
    orig_max_pos,
    D_NOPE: tl.constexpr,
    D_ROPE_HALF: tl.constexpr,
    D_NOPE_PAD: tl.constexpr,
    D_ROPE_HALF_PAD: tl.constexpr,
    ROPE_INTERLEAVE: tl.constexpr,
    H_TILE: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    if tok >= n_tokens:
        return
    h0 = tl.program_id(1).to(tl.int64) * H_TILE
    b = tok // seq_len
    s = tok - b * seq_len

    d_rope = 2 * D_ROPE_HALF
    d_qk = D_NOPE + d_rope
    out_dtype = q_out_ptr.dtype.element_ty
    pos = tl.load(pos_ptr + b * pos_b_stride + s * pos_s_stride)
    scale = _llama4_scale(pos, beta, orig_max_pos, out_dtype)

    ri = tl.arange(0, D_ROPE_HALF_PAD)
    rmask = ri < D_ROPE_HALF
    cos_base = cos_ptr + b * cos_b_stride + s * cos_s_stride
    sin_base = sin_ptr + b * sin_b_stride + s * sin_s_stride
    c0 = tl.load(cos_base + ri, mask=rmask, other=0.0).to(tl.float32)[None, :]
    s0 = tl.load(sin_base + ri, mask=rmask, other=0.0).to(tl.float32)[None, :]
    if ROPE_INTERLEAVE:
        c1 = c0
        s1 = s0
    else:
        c1 = tl.load(cos_base + D_ROPE_HALF + ri, mask=rmask, other=0.0).to(tl.float32)[None, :]
        s1 = tl.load(sin_base + D_ROPE_HALF + ri, mask=rmask, other=0.0).to(tl.float32)[None, :]

    h = h0 + tl.arange(0, H_TILE).to(tl.int64)
    hmask = (h < n_heads)[:, None]
    in_ptrs = q_raw_ptr + b * q_b_stride + s * q_s_stride + h[:, None] * q_h_stride
    out_ptrs = q_out_ptr + (tok * n_heads + h[:, None]) * d_qk

    ni = tl.arange(0, D_NOPE_PAD)[None, :]
    nmask = hmask & (ni < D_NOPE)
    q_nope = tl.load(in_ptrs + ni, mask=nmask, other=0.0).to(tl.float32)
    tl.store(out_ptrs + ni, (q_nope * scale).to(out_dtype), mask=nmask)

    rmask_2d = hmask & rmask[None, :]
    if ROPE_INTERLEAVE:
        r_all = tl.arange(0, 2 * D_ROPE_HALF_PAD)[None, :]
        r_full = tl.load(in_ptrs + D_NOPE + r_all, mask=hmask & (r_all < d_rope), other=0.0).to(tl.float32)
        q1, q2 = tl.split(tl.reshape(r_full, (H_TILE, D_ROPE_HALF_PAD, 2)))
    else:
        q1 = tl.load(in_ptrs + D_NOPE + ri[None, :], mask=rmask_2d, other=0.0).to(tl.float32)
        q2 = tl.load(in_ptrs + D_NOPE + D_ROPE_HALF + ri[None, :], mask=rmask_2d, other=0.0).to(tl.float32)

    r0 = (q1 * c0 - q2 * s0) * scale
    r1 = (q2 * c1 + q1 * s1) * scale
    tl.store(out_ptrs + D_NOPE + ri[None, :], r0.to(out_dtype), mask=rmask_2d)
    tl.store(out_ptrs + D_NOPE + D_ROPE_HALF + ri[None, :], r1.to(out_dtype), mask=rmask_2d)


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "seq_len",
        "n_heads",
        "dq_b_stride",
        "dq_s_stride",
        "dq_h_stride",
        "cos_b_stride",
        "cos_s_stride",
        "sin_b_stride",
        "sin_s_stride",
        "pos_b_stride",
        "pos_s_stride",
    ]
)
def _mla_q_prep_bwd_kernel(
    dq_out_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    dq_raw_ptr,
    n_tokens,
    seq_len,
    n_heads,
    dq_b_stride,
    dq_s_stride,
    dq_h_stride,
    cos_b_stride,
    cos_s_stride,
    sin_b_stride,
    sin_s_stride,
    pos_b_stride,
    pos_s_stride,
    beta,
    orig_max_pos,
    D_NOPE: tl.constexpr,
    D_ROPE_HALF: tl.constexpr,
    D_NOPE_PAD: tl.constexpr,
    D_ROPE_HALF_PAD: tl.constexpr,
    ROPE_INTERLEAVE: tl.constexpr,
    H_TILE: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    if tok >= n_tokens:
        return
    h0 = tl.program_id(1).to(tl.int64) * H_TILE
    b = tok // seq_len
    s = tok - b * seq_len

    d_rope = 2 * D_ROPE_HALF
    d_qk = D_NOPE + d_rope
    out_dtype = dq_raw_ptr.dtype.element_ty
    pos = tl.load(pos_ptr + b * pos_b_stride + s * pos_s_stride)
    scale = _llama4_scale(pos, beta, orig_max_pos, out_dtype)

    ri = tl.arange(0, D_ROPE_HALF_PAD)
    rmask = ri < D_ROPE_HALF
    cos_base = cos_ptr + b * cos_b_stride + s * cos_s_stride
    sin_base = sin_ptr + b * sin_b_stride + s * sin_s_stride
    c0 = tl.load(cos_base + ri, mask=rmask, other=0.0).to(tl.float32)[None, :]
    s0 = tl.load(sin_base + ri, mask=rmask, other=0.0).to(tl.float32)[None, :]
    if ROPE_INTERLEAVE:
        c1 = c0
        s1 = s0
    else:
        c1 = tl.load(cos_base + D_ROPE_HALF + ri, mask=rmask, other=0.0).to(tl.float32)[None, :]
        s1 = tl.load(sin_base + D_ROPE_HALF + ri, mask=rmask, other=0.0).to(tl.float32)[None, :]

    h = h0 + tl.arange(0, H_TILE).to(tl.int64)
    hmask = (h < n_heads)[:, None]
    in_ptrs = dq_out_ptr + b * dq_b_stride + s * dq_s_stride + h[:, None] * dq_h_stride
    out_ptrs = dq_raw_ptr + (tok * n_heads + h[:, None]) * d_qk

    ni = tl.arange(0, D_NOPE_PAD)[None, :]
    nmask = hmask & (ni < D_NOPE)
    dq_nope = tl.load(in_ptrs + ni, mask=nmask, other=0.0).to(tl.float32)
    tl.store(out_ptrs + ni, (dq_nope * scale).to(out_dtype), mask=nmask)

    rmask_2d = hmask & rmask[None, :]
    g0 = tl.load(in_ptrs + D_NOPE + ri[None, :], mask=rmask_2d, other=0.0).to(tl.float32) * scale
    g1 = tl.load(in_ptrs + D_NOPE + D_ROPE_HALF + ri[None, :], mask=rmask_2d, other=0.0).to(tl.float32) * scale
    dq1 = (g0 * c0 + g1 * s1).to(out_dtype)
    dq2 = (g1 * c1 - g0 * s0).to(out_dtype)

    if ROPE_INTERLEAVE:
        r_all = tl.arange(0, 2 * D_ROPE_HALF_PAD)[None, :]
        dq_interleaved = tl.reshape(tl.join(dq1, dq2), (H_TILE, 2 * D_ROPE_HALF_PAD))
        tl.store(out_ptrs + D_NOPE + r_all, dq_interleaved, mask=hmask & (r_all < d_rope))
    else:
        tl.store(out_ptrs + D_NOPE + ri[None, :], dq1, mask=rmask_2d)
        tl.store(out_ptrs + D_NOPE + D_ROPE_HALF + ri[None, :], dq2, mask=rmask_2d)


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "seq_len",
        "n_heads",
        "kv_b_stride",
        "kv_s_stride",
        "kv_h_stride",
        "kr_b_stride",
        "kr_s_stride",
        "cos_b_stride",
        "cos_s_stride",
        "sin_b_stride",
        "sin_s_stride",
    ]
)
def _mla_kv_prep_fwd_kernel(
    kv_raw_ptr,
    k_rot_raw_ptr,
    cos_ptr,
    sin_ptr,
    k_out_ptr,
    v_out_ptr,
    n_tokens,
    seq_len,
    n_heads,
    kv_b_stride,
    kv_s_stride,
    kv_h_stride,
    kr_b_stride,
    kr_s_stride,
    cos_b_stride,
    cos_s_stride,
    sin_b_stride,
    sin_s_stride,
    D_NOPE: tl.constexpr,
    D_ROPE_HALF: tl.constexpr,
    D_V: tl.constexpr,
    D_NOPE_PAD: tl.constexpr,
    D_ROPE_HALF_PAD: tl.constexpr,
    D_V_PAD: tl.constexpr,
    ROPE_INTERLEAVE: tl.constexpr,
    H_TILE: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    if tok >= n_tokens:
        return
    h0 = tl.program_id(1).to(tl.int64) * H_TILE
    b = tok // seq_len
    s = tok - b * seq_len

    d_rope = 2 * D_ROPE_HALF
    d_qk = D_NOPE + d_rope
    out_dtype = k_out_ptr.dtype.element_ty

    ri = tl.arange(0, D_ROPE_HALF_PAD)
    rmask = ri < D_ROPE_HALF
    cos_base = cos_ptr + b * cos_b_stride + s * cos_s_stride
    sin_base = sin_ptr + b * sin_b_stride + s * sin_s_stride
    c0 = tl.load(cos_base + ri, mask=rmask, other=0.0).to(tl.float32)
    s0 = tl.load(sin_base + ri, mask=rmask, other=0.0).to(tl.float32)
    if ROPE_INTERLEAVE:
        c1 = c0
        s1 = s0
    else:
        c1 = tl.load(cos_base + D_ROPE_HALF + ri, mask=rmask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_base + D_ROPE_HALF + ri, mask=rmask, other=0.0).to(tl.float32)

    kr_base = k_rot_raw_ptr + b * kr_b_stride + s * kr_s_stride
    if ROPE_INTERLEAVE:
        r_all = tl.arange(0, 2 * D_ROPE_HALF_PAD)
        kr_full = tl.load(kr_base + r_all, mask=r_all < d_rope, other=0.0).to(tl.float32)
        k1, k2 = tl.split(tl.reshape(kr_full, (D_ROPE_HALF_PAD, 2)))
    else:
        k1 = tl.load(kr_base + ri, mask=rmask, other=0.0).to(tl.float32)
        k2 = tl.load(kr_base + D_ROPE_HALF + ri, mask=rmask, other=0.0).to(tl.float32)
    kr0 = tl.broadcast_to((k1 * c0 - k2 * s0).to(out_dtype)[None, :], (H_TILE, D_ROPE_HALF_PAD))
    kr1 = tl.broadcast_to((k2 * c1 + k1 * s1).to(out_dtype)[None, :], (H_TILE, D_ROPE_HALF_PAD))

    h = h0 + tl.arange(0, H_TILE).to(tl.int64)
    hmask = (h < n_heads)[:, None]
    kv_ptrs = kv_raw_ptr + b * kv_b_stride + s * kv_s_stride + h[:, None] * kv_h_stride
    k_ptrs = k_out_ptr + (tok * n_heads + h[:, None]) * d_qk
    v_ptrs = v_out_ptr + (tok * n_heads + h[:, None]) * D_V

    ni = tl.arange(0, D_NOPE_PAD)[None, :]
    nmask = hmask & (ni < D_NOPE)
    tl.store(k_ptrs + ni, tl.load(kv_ptrs + ni, mask=nmask, other=0.0), mask=nmask)

    rmask_2d = hmask & rmask[None, :]
    tl.store(k_ptrs + D_NOPE + ri[None, :], kr0, mask=rmask_2d)
    tl.store(k_ptrs + D_NOPE + D_ROPE_HALF + ri[None, :], kr1, mask=rmask_2d)

    vi = tl.arange(0, D_V_PAD)[None, :]
    vmask = hmask & (vi < D_V)
    tl.store(v_ptrs + vi, tl.load(kv_ptrs + D_NOPE + vi, mask=vmask, other=0.0), mask=vmask)


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "seq_len",
        "n_heads",
        "dk_b_stride",
        "dk_s_stride",
        "dk_h_stride",
        "dv_b_stride",
        "dv_s_stride",
        "dv_h_stride",
        "cos_b_stride",
        "cos_s_stride",
        "sin_b_stride",
        "sin_s_stride",
    ]
)
def _mla_kv_prep_bwd_kernel(
    dk_out_ptr,
    dv_out_ptr,
    cos_ptr,
    sin_ptr,
    dkv_raw_ptr,
    dk_rot_raw_ptr,
    n_tokens,
    seq_len,
    n_heads,
    dk_b_stride,
    dk_s_stride,
    dk_h_stride,
    dv_b_stride,
    dv_s_stride,
    dv_h_stride,
    cos_b_stride,
    cos_s_stride,
    sin_b_stride,
    sin_s_stride,
    D_NOPE: tl.constexpr,
    D_ROPE_HALF: tl.constexpr,
    D_V: tl.constexpr,
    D_NOPE_PAD: tl.constexpr,
    D_ROPE_HALF_PAD: tl.constexpr,
    D_V_PAD: tl.constexpr,
    ROPE_INTERLEAVE: tl.constexpr,
    H_TILE: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    if tok >= n_tokens:
        return
    b = tok // seq_len
    s = tok - b * seq_len

    d_kv = D_NOPE + D_V
    d_rope = 2 * D_ROPE_HALF
    out_dtype = dkv_raw_ptr.dtype.element_ty

    ni = tl.arange(0, D_NOPE_PAD)[None, :]
    ri = tl.arange(0, D_ROPE_HALF_PAD)
    rmask = ri < D_ROPE_HALF
    vi = tl.arange(0, D_V_PAD)[None, :]
    dh = tl.arange(0, H_TILE).to(tl.int64)

    acc0 = tl.zeros((D_ROPE_HALF_PAD,), dtype=tl.float32)
    acc1 = tl.zeros((D_ROPE_HALF_PAD,), dtype=tl.float32)

    dk_tok = dk_out_ptr + b * dk_b_stride + s * dk_s_stride
    dv_tok = dv_out_ptr + b * dv_b_stride + s * dv_s_stride
    dkv_tok = dkv_raw_ptr + (tok * n_heads) * d_kv

    for h0 in range(0, n_heads, H_TILE):
        h = h0 + dh
        hmask = (h < n_heads)[:, None]
        dk_ptrs = dk_tok + h[:, None] * dk_h_stride
        dv_ptrs = dv_tok + h[:, None] * dv_h_stride
        dkv_ptrs = dkv_tok + h[:, None] * d_kv

        nmask = hmask & (ni < D_NOPE)
        tl.store(dkv_ptrs + ni, tl.load(dk_ptrs + ni, mask=nmask, other=0.0), mask=nmask)

        vmask = hmask & (vi < D_V)
        tl.store(dkv_ptrs + D_NOPE + vi, tl.load(dv_ptrs + vi, mask=vmask, other=0.0), mask=vmask)

        rmask_2d = hmask & rmask[None, :]
        acc0 += tl.sum(tl.load(dk_ptrs + D_NOPE + ri[None, :], mask=rmask_2d, other=0.0).to(tl.float32), axis=0)
        acc1 += tl.sum(
            tl.load(dk_ptrs + D_NOPE + D_ROPE_HALF + ri[None, :], mask=rmask_2d, other=0.0).to(tl.float32), axis=0
        )

    cos_base = cos_ptr + b * cos_b_stride + s * cos_s_stride
    sin_base = sin_ptr + b * sin_b_stride + s * sin_s_stride
    c0 = tl.load(cos_base + ri, mask=rmask, other=0.0).to(tl.float32)
    s0 = tl.load(sin_base + ri, mask=rmask, other=0.0).to(tl.float32)
    if ROPE_INTERLEAVE:
        c1 = c0
        s1 = s0
    else:
        c1 = tl.load(cos_base + D_ROPE_HALF + ri, mask=rmask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_base + D_ROPE_HALF + ri, mask=rmask, other=0.0).to(tl.float32)

    dk1 = (acc0 * c0 + acc1 * s1).to(out_dtype)
    dk2 = (acc1 * c1 - acc0 * s0).to(out_dtype)

    dkr_base = dk_rot_raw_ptr + tok * d_rope
    if ROPE_INTERLEAVE:
        r_all = tl.arange(0, 2 * D_ROPE_HALF_PAD)
        dk_interleaved = tl.reshape(tl.join(dk1, dk2), (2 * D_ROPE_HALF_PAD,))
        tl.store(dkr_base + r_all, dk_interleaved, mask=r_all < d_rope)
    else:
        tl.store(dkr_base + ri, dk1, mask=rmask)
        tl.store(dkr_base + D_ROPE_HALF + ri, dk2, mask=rmask)


def _broadcast_bs_strides(tensor: torch.Tensor) -> tuple[int, int]:
    """``(b_stride, s_stride)`` with zero batch stride when ``tensor.shape[0] == 1`` broadcasts over a multi-row
    batch."""
    return (0 if tensor.shape[0] == 1 else tensor.stride(0)), tensor.stride(1)


def _unit_last_stride(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


class _Mistral4MlaQPrep(torch.autograd.Function):
    """Fused Q RoPE + llama-4 logarithmic query scale directly in ``[B, S, H, D_qk]`` layout; saves no Q tensor."""

    @staticmethod
    def forward(
        ctx,
        q_raw: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        rope_interleave: bool,
        llama_4_scaling_beta: float,
        original_max_position_embeddings: int,
    ) -> torch.Tensor:
        q_raw = _unit_last_stride(q_raw)
        cos = _unit_last_stride(cos)
        sin = _unit_last_stride(sin)
        position_ids = _unit_last_stride(position_ids)
        batch_size, seq_len, n_heads, d_qk = q_raw.shape
        q_out = torch.empty((batch_size, seq_len, n_heads, d_qk), device=q_raw.device, dtype=q_raw.dtype)
        n_tokens = batch_size * seq_len
        if n_tokens > 0 and n_heads > 0:
            cos_b, cos_s = _broadcast_bs_strides(cos)
            sin_b, sin_s = _broadcast_bs_strides(sin)
            pos_b, pos_s = _broadcast_bs_strides(position_ids)
            d_rope_half = qk_rope_head_dim // 2
            grid = (n_tokens, triton.cdiv(n_heads, _HEADS_PER_PROGRAM))
            _mla_q_prep_fwd_kernel[grid](
                q_raw,
                cos,
                sin,
                position_ids,
                q_out,
                n_tokens,
                seq_len,
                n_heads,
                q_raw.stride(0),
                q_raw.stride(1),
                q_raw.stride(2),
                cos_b,
                cos_s,
                sin_b,
                sin_s,
                pos_b,
                pos_s,
                float(llama_4_scaling_beta),
                float(original_max_position_embeddings),
                D_NOPE=qk_nope_head_dim,
                D_ROPE_HALF=d_rope_half,
                D_NOPE_PAD=triton.next_power_of_2(qk_nope_head_dim),
                D_ROPE_HALF_PAD=triton.next_power_of_2(d_rope_half),
                ROPE_INTERLEAVE=rope_interleave,
                H_TILE=_HEADS_PER_PROGRAM,
                num_warps=4,
            )
        ctx.save_for_backward(cos, sin, position_ids)
        ctx.meta = (
            qk_nope_head_dim,
            qk_rope_head_dim,
            rope_interleave,
            float(llama_4_scaling_beta),
            float(original_max_position_embeddings),
        )
        return q_out

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor):
        cos, sin, position_ids = ctx.saved_tensors
        qk_nope_head_dim, qk_rope_head_dim, rope_interleave, beta, orig_max_pos = ctx.meta
        dq_out = _unit_last_stride(dq_out)
        batch_size, seq_len, n_heads, d_qk = dq_out.shape
        dq_raw = torch.empty((batch_size, seq_len, n_heads, d_qk), device=dq_out.device, dtype=dq_out.dtype)
        n_tokens = batch_size * seq_len
        if n_tokens > 0 and n_heads > 0:
            cos_b, cos_s = _broadcast_bs_strides(cos)
            sin_b, sin_s = _broadcast_bs_strides(sin)
            pos_b, pos_s = _broadcast_bs_strides(position_ids)
            d_rope_half = qk_rope_head_dim // 2
            grid = (n_tokens, triton.cdiv(n_heads, _HEADS_PER_PROGRAM))
            _mla_q_prep_bwd_kernel[grid](
                dq_out,
                cos,
                sin,
                position_ids,
                dq_raw,
                n_tokens,
                seq_len,
                n_heads,
                dq_out.stride(0),
                dq_out.stride(1),
                dq_out.stride(2),
                cos_b,
                cos_s,
                sin_b,
                sin_s,
                pos_b,
                pos_s,
                beta,
                orig_max_pos,
                D_NOPE=qk_nope_head_dim,
                D_ROPE_HALF=d_rope_half,
                D_NOPE_PAD=triton.next_power_of_2(qk_nope_head_dim),
                D_ROPE_HALF_PAD=triton.next_power_of_2(d_rope_half),
                ROPE_INTERLEAVE=rope_interleave,
                H_TILE=_HEADS_PER_PROGRAM,
                num_warps=4,
            )
        return dq_raw, None, None, None, None, None, None, None, None


class _Mistral4MlaKVPrep(torch.autograd.Function):
    """Fused K-RoPE broadcast-concat and V-split directly into contiguous ``[B, S, H, D]`` tensors; saves no KV
    tensor."""

    @staticmethod
    def forward(
        ctx,
        kv_raw: torch.Tensor,
        k_rot_raw: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        rope_interleave: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kv_raw = _unit_last_stride(kv_raw)
        k_rot_raw = _unit_last_stride(k_rot_raw)
        cos = _unit_last_stride(cos)
        sin = _unit_last_stride(sin)
        batch_size, seq_len, n_heads, _ = kv_raw.shape
        d_qk = qk_nope_head_dim + qk_rope_head_dim
        k_out = torch.empty((batch_size, seq_len, n_heads, d_qk), device=kv_raw.device, dtype=kv_raw.dtype)
        v_out = torch.empty((batch_size, seq_len, n_heads, v_head_dim), device=kv_raw.device, dtype=kv_raw.dtype)
        n_tokens = batch_size * seq_len
        if n_tokens > 0 and n_heads > 0:
            cos_b, cos_s = _broadcast_bs_strides(cos)
            sin_b, sin_s = _broadcast_bs_strides(sin)
            d_rope_half = qk_rope_head_dim // 2
            grid = (n_tokens, triton.cdiv(n_heads, _HEADS_PER_PROGRAM))
            _mla_kv_prep_fwd_kernel[grid](
                kv_raw,
                k_rot_raw,
                cos,
                sin,
                k_out,
                v_out,
                n_tokens,
                seq_len,
                n_heads,
                kv_raw.stride(0),
                kv_raw.stride(1),
                kv_raw.stride(2),
                k_rot_raw.stride(0),
                k_rot_raw.stride(1),
                cos_b,
                cos_s,
                sin_b,
                sin_s,
                D_NOPE=qk_nope_head_dim,
                D_ROPE_HALF=d_rope_half,
                D_V=v_head_dim,
                D_NOPE_PAD=triton.next_power_of_2(qk_nope_head_dim),
                D_ROPE_HALF_PAD=triton.next_power_of_2(d_rope_half),
                D_V_PAD=triton.next_power_of_2(v_head_dim),
                ROPE_INTERLEAVE=rope_interleave,
                H_TILE=_HEADS_PER_PROGRAM,
                num_warps=4,
            )
        ctx.save_for_backward(cos, sin)
        ctx.meta = (
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            rope_interleave,
            kv_raw.shape,
            k_rot_raw.shape,
            kv_raw.dtype,
            kv_raw.device,
        )
        return k_out, v_out

    @staticmethod
    def backward(ctx, dk_out: torch.Tensor | None, dv_out: torch.Tensor | None):
        cos, sin = ctx.saved_tensors
        qk_nope_head_dim, qk_rope_head_dim, v_head_dim, rope_interleave, kv_shape, kr_shape, dtype, device = ctx.meta
        batch_size, seq_len, n_heads, _ = kv_shape
        d_qk = qk_nope_head_dim + qk_rope_head_dim
        if dk_out is None:
            dk_out = torch.zeros((batch_size, seq_len, n_heads, d_qk), device=device, dtype=dtype)
        else:
            dk_out = _unit_last_stride(dk_out)
        if dv_out is None:
            dv_out = torch.zeros((batch_size, seq_len, n_heads, v_head_dim), device=device, dtype=dtype)
        else:
            dv_out = _unit_last_stride(dv_out)
        dkv_raw = torch.empty(kv_shape, device=device, dtype=dtype)
        dk_rot_raw = torch.empty(kr_shape, device=device, dtype=dtype)
        n_tokens = batch_size * seq_len
        if n_tokens > 0 and n_heads > 0:
            cos_b, cos_s = _broadcast_bs_strides(cos)
            sin_b, sin_s = _broadcast_bs_strides(sin)
            d_rope_half = qk_rope_head_dim // 2
            _mla_kv_prep_bwd_kernel[(n_tokens,)](
                dk_out,
                dv_out,
                cos,
                sin,
                dkv_raw,
                dk_rot_raw,
                n_tokens,
                seq_len,
                n_heads,
                dk_out.stride(0),
                dk_out.stride(1),
                dk_out.stride(2),
                dv_out.stride(0),
                dv_out.stride(1),
                dv_out.stride(2),
                cos_b,
                cos_s,
                sin_b,
                sin_s,
                D_NOPE=qk_nope_head_dim,
                D_ROPE_HALF=d_rope_half,
                D_V=v_head_dim,
                D_NOPE_PAD=triton.next_power_of_2(qk_nope_head_dim),
                D_ROPE_HALF_PAD=triton.next_power_of_2(d_rope_half),
                D_V_PAD=triton.next_power_of_2(v_head_dim),
                ROPE_INTERLEAVE=rope_interleave,
                H_TILE=_HEADS_PER_PROGRAM,
                num_warps=4,
            )
        return dkv_raw, dk_rot_raw, None, None, None, None, None, None


def fused_mistral4_mla_q_prep(
    q_raw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    rope_interleave: bool,
    llama_4_scaling_beta: float,
    original_max_position_embeddings: int,
) -> torch.Tensor:
    """``q_raw [B, S, H, D_nope + D_rope]`` -> rotated and llama-4-scaled ``[B, S, H, D_qk]``."""
    return _Mistral4MlaQPrep.apply(
        q_raw,
        cos,
        sin,
        position_ids,
        qk_nope_head_dim,
        qk_rope_head_dim,
        rope_interleave,
        llama_4_scaling_beta,
        original_max_position_embeddings,
    )


def fused_mistral4_mla_kv_prep(
    kv_raw: torch.Tensor,
    k_rot_raw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int,
    rope_interleave: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``kv_raw [B, S, H, D_nope + D_v]``, ``k_rot_raw [B, S, D_rope]`` -> contiguous ``(K, V)`` in ``[B, S, H, D]``."""
    return _Mistral4MlaKVPrep.apply(
        kv_raw,
        k_rot_raw,
        cos,
        sin,
        qk_nope_head_dim,
        qk_rope_head_dim,
        v_head_dim,
        rope_interleave,
    )


def warm_mistral4_mla_kernels(
    *,
    n_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int,
    rope_interleave: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Compile all four MLA prep kernels once (forward + backward); ``n_tokens``, ``n_heads`` and strides are
    unspecialized."""
    d_qk = qk_nope_head_dim + qk_rope_head_dim
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        q_raw = torch.zeros((1, 4, n_heads, d_qk), device=device, dtype=dtype, requires_grad=True)
        kv_raw = torch.zeros(
            (1, 4, n_heads, qk_nope_head_dim + v_head_dim), device=device, dtype=dtype, requires_grad=True
        )
        k_rot_raw = torch.zeros((1, 4, qk_rope_head_dim), device=device, dtype=dtype, requires_grad=True)
        cos = torch.ones((1, 4, qk_rope_head_dim), device=device, dtype=dtype)
        sin = torch.zeros((1, 4, qk_rope_head_dim), device=device, dtype=dtype)
        pos = torch.arange(4, device=device, dtype=torch.long).unsqueeze(0)
        q_out = fused_mistral4_mla_q_prep(
            q_raw,
            cos,
            sin,
            pos,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            rope_interleave=rope_interleave,
            llama_4_scaling_beta=0.1,
            original_max_position_embeddings=8192,
        )
        k_out, v_out = fused_mistral4_mla_kv_prep(
            kv_raw,
            k_rot_raw,
            cos,
            sin,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            rope_interleave=rope_interleave,
        )
        torch.autograd.grad(q_out.sum() + k_out.sum() + v_out.sum(), (q_raw, kv_raw, k_rot_raw))
