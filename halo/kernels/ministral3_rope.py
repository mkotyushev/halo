"""Fused Triton Q/K preparation kernels for Ministral-3 GQA attention: folds rotate-half YaRN RoPE, the llama-4
logarithmic query scale and ``[B, S, H, D]`` flash layout into one zero-saved-activation 2D-tiled kernel pair with an
atomic-free backward pass."""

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
        "n_q_heads",
        "n_k_heads",
        "q_tiles",
        "q_b_stride",
        "q_s_stride",
        "q_h_stride",
        "k_b_stride",
        "k_s_stride",
        "k_h_stride",
        "cos_b_stride",
        "cos_s_stride",
        "sin_b_stride",
        "sin_s_stride",
        "pos_b_stride",
        "pos_s_stride",
    ]
)
def _ministral3_qk_rope_fwd_kernel(
    q_raw_ptr,
    k_raw_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    q_out_ptr,
    k_out_ptr,
    n_tokens,
    seq_len,
    n_q_heads,
    n_k_heads,
    q_tiles,
    q_b_stride,
    q_s_stride,
    q_h_stride,
    k_b_stride,
    k_s_stride,
    k_h_stride,
    cos_b_stride,
    cos_s_stride,
    sin_b_stride,
    sin_s_stride,
    pos_b_stride,
    pos_s_stride,
    beta,
    orig_max_pos,
    D_HALF: tl.constexpr,
    D_HALF_PAD: tl.constexpr,
    H_TILE: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    if tok >= n_tokens:
        return
    tile_id = tl.program_id(1).to(tl.int64)
    b = tok // seq_len
    s = tok - b * seq_len
    d_head = 2 * D_HALF
    out_dtype = q_out_ptr.dtype.element_ty

    ri = tl.arange(0, D_HALF_PAD)
    rmask = ri < D_HALF
    cos_base = cos_ptr + b * cos_b_stride + s * cos_s_stride
    sin_base = sin_ptr + b * sin_b_stride + s * sin_s_stride
    c0 = tl.load(cos_base + ri, mask=rmask, other=0.0).to(tl.float32)[None, :]
    s0 = tl.load(sin_base + ri, mask=rmask, other=0.0).to(tl.float32)[None, :]
    c1 = tl.load(cos_base + D_HALF + ri, mask=rmask, other=0.0).to(tl.float32)[None, :]
    s1 = tl.load(sin_base + D_HALF + ri, mask=rmask, other=0.0).to(tl.float32)[None, :]

    if tile_id < q_tiles:
        pos = tl.load(pos_ptr + b * pos_b_stride + s * pos_s_stride)
        scale = _llama4_scale(pos, beta, orig_max_pos, out_dtype)
        h = tile_id * H_TILE + tl.arange(0, H_TILE).to(tl.int64)
        hmask = (h < n_q_heads)[:, None]
        rmask_2d = hmask & rmask[None, :]
        in_ptrs = q_raw_ptr + b * q_b_stride + s * q_s_stride + h[:, None] * q_h_stride
        out_ptrs = q_out_ptr + (tok * n_q_heads + h[:, None]) * d_head
        x1 = tl.load(in_ptrs + ri[None, :], mask=rmask_2d, other=0.0).to(tl.float32)
        x2 = tl.load(in_ptrs + D_HALF + ri[None, :], mask=rmask_2d, other=0.0).to(tl.float32)
        r0 = (x1 * c0 - x2 * s0) * scale
        r1 = (x2 * c1 + x1 * s1) * scale
        tl.store(out_ptrs + ri[None, :], r0.to(out_dtype), mask=rmask_2d)
        tl.store(out_ptrs + D_HALF + ri[None, :], r1.to(out_dtype), mask=rmask_2d)
    else:
        h = (tile_id - q_tiles) * H_TILE + tl.arange(0, H_TILE).to(tl.int64)
        hmask = (h < n_k_heads)[:, None]
        rmask_2d = hmask & rmask[None, :]
        in_ptrs = k_raw_ptr + b * k_b_stride + s * k_s_stride + h[:, None] * k_h_stride
        out_ptrs = k_out_ptr + (tok * n_k_heads + h[:, None]) * d_head
        x1 = tl.load(in_ptrs + ri[None, :], mask=rmask_2d, other=0.0).to(tl.float32)
        x2 = tl.load(in_ptrs + D_HALF + ri[None, :], mask=rmask_2d, other=0.0).to(tl.float32)
        r0 = x1 * c0 - x2 * s0
        r1 = x2 * c1 + x1 * s1
        tl.store(out_ptrs + ri[None, :], r0.to(out_dtype), mask=rmask_2d)
        tl.store(out_ptrs + D_HALF + ri[None, :], r1.to(out_dtype), mask=rmask_2d)


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "seq_len",
        "n_q_heads",
        "n_k_heads",
        "q_tiles",
        "dq_b_stride",
        "dq_s_stride",
        "dq_h_stride",
        "dk_b_stride",
        "dk_s_stride",
        "dk_h_stride",
        "cos_b_stride",
        "cos_s_stride",
        "sin_b_stride",
        "sin_s_stride",
        "pos_b_stride",
        "pos_s_stride",
    ]
)
def _ministral3_qk_rope_bwd_kernel(
    dq_out_ptr,
    dk_out_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    dq_raw_ptr,
    dk_raw_ptr,
    n_tokens,
    seq_len,
    n_q_heads,
    n_k_heads,
    q_tiles,
    dq_b_stride,
    dq_s_stride,
    dq_h_stride,
    dk_b_stride,
    dk_s_stride,
    dk_h_stride,
    cos_b_stride,
    cos_s_stride,
    sin_b_stride,
    sin_s_stride,
    pos_b_stride,
    pos_s_stride,
    beta,
    orig_max_pos,
    D_HALF: tl.constexpr,
    D_HALF_PAD: tl.constexpr,
    H_TILE: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    if tok >= n_tokens:
        return
    tile_id = tl.program_id(1).to(tl.int64)
    b = tok // seq_len
    s = tok - b * seq_len
    d_head = 2 * D_HALF
    out_dtype = dq_raw_ptr.dtype.element_ty

    ri = tl.arange(0, D_HALF_PAD)
    rmask = ri < D_HALF
    cos_base = cos_ptr + b * cos_b_stride + s * cos_s_stride
    sin_base = sin_ptr + b * sin_b_stride + s * sin_s_stride
    c0 = tl.load(cos_base + ri, mask=rmask, other=0.0).to(tl.float32)[None, :]
    s0 = tl.load(sin_base + ri, mask=rmask, other=0.0).to(tl.float32)[None, :]
    c1 = tl.load(cos_base + D_HALF + ri, mask=rmask, other=0.0).to(tl.float32)[None, :]
    s1 = tl.load(sin_base + D_HALF + ri, mask=rmask, other=0.0).to(tl.float32)[None, :]

    if tile_id < q_tiles:
        pos = tl.load(pos_ptr + b * pos_b_stride + s * pos_s_stride)
        scale = _llama4_scale(pos, beta, orig_max_pos, out_dtype)
        h = tile_id * H_TILE + tl.arange(0, H_TILE).to(tl.int64)
        hmask = (h < n_q_heads)[:, None]
        rmask_2d = hmask & rmask[None, :]
        in_ptrs = dq_out_ptr + b * dq_b_stride + s * dq_s_stride + h[:, None] * dq_h_stride
        out_ptrs = dq_raw_ptr + (tok * n_q_heads + h[:, None]) * d_head
        g0 = tl.load(in_ptrs + ri[None, :], mask=rmask_2d, other=0.0).to(tl.float32) * scale
        g1 = tl.load(in_ptrs + D_HALF + ri[None, :], mask=rmask_2d, other=0.0).to(tl.float32) * scale
        dx1 = (g0 * c0 + g1 * s1).to(out_dtype)
        dx2 = (g1 * c1 - g0 * s0).to(out_dtype)
        tl.store(out_ptrs + ri[None, :], dx1, mask=rmask_2d)
        tl.store(out_ptrs + D_HALF + ri[None, :], dx2, mask=rmask_2d)
    else:
        h = (tile_id - q_tiles) * H_TILE + tl.arange(0, H_TILE).to(tl.int64)
        hmask = (h < n_k_heads)[:, None]
        rmask_2d = hmask & rmask[None, :]
        in_ptrs = dk_out_ptr + b * dk_b_stride + s * dk_s_stride + h[:, None] * dk_h_stride
        out_ptrs = dk_raw_ptr + (tok * n_k_heads + h[:, None]) * d_head
        g0 = tl.load(in_ptrs + ri[None, :], mask=rmask_2d, other=0.0).to(tl.float32)
        g1 = tl.load(in_ptrs + D_HALF + ri[None, :], mask=rmask_2d, other=0.0).to(tl.float32)
        dx1 = (g0 * c0 + g1 * s1).to(out_dtype)
        dx2 = (g1 * c1 - g0 * s0).to(out_dtype)
        tl.store(out_ptrs + ri[None, :], dx1, mask=rmask_2d)
        tl.store(out_ptrs + D_HALF + ri[None, :], dx2, mask=rmask_2d)


def _broadcast_bs_strides(tensor: torch.Tensor) -> tuple[int, int]:
    """``(b_stride, s_stride)`` with zero batch stride when ``tensor.shape[0] == 1`` broadcasts over a multi-row
    batch."""
    return (0 if tensor.shape[0] == 1 else tensor.stride(0)), tensor.stride(1)


def _unit_last_stride(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


class _Ministral3QKRope(torch.autograd.Function):
    """Fused GQA Q+K rotate-half RoPE and llama-4 query scale in ``[B, S, H, D]`` layout; saves no Q or K tensor."""

    @staticmethod
    def forward(
        ctx,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        llama_4_scaling_beta: float,
        original_max_position_embeddings: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_raw = _unit_last_stride(q_raw)
        k_raw = _unit_last_stride(k_raw)
        cos = _unit_last_stride(cos)
        sin = _unit_last_stride(sin)
        position_ids = _unit_last_stride(position_ids)
        batch_size, seq_len, n_q_heads, head_dim = q_raw.shape
        n_k_heads = k_raw.shape[2]
        q_out = torch.empty((batch_size, seq_len, n_q_heads, head_dim), device=q_raw.device, dtype=q_raw.dtype)
        k_out = torch.empty((batch_size, seq_len, n_k_heads, head_dim), device=k_raw.device, dtype=k_raw.dtype)
        n_tokens = batch_size * seq_len
        q_tiles = triton.cdiv(n_q_heads, _HEADS_PER_PROGRAM)
        k_tiles = triton.cdiv(n_k_heads, _HEADS_PER_PROGRAM)
        total_tiles = q_tiles + k_tiles
        if n_tokens > 0 and total_tiles > 0:
            cos_b, cos_s = _broadcast_bs_strides(cos)
            sin_b, sin_s = _broadcast_bs_strides(sin)
            pos_b, pos_s = _broadcast_bs_strides(position_ids)
            d_half = head_dim // 2
            _ministral3_qk_rope_fwd_kernel[(n_tokens, total_tiles)](
                q_raw,
                k_raw,
                cos,
                sin,
                position_ids,
                q_out,
                k_out,
                n_tokens,
                seq_len,
                n_q_heads,
                n_k_heads,
                q_tiles,
                q_raw.stride(0),
                q_raw.stride(1),
                q_raw.stride(2),
                k_raw.stride(0),
                k_raw.stride(1),
                k_raw.stride(2),
                cos_b,
                cos_s,
                sin_b,
                sin_s,
                pos_b,
                pos_s,
                float(llama_4_scaling_beta),
                float(original_max_position_embeddings),
                D_HALF=d_half,
                D_HALF_PAD=triton.next_power_of_2(d_half),
                H_TILE=_HEADS_PER_PROGRAM,
                num_warps=4,
            )
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(cos, sin, position_ids)
        ctx.meta = (
            batch_size,
            seq_len,
            n_q_heads,
            n_k_heads,
            head_dim,
            q_raw.dtype,
            q_raw.device,
            float(llama_4_scaling_beta),
            float(original_max_position_embeddings),
        )
        return q_out, k_out

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor | None, dk_out: torch.Tensor | None):
        cos, sin, position_ids = ctx.saved_tensors
        batch_size, seq_len, n_q_heads, n_k_heads, head_dim, dtype, device, beta, orig_max_pos = ctx.meta
        need_q = dq_out is not None and ctx.needs_input_grad[0]
        need_k = dk_out is not None and ctx.needs_input_grad[1]
        if not need_q and not need_k:
            return None, None, None, None, None, None, None
        dq_raw = (
            torch.empty((batch_size, seq_len, n_q_heads, head_dim), device=device, dtype=dtype) if need_q else None
        )
        dk_raw = (
            torch.empty((batch_size, seq_len, n_k_heads, head_dim), device=device, dtype=dtype) if need_k else None
        )
        n_tokens = batch_size * seq_len
        q_tiles = triton.cdiv(n_q_heads, _HEADS_PER_PROGRAM) if need_q else 0
        k_tiles = triton.cdiv(n_k_heads, _HEADS_PER_PROGRAM) if need_k else 0
        total_tiles = q_tiles + k_tiles
        if n_tokens > 0 and total_tiles > 0:
            dq_in = _unit_last_stride(dq_out) if need_q else _unit_last_stride(dk_out)
            dk_in = _unit_last_stride(dk_out) if need_k else dq_in
            dq_dst = dq_raw if need_q else dk_raw
            dk_dst = dk_raw if need_k else dq_raw
            cos_b, cos_s = _broadcast_bs_strides(cos)
            sin_b, sin_s = _broadcast_bs_strides(sin)
            pos_b, pos_s = _broadcast_bs_strides(position_ids)
            d_half = head_dim // 2
            _ministral3_qk_rope_bwd_kernel[(n_tokens, total_tiles)](
                dq_in,
                dk_in,
                cos,
                sin,
                position_ids,
                dq_dst,
                dk_dst,
                n_tokens,
                seq_len,
                n_q_heads,
                n_k_heads,
                q_tiles,
                dq_in.stride(0),
                dq_in.stride(1),
                dq_in.stride(2),
                dk_in.stride(0),
                dk_in.stride(1),
                dk_in.stride(2),
                cos_b,
                cos_s,
                sin_b,
                sin_s,
                pos_b,
                pos_s,
                beta,
                orig_max_pos,
                D_HALF=d_half,
                D_HALF_PAD=triton.next_power_of_2(d_half),
                H_TILE=_HEADS_PER_PROGRAM,
                num_warps=4,
            )
        return dq_raw, dk_raw, None, None, None, None, None


def fused_ministral3_qk_rope(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    llama_4_scaling_beta: float,
    original_max_position_embeddings: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``q_raw [B, S, H_q, D]``, ``k_raw [B, S, H_kv, D]`` -> rotated ``(Q, K)`` in ``[B, S, H, D]`` with llama-4
    query scaling applied to ``Q``."""
    return _Ministral3QKRope.apply(
        q_raw,
        k_raw,
        cos,
        sin,
        position_ids,
        llama_4_scaling_beta,
        original_max_position_embeddings,
    )


def warm_ministral3_rope_kernels(
    *,
    n_q_heads: int,
    n_k_heads: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Compile the forward and backward Q/K RoPE kernels once; token counts, head counts and strides are
    unspecialized."""
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        q_raw = torch.zeros((1, 4, n_q_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
        k_raw = torch.zeros((1, 4, n_k_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
        cos = torch.ones((1, 4, head_dim), device=device, dtype=dtype)
        sin = torch.zeros((1, 4, head_dim), device=device, dtype=dtype)
        pos = torch.arange(4, device=device, dtype=torch.long).unsqueeze(0)
        q_out, k_out = fused_ministral3_qk_rope(
            q_raw,
            k_raw,
            cos,
            sin,
            pos,
            llama_4_scaling_beta=0.1,
            original_max_position_embeddings=16384,
        )
        torch.autograd.grad(q_out.sum() + k_out.sum(), (q_raw, k_raw))
