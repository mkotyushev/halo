#!/usr/bin/env python
"""Fused Triton Mistral-4 MLA Q/K/V prep kernels (``halo/kernels/mistral4_mla.py``) and Liger wiring: forward and
backward parity under ``TRITON_INTERPRET=1`` across odd/zero/non-power-of-two/broadcast shapes, class-name identity
for TP/CP registries, CPU/cache fallbacks, and warmup registration."""

from __future__ import annotations

import types

import torch

from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import _can_use_fused_mistral4_mla
from tests.common.repo import probe_findings

_MARKER = "MLA_FUSED_MISMATCHES:"
_INTERPRET_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"

import torch
from transformers.models.mistral4.modeling_mistral4 import (
    apply_rotary_pos_emb,
    apply_rotary_pos_emb_interleave,
    get_llama_4_attn_scale,
)

from halo.kernels.mistral4_mla import fused_mistral4_mla_kv_prep, fused_mistral4_mla_q_prep


def _reference_q(q_raw, cos, sin, pos, d_nope, d_rope, interleave, beta, orig_max_pe):
    q_bhsd = q_raw.transpose(1, 2)
    q_pass, q_rot = torch.split(q_bhsd, [d_nope, d_rope], dim=-1)
    dummy_k = torch.zeros_like(q_rot[:, :1])
    if interleave:
        q_rot, _ = apply_rotary_pos_emb_interleave(q_rot, dummy_k, cos, sin)
    else:
        q_rot, _ = apply_rotary_pos_emb(q_rot, dummy_k, cos, sin)
    q_out = torch.cat((q_pass, q_rot), dim=-1)
    q_out = q_out * get_llama_4_attn_scale(pos, beta, orig_max_pe).to(q_out.dtype)
    return q_out.transpose(1, 2)


def _reference_kv(kv_raw, k_rot_raw, cos, sin, d_nope, d_rope, d_v, interleave):
    batch_size, seq_len, n_heads, _ = kv_raw.shape
    k_rot = k_rot_raw.unsqueeze(1)
    dummy_q = torch.zeros_like(k_rot)
    if interleave:
        _, k_rot = apply_rotary_pos_emb_interleave(dummy_q, k_rot, cos, sin)
    else:
        _, k_rot = apply_rotary_pos_emb(dummy_q, k_rot, cos, sin)
    kv_bhsd = kv_raw.transpose(1, 2)
    k_nope, v_bhsd = torch.split(kv_bhsd, [d_nope, d_v], dim=-1)
    k_rot_exp = k_rot.expand(-1, n_heads, -1, -1)
    k_bhsd = torch.cat((k_nope, k_rot_exp), dim=-1)
    return k_bhsd.transpose(1, 2), v_bhsd.transpose(1, 2)


findings = []
cases = [
    # (B, S, H, d_nope, d_rope, d_v, broadcast_pos)
    (1, 0, 4, 16, 16, 16, False),
    (1, 1, 1, 8, 8, 8, False),
    (2, 7, 3, 12, 12, 20, False),
    (2, 13, 6, 16, 16, 32, True),
]
beta = 0.1
orig_max_pe = 8192

for dtype in (torch.float32, torch.bfloat16):
    # Fused fp32 math rounds once vs four bf16 ops upstream (+ TRITON_INTERPRET truncation), up to ~2 ULPs at |x|~4.
    atol = 1e-5 if dtype == torch.float32 else 6e-2
    for interleave in (True, False):
        for b, s, h, d_nope, d_rope, d_v, broadcast_pos in cases:
            gen = torch.Generator().manual_seed(42)
            q_data = torch.randn(b, s, h, d_nope + d_rope, generator=gen, dtype=dtype)
            kv_data = torch.randn(b, s, h, d_nope + d_v, generator=gen, dtype=dtype)
            # Slice k_rot from a wider compressed_kv tensor to exercise non-contiguous stride(1).
            compressed = torch.randn(b, s, 24 + d_rope, generator=gen, dtype=dtype)
            pb = 1 if broadcast_pos else b
            angles = torch.randn(pb, s, d_rope // 2, generator=gen, dtype=torch.float32)
            freqs = torch.cat((angles, angles), dim=-1)
            cos = freqs.cos().to(dtype)
            sin = freqs.sin().to(dtype)
            if s > 0:
                pos = (torch.arange(s, dtype=torch.long) * 4096).unsqueeze(0).expand(pb, -1).contiguous()
            else:
                pos = torch.empty((pb, 0), dtype=torch.long)

            # Reference
            q_ref_in = q_data.clone().requires_grad_(True)
            kv_ref_in = kv_data.clone().requires_grad_(True)
            comp_ref = compressed.clone().requires_grad_(True)
            _, kr_ref_in = torch.split(comp_ref, [24, d_rope], dim=-1)
            q_ref = _reference_q(q_ref_in, cos, sin, pos, d_nope, d_rope, interleave, beta, orig_max_pe)
            k_ref, v_ref = _reference_kv(kv_ref_in, kr_ref_in, cos, sin, d_nope, d_rope, d_v, interleave)

            # Fused
            q_f_in = q_data.clone().requires_grad_(True)
            kv_f_in = kv_data.clone().requires_grad_(True)
            comp_f = compressed.clone().requires_grad_(True)
            _, kr_f_in = torch.split(comp_f, [24, d_rope], dim=-1)
            q_f = fused_mistral4_mla_q_prep(
                q_f_in,
                cos,
                sin,
                pos,
                qk_nope_head_dim=d_nope,
                qk_rope_head_dim=d_rope,
                rope_interleave=interleave,
                llama_4_scaling_beta=beta,
                original_max_position_embeddings=orig_max_pe,
            )
            k_f, v_f = fused_mistral4_mla_kv_prep(
                kv_f_in,
                kr_f_in,
                cos,
                sin,
                qk_nope_head_dim=d_nope,
                qk_rope_head_dim=d_rope,
                v_head_dim=d_v,
                rope_interleave=interleave,
            )

            tag = f"dtype={{dtype}},interleave={{interleave}},shape=({{b}},{{s}},{{h}},{{d_nope}},{{d_rope}},{{d_v}}),bc={{broadcast_pos}}"
            for name, got, want in (("Q", q_f, q_ref), ("K", k_f, k_ref), ("V", v_f, v_ref)):
                if got.shape != want.shape or got.dtype != want.dtype:
                    findings.append(f"{{tag}} {{name}} meta {{got.shape}}/{{got.dtype}} != {{want.shape}}/{{want.dtype}}")
                elif got.numel() > 0:
                    diff = (got.float() - want.float()).abs().max().item()
                    if diff > atol:
                        findings.append(f"{{tag}} {{name}} fwd diff={{diff:.6g}} > {{atol}}")

            if s > 0:
                gq = torch.randn_like(q_ref)
                gk = torch.randn_like(k_ref)
                gv = torch.randn_like(v_ref)
                (q_ref * gq).sum().backward()
                ((k_ref * gk).sum() + (v_ref * gv).sum()).backward()
                (q_f * gq).sum().backward()
                ((k_f * gk).sum() + (v_f * gv).sum()).backward()
                for name, got, want in (
                    ("dQ", q_f_in.grad, q_ref_in.grad),
                    ("dKV", kv_f_in.grad, kv_ref_in.grad),
                    ("dKrot", comp_f.grad[..., 24:], comp_ref.grad[..., 24:]),
                ):
                    diff = (got.float() - want.float()).abs().max().item()
                    if diff > atol * 4:
                        findings.append(f"{{tag}} {{name}} bwd diff={{diff:.6g}} > {{atol * 4}}")

# Exercise dk_out is None and dv_out is None independently.
kv_p = torch.randn(1, 5, 4, 24, dtype=torch.float32, requires_grad=True)
kr_p = torch.randn(1, 5, 8, dtype=torch.float32, requires_grad=True)
cos_p = torch.ones(1, 5, 8, dtype=torch.float32)
sin_p = torch.zeros(1, 5, 8, dtype=torch.float32)
k_only, v_only = fused_mistral4_mla_kv_prep(
    kv_p, kr_p, cos_p, sin_p, qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=16, rope_interleave=True
)
dkv_k, dkr_k = torch.autograd.grad(k_only.sum(), (kv_p, kr_p), retain_graph=True)
dkv_v, dkr_v = torch.autograd.grad(v_only.sum(), (kv_p, kr_p))
if dkv_k[..., 8:].abs().max().item() != 0.0:
    findings.append("k-only backward leaked non-zero dV")
if dkv_v[..., :8].abs().max().item() != 0.0 or dkr_v.abs().max().item() != 0.0:
    findings.append("v-only backward leaked non-zero dK")

print("{_MARKER}" + "|".join(findings))
"""


def test_fused_mla_prep_matches_upstream_under_triton_interpret():
    """Forward and backward parity across odd, zero-length, non-power-of-two, broadcast and partial-grad shapes."""
    findings = probe_findings(_INTERPRET_PROBE, _MARKER)
    assert not findings, "\n".join(findings)


def test_mistral4_spec_declares_mla_attention_and_keeps_rope_off():
    spec = next(s for s in LIGER_FAMILY_SPECS if "mistral4" in s.model_types)
    assert spec.mla_attention == ("Mistral4Attention",)
    assert spec.rope is False


def test_can_use_fused_mla_guards():
    module = types.SimpleNamespace(
        qk_nope_head_dim=64,
        qk_rope_head_dim=64,
        v_head_dim=128,
        config=types.SimpleNamespace(
            rope_parameters={"llama_4_scaling_beta": 0.1, "original_max_position_embeddings": 8192}
        ),
    )
    h = torch.randn(1, 4, 32)
    cos = torch.ones(1, 4, 64)
    sin = torch.zeros(1, 4, 64)
    pos = torch.arange(4).unsqueeze(0)
    # CPU tensors must always delegate to upstream.
    assert _can_use_fused_mistral4_mla(module, h, (cos, sin), pos, None, {}) is None
    # Non-None cache or deprecated past_key_values must delegate even before device checks matter.
    assert _can_use_fused_mistral4_mla(module, h, (cos, sin), pos, object(), {}) is None
    assert _can_use_fused_mistral4_mla(module, h, (cos, sin), pos, None, {"past_key_values": object()}) is None


def test_patched_mistral4_attention_preserves_identity_fallback_pickle_and_warmup():
    """Subprocess: applying Liger rebinds ``Mistral4Attention`` for the rest of the process."""
    script = """
import pickle
import torch
from transformers import Mistral4Config
from transformers.models.mistral4 import modeling_mistral4 as m4
from transformers.models.mistral4.modeling_mistral4 import Mistral4Attention, Mistral4RotaryEmbedding

from halo.model_loading.liger.dispatch import apply_liger_kernel
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import (
    _PATCHED_MARKER,
    _warm_mistral4_mla_modules,
    apply_fused_modules,
    apply_fused_modules_to_model,
)
from halo.models.kernel_warmups import _warmups

cfg = Mistral4Config(
    hidden_size=64,
    num_hidden_layers=1,
    num_attention_heads=4,
    num_key_value_heads=4,
    q_lora_rank=32,
    kv_lora_rank=16,
    qk_nope_head_dim=8,
    qk_rope_head_dim=8,
    v_head_dim=16,
    intermediate_size=64,
    moe_intermediate_size=32,
    n_routed_experts=4,
    num_experts_per_tok=2,
    vocab_size=128,
    attn_implementation="eager",
)

torch.manual_seed(0)
ref_attn = Mistral4Attention(cfg, layer_idx=0).eval()
rotary = Mistral4RotaryEmbedding(cfg)
x = torch.randn(2, 5, 64)
pos = torch.arange(5).unsqueeze(0).expand(2, -1)
cos, sin = rotary(x, pos)
ref_out, _ = ref_attn(x, (cos, sin), attention_mask=None, position_ids=pos)

findings = []
spec = next(s for s in LIGER_FAMILY_SPECS if "mistral4" in s.model_types)

# Instance-level binding via apply_fused_modules_to_model must stay pickleable and match on CPU.
inst_attn = Mistral4Attention(cfg, layer_idx=0).eval()
inst_attn.load_state_dict(ref_attn.state_dict())
apply_fused_modules_to_model(inst_attn, spec, {"mla_attention": True})
roundtripped = pickle.loads(pickle.dumps(inst_attn))
rt_out, _ = roundtripped(x, (cos, sin), attention_mask=None, position_ids=pos)
if not torch.equal(rt_out, ref_out):
    findings.append("pickled instance-bound Mistral4Attention output differs")

# Class-level MLA swap alone (keeping CPU-runnable eager RMSNorm) verifies identity + CPU fallback.
roles = apply_fused_modules(m4, spec, {"mla_attention": True})
if not any("MLA(" in r for r in roles):
    findings.append(f"MLA role missing from {roles}")
if _warm_mistral4_mla_modules not in _warmups:
    findings.append("_warm_mistral4_mla_modules not registered in halo.models.kernel_warmups._warmups")

patched_attn = m4.Mistral4Attention(cfg, layer_idx=0).eval()
patched_attn.load_state_dict(ref_attn.state_dict())
if type(patched_attn).__name__ != "Mistral4Attention":
    findings.append(f"class name changed to {type(patched_attn).__name__}")
out, _ = patched_attn(x, (cos, sin), attention_mask=None, position_ids=pos)
if not torch.equal(out, ref_out):
    findings.append("CPU fallback output differs from unpatched Mistral4Attention")

# Warmup must safely skip CPU modules.
_warm_mistral4_mla_modules(patched_attn)

# Full apply_liger_kernel(cfg) with unmodified defaults must activate MLA automatically.
m4.Mistral4Attention = Mistral4Attention
applied = apply_liger_kernel(cfg)
if not applied or not applied.get("rms_norm"):
    findings.append(f"unexpected applied config: {applied}")
if getattr(m4.Mistral4Attention, _PATCHED_MARKER, None) != "mla_attention":
    findings.append("apply_liger_kernel did not patch Mistral4Attention")

print("PATCH_FINDINGS:" + "|".join(findings))
"""
    findings = probe_findings(script, "PATCH_FINDINGS:")
    assert not findings, "\n".join(findings)


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
