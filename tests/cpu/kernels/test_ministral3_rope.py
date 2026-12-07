#!/usr/bin/env python
"""Fused Triton Ministral-3 GQA YaRN RoPE + llama-4 query-scale kernels (``halo/kernels/ministral3_rope.py``) and
Liger wiring: forward and backward parity under ``TRITON_INTERPRET=1`` across odd/zero/non-power-of-two/broadcast/
partial-grad shapes, class identity for TP/CP/PEFT, CPU/cache fallbacks, pickle roundtrip, and warmup registration."""

from __future__ import annotations

import types

import pytest
import torch

from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import _can_use_fused_ministral3_attention
from tests.common.repo import probe_findings

_MARKER = "MINISTRAL3_ROPE_MISMATCHES:"
_INTERPRET_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"

import torch
from transformers.models.ministral3.modeling_ministral3 import (
    apply_rotary_pos_emb,
    get_llama_4_attn_scale,
)

from halo.kernels.ministral3_rope import fused_ministral3_qk_rope


def _reference_qk(q_raw, k_raw, cos, sin, pos, beta, orig_max_pe):
    q_bhsd = q_raw.transpose(1, 2)
    k_bhsd = k_raw.transpose(1, 2)
    q_rot, k_rot = apply_rotary_pos_emb(q_bhsd, k_bhsd, cos, sin)
    q_rot = q_rot * get_llama_4_attn_scale(pos, beta, orig_max_pe).to(q_rot.dtype)
    return q_rot.transpose(1, 2), k_rot.transpose(1, 2)


findings = []
cases = [
    # (B, S, H_q, H_kv, head_dim, broadcast_pos, non_contig)
    (1, 0, 4, 2, 16, False, False),
    (1, 1, 1, 1, 8, False, False),
    (2, 3, 5, 2, 12, False, False),
    (2, 7, 10, 3, 24, True, True),
]
beta = 0.1
orig_max_pe = 16384

for dtype in (torch.float32, torch.bfloat16):
    atol = 1e-5 if dtype == torch.float32 else 6e-2
    for b, s, hq, hk, d, broadcast_pos, non_contig in cases:
        gen = torch.Generator().manual_seed(42)
        q_data = torch.randn(b, s, hq, d, generator=gen, dtype=dtype)
        k_data = torch.randn(b, s, hk, d, generator=gen, dtype=dtype)
        if non_contig and s > 0:
            q_data = q_data.transpose(1, 2).contiguous().transpose(1, 2)
            k_data = k_data.transpose(1, 2).contiguous().transpose(1, 2)
        pb = 1 if broadcast_pos else b
        angles = torch.randn(pb, s, d // 2, generator=gen, dtype=torch.float32)
        freqs = torch.cat((angles, angles), dim=-1)
        cos = freqs.cos().to(dtype)
        sin = freqs.sin().to(dtype)
        if s > 0:
            pos = (torch.arange(s, dtype=torch.long) * 8192).unsqueeze(0).expand(pb, -1).contiguous()
        else:
            pos = torch.empty((pb, 0), dtype=torch.long)

        q_ref_in = q_data.clone().requires_grad_(True)
        k_ref_in = k_data.clone().requires_grad_(True)
        q_ref, k_ref = _reference_qk(q_ref_in, k_ref_in, cos, sin, pos, beta, orig_max_pe)

        q_f_in = q_data.clone().requires_grad_(True)
        k_f_in = k_data.clone().requires_grad_(True)
        q_f, k_f = fused_ministral3_qk_rope(
            q_f_in,
            k_f_in,
            cos,
            sin,
            pos,
            llama_4_scaling_beta=beta,
            original_max_position_embeddings=orig_max_pe,
        )

        tag = f"dtype={{dtype}},shape=({{b}},{{s}},{{hq}},{{hk}},{{d}}),bc={{broadcast_pos}},nc={{non_contig}}"
        for name, got, want in (("Q", q_f, q_ref), ("K", k_f, k_ref)):
            if got.shape != want.shape or got.dtype != want.dtype:
                findings.append(f"{{tag}} {{name}} meta {{got.shape}}/{{got.dtype}} != {{want.shape}}/{{want.dtype}}")
            elif got.numel() > 0:
                diff = (got.float() - want.float()).abs().max().item()
                if diff > atol:
                    findings.append(f"{{tag}} {{name}} fwd diff={{diff:.6g}} > {{atol}}")

        if s > 0:
            gq = torch.randn_like(q_ref)
            gk = torch.randn_like(k_ref)
            ((q_ref * gq).sum() + (k_ref * gk).sum()).backward()
            ((q_f * gq).sum() + (k_f * gk).sum()).backward()
            for name, got, want in (("dQ", q_f_in.grad, q_ref_in.grad), ("dK", k_f_in.grad, k_ref_in.grad)):
                diff = (got.float() - want.float()).abs().max().item()
                if diff > atol * 4:
                    findings.append(f"{{tag}} {{name}} bwd diff={{diff:.6g}} > {{atol * 4}}")

# Exercise dq_out is None and dk_out is None independently.
q_p = torch.randn(2, 5, 4, 16, dtype=torch.float32, requires_grad=True)
k_p = torch.randn(2, 5, 2, 16, dtype=torch.float32, requires_grad=True)
cos_p = torch.ones(2, 5, 16, dtype=torch.float32)
sin_p = torch.zeros(2, 5, 16, dtype=torch.float32)
pos_p = torch.arange(5, dtype=torch.long).unsqueeze(0).expand(2, -1).contiguous()
q_only, k_only = fused_ministral3_qk_rope(
    q_p, k_p, cos_p, sin_p, pos_p, llama_4_scaling_beta=0.1, original_max_position_embeddings=16384
)
dq_only, dk_none = torch.autograd.grad(q_only.sum(), (q_p, k_p), allow_unused=True, retain_graph=True)
dq_none, dk_only = torch.autograd.grad(k_only.sum(), (q_p, k_p), allow_unused=True)
if dq_only is None or dk_none is not None:
    findings.append(f"q-only partial grad broken: dq={{dq_only is not None}}, dk={{dk_none is not None}}")
if dq_none is not None or dk_only is None:
    findings.append(f"k-only partial grad broken: dq={{dq_none is not None}}, dk={{dk_only is not None}}")

print("{_MARKER}" + "|".join(findings))
"""


def test_fused_ministral3_qk_rope_matches_upstream_under_triton_interpret():
    """Forward and backward parity across odd, zero-length, non-power-of-two, non-contiguous, broadcast and
    partial-grad shapes."""
    findings = probe_findings(_INTERPRET_PROBE, _MARKER)
    assert not findings, "\n".join(findings)


def test_ministral3_and_mistral4_specs_use_native_rmsnorm_and_fused_attention():
    m3 = next(s for s in LIGER_FAMILY_SPECS if "ministral3" in s.model_types)
    m4 = next(s for s in LIGER_FAMILY_SPECS if "mistral4" in s.model_types)
    assert m3.rms_norm_kernel == "native"
    assert m4.rms_norm_kernel == "native"
    assert m3.gqa_rope_attention == ("Ministral3Attention",)
    assert m3.rope is False


def test_can_use_fused_ministral3_attention_guards():
    module = types.SimpleNamespace(
        head_dim=128,
        config=types.SimpleNamespace(
            rope_parameters={"llama_4_scaling_beta": 0.1, "original_max_position_embeddings": 16384}
        ),
    )
    h = torch.randn(1, 4, 32)
    cos = torch.ones(1, 4, 128)
    sin = torch.zeros(1, 4, 128)
    pos = torch.arange(4).unsqueeze(0)
    assert _can_use_fused_ministral3_attention(module, h, (cos, sin), pos, None, {}) is None
    assert _can_use_fused_ministral3_attention(module, h, (cos, sin), pos, object(), {}) is None
    assert _can_use_fused_ministral3_attention(module, h, (cos, sin), pos, None, {"past_key_values": object()}) is None


def test_patched_ministral3_attention_preserves_identity_fallback_pickle_and_warmups():
    """Subprocess: applying Liger rebinds ``Ministral3Attention`` for the rest of the process."""
    script = """
import pickle
import torch
from transformers import Ministral3Config
from transformers.models.ministral3 import modeling_ministral3 as m3
from transformers.models.ministral3.modeling_ministral3 import Ministral3Attention, Ministral3RotaryEmbedding

from halo.model_loading.liger.cross_entropy import warm_flce_head
from halo.model_loading.liger.dispatch import apply_liger_kernel
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import (
    _PATCHED_MARKER,
    _warm_fused_glu_modules,
    _warm_ministral3_attention_modules,
    apply_fused_modules,
    apply_fused_modules_to_model,
)
from halo.models.kernel_warmups import _warmups

cfg = Ministral3Config(
    hidden_size=64,
    num_hidden_layers=1,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    intermediate_size=128,
    vocab_size=128,
    attn_implementation="eager",
)

torch.manual_seed(0)
ref_attn = Ministral3Attention(cfg, layer_idx=0).eval()
rotary = Ministral3RotaryEmbedding(cfg)
x = torch.randn(2, 5, 64)
pos = torch.arange(5).unsqueeze(0).expand(2, -1)
cos, sin = rotary(x, pos)
ref_out, _ = ref_attn(x, (cos, sin), attention_mask=None, position_ids=pos)

findings = []
spec = next(s for s in LIGER_FAMILY_SPECS if "ministral3" in s.model_types)

inst_attn = Ministral3Attention(cfg, layer_idx=0).eval()
inst_attn.load_state_dict(ref_attn.state_dict())
apply_fused_modules_to_model(inst_attn, spec, {"gqa_rope_attention": True})
roundtripped = pickle.loads(pickle.dumps(inst_attn))
rt_out, _ = roundtripped(x, (cos, sin), attention_mask=None, position_ids=pos)
if not torch.equal(rt_out, ref_out):
    findings.append("pickled instance-bound Ministral3Attention output differs")

roles = apply_fused_modules(m3, spec, {"gqa_rope_attention": True})
if not any("GQARoPE(" in r for r in roles):
    findings.append(f"GQARoPE role missing from {roles}")
if _warm_ministral3_attention_modules not in _warmups:
    findings.append("_warm_ministral3_attention_modules not registered in _warmups")

patched_attn = m3.Ministral3Attention(cfg, layer_idx=0).eval()
patched_attn.load_state_dict(ref_attn.state_dict())
if type(patched_attn).__name__ != "Ministral3Attention":
    findings.append(f"class name changed to {type(patched_attn).__name__}")
out, _ = patched_attn(x, (cos, sin), attention_mask=None, position_ids=pos)
if not torch.equal(out, ref_out):
    findings.append("CPU fallback output differs from unpatched Ministral3Attention")

_warm_ministral3_attention_modules(patched_attn)

m3.Ministral3Attention = Ministral3Attention
applied = apply_liger_kernel(cfg)
if not applied or not applied.get("rms_norm") or not applied.get("fused_linear_cross_entropy"):
    findings.append(f"unexpected applied config: {applied}")
if getattr(m3.Ministral3Attention, _PATCHED_MARKER, None) != "gqa_rope_attention":
    findings.append("apply_liger_kernel did not patch Ministral3Attention")
for fn in (_warm_ministral3_attention_modules, _warm_fused_glu_modules, warm_flce_head):
    if fn not in _warmups:
        findings.append(f"{fn.__name__} not registered in _warmups")

print("PATCH_FINDINGS:" + "|".join(findings))
"""
    findings = probe_findings(script, "PATCH_FINDINGS:")
    assert not findings, "\n".join(findings)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
