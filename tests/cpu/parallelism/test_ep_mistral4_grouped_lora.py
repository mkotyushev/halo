#!/usr/bin/env python
"""End-to-end CPU readiness test for Mistral4 EP grouped-LoRA alongside MLA PEFT adapters, plus no-op dtype cast
avoidance in ``_expert_proj``."""

from __future__ import annotations

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Mistral4Config, Mistral4ForCausalLM

from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.model_loading.parallel.peft_setup import apply_expert_lora_trainability
from halo.models.moe.expert_lora_spec import ExpertLoraSpec
from tests.common.parallelism import single_process_ep_config

MLA_TARGETS = ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj")
EXPERT_TARGETS = ("gate_up_proj", "down_proj")


def _tiny_mistral4_model() -> Mistral4ForCausalLM:
    cfg = Mistral4Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=1,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
    )
    return Mistral4ForCausalLM(cfg).to(torch.bfloat16)


def test_mistral4_ep_grouped_lora_and_mla_peft_forward_backward():
    torch.manual_seed(0)
    model = _tiny_mistral4_model()
    spec = ExpertLoraSpec(r=8, alpha=16.0, dropout=0.0, projections=frozenset({"gate", "up", "down"}))
    ep_cfg = single_process_ep_config(
        4,
        experts_fsdp_managed=False,
        fp32_experts=False,
        use_grouped_gemm=False,
        expert_lora=spec,
    )
    apply_ep_layers(model, ep_cfg)
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=list(MLA_TARGETS)))
    apply_expert_lora_trainability(model)

    ep_layers = named_ep_layers(model)
    assert len(ep_layers) == 2
    for _, layer in ep_layers:
        assert layer.has_expert_lora
        assert layer._expert_lora_attrs == frozenset(EXPERT_TARGETS)
        for attr in EXPERT_TARGETS:
            assert not getattr(layer, attr).requires_grad
            lora_a = getattr(layer, f"{attr}_lora_A")
            lora_b = getattr(layer, f"{attr}_lora_B")
            # Re-init non-zero B so both A and B receive non-zero grads on step 1.
            with torch.no_grad():
                lora_b.normal_(std=0.02)
            assert lora_a.requires_grad and lora_b.requires_grad
            assert lora_a.dtype == torch.bfloat16 and lora_b.dtype == torch.bfloat16

    ids = torch.randint(0, 64, (2, 8))
    out = model(input_ids=ids, labels=ids)
    assert torch.isfinite(out.loss)
    out.loss.backward()

    for _, layer in ep_layers:
        for attr in EXPERT_TARGETS:
            assert getattr(layer, attr).grad is None
            for suffix in ("_lora_A", "_lora_B"):
                grad = getattr(layer, f"{attr}{suffix}").grad
                assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0

    mla_grads = [
        name
        for name, param in model.named_parameters()
        if param.requires_grad and any(t in name for t in MLA_TARGETS) and param.grad is not None
    ]
    assert len(mla_grads) == 2 * len(MLA_TARGETS) * 2  # 2 layers x 5 projections x (lora_A, lora_B)


@pytest.mark.parametrize("fp32_experts", [False, True])
def test_expert_proj_skips_redundant_adapter_cast_when_dtype_matches(fp32_experts, monkeypatch):
    """When adapters already match ``out_dtype``, ``_expert_proj`` must pass the Parameter directly to ``_grouped_mm``;
    when ``fp32_experts=True``, it casts adapters cleanly to ``out_dtype``."""
    torch.manual_seed(0)
    model = _tiny_mistral4_model()
    spec = ExpertLoraSpec(r=8, alpha=8.0, dropout=0.0, projections=frozenset({"gate", "up", "down"}))
    apply_ep_layers(
        model, single_process_ep_config(4, experts_fsdp_managed=False, fp32_experts=fp32_experts, expert_lora=spec)
    )
    _, layer = named_ep_layers(model)[0]

    seen_weights: list[torch.Tensor] = []

    def fake_grouped_mm(mat_a, mat_b, *, offs=None, lowp=True):
        seen_weights.append(mat_b)
        ends = offs.tolist()
        starts = [0, *ends[:-1]]
        return torch.cat([mat_a[s:e] @ mat_b[g] for g, (s, e) in enumerate(zip(starts, ends, strict=True))], dim=0)

    monkeypatch.setattr(layer, "_expert_base_proj", lambda x_, attr, offs_, dt: torch.zeros(x_.shape[0], 64, dtype=dt))
    monkeypatch.setattr(layer, "_grouped_mm", fake_grouped_mm)
    x = torch.randn(4, 32, dtype=torch.bfloat16)
    offs = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    out = layer._expert_proj(x, "gate_up_proj", offs, torch.bfloat16)
    assert out.shape == (4, 64)
    assert len(seen_weights) == 2
    assert all(w.dtype == torch.bfloat16 for w in seen_weights)
    if not fp32_experts:
        assert seen_weights[0] is layer.gate_up_proj_lora_A
        assert seen_weights[1] is layer.gate_up_proj_lora_B


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
