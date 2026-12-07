#!/usr/bin/env python
"""CPU contract tests for ``halo.kernels.moe_router`` and its ``EPGroupLimitedMoELayerBase`` dispatch gates."""

from __future__ import annotations

import pytest
import torch
from transformers import Mistral4Config
from transformers.models.glm4_moe_lite import Glm4MoeLiteConfig
from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteMoE
from transformers.models.mistral4.modeling_mistral4 import Mistral4MoE

from halo.distributed.expert_parallel.families.glm4 import EPGlm4MoELayer
from halo.distributed.expert_parallel.families.mistral4 import EPMistral4MoELayer
from halo.distributed.expert_parallel.moe_layer import shared_experts_layer
from halo.kernels import moe_router as moe_router_mod
from halo.kernels.moe_router import can_use_fused_moe_router, fused_moe_router
from tests.common.parallelism import single_process_ep_config

E, H, M, K = 8, 16, 32, 2


def _mistral4_layer(*, n_group: int = 1, norm_topk_prob: bool = True, scaling: float = 1.0) -> EPMistral4MoELayer:
    cfg = Mistral4Config(
        vocab_size=64,
        hidden_size=H,
        intermediate_size=M,
        moe_intermediate_size=M,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        kv_lora_rank=8,
        q_lora_rank=None,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=4,
        n_routed_experts=E,
        num_experts_per_tok=K,
        n_group=n_group,
        topk_group=1,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=scaling,
    )
    return EPMistral4MoELayer(Mistral4MoE(cfg), single_process_ep_config(E)).cpu()


def _glm4_layer(*, n_group: int = 1) -> EPGlm4MoELayer:
    cfg = Glm4MoeLiteConfig(
        vocab_size=64,
        hidden_size=H,
        intermediate_size=M,
        moe_intermediate_size=M,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        n_shared_experts=1,
        n_routed_experts=E,
        num_experts_per_tok=K,
        n_group=n_group,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.8,
    )
    return EPGlm4MoELayer(Glm4MoeLiteMoE(cfg), single_process_ep_config(E)).cpu()


def test_can_use_fused_moe_router_rejects_cpu_and_out_of_range_shapes():
    assert not can_use_fused_moe_router(torch.zeros(4, 128), top_k=4)
    assert not can_use_fused_moe_router(torch.zeros(2, 4, 128), top_k=4)


def test_fused_moe_router_raises_loudly_on_cpu_or_bad_inputs(monkeypatch):
    with pytest.raises(ValueError, match="2-D CUDA tensor"):
        fused_moe_router(
            torch.zeros(4, 8),
            None,
            top_k=2,
            score_kind="softmax",
            norm_topk_prob=True,
            norm_eps=1e-20,
            routed_scaling_factor=1.0,
        )
    # Device mismatch between logits and bias raises ValueError cleanly.
    monkeypatch.setattr(moe_router_mod, "can_use_fused_moe_router", lambda logits, top_k: True)
    with pytest.raises(ValueError, match="bias on device"):
        fused_moe_router(
            torch.zeros(4, 8, device="meta"),
            torch.zeros(8, device="cpu"),
            top_k=2,
            score_kind="softmax",
            norm_topk_prob=True,
            norm_eps=1e-20,
            routed_scaling_factor=1.0,
        )


def test_fused_moe_router_does_not_alias_returned_weights_in_saved_tensors(monkeypatch):
    """When ``norm_topk_prob=False``, saving returned ``weights`` as dummy ``denom`` breaks in-place ops on output."""
    saved_objs: list[tuple[torch.Tensor, ...]] = []

    class _FakeCtx:
        def save_for_backward(self, *tensors):
            saved_objs.append(tensors)

        def mark_non_differentiable(self, *tensors):
            pass

        def set_materialize_grads(self, flag):
            pass

    # Stub kernel grid dispatch ``kernel[grid](*args, **kwargs)`` as a no-op on CPU.
    noop_kernel = type("_K", (), {"__getitem__": lambda self, g: lambda *a, **kw: None})()
    monkeypatch.setattr(moe_router_mod, "_moe_router_fwd_kernel", noop_kernel)
    ctx = _FakeCtx()
    _, weights = moe_router_mod._FusedMoERouter.forward(ctx, torch.zeros(4, 8), None, 2, True, False, 0.0, 1.0)
    assert saved_objs and all(t is not weights for t in saved_objs[0])


def test_score_kind_polymorphism_matches_eager_scores():
    torch.manual_seed(0)
    logits = torch.randn(5, E)
    m4 = _mistral4_layer()
    glm4 = _glm4_layer()
    assert m4._SCORE_KIND == "softmax"
    assert glm4._SCORE_KIND == "sigmoid"
    assert torch.equal(m4._routing_scores(logits), logits.softmax(dim=-1))
    assert torch.equal(glm4._routing_scores(logits), logits.sigmoid())


def test_group_limited_layer_dispatches_to_fused_router_only_when_eligible(monkeypatch):
    calls: list[dict] = []

    def spy_fused(logits, bias, **kwargs):
        calls.append({"shape": tuple(logits.shape), "has_bias": bias is not None, **kwargs})
        scores = logits.softmax(dim=-1) if kwargs["score_kind"] == "softmax" else logits.sigmoid()
        sel = scores if bias is None else scores + bias
        idx = torch.topk(sel, k=kwargs["top_k"], dim=-1, sorted=False)[1]
        w = scores.gather(1, idx)
        if kwargs["norm_topk_prob"]:
            w = w / (w.sum(dim=-1, keepdim=True) + kwargs["norm_eps"])
        return idx, w * kwargs["routed_scaling_factor"]

    monkeypatch.setattr(shared_experts_layer, "can_use_fused_moe_router", lambda logits, top_k: True)
    monkeypatch.setattr(shared_experts_layer, "fused_moe_router", spy_fused)

    logits = torch.randn(6, E)
    m4 = _mistral4_layer(n_group=1, norm_topk_prob=True, scaling=2.5)
    m4.route_tokens_to_experts(logits)
    assert len(calls) == 1
    assert calls[-1] == {
        "shape": (6, E),
        "has_bias": False,
        "top_k": K,
        "score_kind": "softmax",
        "norm_topk_prob": True,
        "norm_eps": m4._TOPK_WEIGHT_NORM_EPS,
        "routed_scaling_factor": 2.5,
    }

    # Transient balancing bias flows through to the fused router.
    m4.enable_bias_balancing()
    m4.route_tokens_to_experts(logits)
    assert len(calls) == 2 and calls[-1]["has_bias"] is True

    # Routing replay forces eager so flip counting and recompute scope stay untouched.
    m4._forced_topk_indices = torch.zeros((6, K), dtype=torch.long)
    m4.route_tokens_to_experts(logits)
    assert len(calls) == 2

    # n_group > 1 forces eager.
    m4_grouped = _mistral4_layer(n_group=2)
    m4_grouped.route_tokens_to_experts(logits)
    assert len(calls) == 2

    # Native correction bias (GLM-4) flows through to the fused router.
    glm4 = _glm4_layer(n_group=1)
    glm4.route_tokens_to_experts(logits)
    assert len(calls) == 3
    assert calls[-1]["score_kind"] == "sigmoid" and calls[-1]["has_bias"] is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
