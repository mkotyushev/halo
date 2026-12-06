#!/usr/bin/env python
"""``EPMistral4MoELayer`` routes through ``_linear_router_logits`` without running ``Mistral4TopkRouter.forward`` a
second time, matching ``Mistral4MoE`` forward and backward across routing knobs and edge token counts."""

from __future__ import annotations

import copy

import pytest
import torch
from transformers import Mistral4Config
from transformers.models.mistral4.modeling_mistral4 import Mistral4MoE

from halo.distributed.expert_parallel.families.mistral4 import EPMistral4MoELayer
from tests.common.parallelism import single_process_ep_config

_E, _H, _M, _K = 8, 16, 32, 4


def _mistral4_moe(*, n_group: int = 1, topk_group: int = 1, routed_scaling_factor: float = 1.0) -> Mistral4MoE:
    config = Mistral4Config(
        vocab_size=64,
        hidden_size=_H,
        intermediate_size=_M,
        moe_intermediate_size=_M,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        kv_lora_rank=8,
        q_lora_rank=None,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=4,
        n_routed_experts=_E,
        n_shared_experts=1,
        num_experts_per_tok=_K,
        n_group=n_group,
        topk_group=topk_group,
        norm_topk_prob=True,
        routed_scaling_factor=routed_scaling_factor,
    )
    block = Mistral4MoE(config)
    with torch.no_grad():
        for p in block.parameters():
            p.normal_(0.0, 0.05)
    return block


def test_the_router_module_never_runs(monkeypatch):
    """Skipping ``Mistral4TopkRouter.forward`` avoids its redundant group-limited top-k and makes ``SEVERS_AUX_LOSS``
    accurate."""
    assert EPMistral4MoELayer.SEVERS_AUX_LOSS is True
    torch.manual_seed(0)
    layer = EPMistral4MoELayer(_mistral4_moe(), single_process_ep_config(_E)).cpu()

    def refuse(*_args, **_kwargs):
        raise AssertionError("EPMistral4MoELayer called Mistral4TopkRouter.forward")

    monkeypatch.setattr(layer.gate, "forward", refuse)
    x = torch.randn(2, 7, _H, requires_grad=True)
    out = layer(x)
    out.sum().backward()
    assert x.grad is not None and layer.gate.weight.grad is not None


@pytest.mark.parametrize("seq_len", [1, 2, 3, 17, 64])
@pytest.mark.parametrize("scale", [1.0, 2.5], ids=["scale1", "scale2p5"])
@pytest.mark.parametrize("n_group", [1, 2], ids=["g1", "g2"])
def test_linear_router_logits_matches_reference_forward_and_grads(seq_len, scale, n_group):
    """Forward output and input/router/shared-expert gradients match the upstream ``Mistral4MoE`` block."""
    torch.manual_seed(42)
    ref = _mistral4_moe(n_group=n_group, topk_group=1, routed_scaling_factor=scale)
    ep = EPMistral4MoELayer(copy.deepcopy(ref), single_process_ep_config(_E)).cpu()

    x_ref = torch.randn(2, seq_len, _H, requires_grad=True)
    x_ep = x_ref.detach().clone().requires_grad_(True)
    y_ref = ref(x_ref)
    y_ep = ep(x_ep)
    assert torch.allclose(y_ep, y_ref, rtol=1e-5, atol=1e-6)

    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_ep.backward(grad_out)
    assert torch.allclose(x_ep.grad, x_ref.grad, rtol=1e-5, atol=1e-6)
    assert torch.allclose(ep.gate.weight.grad, ref.gate.weight.grad, rtol=1e-5, atol=1e-6)
    assert torch.allclose(
        ep.shared_experts.down_proj.weight.grad, ref.shared_experts.down_proj.weight.grad, rtol=1e-5, atol=1e-6
    )


def test_transient_balancing_bias_still_steers_selection_without_touching_weights():
    """When transient bias is installed, selection reads biased scores while gate weights stay unbiased."""
    torch.manual_seed(7)
    layer = EPMistral4MoELayer(_mistral4_moe(), single_process_ep_config(_E)).cpu()
    x = torch.randn(1, 5, _H)
    idx_plain, w_plain = layer._route_hidden_states(x.view(-1, _H))
    bias = torch.zeros(_E)
    bias[:_K] = 100.0
    assert layer.enable_bias_balancing()
    layer.balancing_biases.copy_(bias)
    idx_biased, w_biased = layer._route_hidden_states(x.view(-1, _H))
    assert all(set(row.tolist()) == set(range(_K)) for row in idx_biased)
    assert torch.allclose(w_biased.sum(dim=-1), torch.ones(5), atol=1e-5)
    assert not torch.equal(idx_plain.sort(dim=-1).values, idx_biased.sort(dim=-1).values)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
