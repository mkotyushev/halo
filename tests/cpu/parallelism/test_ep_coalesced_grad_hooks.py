#!/usr/bin/env python
"""Coalesced in-backward EP shared-expert gradient hooks: 3 shared-expert params reduce in 1 flat ``all_reduce``
instead of 3, stay safe under post-init partial/full freezes, ``grad_accum > 1`` and reentrant backward, and match
uncoalesced per-param ``reduce_grad`` bit for bit."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from accelerate.state import GradientState
from transformers import Mistral4Config
from transformers.models.mistral4.modeling_mistral4 import Mistral4MoE

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.mistral4 import EPMistral4MoELayer
from halo.distributed.grad_reduce import reduce_grad
from tests.common.parallelism import stubbed_process_groups

E, H, M, K = 4, 16, 32, 2


def _build_mistral4_ep_layer(*, fp32_grad_reduce: bool = False, dtype: torch.dtype = torch.bfloat16):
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
        n_shared_experts=1,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
    )
    torch.manual_seed(0)
    block = Mistral4MoE(cfg).to(dtype)
    with stubbed_process_groups(world_size=4, rank=0):
        ep_cfg = EPConfig(
            ep_size=4,
            stage_world_size=4,
            nvlink_domain_size=4,
            use_grouped_gemm=False,
            experts_fsdp_managed=False,
            fp32_router=True,
            fp32_grad_reduce=fp32_grad_reduce,
        )
        ep_cfg.finalize_expert_assignment(E)
        layer = EPMistral4MoELayer(block, ep_cfg).cpu()
    return layer, ep_cfg


def _run_shared_backward(layer: EPMistral4MoELayer, x: torch.Tensor, *, sync: bool = True):
    GradientState()._set_sync_gradients(sync)
    out = layer.shared_experts(x)
    out.float().sum().backward()


@pytest.mark.parametrize("fp32_grad_reduce", [False, True])
def test_shared_experts_coalesce_three_params_into_one_all_reduce_bit_identical(fp32_grad_reduce):
    layer, _ = _build_mistral4_ep_layer(fp32_grad_reduce=fp32_grad_reduce)
    shared_params = list(layer.shared_experts.parameters())
    assert len(shared_params) == 3

    # Record uncoalesced reference gradients by running with sync disabled, then applying per-param reduce_grad.
    torch.manual_seed(11)
    x = torch.randn(2, 5, H, dtype=torch.bfloat16)
    _run_shared_backward(layer, x, sync=False)
    ref_grads = [p.grad.clone() for p in shared_params]

    def fake_all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
        # Deterministic stand-in for summing across 4 ranks: multiply by 3.0.
        tensor.mul_(3.0)

    with patch.object(dist, "all_reduce", fake_all_reduce):
        for g in ref_grads:
            reduce_grad(g, op=dist.ReduceOp.SUM, divisor=4, group=None, fp32=fp32_grad_reduce)

    # Now run with coalesced hooks active and count dist.all_reduce calls.
    for p in shared_params:
        p.grad = None
    ar_shapes: list[tuple[tuple[int, ...], torch.dtype]] = []

    def spy_all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
        ar_shapes.append((tuple(tensor.shape), tensor.dtype))
        tensor.mul_(3.0)

    with patch.object(dist, "all_reduce", spy_all_reduce):
        _run_shared_backward(layer, x, sync=True)

    expected_numel = sum(p.numel() for p in shared_params)
    expected_dtype = torch.float32 if fp32_grad_reduce else torch.bfloat16
    assert ar_shapes == [((expected_numel,), expected_dtype)]
    for param, ref in zip(shared_params, ref_grads, strict=True):
        assert torch.equal(param.grad, ref)


def test_post_init_partial_and_single_freeze_flush_without_deadlock():
    layer, _ = _build_mistral4_ep_layer()
    shared_params = list(layer.shared_experts.parameters())
    x = torch.randn(2, 4, H, dtype=torch.bfloat16)

    # Freeze 1 of 3 after construction -> must still flush the remaining 2 in 1 coalesced all_reduce.
    shared_params[0].requires_grad_(False)
    calls: list[int] = []
    with patch.object(dist, "all_reduce", lambda t, **kw: calls.append(t.numel())):
        _run_shared_backward(layer, x, sync=True)
    assert calls == [shared_params[1].numel() + shared_params[2].numel()]

    # Freeze 2 of 3 -> single remaining param reduces directly in place.
    for p in shared_params:
        p.grad = None
    shared_params[1].requires_grad_(False)
    calls.clear()
    with patch.object(dist, "all_reduce", lambda t, **kw: calls.append(t.numel())):
        _run_shared_backward(layer, x, sync=True)
    assert calls == [shared_params[2].numel()]

    # Freeze all 3 (e.g. LoRA) -> 0 all_reduce calls.
    for p in shared_params:
        p.grad = None
    shared_params[2].requires_grad_(False)
    calls.clear()
    with patch.object(dist, "all_reduce", lambda t, **kw: calls.append(t.numel())):
        out = layer.shared_experts(x.detach().requires_grad_(True))
        out.float().sum().backward()
    assert calls == []


def test_grad_accum_and_repeated_backward_clear_ready_state_cleanly():
    layer, _ = _build_mistral4_ep_layer()
    shared_params = list(layer.shared_experts.parameters())
    total_numel = sum(p.numel() for p in shared_params)
    calls: list[int] = []

    with patch.object(dist, "all_reduce", lambda t, **kw: calls.append(t.numel())):
        # 2 non-sync microsteps -> 0 collectives.
        for _ in range(2):
            _run_shared_backward(layer, torch.randn(2, 3, H, dtype=torch.bfloat16), sync=False)
        assert calls == []
        # Final microstep -> 1 coalesced collective.
        _run_shared_backward(layer, torch.randn(2, 3, H, dtype=torch.bfloat16), sync=True)
        assert calls == [total_numel]
        # Second step (or nested reentrant backward) -> fires cleanly again.
        for p in shared_params:
            p.grad = None
        _run_shared_backward(layer, torch.randn(2, 3, H, dtype=torch.bfloat16), sync=True)
        assert calls == [total_numel, total_numel]


def test_synthetic_probe_invoking_coalesced_hook_reports_direct_reduce():
    """Matches ``ep_bitwise._hook_effect`` calling each registered hook on a synthetic probe tensor."""
    layer, _ = _build_mistral4_ep_layer()
    p0 = next(layer.shared_experts.parameters())
    hook = next(iter(p0._post_accumulate_grad_hooks.values()))
    probe = torch.zeros((), dtype=p0.dtype, requires_grad=True)
    probe.grad = torch.ones((), dtype=p0.dtype)
    calls: list[int] = []
    GradientState()._set_sync_gradients(True)
    with patch.object(dist, "all_reduce", lambda t, **kw: calls.append(t.numel())):
        hook(probe)
    assert calls == [1]
    assert probe.grad.item() == pytest.approx(0.25)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
