#!/usr/bin/env python
"""Single-group EP expert gradient scaling uses ``torch._foreach_mul_`` with the reciprocal instead of a per-tensor
``div_`` loop, matching CUDA per-tensor rounding across mixed dtypes and skipping divisor 1."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import halo.trainers.parallelism.grad_sync as grad_sync_mod
from halo.trainers.parallelism.grad_sync import GradientSyncMixin


class _StubTrainer(GradientSyncMixin):
    def __init__(self, params: list[nn.Parameter], *, stage_world_size: int, expert_tp_size: int = 1):
        self._params = params
        self.state = SimpleNamespace(global_step=0)
        self._ep_config = SimpleNamespace(
            runs_post_backward_sweep=True,
            sweep_reduces_across_replicas=False,
            expert_replica_group=None,
            stage_world_size=stage_world_size,
            expert_tp_size=expert_tp_size,
            fp32_grad_reduce=False,
        )

    def _classify_deferred_params(self, ep_cfg):
        return self._params, [], []


@pytest.mark.parametrize("divisor", [2, 4, 8])
def test_single_group_expert_divide_uses_foreach_mul_and_matches_per_tensor_div(divisor, monkeypatch):
    torch.manual_seed(0)
    fp32_param = nn.Parameter(torch.randn(4, 16, dtype=torch.float32))
    bf16_param = nn.Parameter(torch.randn(4, 16, dtype=torch.bfloat16))
    none_param = nn.Parameter(torch.randn(4, 16, dtype=torch.float32))
    fp32_param.grad = torch.randn_like(fp32_param)
    bf16_param.grad = torch.randn_like(bf16_param)
    none_param.grad = None

    expected_fp32 = fp32_param.grad.clone().div_(divisor)
    expected_bf16 = bf16_param.grad.clone().div_(divisor)

    calls: list[tuple[int, float]] = []
    real_foreach_mul = torch._foreach_mul_

    def spy_foreach_mul(tensors, scalar):
        calls.append((len(tensors), scalar))
        return real_foreach_mul(tensors, scalar)

    monkeypatch.setattr(torch, "_foreach_mul_", spy_foreach_mul)
    trainer = _StubTrainer([fp32_param, bf16_param, none_param], stage_world_size=divisor)
    trainer._run_deferred_grad_sweep()

    assert calls == [(2, 1.0 / divisor)]
    assert torch.equal(fp32_param.grad, expected_fp32)
    assert torch.equal(bf16_param.grad, expected_bf16)
    assert none_param.grad is None


def test_single_group_expert_divide_skips_empty_and_unit_divisor(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(torch, "_foreach_mul_", lambda tensors, scalar: calls.append(len(tensors)))

    # Empty grad list -> zero launches.
    p_none = nn.Parameter(torch.randn(4, 4))
    _StubTrainer([p_none], stage_world_size=8)._run_deferred_grad_sweep()
    assert calls == []

    # Pure ETP (stage_world_size == expert_tp_size -> expert_divisor == 1) -> zero launches and untouched grads.
    p = nn.Parameter(torch.randn(4, 4))
    p.grad = torch.randn_like(p)
    before = p.grad.clone()
    _StubTrainer([p], stage_world_size=8, expert_tp_size=8)._run_deferred_grad_sweep()
    assert calls == []
    assert torch.equal(p.grad, before)


def test_large_expert_grads_use_per_tensor_div_and_small_use_foreach(monkeypatch):
    monkeypatch.setattr(grad_sync_mod, "_FOREACH_SCALE_MAX_BYTES", 1024)
    torch.manual_seed(1)
    small = nn.Parameter(torch.randn(16, dtype=torch.float32))  # 64 B < 1024 B
    large = nn.Parameter(torch.randn(512, dtype=torch.float32))  # 2048 B >= 1024 B
    small.grad = torch.randn_like(small)
    large.grad = torch.randn_like(large)
    expected_small = small.grad.clone().div_(8)
    expected_large = large.grad.clone().div_(8)

    foreach_seen: list[int] = []
    real_foreach_mul = torch._foreach_mul_

    def spy_foreach_mul(tensors, scalar):
        foreach_seen.extend(id(t) for t in tensors)
        return real_foreach_mul(tensors, scalar)

    monkeypatch.setattr(torch, "_foreach_mul_", spy_foreach_mul)
    _StubTrainer([small, large], stage_world_size=8)._run_deferred_grad_sweep()

    assert foreach_seen == [id(small.grad)]
    assert torch.equal(small.grad, expected_small)
    assert torch.equal(large.grad, expected_large)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
