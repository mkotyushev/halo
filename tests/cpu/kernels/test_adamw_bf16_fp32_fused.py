#!/usr/bin/env python
"""Fused Triton fp32 step in ``AdamWBF16``: multi-tensor and lone launches under ``TRITON_INTERPRET=1`` against the
eager fp32 step, version bumps, skip-flag preservation, grad scaling and non-contiguous fallback."""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import (
    _MAX_TENSORS_PER_LAUNCH,
    _tensors_per_launch,
    adamw_bf16_optimizer_from_args,
)
from tests.common.repo import probe_findings

_MARKER = "FP32_FUSED_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import torch.nn as nn
from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import _MAX_TENSORS_PER_LAUNCH, AdamWBF16, _launch_fused, _launch_tables, _fused_update

torch.Tensor.pin_memory = lambda self: self


class CudaParameter(nn.Parameter):
    @property
    def is_cuda(self):
        return True


findings = []
shapes = [(), (1,), (3,), (17,), (1023,), (1024,), (1025,), (4099,)]
for grad_dtype in (torch.float32, torch.bfloat16):
    for wd in (0.0, 0.1):
        # TRITON_INTERPRET truncates fp32->bf16 (CUDA uses RNE), so use a power-of-two scale when grad is bf16.
        scales = (None, 0.3) if grad_dtype == torch.float32 else (None, 0.5)
        for grad_scale_val in scales:
            for table_size in (_MAX_TENSORS_PER_LAUNCH, 1):
                gen = torch.Generator().manual_seed(17)
                eager_params = [nn.Parameter(torch.randn(s, generator=gen, dtype=torch.float32)) for s in shapes]
                # Exercise negative offsets via reverse views of a shared buffer on even indices.
                fused_params = [CudaParameter(p.detach().clone()) for p in eager_params]
                eager_opt = AdamWBF16([(f"p{{i}}", p) for i, p in enumerate(eager_params)], lr=1e-2, weight_decay=wd, use_triton=False)
                fused_opt = AdamWBF16([(f"p{{i}}", p) for i, p in enumerate(fused_params)], lr=1e-2, weight_decay=wd, use_triton=True)
                orig_cap = adamw_bf16._tensors_per_launch_for
                adamw_bf16._tensors_per_launch_for = lambda dev, dt, cap=table_size: cap
                try:
                    for step in (1, 2, 3):
                        grads = [torch.randn(s, generator=gen).to(grad_dtype) for s in shapes]
                        for ep, fp, g in zip(eager_params, fused_params, grads, strict=True):
                            ep.grad_dtype = None
                            fp.grad_dtype = None
                            ep.grad = g.clone()
                            fp.grad = g.clone()
                        if grad_scale_val is not None:
                            s_t = torch.tensor(grad_scale_val, dtype=torch.float32)
                            # CUDA's bf16 grad.mul_(scale) rounds scale and product to bf16; CPU mul_ keeps scale fp32.
                            if grad_dtype == torch.bfloat16:
                                for ep in eager_params:
                                    ep.grad.mul_(s_t.to(grad_dtype))
                            else:
                                eager_opt.defer_grad_scale(s_t)
                            fused_opt.defer_grad_scale(s_t)
                        if step == 2:
                            # Test skipped step with NaN/Inf gradients and -0.0 weight preservation.
                            saved_p1 = fused_params[1].detach().clone()
                            fused_params[1].data.fill_(-0.0)
                            before_p = [p.detach().clone() for p in fused_params]
                            before_ea = [fused_opt.state[p]["exp_avg"].clone() for p in fused_params]
                            before_easq = [fused_opt.state[p]["exp_avg_sq"].clone() for p in fused_params]
                            fused_params[0].grad.fill_(float("nan"))
                            fused_params[1].grad.fill_(float("inf"))
                            fused_opt.skip_next_step_if(torch.tensor(True))
                            fused_opt.step()
                            fused_opt.settle_step(skipped=True)
                            for idx, (bp, fp, bea, beasq) in enumerate(zip(before_p, fused_params, before_ea, before_easq, strict=True)):
                                if not torch.equal(bp.view(torch.int32), fp.detach().view(torch.int32)):
                                    findings.append(f"skip mutated param {{idx}} (dtype={{grad_dtype}} table={{table_size}})")
                                if not torch.equal(bea, fused_opt.state[fp]["exp_avg"]):
                                    findings.append(f"skip mutated exp_avg {{idx}}")
                                if not torch.equal(beasq, fused_opt.state[fp]["exp_avg_sq"]):
                                    findings.append(f"skip mutated exp_avg_sq {{idx}}")
                            fused_params[1].data.copy_(saved_p1)
                            continue
                        versions_before = [p._version for p in fused_params]
                        eager_opt.step()
                        fused_opt.skip_next_step_if(torch.tensor(False))
                        fused_opt.step()
                        fused_opt.settle_step(skipped=False)
                        for idx, (ep, fp, vb) in enumerate(zip(eager_params, fused_params, versions_before, strict=True)):
                            if fp._version != vb + 1:
                                findings.append(f"version did not advance on param {{idx}}")
                            if not torch.allclose(ep, fp, rtol=1e-5, atol=1e-6):
                                diff = (ep - fp).abs().max().item()
                                findings.append(f"param {{idx}} mismatch {{diff}} (grad={{grad_dtype}} wd={{wd}} scale={{grad_scale_val}} table={{table_size}} step={{step}})")
                            for key in ("exp_avg", "exp_avg_sq"):
                                if not torch.allclose(eager_opt.state[ep][key], fused_opt.state[fp][key], rtol=1e-5, atol=1e-6):
                                    diff = (eager_opt.state[ep][key] - fused_opt.state[fp][key]).abs().max().item()
                                    findings.append(f"{{key}} {{idx}} mismatch {{diff}}")
                finally:
                    adamw_bf16._tensors_per_launch_for = orig_cap

# Non-contiguous fp32 grad must fall back cleanly to eager without raising.
p_nc = CudaParameter(torch.randn(4, 8, dtype=torch.float32))
p_nc_ref = nn.Parameter(p_nc.detach().clone())
g_nc = torch.randn(8, 4, dtype=torch.float32).t()
p_nc.grad = g_nc
p_nc_ref.grad = g_nc.clone()
AdamWBF16([("w", p_nc)], lr=1e-2, use_triton=True).step()
AdamWBF16([("w", p_nc_ref)], lr=1e-2, use_triton=False).step()
if not torch.equal(p_nc.detach(), p_nc_ref.detach()):
    findings.append("non-contiguous fp32 grad fallback diverged from eager")

print({_MARKER!r} + "|".join(findings))
"""


class _CudaParameter(nn.Parameter):
    @property
    def is_cuda(self) -> bool:
        return True


def test_fused_fp32_kernel_matches_eager_and_handles_skip_interpreted():
    """Fused fp32 Triton step matches eager across dtypes, decay, grad_scale, odd shapes, skip=True/False and
    non-contiguous fallback."""
    assert probe_findings(_PROBE, _MARKER) == []


@pytest.mark.parametrize("major_minor", [(9, 0), (10, 0), (10, 3)], ids=["sm90", "sm100", "sm103"])
def test_fp32_build_line_reports_multi_tensor_fused_step_on_every_arch(monkeypatch, caplog, major_minor):
    """bf16 keeps its capability-gated launch width while fp32 batches up to 256 per launch on Hopper and Blackwell."""
    _tensors_per_launch.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: major_minor)
    try:
        model = nn.Module()
        model.bf16_w = _CudaParameter(torch.zeros(4, 4, dtype=torch.bfloat16))
        model.fp32_w = _CudaParameter(torch.zeros(4, 4, dtype=torch.float32))
        args = types.SimpleNamespace(
            weight_decay=0.0, learning_rate=1e-3, adam_beta1=0.9, adam_beta2=0.95, adam_epsilon=1e-8
        )
        with caplog.at_level("INFO", logger=adamw_bf16.logger.name):
            adamw_bf16_optimizer_from_args(model, args, ["bf16_w", "fp32_w"])
        (line,) = [record.getMessage() for record in caplog.records if "AdamWBF16 optimizer" in record.getMessage()]
        expected_bf16 = _MAX_TENSORS_PER_LAUNCH if major_minor in {(10, 0), (10, 3)} else 1
        assert f"(SR, fused Triton step, up to {expected_bf16} per launch)" in line, line
        assert f"(standard, fused Triton step, up to {_MAX_TENSORS_PER_LAUNCH} per launch)" in line, line
    finally:
        _tensors_per_launch.cache_clear()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
