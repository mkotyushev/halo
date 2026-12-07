"""The ``halo/kernels/grouped_mm.py`` autograd wrappers (bf16 and FP32-master), with a CPU reference for the CUDA-only
``F.grouped_mm``. The reference enforces the kernel's matching-dtype and int32-offsets contracts."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional
from transformers import Mistral4Config
from transformers.models.mistral4.modeling_mistral4 import Mistral4MoE

import halo.kernels.grouped_mm as grouped_mm_mod
from halo.distributed.expert_parallel.families.mistral4 import EPMistral4MoELayer
from halo.kernels.grouped_mm import fp32_weight_grouped_mm, grouped_mm
from halo.optimizers.adamw_bf16 import AdamWBF16
from tests.common.parallelism import single_process_ep_config


def _reference_grouped_mm(mat_a, mat_b, offs=None):
    """Mimics the kernel's contracts."""
    if mat_a.dtype != mat_b.dtype:
        raise RuntimeError(f"grouped_mm requires matching operand dtypes, got {mat_a.dtype} vs {mat_b.dtype}")
    assert offs is not None and offs.dtype == torch.int32
    ends = offs.tolist()
    starts = [0] + ends[:-1]
    spans = list(zip(starts, ends, strict=True))
    if mat_a.dim() == 2 and mat_b.dim() == 3:
        return torch.cat([mat_a[s:e] @ mat_b[g] for g, (s, e) in enumerate(spans)], dim=0)
    if mat_a.dim() == 2 and mat_b.dim() == 2:
        # Offsets segment the shared dim (a's dim-1, b's dim-0) → stacked per-group [M, N].
        return torch.stack([mat_a[:, s:e] @ mat_b[s:e] for s, e in spans], dim=0)
    raise AssertionError(f"unexpected reference shapes: {mat_a.shape} x {mat_b.shape}")


@pytest.fixture(autouse=True)
def _patch_grouped_mm(monkeypatch):
    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _reference_grouped_mm)


def _inputs():
    torch.manual_seed(0)
    mat_a = torch.randn(6, 8, dtype=torch.bfloat16, requires_grad=True)
    mat_b = torch.randn(2, 8, 4, dtype=torch.bfloat16, requires_grad=True)
    offs = torch.tensor([3, 6], dtype=torch.int64)  # int64 on purpose: forward must normalize to int32.
    return mat_a, mat_b, offs


def test_int64_offsets_are_normalized_and_grads_keep_input_dtype():
    mat_a, mat_b, offs = _inputs()
    out = grouped_mm(mat_a, mat_b, offs=offs)
    assert out.dtype == torch.bfloat16
    out.float().sum().backward()
    assert mat_a.grad is not None and mat_a.grad.dtype == torch.bfloat16
    assert mat_b.grad is not None and mat_b.grad.dtype == torch.bfloat16


@pytest.mark.parametrize("weight_cacheable", [True, False])
@pytest.mark.parametrize("accumulate_into_grad", [True, False])
@pytest.mark.parametrize("offs_vals", [[3, 6], [0, 6], [6, 6]])
def test_fp32_weight_grouped_mm_matches_reference_across_grad_accum(weight_cacheable, accumulate_into_grad, offs_vals):
    torch.manual_seed(1)
    w_ref = nn.Parameter(torch.randn(2, 8, 4, dtype=torch.float32))
    w_got = nn.Parameter(w_ref.detach().clone())
    offs = torch.tensor(offs_vals, dtype=torch.int64)

    for micro in range(3):
        x_base = torch.randn(6, 8, dtype=torch.bfloat16)
        g_out = torch.randn(6, 4, dtype=torch.bfloat16)
        x_ref = x_base.clone().requires_grad_(True)
        x_got = x_base.clone().requires_grad_(True)

        y_ref = grouped_mm(x_ref, w_ref.to(torch.bfloat16), offs=offs)
        y_got = fp32_weight_grouped_mm(
            x_got,
            w_got,
            offs=offs,
            out_dtype=torch.bfloat16,
            weight_cacheable=weight_cacheable,
            accumulate_into_grad=accumulate_into_grad,
        )
        assert torch.equal(y_ref, y_got), f"forward mismatch at microstep {micro}"

        y_ref.backward(g_out)
        y_got.backward(g_out)
        assert torch.equal(x_ref.grad, x_got.grad), f"grad_a mismatch at microstep {micro}"
        assert w_got.grad is not None and w_got.grad.dtype == torch.float32
        assert torch.equal(w_ref.grad, w_got.grad), f"grad_w mismatch at microstep {micro}"


def test_fp32_weight_grouped_mm_supports_frozen_weight_and_autograd_grad():
    torch.manual_seed(2)
    x = torch.randn(6, 8, dtype=torch.bfloat16, requires_grad=True)
    w_frozen = nn.Parameter(torch.randn(2, 8, 4, dtype=torch.float32), requires_grad=False)
    offs = torch.tensor([2, 6], dtype=torch.int32)
    out = fp32_weight_grouped_mm(
        x, w_frozen, offs=offs, out_dtype=torch.bfloat16, weight_cacheable=True, accumulate_into_grad=False
    )
    out.float().sum().backward()
    assert x.grad is not None and w_frozen.grad is None

    # torch.autograd.grad with accumulate_into_grad=False returns exact fp32 grad and leaves w.grad None.
    w_train = nn.Parameter(torch.randn(2, 8, 4, dtype=torch.float32))
    x2 = torch.randn(6, 8, dtype=torch.bfloat16, requires_grad=True)
    y = fp32_weight_grouped_mm(
        x2, w_train, offs=offs, out_dtype=torch.bfloat16, weight_cacheable=True, accumulate_into_grad=False
    )
    gx, gw = torch.autograd.grad(y.float().sum(), (x2, w_train))
    assert gx.dtype == torch.bfloat16 and gw.dtype == torch.float32
    assert w_train.grad is None


@pytest.mark.parametrize(
    "build_opt",
    [
        lambda p: torch.optim.SGD([p], lr=0.1),
        lambda p: torch.optim.AdamW([p], lr=0.1, fused=True),
        lambda p: AdamWBF16([("w", p)], lr=0.1),
    ],
    ids=["sgd", "adamw_fused", "adamw_bf16"],
)
def test_fp32_weight_cache_hits_within_step_and_invalidates_after_optimizer_step(build_opt):
    torch.manual_seed(3)
    w = nn.Parameter(torch.randn(2, 8, 4, dtype=torch.float32))
    opt = build_opt(w)
    offs = torch.tensor([3, 6], dtype=torch.int32)
    x = torch.randn(6, 8, dtype=torch.bfloat16)

    y1 = fp32_weight_grouped_mm(x, w, offs=offs, out_dtype=torch.bfloat16, weight_cacheable=True)
    cached_v0 = grouped_mm_mod._fp32_weight_cast_cache.get(w, (w._version, torch.bfloat16))
    assert cached_v0 is not None
    # Second forward (e.g. GC recompute / grad_accum) hits the exact cached tensor.
    y2 = fp32_weight_grouped_mm(x, w, offs=offs, out_dtype=torch.bfloat16, weight_cacheable=True)
    assert torch.equal(y1, y2)
    assert grouped_mm_mod._fp32_weight_cast_cache.get(w, (w._version, torch.bfloat16)) is cached_v0

    # Optimizer step advances _version so the next forward casts the updated master weight.
    w.grad = torch.randn_like(w)
    opt.step()
    y_stepped = fp32_weight_grouped_mm(x, w, offs=offs, out_dtype=torch.bfloat16, weight_cacheable=True)
    y_expected = grouped_mm(x, w.detach().to(torch.bfloat16), offs=offs)
    assert torch.equal(y_stepped, y_expected)
    assert not torch.equal(y_stepped, y1)


def test_fp32_weight_cache_respects_headroom_gate(monkeypatch):
    monkeypatch.setattr(grouped_mm_mod, "_has_bf16_cache_headroom", lambda weight, dtype: False)
    torch.manual_seed(4)
    w = nn.Parameter(torch.randn(2, 8, 4, dtype=torch.float32))
    x = torch.randn(6, 8, dtype=torch.bfloat16, requires_grad=True)
    offs = torch.tensor([3, 6], dtype=torch.int32)
    out = fp32_weight_grouped_mm(
        x, w, offs=offs, out_dtype=torch.bfloat16, weight_cacheable=True, accumulate_into_grad=True
    )
    assert grouped_mm_mod._fp32_weight_cast_cache.get(w, (w._version, torch.bfloat16)) is None
    out.float().sum().backward()
    assert w.grad is not None and w.grad.dtype == torch.float32


def test_fp32_weight_cache_evicts_in_optimizer_pre_step_hook_before_state_alloc():
    """Cached bf16 expert banks must be released BEFORE ``optimizer.step()`` allocates optimizer states on step 1."""
    torch.manual_seed(5)
    w_stepped = nn.Parameter(torch.randn(2, 8, 4, dtype=torch.float32))
    w_other = nn.Parameter(torch.randn(2, 8, 4, dtype=torch.float32))
    offs = torch.tensor([3, 6], dtype=torch.int32)
    x = torch.randn(6, 8, dtype=torch.bfloat16)

    fp32_weight_grouped_mm(x, w_stepped, offs=offs, out_dtype=torch.bfloat16, weight_cacheable=True)
    fp32_weight_grouped_mm(x, w_other, offs=offs, out_dtype=torch.bfloat16, weight_cacheable=True)
    assert grouped_mm_mod._fp32_weight_cast_cache.get(w_stepped, (w_stepped._version, torch.bfloat16)) is not None
    assert grouped_mm_mod._fp32_weight_cast_cache.get(w_other, (w_other._version, torch.bfloat16)) is not None

    observed_inside_step: dict[str, bool] = {}

    class _ProbeOptimizer(torch.optim.Optimizer):
        def __init__(self, params):
            super().__init__(params, {})

        def step(self, closure=None):
            observed_inside_step["stepped_evicted"] = (
                grouped_mm_mod._fp32_weight_cast_cache.get(w_stepped, (w_stepped._version, torch.bfloat16)) is None
            )
            observed_inside_step["other_kept"] = (
                grouped_mm_mod._fp32_weight_cast_cache.get(w_other, (w_other._version, torch.bfloat16)) is not None
            )

    _ProbeOptimizer([w_stepped]).step()
    assert observed_inside_step == {"stepped_evicted": True, "other_kept": True}


def test_fp32_weight_grouped_mm_supports_retain_graph():
    torch.manual_seed(6)
    w_ref = nn.Parameter(torch.randn(2, 8, 4, dtype=torch.float32))
    w_got = nn.Parameter(w_ref.detach().clone())
    offs = torch.tensor([3, 6], dtype=torch.int32)
    x_ref = torch.randn(6, 8, dtype=torch.bfloat16, requires_grad=True)
    x_got = x_ref.detach().clone().requires_grad_(True)
    g = torch.randn(6, 4, dtype=torch.bfloat16)

    y_ref = grouped_mm(x_ref, w_ref.to(torch.bfloat16), offs=offs)
    y_got = fp32_weight_grouped_mm(
        x_got, w_got, offs=offs, out_dtype=torch.bfloat16, weight_cacheable=True, accumulate_into_grad=True
    )
    y_ref.backward(g, retain_graph=True)
    y_ref.backward(g)
    y_got.backward(g, retain_graph=True)
    y_got.backward(g)
    assert torch.equal(x_ref.grad, x_got.grad)
    assert torch.equal(w_ref.grad, w_got.grad)


def test_ep_layer_preserves_weight_backward_hooks_under_fp32_experts():
    """Registering a ``Tensor.register_hook`` on an FP32 expert bank must disable direct accumulation so it fires."""
    torch.manual_seed(7)
    cfg = Mistral4Config(
        vocab_size=64,
        hidden_size=8,
        intermediate_size=16,
        moe_intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        kv_lora_rank=4,
        q_lora_rank=None,
        qk_nope_head_dim=2,
        qk_rope_head_dim=2,
        v_head_dim=2,
        n_routed_experts=2,
        num_experts_per_tok=1,
        n_shared_experts=1,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
    )
    layer = EPMistral4MoELayer(
        Mistral4MoE(cfg).to(torch.bfloat16),
        single_process_ep_config(2, experts_fsdp_managed=False, fp32_experts=True),
    ).cpu()
    fired: list[tuple[int, ...]] = []

    def hook(grad):
        fired.append(tuple(grad.shape))
        return grad * 2.0

    layer.gate_up_proj.register_hook(hook)
    x = torch.randn(4, 8, dtype=torch.bfloat16, requires_grad=True)
    offs = torch.tensor([2, 4], dtype=torch.int32)
    out = layer._expert_base_proj(x, "gate_up_proj", offs, torch.bfloat16)
    out.float().sum().backward()
    assert fired == [tuple(layer.gate_up_proj.shape)]


def test_headroom_gate_uses_cached_total_memory_without_mem_get_info(monkeypatch):
    """``_has_bf16_cache_headroom`` caches ``total_memory`` per device and avoids ``torch.cuda.mem_get_info``."""

    class _FakeCudaTensor:
        is_cuda = True
        device = torch.device("cuda", 0)

        def numel(self) -> int:
            return 512 * 1024 * 1024  # 1 GiB in bf16

    class _FakeProps:
        total_memory = 80 * 1024**3

    props_calls = 0

    def _fake_props(idx: int):
        nonlocal props_calls
        props_calls += 1
        assert idx == 0
        return _FakeProps()

    def _forbid_mem_get_info(*_args, **_kwargs):
        raise AssertionError("torch.cuda.mem_get_info must not be called on the hot path")

    monkeypatch.setattr(grouped_mm_mod, "_device_total_memory_bytes", {})
    monkeypatch.setattr(torch.cuda, "get_device_properties", _fake_props)
    monkeypatch.setattr(torch.cuda, "mem_get_info", _forbid_mem_get_info)

    w = _FakeCudaTensor()
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev: 50 * 1024**3)
    assert grouped_mm_mod._has_bf16_cache_headroom(w, torch.bfloat16) is True

    # 80 - 60 = 20 GiB left, need 20 GiB + 1 GiB -> False, and total_memory stays cached (1 props call total).
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev: 60 * 1024**3)
    assert grouped_mm_mod._has_bf16_cache_headroom(w, torch.bfloat16) is False
    assert props_calls == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
