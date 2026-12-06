"""Bit-identical ``state_dict`` equivalence between ``load_ep_model_lazy`` (both inline CPU reads and concurrent
multi-threaded ``prefetch_ordered`` shard/expert reads) and the eager ``from_pretrained`` + ``restore_fp32_master`` +
``apply_ep_layers`` reference across:
- ``mistral3`` (Mistral Small 4 composite: Pixtral vision tower + Mistral4 MLA/MoE text tower, fused 3D experts),
- ``glm4_moe_lite`` (per-expert Hub keys fused through ``ExpertFuser`` + persistent FP32 ``e_score_correction_bias``),
- ``qwen3_next`` (per-expert Hub keys fused through ``ExpertFuser`` + shared expert),
covering both standard BF16 runs and full FP32-master runs (``fp32_experts``, ``fp32_router``, ``fp32_non_ep_params``)
as used by ``mistral-small-4-sft-ep8``."""

from __future__ import annotations

from contextlib import closing

import pytest
import torch
from transformers import AutoConfig

import halo.model_loading.lazy_safetensors.materialization as materialization
import halo.model_loading.parallel.expert_fuser as expert_fuser
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.model_loading.checkpoint_coverage import from_pretrained_verified
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.lazy_safetensors.device_staging import STAGING_THREADS, prefetch_ordered
from halo.model_loading.parallel.ep import load_ep_model_lazy
from halo.model_loading.parallel.fp32_masters import restore_fp32_master_parameters
from halo.model_loading.parallel.whole_model import cast_loaded_parameters
from halo.models.moe.config_fields import require_expert_count
from tests.common.parallelism import stubbed_rank_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, build_tiny_family_checkpoint

_FAMILIES = {
    "mistral3": TINY_MOE_VLM_FAMILIES["mistral3"],
    "glm4_moe_lite": TINY_MOE_FAMILIES["glm4_moe_lite"],
    "qwen3_next": TINY_MOE_FAMILIES["qwen3_next"],
}
# Each mode tuple holds EP size, EP rank, and whether FP32 master weights are enabled.
_MODES = {
    "ep2-rank0-bf16": (2, 0, False),
    "ep2-rank1-fp32-masters": (2, 1, True),
    "ep1-bf16": (1, 0, False),
}


@pytest.fixture(scope="module", params=sorted(_FAMILIES))
def family_checkpoint(request, tmp_path_factory):
    name = request.param
    family = _FAMILIES[name]
    path = tmp_path_factory.mktemp(name) / "checkpoint"
    build_tiny_family_checkpoint(family, str(path), seed=17, fp32_pins=True, overrides=dict(family.text_overrides))
    return name, family, str(path)


def _ep_config_for(config, ep_size: int, rank: int, fp32_masters: bool) -> EPConfig:
    if ep_size == 1:
        return EPConfig(
            ep_size=1,
            stage_world_size=1,
            nvlink_domain_size=1,
            experts_fsdp_managed=True,
            fp32_router=fp32_masters,
            fp32_experts=fp32_masters,
        )
    return stubbed_rank_ep_config(
        ep_size,
        ep_size,
        rank,
        require_expert_count(config),
        fp32_router=fp32_masters,
        fp32_experts=fp32_masters,
    )


def _eager_reference_state(family, path: str, ep_size: int, rank: int, fp32_masters: bool) -> dict[str, torch.Tensor]:
    config = AutoConfig.from_pretrained(path, trust_remote_code=family.trust_remote_code)
    ep_config = _ep_config_for(config, ep_size, rank, fp32_masters)
    keep_non_ep = fp32_masters and not ep_config.experts_fsdp_managed
    model = from_pretrained_verified(
        family.load_class,
        path,
        config=config,
        dtype=torch.bfloat16,
        trust_remote_code=family.trust_remote_code,
        device_map="cpu",
    )
    cast_loaded_parameters(model, torch.bfloat16, keep_fp32=keep_non_ep, ep_wrapped=True)
    restore_fp32_master_parameters(model, path, ep_config, keep_non_ep=keep_non_ep, strict=True)
    model = apply_ep_layers(model, ep_config, weights_already_sharded=False)
    finalize_loaded_model(model, weights_dir=path)
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _assert_state_bitwise_equal(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> None:
    assert actual.keys() == expected.keys(), f"key mismatch: {sorted(actual.keys() ^ expected.keys())[:5]}"
    for key, ref in expected.items():
        got = actual[key]
        assert got.dtype == ref.dtype, f"{key}: dtype {got.dtype} != {ref.dtype}"
        assert got.shape == ref.shape, f"{key}: shape {tuple(got.shape)} != {tuple(ref.shape)}"
        assert torch.equal(got.reshape(-1).view(torch.uint8), ref.reshape(-1).view(torch.uint8)), (
            f"{key}: bytes differ"
        )


def _threaded_cpu_staging(items, read_fn, _device, *, cost, dtype_of=None):
    """Exercise the concurrent worker-pool read + optional cast path on CPU."""

    def work(item):
        target_dtype = None if dtype_of is None else dtype_of(item)
        out = {}
        for key, host in read_fn(item).items():
            cast = (
                target_dtype is not None
                and target_dtype != host.dtype
                and host.is_floating_point()
                and host.element_size() > 1
            )
            out[key] = host.to(target_dtype) if cast else host.clone()
        return out

    with closing(prefetch_ordered(items, work, cost=cost, budget=64 * 1024, threads=STAGING_THREADS)) as staged:
        yield from staged


@pytest.mark.parametrize("mode", sorted(_MODES))
@pytest.mark.parametrize("threaded", [False, True], ids=["inline-cpu", "threaded-pool"])
def test_lazy_load_matches_eager_reference_bit_for_bit(family_checkpoint, mode: str, threaded: bool, monkeypatch):
    family_name, family, path = family_checkpoint
    ep_size, rank, fp32_masters = _MODES[mode]
    expected = _eager_reference_state(family, path, ep_size, rank, fp32_masters)

    if threaded:
        monkeypatch.setattr(materialization, "stream_reads_to_device", _threaded_cpu_staging)
        monkeypatch.setattr(expert_fuser, "stream_reads_to_device", _threaded_cpu_staging)

    config = AutoConfig.from_pretrained(path, trust_remote_code=family.trust_remote_code)
    ep_config = _ep_config_for(config, ep_size, rank, fp32_masters)
    keep_non_ep = fp32_masters and not ep_config.experts_fsdp_managed
    lazy = load_ep_model_lazy(
        path,
        ep_config,
        config,
        dtype=torch.bfloat16,
        trust_remote_code=family.trust_remote_code,
        model_class=family.load_class,
        keep_fp32_params=keep_non_ep,
        preserve_checkpoint_precision=fp32_masters,
    )
    actual = lazy.state_dict()
    _assert_state_bitwise_equal(actual, expected)

    if family_name == "glm4_moe_lite":
        bias_keys = [k for k in actual if k.endswith("e_score_correction_bias")]
        assert bias_keys and all(actual[k].dtype == torch.float32 for k in bias_keys)
    if fp32_masters and ep_size > 1:
        for name, param in lazy.named_parameters():
            expected_dtype = torch.bfloat16 if ".shared_expert" in name else torch.float32
            assert param.dtype == expected_dtype, f"{name}: {param.dtype} != {expected_dtype}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
