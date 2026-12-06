"""Native lazy static-FP8 decode for Mistral 3/4 checkpoints: verifies gating, chunked dequant bitwise parity,
direct EP/text-only/FP32-master parity vs offline ``run_dequant_conversion(..., static_fp8_rules)``, and guards."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, Mistral4ForCausalLM

import halo.model_loading.lazy_safetensors.conversion as conversion_mod
import halo.model_loading.parallel.lazy_load as lazy_load
from halo.checkpoint.tools.fp8_dequant import run_dequant_conversion, static_fp8_rules
from halo.model_loading.lazy_safetensors.conversion import attach_static_fp8_scales, dequantize_static_fp8
from halo.model_loading.parallel.ep import load_ep_model_lazy
from halo.model_loading.parallel.lazy_plan import LAZY_QUANTIZED, is_native_static_fp8, lazy_load_blocker
from tests.common.gloo import run_gloo_ranks
from tests.common.parallelism import stubbed_rank_ep_config
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, build_tiny_family_checkpoint

MISTRAL3 = TINY_MOE_VLM_FAMILIES["mistral3"]

_MISTRAL4_FP8_QUANT_CONFIG = {
    "activation_scheme": "static",
    "dequantize": False,
    "modules_to_not_convert": ["model.vision_tower", "model.multi_modal_projector", "lm_head"],
    "quant_method": "fp8",
    "weight_block_size": None,
}


def _to_fp8_with_scale(tensor: torch.Tensor, *, per_expert: bool = False, shape_3d: bool = False):
    f32 = tensor.float()
    if per_expert:
        amax = f32.abs().amax(dim=(1, 2)).clamp_min(1e-6)
        scale = (amax / 448.0).to(torch.float32)
        q = (f32 / scale.view(-1, 1, 1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q, (scale.view(-1, 1, 1) if shape_3d else scale)
    amax = f32.abs().amax().clamp_min(1e-6)
    scale = (amax / 448.0).to(torch.float32)
    q = (f32 / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale


def _build_mistral3_fp8_and_golden_bf16(root: Path) -> tuple[str, str]:
    src = root / "src_bf16"
    build_tiny_family_checkpoint(MISTRAL3, str(src), seed=29, fp32_pins=False)

    fp8_dir = root / "raw_fp8"
    fp8_dir.mkdir()
    for aux in src.iterdir():
        if aux.suffix != ".safetensors" and aux.name != "model.safetensors.index.json":
            (fp8_dir / aux.name).write_bytes(aux.read_bytes())

    cfg = json.loads((src / "config.json").read_text())
    cfg["quantization_config"] = dict(_MISTRAL4_FP8_QUANT_CONFIG)
    (fp8_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    # Load all source tensors and quantize Mistral Small 4's exact quantized layers into two shards.
    src_index = json.loads((src / "model.safetensors.index.json").read_text())
    src_tensors: dict[str, torch.Tensor] = {}
    for shard_file in sorted(set(src_index["weight_map"].values())):
        src_tensors.update(load_file(str(src / shard_file)))

    shard0: dict[str, torch.Tensor] = {}
    shard1: dict[str, torch.Tensor] = {}
    weight_map: dict[str, str] = {}

    def put(shard: dict[str, torch.Tensor], shard_name: str, key: str, tensor: torch.Tensor) -> None:
        shard[key] = tensor
        weight_map[key] = shard_name

    for idx, key in enumerate(sorted(src_tensors)):
        tensor = src_tensors[key]
        is_s0 = idx % 2 == 0
        shard, shard_name = (
            (shard0, "model-00001-of-00002.safetensors") if is_s0 else (shard1, "model-00002-of-00002.safetensors")
        )
        is_fused_expert = ".mlp.experts.gate_up_proj" in key or ".mlp.experts.down_proj" in key
        is_quant_linear = (
            key.startswith("language_model.model.layers.")
            and key.endswith(".weight")
            and tensor.dim() == 2
            and ".mlp.gate." not in key
            and "norm" not in key
        )
        if is_fused_expert:
            # Exercise all three scale shapes supported by convert_mistral4_bf16.py:
            # per-expert [E], per-expert [E, 1, 1], and scalar ().
            if ".layers.0." in key and key.endswith("down_proj"):
                q, scale = _to_fp8_with_scale(tensor, per_expert=False)
            elif ".layers.1." in key and key.endswith("down_proj"):
                q, scale = _to_fp8_with_scale(tensor, per_expert=True, shape_3d=True)
            else:
                q, scale = _to_fp8_with_scale(tensor, per_expert=True, shape_3d=False)
            put(shard, shard_name, key, q)
            put(shard, shard_name, f"{key}_scale_inv", scale)
            put(shard, shard_name, f"{key}_activation_scale", torch.tensor(0.5, dtype=torch.float32))
        elif is_quant_linear:
            q, scale = _to_fp8_with_scale(tensor, per_expert=False)
            put(shard, shard_name, key, q)
            put(shard, shard_name, f"{key}_scale_inv", scale)
            act_key = key[: -len(".weight")] + ".activation_scale"
            put(shard, shard_name, act_key, torch.tensor(0.25, dtype=torch.float32))
        else:
            put(shard, shard_name, key, tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor)

    save_file(shard0, str(fp8_dir / "model-00001-of-00002.safetensors"))
    save_file(shard1, str(fp8_dir / "model-00002-of-00002.safetensors"))
    total_size = sum(t.numel() * t.element_size() for t in (*shard0.values(), *shard1.values()))
    (fp8_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2)
    )

    bf16_dir = root / "converted_bf16"
    run_dequant_conversion(str(fp8_dir), str(bf16_dir), tool="test_native_static_fp8", rules=static_fp8_rules)
    return str(fp8_dir), str(bf16_dir)


@pytest.fixture(scope="module")
def fp8_and_bf16_checkpoints(tmp_path_factory) -> tuple[str, str]:
    return _build_mistral3_fp8_and_golden_bf16(tmp_path_factory.mktemp("mistral4_fp8"))


def _assert_state_dicts_bit_identical(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> None:
    assert actual.keys() == expected.keys()
    for key, ref in expected.items():
        got = actual[key]
        assert got.dtype == ref.dtype, f"{key}: {got.dtype} != {ref.dtype}"
        assert got.shape == ref.shape, f"{key}: {got.shape} != {ref.shape}"
        assert torch.equal(got.reshape(-1).view(torch.uint8), ref.reshape(-1).view(torch.uint8)), f"{key} mismatch"


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"model_type": "mistral3", "quantization_config": dict(_MISTRAL4_FP8_QUANT_CONFIG)}, True),
        ({"model_type": "mistral4", "quantization_config": {"quant_method": "fp8"}}, True),
        (
            {
                "model_type": "mistral3",
                "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
            },
            False,
        ),
        ({"model_type": "mistral3", "quantization_config": {"quant_method": "fp8", "fmt": "e5m2"}}, False),
        ({"model_type": "gpt_oss", "quantization_config": {"quant_method": "fp8"}}, False),
        ({"model_type": "glm5_next", "quantization_config": {"quant_method": "fp8"}}, False),
        ({"model_type": "mistral3"}, False),
    ],
)
def test_is_native_static_fp8_gate(tmp_path: Path, config: dict, expected: bool):
    assert is_native_static_fp8(config) is expected
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps(config))
    if config.get("quantization_config"):
        blocker = lazy_load_blocker(str(ckpt))
        assert (blocker is None) is expected
        if not expected:
            assert blocker == LAZY_QUANTIZED


@pytest.mark.parametrize("chunk_elems", [16 * 1024 * 1024, 17])
def test_dequantize_static_fp8_matches_reference_bitwise(chunk_elems: int):
    gen = torch.Generator().manual_seed(7)
    w2d = torch.randn(9, 7, generator=gen).to(torch.float8_e4m3fn)
    s_scalar = torch.tensor(0.375, dtype=torch.float32)
    w3d = torch.randn(5, 4, 6, generator=gen).to(torch.float8_e4m3fn)
    s_exp = torch.tensor([0.125, 0.25, 0.5, 1.0, 2.0], dtype=torch.float32)

    with patch.object(conversion_mod, "_FP8_DEQUANT_CHUNK_ELEMS", chunk_elems):
        out_2d = dequantize_static_fp8(w2d, s_scalar, "w2d_scale_inv")
        out_3d_scalar = dequantize_static_fp8(w3d, s_scalar.view(1, 1, 1), "w3d_scalar_scale_inv")
        out_3d_1d = dequantize_static_fp8(w3d, s_exp, "w3d_exp_scale_inv")
        out_3d_3d = dequantize_static_fp8(w3d, s_exp.view(-1, 1, 1), "w3d_exp3d_scale_inv")

    ref_2d = (w2d.float() * s_scalar).to(torch.bfloat16)
    ref_3d_scalar = (w3d.float() * s_scalar).to(torch.bfloat16)
    ref_3d_exp = (w3d.float() * s_exp.view(-1, 1, 1)).to(torch.bfloat16)
    for got, ref in (
        (out_2d, ref_2d),
        (out_3d_scalar, ref_3d_scalar),
        (out_3d_1d, ref_3d_exp),
        (out_3d_3d, ref_3d_exp),
    ):
        assert got.dtype == torch.bfloat16
        assert torch.equal(got.reshape(-1).view(torch.uint8), ref.reshape(-1).view(torch.uint8))

    with pytest.raises(ValueError, match="expected float8_e4m3fn"):
        dequantize_static_fp8(w2d.to(torch.bfloat16), s_scalar, "bad_dtype")
    with pytest.raises(ValueError, match="Unsupported static FP8 scale layout"):
        dequantize_static_fp8(w2d, torch.ones(2, 2), "bad_shape")


@pytest.mark.parametrize(
    ("ep_size", "ep_rank", "fp32_masters"),
    [
        (1, 0, False),
        (2, 0, False),
        (2, 1, False),
        (2, 0, True),
        (2, 1, True),
    ],
)
def test_native_fp8_lazy_load_matches_offline_bf16_conversion_bitwise(
    fp8_and_bf16_checkpoints: tuple[str, str],
    caplog: pytest.LogCaptureFixture,
    ep_size: int,
    ep_rank: int,
    fp32_masters: bool,
):
    fp8_dir, bf16_dir = fp8_and_bf16_checkpoints
    assert lazy_load_blocker(fp8_dir) is None
    assert lazy_load_blocker(bf16_dir) is None

    def load_one(ckpt: str):
        config = AutoConfig.from_pretrained(ckpt)
        ep_config = stubbed_rank_ep_config(
            ep_size,
            ep_size,
            ep_rank,
            config.text_config.n_routed_experts,
            fp32_router=fp32_masters,
            fp32_experts=fp32_masters,
        )
        return load_ep_model_lazy(
            ckpt,
            ep_config,
            config,
            dtype=torch.bfloat16,
            model_class=MISTRAL3.load_class,
            keep_fp32_params=fp32_masters,
            preserve_checkpoint_precision=fp32_masters,
        )

    with caplog.at_level(logging.WARNING, logger="halo.model_loading.parallel.lazy_plan"):
        fp8_model = load_one(fp8_dir)
    assert not [r for r in caplog.records if "align to no model tensor" in r.getMessage()]
    assert getattr(fp8_model.config, "quantization_config", None) is None

    bf16_model = load_one(bf16_dir)
    _assert_state_dicts_bit_identical(fp8_model.state_dict(), bf16_model.state_dict())


def test_native_fp8_standalone_mistral4_matches_offline_bf16_bitwise(
    fp8_and_bf16_checkpoints: tuple[str, str], tmp_path: Path
):
    """A standalone ``model_type="mistral4"`` static-FP8 checkpoint decodes bit-identically to offline conversion."""
    _, src_bf16_dir = fp8_and_bf16_checkpoints
    text_cfg = AutoConfig.from_pretrained(src_bf16_dir).text_config
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        src_model = Mistral4ForCausalLM(text_cfg).to(torch.bfloat16)

    fp8_dir = tmp_path / "mistral4_fp8"
    fp8_dir.mkdir()
    tensors: dict[str, torch.Tensor] = {}
    for key, tensor in src_model.state_dict().items():
        if ".mlp.experts.gate_up_proj" in key or ".mlp.experts.down_proj" in key:
            q, scale = _to_fp8_with_scale(tensor, per_expert=True)
            tensors[key] = q
            tensors[f"{key}_scale_inv"] = scale
            tensors[f"{key}_activation_scale"] = torch.tensor(0.5, dtype=torch.float32)
        elif (
            key.startswith("model.layers.")
            and key.endswith(".weight")
            and tensor.dim() == 2
            and ".mlp.gate." not in key
        ):
            q, scale = _to_fp8_with_scale(tensor, per_expert=False)
            tensors[key] = q
            tensors[f"{key}_scale_inv"] = scale
            tensors[key[: -len(".weight")] + ".activation_scale"] = torch.tensor(0.25, dtype=torch.float32)
        else:
            tensors[key] = tensor
    save_file(tensors, str(fp8_dir / "model.safetensors"))
    text_cfg.save_pretrained(str(fp8_dir))
    cfg = json.loads((fp8_dir / "config.json").read_text())
    cfg["quantization_config"] = dict(_MISTRAL4_FP8_QUANT_CONFIG)
    (fp8_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    bf16_dir = tmp_path / "mistral4_bf16"
    run_dequant_conversion(str(fp8_dir), str(bf16_dir), tool="test_native_static_fp8", rules=static_fp8_rules)

    def load_text(ckpt: str):
        cfg_obj = AutoConfig.from_pretrained(ckpt)
        ep_config = stubbed_rank_ep_config(2, 2, 1, cfg_obj.n_routed_experts)
        return load_ep_model_lazy(ckpt, ep_config, cfg_obj, dtype=torch.bfloat16, model_class=Mistral4ForCausalLM)

    fp8_model = load_text(str(fp8_dir))
    bf16_model = load_text(str(bf16_dir))
    assert getattr(fp8_model.config, "quantization_config", None) is None
    _assert_state_dicts_bit_identical(fp8_model.state_dict(), bf16_model.state_dict())


def test_orphan_or_missing_static_fp8_scale_raises(fp8_and_bf16_checkpoints: tuple[str, str], tmp_path: Path):
    with pytest.raises(ValueError, match="has no matching weight key"):
        attach_static_fp8_scales({"a.weight_scale_inv": "s.safetensors"}, {}, {})

    # Copy raw_fp8 index minus one scale_inv key: reject_fp8_tensor must still refuse the unscaled FP8 weight.
    fp8_dir, _ = fp8_and_bf16_checkpoints
    broken = tmp_path / "missing_scale"
    broken.mkdir()
    for item in Path(fp8_dir).iterdir():
        (broken / item.name).write_bytes(item.read_bytes())
    idx_path = broken / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text())
    drop_key = next(k for k in sorted(idx["weight_map"]) if k.endswith(".weight_scale_inv"))
    del idx["weight_map"][drop_key]
    idx_path.write_text(json.dumps(idx))

    config = AutoConfig.from_pretrained(str(broken))
    ep_config = stubbed_rank_ep_config(1, 1, 0, config.text_config.n_routed_experts)
    with pytest.raises(RuntimeError, match="quantized fp8 checkpoint"):
        load_ep_model_lazy(str(broken), ep_config, config, dtype=torch.bfloat16, model_class=MISTRAL3.load_class)


def _gloo_fp8_broadcast_worker(rank: int, fp8_dir: str, out_dir: str) -> None:
    config = AutoConfig.from_pretrained(fp8_dir)
    ep_config = stubbed_rank_ep_config(
        2, 2, rank, config.text_config.n_routed_experts, fp32_router=True, fp32_experts=True
    )
    with (
        patch.object(lazy_load, "_uses_intra_node_broadcast", return_value=True),
        patch.object(lazy_load, "_DIRECT_BROADCAST_BYTES", 4096),
        patch.object(lazy_load, "_BROADCAST_BUCKET_BYTES", 8192),
    ):
        model = load_ep_model_lazy(
            fp8_dir,
            ep_config,
            config,
            dtype=torch.bfloat16,
            model_class=MISTRAL3.load_class,
            keep_fp32_params=True,
            preserve_checkpoint_precision=True,
        )
    torch.save({k: v.detach().clone() for k, v in model.state_dict().items()}, Path(out_dir, f"state{rank}.pt"))


def test_native_fp8_replicated_broadcast_matches_offline_bf16_bitwise(
    fp8_and_bf16_checkpoints: tuple[str, str], tmp_path: Path
):
    fp8_dir, bf16_dir = fp8_and_bf16_checkpoints
    run_gloo_ranks(_gloo_fp8_broadcast_worker, 2, fp8_dir, str(tmp_path), env={"LOCAL_WORLD_SIZE": "2"})
    for rank in range(2):
        config = AutoConfig.from_pretrained(bf16_dir)
        ep_config = stubbed_rank_ep_config(
            2, 2, rank, config.text_config.n_routed_experts, fp32_router=True, fp32_experts=True
        )
        ref = load_ep_model_lazy(
            bf16_dir,
            ep_config,
            config,
            dtype=torch.bfloat16,
            model_class=MISTRAL3.load_class,
            keep_fp32_params=True,
            preserve_checkpoint_precision=True,
        ).state_dict()
        actual = torch.load(tmp_path / f"state{rank}.pt", weights_only=True)
        _assert_state_dicts_bit_identical(actual, ref)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
