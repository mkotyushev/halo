"""Dense and whole-model lazy safetensors loading: routing guards, NVLINK_DOMAIN_SIZE broadcast groups,
bit-identical BF16 + FP32-master + tied-weight + vision-tower + RoPE buffer parity against ``from_pretrained``, and
native static-FP8 decode for dense ``mistral3`` (``ministral3`` text tower) and standalone ``ministral3``."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    Ministral3Config,
    Ministral3ForCausalLM,
    Mistral3Config,
    Mistral3ForConditionalGeneration,
    PixtralVisionConfig,
)

import halo.model_loading.parallel.lazy_load as lazy_load
import halo.model_loading.parallel.whole_model as whole_model
from halo.checkpoint.tools.fp8_dequant import run_dequant_conversion, static_fp8_rules
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.lazy_safetensors.materialization import SafetensorsWeightLoader, WeightAction
from halo.model_loading.parallel.lazy_plan import LAZY_QUANTIZED, is_native_static_fp8, lazy_load_blocker
from halo.model_loading.parallel.model_source import ModelSource
from halo.model_loading.parallel.whole_model import load_whole_model
from tests.common.gloo import run_gloo_ranks

_MISTRAL3_STATIC_FP8_QUANT = {
    "activation_scheme": "static",
    "dequantize": False,
    "modules_to_not_convert": ["model.vision_tower", "model.multi_modal_projector", "lm_head"],
    "quant_method": "fp8",
    "weight_block_size": None,
}


def _tiny_ministral3_text_config(*, tie_word_embeddings: bool = False) -> Ministral3Config:
    return Ministral3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
        tie_word_embeddings=tie_word_embeddings,
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": 1_000_000.0,
            "factor": 2.0,
            "original_max_position_embeddings": 64,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "llama_4_scaling_beta": 0.1,
        },
    )


def _tiny_mistral3_dense_config(*, tie_word_embeddings: bool = False) -> Mistral3Config:
    vision = PixtralVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        image_size=16,
        patch_size=8,
        num_channels=3,
    )
    text = _tiny_ministral3_text_config(tie_word_embeddings=tie_word_embeddings)
    return Mistral3Config(
        vision_config=vision,
        text_config=text,
        image_token_index=10,
        spatial_merge_size=1,
        vision_feature_layer=-1,
        tie_word_embeddings=tie_word_embeddings,
    )


def _to_fp8_scalar(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    f32 = tensor.float()
    scale = (f32.abs().amax().clamp_min(1e-6) / 448.0).to(torch.float32)
    q = (f32 / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale


def _build_tiny_mistral3_dense_bf16(out_dir: Path, *, tie_word_embeddings: bool, seed: int = 13) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = _tiny_mistral3_dense_config(tie_word_embeddings=tie_word_embeddings)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Mistral3ForConditionalGeneration(cfg).to(torch.bfloat16)
    model.save_pretrained(str(out_dir), safe_serialization=True, max_shard_size="16KB")
    return str(out_dir)


def _build_tiny_mistral3_dense_fp8_and_golden(root: Path) -> tuple[str, str]:
    src = Path(_build_tiny_mistral3_dense_bf16(root / "src_bf16", tie_word_embeddings=False, seed=19))
    fp8_dir = root / "raw_fp8"
    fp8_dir.mkdir()
    for aux in src.iterdir():
        if aux.suffix != ".safetensors" and aux.name != "model.safetensors.index.json":
            (fp8_dir / aux.name).write_bytes(aux.read_bytes())

    cfg = json.loads((src / "config.json").read_text())
    cfg["quantization_config"] = dict(_MISTRAL3_STATIC_FP8_QUANT)
    (fp8_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    src_tensors: dict[str, torch.Tensor] = {}
    idx_file = src / "model.safetensors.index.json"
    if idx_file.is_file():
        src_index = json.loads(idx_file.read_text())
        for shard_file in sorted(set(src_index["weight_map"].values())):
            src_tensors.update(load_file(str(src / shard_file)))
    else:
        src_tensors.update(load_file(str(src / "model.safetensors")))

    shard0: dict[str, torch.Tensor] = {}
    shard1: dict[str, torch.Tensor] = {}
    weight_map: dict[str, str] = {}

    def put(shard: dict[str, torch.Tensor], shard_name: str, key: str, tensor: torch.Tensor) -> None:
        shard[key] = tensor
        weight_map[key] = shard_name

    for idx, key in enumerate(sorted(src_tensors)):
        tensor = src_tensors[key]
        shard, shard_name = (
            (shard0, "model-00001-of-00002.safetensors")
            if idx % 2 == 0
            else (shard1, "model-00002-of-00002.safetensors")
        )
        is_lm_linear = (
            "language_model." in key
            and ".layers." in key
            and key.endswith(".weight")
            and tensor.dim() == 2
            and "norm" not in key
        )
        if is_lm_linear:
            q, scale = _to_fp8_scalar(tensor)
            put(shard, shard_name, key, q)
            put(shard, shard_name, f"{key}_scale_inv", scale)
            put(
                shard,
                shard_name,
                key[: -len(".weight")] + ".activation_scale",
                torch.tensor(0.25, dtype=torch.float32),
            )
        else:
            put(shard, shard_name, key, tensor)

    save_file(shard0, str(fp8_dir / "model-00001-of-00002.safetensors"))
    save_file(shard1, str(fp8_dir / "model-00002-of-00002.safetensors"))
    total_size = sum(t.numel() * t.element_size() for t in (*shard0.values(), *shard1.values()))
    (fp8_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2)
    )

    bf16_dir = root / "golden_bf16"
    run_dequant_conversion(str(fp8_dir), str(bf16_dir), tool="test_dense_mistral3_fp8", rules=static_fp8_rules)
    return str(fp8_dir), str(bf16_dir)


def _dense_pc(*, fp32_non_ep_params: bool = False, ep_lazy_loading: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        max_concurrent_loading=1,
        fp32_non_ep_params=fp32_non_ep_params,
        ep_lazy_loading=ep_lazy_loading,
        frozen_quantized_experts=False,
    )


def _assert_state_bitwise_equal(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> None:
    assert actual.keys() == expected.keys()
    for key, ref in expected.items():
        got = actual[key]
        assert got.dtype == ref.dtype, f"{key}: {got.dtype} != {ref.dtype}"
        assert got.shape == ref.shape, f"{key}: {got.shape} != {ref.shape}"
        assert torch.equal(got.reshape(-1).view(torch.uint8), ref.reshape(-1).view(torch.uint8)), f"{key} mismatch"


@pytest.fixture(scope="module")
def dense_mistral3_fixtures(tmp_path_factory) -> dict[str, str]:
    root = tmp_path_factory.mktemp("dense_mistral3")
    untied_bf16 = _build_tiny_mistral3_dense_bf16(root / "untied_bf16", tie_word_embeddings=False, seed=11)
    tied_bf16 = _build_tiny_mistral3_dense_bf16(root / "tied_bf16", tie_word_embeddings=True, seed=17)
    raw_fp8, golden_bf16 = _build_tiny_mistral3_dense_fp8_and_golden(root / "fp8_pair")
    return {
        "untied_bf16": untied_bf16,
        "tied_bf16": tied_bf16,
        "raw_fp8": raw_fp8,
        "golden_bf16": golden_bf16,
    }


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (
            {
                "model_type": "mistral3",
                "text_config": {"model_type": "ministral3"},
                "quantization_config": dict(_MISTRAL3_STATIC_FP8_QUANT),
            },
            True,
        ),
        (
            {
                "model_type": "mistral3",
                "text_config": {"model_type": "ministral3", "quantization_config": dict(_MISTRAL3_STATIC_FP8_QUANT)},
            },
            True,
        ),
        (
            {
                "model_type": "ministral3",
                "quantization_config": dict(_MISTRAL3_STATIC_FP8_QUANT),
            },
            True,
        ),
        (
            {
                "model_type": "mistral3",
                "text_config": {"model_type": "ministral3"},
            },
            False,
        ),
        (
            {
                "model_type": "ministral3",
                "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
            },
            False,
        ),
        (
            {
                "model_type": "ministral3",
                "quantization_config": {"quant_method": "bitsandbytes"},
            },
            False,
        ),
        (
            {
                "model_type": "mistral3",
                "text_config": {"model_type": "ministral3", "quantization_config": {"quant_method": "modelopt"}},
            },
            False,
        ),
        (
            {
                "model_type": "qwen3",
                "quantization_config": dict(_MISTRAL3_STATIC_FP8_QUANT),
            },
            False,
        ),
    ],
)
def test_is_native_static_fp8_covers_dense_mistral3_and_rejects_other_formats(
    tmp_path: Path, config: dict, expected: bool
):
    assert is_native_static_fp8(config) is expected
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps(config))
    has_quant = bool(config.get("quantization_config") or (config.get("text_config") or {}).get("quantization_config"))
    if has_quant:
        blocker = lazy_load_blocker(str(ckpt))
        assert (blocker is None) is expected
        if not expected:
            assert blocker == LAZY_QUANTIZED


def test_resolve_lazy_whole_device_respects_cpu_device_maps() -> None:
    with patch.object(torch.cuda, "is_available", return_value=True):
        assert whole_model._resolve_lazy_whole_device(place_on_device=True, device_map=None) == ("cuda:0", True)
        assert whole_model._resolve_lazy_whole_device(place_on_device=False, device_map=None) == ("cpu", False)
        assert whole_model._resolve_lazy_whole_device(place_on_device=False, device_map="cpu") == ("cpu", False)
        assert whole_model._resolve_lazy_whole_device(place_on_device=False, device_map={"": "cpu"}) == ("cpu", False)
        assert whole_model._resolve_lazy_whole_device(place_on_device=False, device_map={"": 0}) == ("cuda:0", True)


def test_should_load_whole_model_lazy_routing_matrix(dense_mistral3_fixtures: dict[str, str], tmp_path: Path):
    bf16_dir = dense_mistral3_fixtures["untied_bf16"]
    fp8_dir = dense_mistral3_fixtures["raw_fp8"]
    cfg_bf16 = AutoConfig.from_pretrained(bf16_dir)
    cfg_fp8 = AutoConfig.from_pretrained(fp8_dir)

    # Non-safetensors directory (pytorch_model.bin only) stays on eager path.
    bin_dir = tmp_path / "bin_only"
    bin_dir.mkdir()
    (bin_dir / "config.json").write_text((Path(fp8_dir) / "config.json").read_text())
    (bin_dir / "pytorch_model.bin").write_bytes(b"stub")

    # 1. Static-FP8 activates on single-rank/CPU too.
    use_lazy, _ = whole_model._should_load_whole_model_lazy(
        ModelSource(fp8_dir, None, fp8_dir),
        _dense_pc(),
        {"config": cfg_fp8, "dtype": torch.bfloat16},
        before_move=None,
        place_on_device=False,
    )
    assert use_lazy is True

    # 2. BF16 on single-rank/CPU stays eager.
    use_lazy, _ = whole_model._should_load_whole_model_lazy(
        ModelSource(bf16_dir, None, bf16_dir),
        _dense_pc(),
        {"config": cfg_bf16, "dtype": torch.bfloat16},
        before_move=None,
        place_on_device=False,
    )
    assert use_lazy is False

    # 3. BF16 on multi-rank NCCL CUDA activates lazy sharded broadcast.
    with (
        patch.object(whole_model, "_resolve_lazy_whole_device", return_value=("cuda:0", True)),
        patch.object(whole_model, "_uses_nccl_multi_rank", return_value=True),
    ):
        use_lazy, dev = whole_model._should_load_whole_model_lazy(
            ModelSource(bf16_dir, None, bf16_dir),
            _dense_pc(),
            {"config": cfg_bf16, "dtype": torch.bfloat16, "device_map": {"": 0}},
            before_move=None,
            place_on_device=False,
        )
    assert use_lazy is True and dev == "cuda:0"

    # 4. Every exclusion guard blocks lazy routing even on static-FP8 / NCCL.
    with (
        patch.object(whole_model, "_resolve_lazy_whole_device", return_value=("cuda:0", True)),
        patch.object(whole_model, "_uses_nccl_multi_rank", return_value=True),
    ):
        assert (
            whole_model._should_load_whole_model_lazy(
                ModelSource(fp8_dir, None, fp8_dir, random_init_seed=42),
                _dense_pc(),
                {"config": cfg_fp8},
                before_move=None,
                place_on_device=True,
            )[0]
            is False
        )
        assert (
            whole_model._should_load_whole_model_lazy(
                ModelSource(fp8_dir, None, fp8_dir),
                _dense_pc(),
                {"config": cfg_fp8, "quantization_config": object()},
                before_move=None,
                place_on_device=True,
            )[0]
            is False
        )
        assert (
            whole_model._should_load_whole_model_lazy(
                ModelSource(fp8_dir, None, fp8_dir),
                _dense_pc(),
                {"config": cfg_fp8},
                before_move=lambda m: m,
                place_on_device=True,
            )[0]
            is False
        )
        assert (
            whole_model._should_load_whole_model_lazy(
                ModelSource(fp8_dir, None, fp8_dir),
                _dense_pc(ep_lazy_loading=False),
                {"config": cfg_fp8},
                before_move=None,
                place_on_device=True,
            )[0]
            is False
        )
        assert (
            whole_model._should_load_whole_model_lazy(
                ModelSource(str(bin_dir), None, str(bin_dir)),
                _dense_pc(),
                {"config": cfg_fp8},
                before_move=None,
                place_on_device=True,
            )[0]
            is False
        )


@pytest.mark.parametrize("fp32_masters", [False, True], ids=["bf16", "fp32_masters"])
def test_dense_mistral3_static_fp8_whole_load_matches_golden_bf16_bitwise(
    dense_mistral3_fixtures: dict[str, str], caplog: pytest.LogCaptureFixture, fp32_masters: bool
):
    raw_fp8 = dense_mistral3_fixtures["raw_fp8"]
    golden_bf16 = dense_mistral3_fixtures["golden_bf16"]

    with caplog.at_level(logging.WARNING, logger="halo.model_loading.parallel.lazy_plan"):
        loaded = load_whole_model(
            AutoModelForImageTextToText,
            ModelSource(raw_fp8, None, raw_fp8),
            _dense_pc(fp32_non_ep_params=fp32_masters),
            load_phase="Model load",
            ep_config=None,
            preserve_checkpoint_precision=fp32_masters,
            place_on_device=False,
            device_map="cpu",
            config=AutoConfig.from_pretrained(raw_fp8),
            dtype=torch.bfloat16,
            trust_remote_code=False,
            attn_implementation="eager",
        )
    assert not [r for r in caplog.records if "align to no model tensor" in r.getMessage()]
    assert getattr(loaded.config, "quantization_config", None) is None

    ref = Mistral3ForConditionalGeneration.from_pretrained(
        golden_bf16,
        dtype=torch.float32 if fp32_masters else torch.bfloat16,
        attn_implementation="eager",
    )
    finalize_loaded_model(ref, weights_dir=golden_bf16)

    _assert_state_bitwise_equal(loaded.state_dict(), ref.state_dict())

    # RoPE non-persistent buffers on both text tower and Pixtral vision tower must be real fp32 and identical.
    loaded_bufs = dict(loaded.named_buffers())
    ref_bufs = dict(ref.named_buffers())
    inv_freq_keys = [k for k in ref_bufs if k.endswith("inv_freq")]
    assert len(inv_freq_keys) >= 2, f"expected both text and vision inv_freq buffers, got {inv_freq_keys}"
    for key in inv_freq_keys:
        assert not loaded_bufs[key].is_meta and loaded_bufs[key].dtype == torch.float32
        assert torch.equal(loaded_bufs[key], ref_bufs[key]), key

    input_ids = torch.tensor([[1, 5, 17, 23, 42]])
    with torch.no_grad():
        got_logits = loaded(input_ids=input_ids).logits
        ref_logits = ref(input_ids=input_ids).logits
    assert torch.equal(got_logits, ref_logits)


def test_standalone_ministral3_static_fp8_whole_load_matches_golden_bf16_bitwise(tmp_path: Path):
    cfg = _tiny_ministral3_text_config(tie_word_embeddings=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        src_model = Ministral3ForCausalLM(cfg).to(torch.bfloat16)

    fp8_dir = tmp_path / "ministral3_fp8"
    fp8_dir.mkdir()
    tensors: dict[str, torch.Tensor] = {}
    for key, tensor in src_model.state_dict().items():
        if key == "lm_head.weight":
            continue  # tied to model.embed_tokens.weight
        if key.startswith("model.layers.") and key.endswith(".weight") and tensor.dim() == 2 and "norm" not in key:
            q, scale = _to_fp8_scalar(tensor)
            tensors[key] = q
            tensors[f"{key}_scale_inv"] = scale
            tensors[key[: -len(".weight")] + ".activation_scale"] = torch.tensor(0.5, dtype=torch.float32)
        else:
            tensors[key] = tensor
    save_file(tensors, str(fp8_dir / "model.safetensors"))
    cfg.save_pretrained(str(fp8_dir))
    raw_cfg = json.loads((fp8_dir / "config.json").read_text())
    raw_cfg["quantization_config"] = dict(_MISTRAL3_STATIC_FP8_QUANT)
    (fp8_dir / "config.json").write_text(json.dumps(raw_cfg, indent=2))

    bf16_dir = tmp_path / "ministral3_bf16"
    run_dequant_conversion(str(fp8_dir), str(bf16_dir), tool="test_standalone_ministral3", rules=static_fp8_rules)

    loaded = load_whole_model(
        AutoModelForCausalLM,
        ModelSource(str(fp8_dir), None, str(fp8_dir)),
        _dense_pc(),
        load_phase="Model load",
        ep_config=None,
        preserve_checkpoint_precision=False,
        place_on_device=False,
        device_map="cpu",
        config=AutoConfig.from_pretrained(str(fp8_dir)),
        dtype=torch.bfloat16,
        trust_remote_code=False,
        attn_implementation="eager",
    )
    assert loaded.lm_head.weight is loaded.model.embed_tokens.weight
    assert getattr(loaded.config, "quantization_config", None) is None

    ref = Ministral3ForCausalLM.from_pretrained(str(bf16_dir), dtype=torch.bfloat16, attn_implementation="eager")
    finalize_loaded_model(ref, weights_dir=str(bf16_dir))
    _assert_state_bitwise_equal(loaded.state_dict(), ref.state_dict())


def _gloo_dense_whole_worker(rank: int, ckpt: str, out_dir: str, fp32_masters: bool) -> None:
    reads: list[str] = []
    real_read = SafetensorsWeightLoader._read

    def counting_read(self, disk_key: str, plan):
        if plan.action is WeightAction.REPLICATE and disk_key == plan.disk_key:
            reads.append(plan.model_key)
        return real_read(self, disk_key, plan)

    with (
        patch.object(whole_model, "_uses_nccl_multi_rank", return_value=True),
        patch.object(lazy_load, "_uses_intra_node_broadcast", return_value=True),
        patch.object(lazy_load, "_DIRECT_BROADCAST_BYTES", 4096),
        patch.object(lazy_load, "_BROADCAST_BUCKET_BYTES", 8192),
        patch.object(SafetensorsWeightLoader, "_read", counting_read),
    ):
        model = load_whole_model(
            AutoModelForImageTextToText,
            ModelSource(ckpt, None, ckpt),
            _dense_pc(fp32_non_ep_params=fp32_masters),
            load_phase="Model load",
            ep_config=None,
            preserve_checkpoint_precision=fp32_masters,
            place_on_device=False,
            device_map="cpu",
            config=AutoConfig.from_pretrained(ckpt),
            dtype=torch.bfloat16,
            trust_remote_code=False,
            attn_implementation="eager",
        )
    tied = model.get_output_embeddings().weight is model.get_input_embeddings().weight
    torch.save({k: v.detach().clone() for k, v in model.state_dict().items()}, Path(out_dir, f"state{rank}.pt"))
    Path(out_dir, f"meta{rank}.json").write_text(json.dumps({"reads": reads, "tied": tied}))


@pytest.mark.parametrize(
    ("fixture_key", "expected_tied", "fp32_masters", "nvlink_domain"),
    [
        ("untied_bf16", False, False, None),
        ("tied_bf16", True, True, None),
        ("raw_fp8", False, False, None),
        ("untied_bf16", False, False, 2),
    ],
    ids=["untied-bf16-4ranks", "tied-fp32masters-4ranks", "static-fp8-4ranks", "nvlink-domain-2x2"],
)
def test_dense_whole_model_sharded_broadcast_and_nvlink_domain(
    dense_mistral3_fixtures: dict[str, str],
    tmp_path: Path,
    fixture_key: str,
    expected_tied: bool,
    fp32_masters: bool,
    nvlink_domain: int | None,
):
    ckpt = dense_mistral3_fixtures[fixture_key]
    ref_ckpt = dense_mistral3_fixtures["golden_bf16"] if fixture_key == "raw_fp8" else ckpt
    ref = Mistral3ForConditionalGeneration.from_pretrained(
        ref_ckpt,
        dtype=torch.float32 if fp32_masters else torch.bfloat16,
        attn_implementation="eager",
    )
    finalize_loaded_model(ref, weights_dir=ref_ckpt)
    expected = {k: v.detach().clone() for k, v in ref.state_dict().items()}

    env = {"LOCAL_WORLD_SIZE": "4"}
    if nvlink_domain is not None:
        env["NVLINK_DOMAIN_SIZE"] = str(nvlink_domain)
    run_gloo_ranks(_gloo_dense_whole_worker, 4, ckpt, str(tmp_path), fp32_masters, env=env)

    group_size = nvlink_domain or 4
    for rank in range(4):
        actual = torch.load(tmp_path / f"state{rank}.pt", weights_only=True)
        _assert_state_bitwise_equal(actual, expected)
        meta = json.loads((tmp_path / f"meta{rank}.json").read_text())
        assert meta["tied"] is expected_tied

    for group_start in range(0, 4, group_size):
        per_rank = [
            json.loads((tmp_path / f"meta{r}.json").read_text())["reads"]
            for r in range(group_start, group_start + group_size)
        ]
        assert all(len(keys) > 0 for keys in per_rank), f"unbalanced ownership: {per_rank}"
        group_reads = [k for keys in per_rank for k in keys]
        # Every shared parameter (vision + projector + language model) is read once per NVLink broadcast group.
        assert len(group_reads) == len(set(group_reads)), "duplicate parameter read within one NVLink broadcast group"
        assert any("vision_tower" in k for k in group_reads)
        assert any("language_model" in k for k in group_reads)


def _gloo_nvlink_domain1_worker(rank: int, out_dir: str) -> None:
    scope = lazy_load._resolve_node_broadcast_scope()
    Path(out_dir, f"scope{rank}.json").write_text(json.dumps({"is_none": scope is None}))


def test_nvlink_domain_size_1_disables_intra_node_broadcast(tmp_path: Path):
    run_gloo_ranks(
        _gloo_nvlink_domain1_worker,
        2,
        str(tmp_path),
        env={"LOCAL_WORLD_SIZE": "2", "NVLINK_DOMAIN_SIZE": "1"},
    )
    for rank in range(2):
        assert json.loads((tmp_path / f"scope{rank}.json").read_text())["is_none"] is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
