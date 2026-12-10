#!/usr/bin/env python
"""The image-run options of the scripts with a vision path: which parameters ``freeze_vision_tower`` holds on every
composite, what ``min_pixels`` / ``max_pixels`` do to a real image processor, and what each refuses."""

import copy
import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import Gemma4ImageProcessor, Qwen2VLImageProcessor

from halo.configs.sft import SFTScriptArguments
from halo.data.vlm_render import apply_image_pixel_bounds, apply_image_soft_token_range, parse_soft_token_range
from halo.entrypoints.data_setup import apply_vision_options
from halo.models.introspection.module_tree import (
    backbone_with_layers,
    media_module_names,
    media_projector_module_names,
    media_tower_module_names,
)
from tests.common.tiny_models import TINY_DENSE_FAMILY, TINY_MOE_VLM_FAMILIES, TINY_QWEN3_VL_FAMILY, tiny_family_model

_COMPOSITES = {**TINY_MOE_VLM_FAMILIES, "qwen3_vl": TINY_QWEN3_VL_FAMILY}


def _options(**overrides) -> SimpleNamespace:
    return SimpleNamespace(**{"freeze_vision_tower": False, "min_pixels": None, "max_pixels": None, **overrides})


def _no_adapters() -> SimpleNamespace:
    return SimpleNamespace(use_peft=False, lora_target_modules=None)


def _image_processing() -> SimpleNamespace:
    return SimpleNamespace(image_processor=Qwen2VLImageProcessor())


def _text_tower_names(model) -> set[str]:
    backbone = backbone_with_layers(model)
    # Nemotron's composite exposes no output embedding of its own.
    output_embeddings = model.get_output_embeddings() or model.language_model.get_output_embeddings()
    kept = {id(param) for param in backbone.parameters()} | {id(param) for param in output_embeddings.parameters()}
    return {name for name, param in model.named_parameters() if id(param) in kept}


@pytest.mark.parametrize("family", list(_COMPOSITES))
def test_the_freeze_holds_exactly_what_lies_outside_the_text_tower(family):
    """Anything a text row never reaches would otherwise train only on some ranks, and anything it reaches must stay."""
    torch.manual_seed(0)
    model = tiny_family_model(_COMPOSITES[family])
    apply_vision_options(_options(freeze_vision_tower=True), model, _no_adapters(), None, is_vlm=True)

    text_tower = _text_tower_names(model)
    frozen = {name for name, param in model.named_parameters() if not param.requires_grad}
    assert frozen, "the premise: this composite has a tower"
    assert frozen == {name for name, _ in model.named_parameters()} - text_tower


def test_a_full_fine_tune_keeps_training_its_tower():
    model = tiny_family_model(TINY_QWEN3_VL_FAMILY)
    apply_vision_options(_options(), model, _no_adapters(), None, is_vlm=True)
    assert all(param.requires_grad for param in model.parameters())


def test_a_checkpoint_with_no_tower_refuses_the_freeze():
    model = tiny_family_model(TINY_DENSE_FAMILY)
    with pytest.raises(ValueError, match="holds no vision or audio tower"):
        apply_vision_options(_options(freeze_vision_tower=True), model, _no_adapters(), None, is_vlm=False)


def test_adapters_refuse_the_freeze():
    model = tiny_family_model(TINY_QWEN3_VL_FAMILY)
    with pytest.raises(ValueError, match="adapters"):
        apply_vision_options(
            _options(freeze_vision_tower=True), model, SimpleNamespace(use_peft=True), None, is_vlm=True
        )


def test_the_module_walk_names_each_tower_once():
    """SigLIP nests a ``vision_model`` inside the ``vision_tower`` the walk already named."""
    siglip = torch.nn.Module()
    siglip.vision_model = torch.nn.Linear(1, 1)
    model = torch.nn.Module()
    model.vision_tower = siglip
    model.embed_vision = torch.nn.Linear(1, 1)
    assert media_module_names(model) == ["vision_tower", "embed_vision"]


def _synthetic_composite_with_projector() -> torch.nn.Module:
    model = torch.nn.Module()
    model.vision_tower = torch.nn.Linear(4, 4)
    model.multi_modal_projector = torch.nn.Linear(4, 8)
    model.language_model = torch.nn.Linear(8, 8)
    return model


def test_freeze_projector_false_keeps_projector_trainable_and_registers_image_hook():
    model = _synthetic_composite_with_projector()
    assert media_tower_module_names(model) == ["vision_tower"]
    assert media_projector_module_names(model) == ["multi_modal_projector"]

    apply_vision_options(
        _options(freeze_vision_tower=True, freeze_projector=False),
        model,
        _no_adapters(),
        None,
        is_vlm=True,
    )

    assert not any(p.requires_grad for p in model.vision_tower.parameters())
    assert all(p.requires_grad for p in model.multi_modal_projector.parameters())
    assert all(p.requires_grad for p in model.language_model.parameters())
    # Projector still trains on image rows only, so the FSDP2 no-image refusal hook must be registered.
    assert model._forward_pre_hooks


def test_freeze_projector_true_freezes_only_projector_when_tower_unfrozen():
    model = _synthetic_composite_with_projector()
    apply_vision_options(
        _options(freeze_vision_tower=False, freeze_projector=True),
        model,
        _no_adapters(),
        None,
        is_vlm=True,
    )

    assert all(p.requires_grad for p in model.vision_tower.parameters())
    assert not any(p.requires_grad for p in model.multi_modal_projector.parameters())
    assert all(p.requires_grad for p in model.language_model.parameters())


def test_freeze_projector_false_without_standalone_projector_refuses_loudly():
    model = torch.nn.Module()
    model.visual = torch.nn.Linear(4, 4)
    model.language_model = torch.nn.Linear(4, 4)
    with pytest.raises(ValueError, match="standalone projector"):
        apply_vision_options(
            _options(freeze_vision_tower=True, freeze_projector=False),
            model,
            _no_adapters(),
            None,
            is_vlm=True,
        )


def _grid(processing, side: int = 400) -> list[list[int]]:
    image = Image.fromarray((np.random.RandomState(0).rand(side, side, 3) * 255).astype("uint8"))
    return processing.image_processor(images=[image], return_tensors="pt")["image_grid_thw"].tolist()


def test_max_pixels_lowers_the_patches_each_image_costs():
    unbounded, bounded = _image_processing(), _image_processing()
    apply_image_pixel_bounds(bounded, None, 56 * 56 * 4)
    assert np.prod(_grid(bounded)) < np.prod(_grid(unbounded))


def test_min_pixels_raises_them_and_each_bound_leaves_the_other():
    unbounded, bounded = _image_processing(), _image_processing()
    original_cap = bounded.image_processor.size.longest_edge
    apply_image_pixel_bounds(bounded, 1200 * 1200, None)
    assert np.prod(_grid(bounded)) > np.prod(_grid(unbounded))
    assert bounded.image_processor.size.longest_edge == original_cap


def test_the_export_carries_the_bounds(tmp_path):
    processing = _image_processing()
    apply_image_pixel_bounds(processing, 1000, 2000)
    processing.image_processor.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "preprocessor_config.json").read_text())
    assert (saved["size"]["shortest_edge"], saved["size"]["longest_edge"]) == (1000, 2000)


def test_a_processor_that_does_not_resize_by_pixel_count_refuses_the_bounds():
    """Gemma 4's would ignore them, as ``from_pretrained`` does when handed them."""
    with pytest.raises(ValueError, match="would ignore them"):
        apply_image_pixel_bounds(SimpleNamespace(image_processor=Gemma4ImageProcessor()), None, 1000)


def test_a_tokenizer_refuses_the_bounds():
    with pytest.raises(ValueError, match="would ignore them"):
        apply_image_pixel_bounds(SimpleNamespace(), 10, None)


def test_a_text_run_refuses_the_bounds():
    with pytest.raises(ValueError, match="take"):
        apply_vision_options(_options(max_pixels=10), None, _no_adapters(), None, is_vlm=False)


def test_bounds_left_unset_touch_nothing():
    apply_image_pixel_bounds(SimpleNamespace(), None, None)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"min_pixels": 0}, "min_pixels"),
        ({"max_pixels": 1.5}, "max_pixels"),
        ({"min_pixels": 9, "max_pixels": 3}, "over"),
    ],
)
def test_the_arguments_refuse_a_bad_bound(overrides, match):
    with pytest.raises(ValueError, match=match):
        SFTScriptArguments(dataset=["dummy"], **overrides)


def _gemma4_image(width: int, height: int) -> Image.Image:
    return Image.fromarray((np.random.RandomState(0).rand(height, width, 3) * 255).astype("uint8"))


def test_gemma4_dynamic_soft_token_range_clamps_and_pads_tightly():
    stock = Gemma4ImageProcessor()
    dyn_proc = SimpleNamespace(image_processor=Gemma4ImageProcessor(), image_seq_length=280)
    apply_image_soft_token_range(dyn_proc, "280,1120")

    small = _gemma4_image(400, 300)
    medium = _gemma4_image(1008, 1008)
    huge = _gemma4_image(2400, 2400)

    out_small = dyn_proc.image_processor(images=[small], return_tensors="pt")
    out_med = dyn_proc.image_processor(images=[medium], return_tensors="pt")
    out_huge = dyn_proc.image_processor(images=[huge], return_tensors="pt")
    out_mixed = dyn_proc.image_processor(images=[small, medium], return_tensors="pt")
    out_stock = stock(images=[medium], return_tensors="pt")

    # Discrete bucket snapping: 400x300 -> 280, 1008x1008 (441 native) -> 560, 2400x2400 -> 1120.
    stock_560 = Gemma4ImageProcessor(max_soft_tokens=560)(images=[medium], return_tensors="pt")
    stock_1120 = Gemma4ImageProcessor(max_soft_tokens=1120)(images=[huge], return_tensors="pt")
    assert out_small["num_soft_tokens_per_image"][0] <= 280
    assert out_med["num_soft_tokens_per_image"][0] == stock_560["num_soft_tokens_per_image"][0]
    assert out_huge["num_soft_tokens_per_image"][0] == stock_1120["num_soft_tokens_per_image"][0]
    # Tight per-batch padding: mixed batch pads to medium's 560-bucket grid (~529*9), far below 1120*9=10080.
    assert out_mixed["pixel_values"].shape[1] == out_med["pixel_values"].shape[1]
    assert out_mixed["pixel_values"].shape[1] < 1120 * 9
    # Unconfigured Gemma4ImageProcessor keeps stock 280 behavior untouched.
    assert out_stock["num_soft_tokens_per_image"][0] <= 280
    assert out_stock["pixel_values"].shape[1] == 280 * 9


def test_gemma4_dynamic_soft_token_jitter_runs_only_in_training_mode():
    model = torch.nn.Linear(2, 2)
    dyn_proc = SimpleNamespace(image_processor=Gemma4ImageProcessor(), image_seq_length=280)
    apply_image_soft_token_range(dyn_proc, "280,1120", jitter_prob=1.0, model=model)
    small = _gemma4_image(640, 480)

    torch.manual_seed(0)
    model.train()
    train_toks = [
        int(dyn_proc.image_processor(images=[small], return_tensors="pt")["num_soft_tokens_per_image"][0])
        for _ in range(16)
    ]
    # Discrete jitter visits only Gemma-4's pretrained buckets {280, 560, 1120} (exact stock grid parity).
    valid_counts = {
        int(
            Gemma4ImageProcessor(max_soft_tokens=b)(images=[small], return_tensors="pt")["num_soft_tokens_per_image"][
                0
            ]
        )
        for b in (280, 560, 1120)
    }
    assert set(train_toks).issubset(valid_counts), (
        f"Non-discrete token count emitted: {set(train_toks) - valid_counts}"
    )
    assert set(train_toks) == valid_counts, (
        f"Expected training jitter to visit all 3 buckets {valid_counts}, got {set(train_toks)}"
    )

    model.eval()
    eval_toks = [
        int(dyn_proc.image_processor(images=[small], return_tensors="pt")["num_soft_tokens_per_image"][0])
        for _ in range(6)
    ]
    assert len(set(eval_toks)) == 1
    assert eval_toks[0] <= 280


def test_gemma4_dynamic_soft_token_save_reload_and_pickle(tmp_path):
    model = torch.nn.Linear(2, 2)
    model.train()
    dyn_proc = SimpleNamespace(image_processor=Gemma4ImageProcessor(), image_seq_length=280)
    apply_image_soft_token_range(dyn_proc, "280,1120", jitter_prob=0.25, model=model)

    dyn_proc.image_processor.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "preprocessor_config.json").read_text())
    assert saved["max_soft_tokens"] == 1120
    assert "_halo_dynamic_spec" not in saved
    reloaded = Gemma4ImageProcessor.from_pretrained(tmp_path)
    assert reloaded.max_soft_tokens == 1120

    cloned = copy.deepcopy(dyn_proc.image_processor)
    unpickled = pickle.loads(pickle.dumps(dyn_proc.image_processor))
    assert cloned._halo_dynamic_spec.is_training() is True
    assert unpickled._halo_dynamic_spec.is_training() is True
    model.eval()
    unpickled_eval = pickle.loads(pickle.dumps(dyn_proc.image_processor))
    assert unpickled_eval._halo_dynamic_spec.is_training() is False


def test_gemma4_dynamic_soft_token_refusals():
    with pytest.raises(ValueError, match="Gemma4ImageProcessor"):
        apply_image_soft_token_range(_image_processing(), "280,1120")
    with pytest.raises(ValueError, match="Gemma4ImageProcessor"):
        apply_image_soft_token_range(SimpleNamespace(), "280,1120")
    with pytest.raises(ValueError, match="text data path"):
        apply_vision_options(
            _options(image_soft_token_range="280,1120", image_soft_token_jitter_prob=0.0),
            None,
            _no_adapters(),
            None,
            is_vlm=False,
        )
    assert parse_soft_token_range("280,1120") == (280, 1120)
    assert parse_soft_token_range("560") == (560, 560)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"image_soft_token_range": "0,1120"}, "Invalid"),
        ({"image_soft_token_range": "1120,280"}, "Invalid"),
        ({"image_soft_token_range": "70,280,1120"}, "MIN,MAX"),
        ({"image_soft_token_jitter_prob": -0.1}, "jitter_prob"),
        ({"image_soft_token_jitter_prob": 1.5}, "jitter_prob"),
        ({"image_soft_token_jitter_prob": 0.25}, "requires image_soft_token_range"),
        ({"image_soft_token_range": "280,280", "image_soft_token_jitter_prob": 0.25}, "min < max"),
    ],
)
def test_the_arguments_refuse_bad_soft_token_options(overrides, match):
    with pytest.raises(ValueError, match=match):
        SFTScriptArguments(dataset=["dummy"], **overrides)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
