"""Tests for single-GPU VLM memory optimizations: fused causal-LM head loss, CPU offload of frozen auxiliary
modules, mid-horizon stop-after-steps callback, and VLM group_by_length estimation."""

from __future__ import annotations

from types import SimpleNamespace

import datasets
import pytest
import torch
import torch.nn as nn
from PIL import Image
from transformers.models.gemma4 import Gemma4Config, Gemma4ForConditionalGeneration

from halo.callbacks.vlm_memory import AuxModuleOffloadCallback, StopAfterStepsCallback
from halo.entrypoints.data_setup import _attach_vlm_estimated_lengths
from halo.model_loading.liger.cross_entropy import FusedHeadLossUnavailable
from halo.model_loading.vlm_memory import install_vlm_fused_head_loss, offload_frozen_aux_modules


def _tiny_gemma4_vlm(*, softcap: float = 30.0) -> Gemma4ForConditionalGeneration:
    cfg = Gemma4Config(
        text_config={
            "vocab_size": 128,
            "vocab_size_per_layer_input": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "global_head_dim": 16,
            "hidden_size_per_layer_input": 8,
            "layer_types": ["sliding_attention", "full_attention"],
            "sliding_window": 16,
            "final_logit_softcapping": softcap,
            "tie_word_embeddings": False,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "default_output_length": 4,
            "position_embedding_size": 64,
        },
        audio_config={
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "output_proj_dims": 32,
            "subsampling_conv_channels": [8, 4],
            "conv_kernel_size": 3,
        },
        tie_word_embeddings=False,
    )
    return Gemma4ForConditionalGeneration(cfg)


def test_vlm_fused_head_loss_matches_gemma4_softcapped_loss_and_grads():
    torch.manual_seed(0)
    ref = _tiny_gemma4_vlm(softcap=30.0)
    cand = _tiny_gemma4_vlm(softcap=30.0)
    cand.load_state_dict(ref.state_dict())
    ref.lm_head.weight.requires_grad_(False)
    cand.lm_head.weight.requires_grad_(False)
    install_vlm_fused_head_loss(cand)

    ids = torch.randint(0, 128, (2, 10))
    attn = torch.ones_like(ids)
    labels = ids.clone()
    labels[:, :4] = -100

    out_ref = ref(input_ids=ids, attention_mask=attn, labels=labels, use_cache=False)
    out_cand = cand(input_ids=ids, attention_mask=attn, labels=labels, use_cache=False)
    assert out_cand.logits is None
    assert out_cand.token_accuracy is not None
    assert torch.allclose(out_cand.loss, out_ref.loss, atol=1e-5, rtol=1e-5)

    out_ref.loss.backward()
    out_cand.loss.backward()
    assert cand.lm_head.weight.grad is None
    assert torch.allclose(
        cand.model.language_model.embed_tokens.weight.grad,
        ref.model.language_model.embed_tokens.weight.grad,
        atol=1e-5,
        rtol=1e-5,
    )

    # num_items_in_batch matches ForCausalLMLoss sum / num_items_in_batch scaling
    out_scaled = cand(input_ids=ids, attention_mask=attn, labels=labels, use_cache=False, num_items_in_batch=24)
    valid = (labels[:, 1:] != -100).sum().item()
    assert torch.allclose(out_scaled.loss, out_ref.loss * (valid / 24.0), atol=1e-5, rtol=1e-5)

    # Unlabeled and skip_logits=False delegate to stock forward and return materialized logits
    unlabeled = cand(input_ids=ids, attention_mask=attn, use_cache=False)
    assert unlabeled.logits is not None and unlabeled.logits.shape == (2, 10, 128)
    unskipped = cand(input_ids=ids, attention_mask=attn, labels=labels, use_cache=False, skip_logits=False)
    assert unskipped.logits is not None and torch.allclose(unskipped.loss, out_ref.loss, atol=1e-5, rtol=1e-5)


def test_vlm_fused_head_loss_refuses_peft_wrapped_head():
    model = _tiny_gemma4_vlm()

    class _FakePeftHead(nn.Module):
        def __init__(self, base_layer):
            super().__init__()
            self.base_layer = base_layer

    model.lm_head = _FakePeftHead(model.lm_head)
    with pytest.raises(FusedHeadLossUnavailable):
        install_vlm_fused_head_loss(model)


def test_offload_frozen_aux_modules_moves_and_guards_gemma4_tables():
    model = _tiny_gemma4_vlm()
    with pytest.raises(ValueError, match="trainable"):
        offload_frozen_aux_modules(model)

    for p in model.parameters():
        p.requires_grad_(False)

    names = offload_frozen_aux_modules(model)
    assert "language_model.embed_tokens_per_layer" in names
    assert "audio_tower" in names
    assert "embed_audio" in names
    assert model.model.language_model.embed_tokens_per_layer.weight.device.type == "cpu"

    ids = torch.randint(0, 128, (1, 4))
    ple_out = model.model.language_model.embed_tokens_per_layer(ids)
    assert ple_out.shape == (1, 4, 2 * 8)

    with pytest.raises(RuntimeError, match="audio_tower"):
        model.model.audio_tower(torch.zeros(1, 4, 16))

    cb = AuxModuleOffloadCallback(model)
    cb.on_train_begin(SimpleNamespace(), SimpleNamespace(), SimpleNamespace(), model=model)
    assert model.model.language_model.embed_tokens_per_layer.weight.device.type == "cpu"


def test_stop_after_steps_callback_sets_save_eval_and_stop():
    cb = StopAfterStepsCallback(stop_after_steps=5)
    args = SimpleNamespace(eval_strategy="steps")
    c4 = SimpleNamespace(should_log=False, should_evaluate=False, should_save=False, should_training_stop=False)
    cb.on_step_end(args, SimpleNamespace(global_step=4), c4)
    assert not c4.should_training_stop and not c4.should_save

    c5 = SimpleNamespace(should_log=False, should_evaluate=False, should_save=False, should_training_stop=False)
    cb.on_step_end(args, SimpleNamespace(global_step=5), c5)
    assert c5.should_log and c5.should_evaluate and c5.should_save and c5.should_training_stop


def test_attach_vlm_estimated_lengths_uses_image_headers_without_mutation():
    small_img = Image.new("RGB", (320, 240))
    large_img = Image.new("RGB", (1920, 1440))
    ds = datasets.Dataset.from_dict(
        {
            "history": [
                [{"role": "user", "content": "short"}],
                [{"role": "user", "content": "x" * 1000}],
            ],
            "images": [[small_img], [large_img]],
        },
        features=datasets.Features(
            {
                "history": [{"role": datasets.Value("string"), "content": datasets.Value("string")}],
                "images": datasets.Sequence(datasets.Image()),
            }
        ),
    )
    out = _attach_vlm_estimated_lengths(ds, length_col="length", soft_token_range="280,1120", num_proc=1)
    assert "length" in out.column_names
    assert out[0]["length"] < out[1]["length"]
    assert out[1]["length"] >= 1120 + 250
