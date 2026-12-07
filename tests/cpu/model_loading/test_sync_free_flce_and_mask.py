#!/usr/bin/env python
"""CPU contract tests for sync-free FLCE gating and CPU-tagged unpadded ``attention_mask`` omission in
``DistributedSFTTrainer``: verifies pickle safety, attribute forwarding, ``batch_digest`` invariance, token accounting,
and safe fallback for padded, VLM image, and prefix-LM batches."""

from __future__ import annotations

import pickle
import types

import pytest
import torch

from halo.data.collators.padded import UNPADDED_ATTENTION_MASK_KEY, UnpaddedMaskCollator
from halo.model_loading.liger.cross_entropy import _can_use_sync_free_flce, _SyncFreeFusedLinearCrossEntropy
from halo.trainers.metrics.token_metrics import count_attended_tokens
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import DistributedSFTTrainer, _record_loss_metrics
from scripts.benchmarks.reference.recording import batch_digest, layout_digest


class _DummyCollator:
    required_dataset_columns = ("input_ids", "attention_mask")

    def __init__(self, pad_last: bool = False):
        self.pad_last = pad_last

    def __call__(self, examples):
        bsz = len(examples)
        seq = max(len(ex["input_ids"]) for ex in examples)
        ids = torch.ones((bsz, seq), dtype=torch.long)
        mask = torch.ones((bsz, seq), dtype=torch.long)
        labels = ids.clone()
        if self.pad_last:
            mask[-1, -1] = 0
            labels[-1, -1] = -100
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def test_unpadded_mask_collator_tags_only_unpadded_batches_and_preserves_digests():
    unpadded_inner = _DummyCollator(pad_last=False)
    padded_inner = _DummyCollator(pad_last=True)
    examples = [{"input_ids": [1, 2, 3, 4]}, {"input_ids": [5, 6, 7, 8]}]

    raw_unpadded = unpadded_inner(examples)
    wrapped_unpadded = UnpaddedMaskCollator(unpadded_inner)(examples)
    assert wrapped_unpadded[UNPADDED_ATTENTION_MASK_KEY] is True
    assert "attention_mask" in wrapped_unpadded
    assert batch_digest(wrapped_unpadded) == batch_digest(raw_unpadded)
    assert layout_digest(wrapped_unpadded) == layout_digest(raw_unpadded)

    wrapped_padded = UnpaddedMaskCollator(padded_inner)(examples)
    assert UNPADDED_ATTENTION_MASK_KEY not in wrapped_padded
    assert batch_digest(wrapped_padded) == batch_digest(padded_inner(examples))

    def _doc_id_collator(_examples):
        return {
            "input_ids": torch.ones((1, 4), dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 2, 2]], dtype=torch.long),
        }

    wrapped_doc_ids = UnpaddedMaskCollator(_doc_id_collator)(examples)
    assert UNPADDED_ATTENTION_MASK_KEY not in wrapped_doc_ids


def test_unpadded_mask_collator_pickle_and_attribute_forwarding():
    collator = UnpaddedMaskCollator(_DummyCollator(pad_last=False))
    assert collator.required_dataset_columns == ("input_ids", "attention_mask")
    roundtripped = pickle.loads(pickle.dumps(collator))
    assert roundtripped.required_dataset_columns == ("input_ids", "attention_mask")
    out = roundtripped([{"input_ids": [1, 2, 3]}])
    assert out[UNPADDED_ATTENTION_MASK_KEY] is True


def test_token_metrics_identical_with_or_without_all_ones_attention_mask():
    ids = torch.randint(0, 100, (3, 16))
    labels = ids.clone()
    mask = torch.ones_like(ids)
    with_mask = {"input_ids": ids, "attention_mask": mask, "labels": labels}
    without_mask = {"input_ids": ids, "labels": labels}
    assert int(count_attended_tokens(with_mask)) == int(count_attended_tokens(without_mask)) == 48

    outputs = types.SimpleNamespace(logits=None, token_accuracy=torch.tensor(0.5))
    m1, m2 = WorldMetrics(), WorldMetrics()
    _record_loss_metrics(m1, outputs, with_mask, labels, cp_shard=None, training=True)
    _record_loss_metrics(m2, outputs, without_mask, labels, cp_shard=None, training=True)
    assert m1.flush() == m2.flush()


def test_can_use_sync_free_flce_guards_cpu_and_unusual_kwargs():
    h = torch.randn(4, 16)
    w = torch.randn(32, 16)
    assert _can_use_sync_free_flce(h, w, {}) is False
    # Verify non-default flags are rejected even if tensors were mocked as CUDA.
    fake_cuda = types.SimpleNamespace(is_cuda=True)
    assert _can_use_sync_free_flce(fake_cuda, fake_cuda, {}) is True
    assert _can_use_sync_free_flce(fake_cuda, fake_cuda, {"reduction": "mean"}) is True
    assert _can_use_sync_free_flce(fake_cuda, fake_cuda, {"reduction": "none"}) is False
    assert _can_use_sync_free_flce(fake_cuda, fake_cuda, {"use_token_scaling": True}) is False
    assert _can_use_sync_free_flce(fake_cuda, fake_cuda, {"ce_weight": torch.ones(32)}) is False
    assert _can_use_sync_free_flce(fake_cuda, fake_cuda, {"label_smoothing": 0.1}) is False
    assert _can_use_sync_free_flce(fake_cuda, fake_cuda, {"lse_square_scale": 1e-4}) is False
    assert _can_use_sync_free_flce(fake_cuda, fake_cuda, {"return_z_loss": True}) is False
    assert _can_use_sync_free_flce(fake_cuda, fake_cuda, {"ce_impl": "cute"}) is False


@pytest.mark.parametrize(
    ("extra_inputs", "model_type", "expect_mask_omitted"),
    [
        ({}, "ministral3", True),
        ({"pixel_values": torch.zeros(1, 3, 4, 4)}, "mistral3", False),
        ({"token_type_ids": torch.zeros(2, 8, dtype=torch.long)}, "ministral3", False),
        ({}, "paligemma", False),
    ],
)
def test_sft_compute_loss_omits_tagged_unpadded_mask_only_when_safe(
    monkeypatch, extra_inputs, model_type, expect_mask_omitted
):
    seen_forward_keys: list[set[str]] = []

    def fake_trainer_compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        seen_forward_keys.append(set(inputs.keys()))
        loss = torch.tensor(1.0)
        outputs = types.SimpleNamespace(loss=loss, logits=None, token_accuracy=torch.tensor(0.5))
        return (loss, outputs) if return_outputs else loss

    monkeypatch.setattr("halo.trainers.sft.Trainer.compute_loss", fake_trainer_compute_loss)

    trainer = object.__new__(DistributedSFTTrainer)
    trainer.parallelism_config = types.SimpleNamespace(is_cp_mode=False)
    trainer.args = types.SimpleNamespace(use_liger_kernel=False, loss_type="nll")
    trainer.aux_loss_enabled = False
    dummy_model = torch.nn.Module()
    dummy_model.config = types.SimpleNamespace(model_type=model_type)
    trainer.model = dummy_model
    trainer._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
    trainer._warned_empty_labels = True
    trainer._weigh_router_aux_loss = lambda model, loss, outputs, n: loss

    ids = torch.ones((2, 8), dtype=torch.long)
    inputs = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "labels": ids.clone(),
        UNPADDED_ATTENTION_MASK_KEY: True,
        **extra_inputs,
    }
    trainer.compute_loss(trainer.model, inputs)

    assert len(seen_forward_keys) == 1
    assert UNPADDED_ATTENTION_MASK_KEY not in seen_forward_keys[0]
    assert ("attention_mask" not in seen_forward_keys[0]) is expect_mask_omitted
    # Original inputs dict retains attention_mask for any caller inspecting it after compute_loss.
    assert "attention_mask" in inputs


def test_sync_free_flce_marks_aux_outputs_non_differentiable():
    x = torch.zeros((0, 8), dtype=torch.float32, requires_grad=True)
    w = torch.zeros((16, 8), dtype=torch.float32, requires_grad=True)
    y = torch.zeros((0,), dtype=torch.long)
    loss, token_acc, pred_tokens = _SyncFreeFusedLinearCrossEntropy.apply(
        x, w, y, None, -100, "mean", None, None, True, True, 1
    )
    assert loss.requires_grad is True
    assert token_acc is not None and token_acc.requires_grad is False and token_acc.grad_fn is None
    assert pred_tokens is not None and pred_tokens.requires_grad is False and pred_tokens.grad_fn is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
