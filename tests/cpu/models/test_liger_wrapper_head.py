#!/usr/bin/env python
"""The fused loss on a multimodal wrapper's own head: Mistral 3 checkpoints (Mistral Small 4 over ``mistral4``, Ministral
3 over ``ministral3``) resolve it on by default and score what ``Mistral3ForConditionalGeneration.forward`` scores."""

from __future__ import annotations

import types

import pytest
import torch
from liger_kernel.transformers.auto_model import MODEL_TYPE_TO_APPLY_LIGER_FN

from halo.model_loading.liger import dispatch
from halo.model_loading.liger.applier import LigerApplier
from halo.model_loading.liger.cross_entropy import _flce_chunk_mem_const, build_lce_forward
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS, MISTRAL3_WRAPPER_HEAD
from tests.common.repo import probe_findings

_MISTRAL3_TOWERS = ("mistral4", "ministral3")


class _RecordingLigerApplier(LigerApplier):
    """The family's real applier, signature and spec included, recording each call instead of patching classes."""

    def __init__(self, spec):
        super().__init__(spec)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)


class _RecordingApplier:
    def __init__(self):
        self.calls = []

    def __call__(self, rope=True, cross_entropy=True, fused_linear_cross_entropy=False, rms_norm=True, swiglu=True):
        self.calls.append({"cross_entropy": cross_entropy, "fused_linear_cross_entropy": fused_linear_cross_entropy})


def _wrapper_config(wrapper: str, text: str):
    text_config = types.SimpleNamespace(model_type=text)
    return types.SimpleNamespace(model_type=wrapper, text_config=text_config, get_text_config=lambda: text_config)


def _stub_tower_applier(monkeypatch, tower: str) -> _RecordingLigerApplier:
    spec = next(spec for spec in LIGER_FAMILY_SPECS if tower in spec.model_types)
    applier = _RecordingLigerApplier(spec)
    monkeypatch.setitem(dispatch._TOOLKIT_LIGER_APPLIERS, tower, applier)
    return applier


@pytest.mark.parametrize("tower", _MISTRAL3_TOWERS)
def test_a_mistral3_checkpoint_fuses_its_wrapper_head_by_default(monkeypatch, tower):
    """The unmodified config of a Mistral 3 checkpoint resolves the fused loss on, so the ``[B*S, 131072]`` logits
    plane is never built; the logits loss stays one explicit pair away."""
    applier = _stub_tower_applier(monkeypatch, tower)
    applied = dispatch.apply_liger_kernel(_wrapper_config("mistral3", tower), None)
    assert applied["fused_linear_cross_entropy"] is True and applied["cross_entropy"] is False
    assert applier.calls[-1]["fused_linear_cross_entropy"] is True

    unfused = {"fused_linear_cross_entropy": False, "cross_entropy": True}
    applied = dispatch.apply_liger_kernel(_wrapper_config("mistral3", tower), unfused)
    assert applied["fused_linear_cross_entropy"] is False and applied["cross_entropy"] is True


@pytest.mark.parametrize("tower", _MISTRAL3_TOWERS)
def test_parallelism_axes_override_the_wrapper_fused_loss(monkeypatch, tower):
    """TP and PP force the fused loss off on the wrapper; CP hands it to the Ulysses wrapper and keeps the head plain."""
    _stub_tower_applier(monkeypatch, tower)
    tp = dispatch.apply_liger_kernel(_wrapper_config("mistral3", tower), None, tp_size=2)
    assert tp["fused_linear_cross_entropy"] is False and tp["cross_entropy"] is False

    pp = dispatch.apply_liger_kernel(_wrapper_config("mistral3", tower), None, pp_size=2)
    assert pp["fused_linear_cross_entropy"] is False and pp["cross_entropy"] is False

    cfg = _wrapper_config("mistral3", tower)
    cp = dispatch.apply_liger_kernel(cfg, None, cp_size=2)
    assert cp["fused_linear_cross_entropy"] is False and cp["cross_entropy"] is False
    assert getattr(cfg, dispatch.LIGER_CP_FUSED_LOSS_ATTR) is True


def test_only_a_declared_wrapper_head_takes_the_fused_loss(monkeypatch):
    """A wrapper the tower's spec does not name keeps its unpatched head, so the fused loss stays off there; so does a
    ``mistral3`` checkpoint over Mistral Small 3.x's ``mistral`` tower, whose applier is upstream's."""
    _stub_tower_applier(monkeypatch, "mistral4")
    applied = dispatch.apply_liger_kernel(_wrapper_config("lfm2_vl", "mistral4"), {"fused_linear_cross_entropy": True})
    assert applied["fused_linear_cross_entropy"] is False and applied["cross_entropy"] is True

    upstream = _RecordingApplier()
    monkeypatch.setitem(MODEL_TYPE_TO_APPLY_LIGER_FN, "mistral", upstream)
    applied = dispatch.apply_liger_kernel(_wrapper_config("mistral3", "mistral"), {"fused_linear_cross_entropy": True})
    assert applied["fused_linear_cross_entropy"] is False
    assert upstream.calls[-1]["fused_linear_cross_entropy"] is False


def test_both_mistral3_towers_declare_the_wrapper_head():
    for tower in _MISTRAL3_TOWERS:
        spec = next(spec for spec in LIGER_FAMILY_SPECS if tower in spec.model_types)
        assert MISTRAL3_WRAPPER_HEAD in spec.wrapper_heads, f"{tower} no longer fuses the mistral3 head"
        assert spec.flce_default, f"{tower}'s 131072-row logits plane is built again by default"


def test_flce_chunk_budget_avoids_short_row_splitting_and_caps_long_rows():
    """Short Mistral 3 rows (<= 4096 tokens) run as one head GEMM instead of 32 tiny chunks, while long rows stay within
    a 1 GiB bf16 chunk."""
    for seq_len in (1024, 2048, 4096):
        hidden = torch.empty((1, seq_len, 4096), dtype=torch.bfloat16)
        const = _flce_chunk_mem_const(hidden, 131072)
        inc_factor = (131072 + const * 4096 - 1) // (const * 4096)
        assert inc_factor == 1, f"S={seq_len} still splits into {inc_factor} chunks"
    for seq_len in (8192, 16384, 32768, 49152, 65536, 131072):
        hidden = torch.empty((1, seq_len, 4096), dtype=torch.bfloat16)
        const = _flce_chunk_mem_const(hidden, 131072)
        inc_factor = (131072 + const * 4096 - 1) // (const * 4096)
        raw_chunk = (seq_len + inc_factor - 1) // inc_factor
        chunk_rows = 1 << (raw_chunk - 1).bit_length()
        assert chunk_rows * 131072 * 2 <= 1 << 30, f"S={seq_len} chunk {chunk_rows} exceeds 1 GiB"


def test_positional_legacy_past_key_values_does_not_collide_with_backbone_cache():
    """A positional ``past_key_values`` on a legacy head signature binds once and never doubles up on ``self.model``."""
    sentinel_cache = object()
    seen = {}

    class _Backbone(torch.nn.Module):
        def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, **kwargs):
            seen["past_key_values"] = past_key_values
            seen["extra"] = kwargs
            return types.SimpleNamespace(
                last_hidden_state=torch.zeros(1, 3, 4),
                past_key_values=past_key_values,
                hidden_states=None,
                attentions=None,
            )

    class _LegacyHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(use_return_dict=True)
            self.model = _Backbone()
            self.lm_head = torch.nn.Linear(4, 8, bias=False)

        def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, **kwargs):
            raise AssertionError("patched forward should run instead")

    model = _LegacyHead().eval()
    patched = build_lce_forward(original_forward=_LegacyHead.forward)
    ids = torch.zeros(1, 3, dtype=torch.long)
    out = patched(model, ids, None, None, sentinel_cache)
    assert seen["past_key_values"] is sentinel_cache
    assert "past_key_values" not in seen["extra"] and "cache" not in seen["extra"]
    assert out.past_key_values is sentinel_cache and out.logits.shape == (1, 3, 8)


# Runs in a fresh interpreter: installing the fused forward rebinds transformers' classes for the rest of the process.
# The fused branch scores through Liger's Triton kernel, so it is stood in for by the same loss in torch: what is
# checked is which hidden states, head and labels the wrapper hands it.
_PARITY_SCRIPT = """
import inspect, torch
import torch.nn.functional as F
from transformers import Mistral3Config, Mistral3ForConditionalGeneration, MistralConfig, PixtralVisionConfig

from halo.model_loading.liger import cross_entropy, dispatch
from tests.common.composite_rows import _pixel_row, _point_at_token, composite_model_and_rows, text_row
from tests.common.tiny_models import TINY_MINISTRAL3_VLM_FAMILY, tiny_family_model


def torch_fused_loss(hidden_states, lm_head_weight, labels, hidden_size, num_items_in_batch=None, shift_labels=None,
                     **kwargs):
    if shift_labels is None:
        shift_labels = F.pad(labels, (0, 1), value=-100)[..., 1:]
    logits = hidden_states.reshape(-1, hidden_size).float() @ lm_head_weight.float().T
    reduction = "sum" if num_items_in_batch is not None else "mean"
    loss = F.cross_entropy(logits, shift_labels.reshape(-1), ignore_index=-100, reduction=reduction)
    return (loss / num_items_in_batch if num_items_in_batch is not None else loss), None, None, None


def rows(model, image_row, text):
    vocab = model.config.text_config.vocab_size
    generator = torch.Generator().manual_seed(3)
    cases = {"text": text, "image": image_row}
    for length in (1, 2, 7, 13, 64, 128, 1024):
        batch = 1 if length == 1024 else 2
        ids = torch.randint(16, vocab, (batch, length), generator=generator)
        cases[f"S{length}"] = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}
    one = cases["S13"] | {"labels": torch.full_like(cases["S13"]["labels"], -100)}
    one["labels"][0, 5] = cases["S13"]["input_ids"][0, 5]
    cases["one_valid"] = one
    cases["all_masked"] = cases["S13"] | {"labels": torch.full_like(cases["S13"]["labels"], -100)}
    return cases


def run(forward, model, row, skip_logits):
    model.zero_grad(set_to_none=True)
    labels = row["labels"]
    valid = int((F.pad(labels, (0, 1), value=-100)[..., 1:] != -100).sum())
    kwargs = {"skip_logits": skip_logits} if skip_logits is not None else {}
    out = forward(model, **row, num_items_in_batch=max(valid, 1), **kwargs)
    out.loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return out, grads


torch.manual_seed(0)
mistral4, mistral4_img, _ = composite_model_and_rows("mistral3")
torch.manual_seed(0)
ministral3 = tiny_family_model(TINY_MINISTRAL3_VLM_FAMILY, overrides={"max_position_embeddings": 1024}).train()
_point_at_token(ministral3, 5)
ministral3_img = _pixel_row("mistral3", ministral3)
mistral4.config.text_config.max_position_embeddings = 1024
models = {
    "mistral4": (mistral4, rows(mistral4, mistral4_img, text_row())),
    "ministral3": (ministral3, rows(ministral3, ministral3_img, text_row())),
}
original = Mistral3ForConditionalGeneration.forward
reference = {
    (tower, case): run(original, model, row, None)
    for tower, (model, cases) in models.items()
    for case, row in cases.items()
}

failures = []
for tower, (model, _) in models.items():
    dispatch.apply_liger_kernel(
        model.config, {"fused_linear_cross_entropy": True, "cross_entropy": False, "rms_norm": False, "swiglu": False}
    )
patched = Mistral3ForConditionalGeneration.forward
if patched is original:
    failures.append("the applier left Mistral3ForConditionalGeneration.forward unpatched")
sig_params = set(inspect.signature(patched).parameters)
for required in ("pixel_values", "image_sizes", "mm_encoder_outputs", "logits_to_keep", "skip_logits"):
    if required not in sig_params:
        failures.append(f"patched signature dropped {required!r}")
if "output_router_logits" in sig_params:
    failures.append("patched signature exposed output_router_logits")
fused_calls = []


def tracked_fused_loss(*args, **kwargs):
    fused_calls.append(True)
    return torch_fused_loss(*args, **kwargs)


cross_entropy.LigerForCausalLMLoss = tracked_fused_loss

for (tower, case), (ref_out, ref_grads) in reference.items():
    model, cases = models[tower]
    row = cases[case]
    out, grads = run(patched, model, row, False)
    if not (torch.equal(out.loss, ref_out.loss) and torch.equal(out.logits, ref_out.logits)):
        failures.append(f"{tower}/{case}: the logits branch differs from the wrapper's head")
    if any(not torch.equal(grads[n], g) for n, g in ref_grads.items()) or grads.keys() != ref_grads.keys():
        failures.append(f"{tower}/{case}: the logits branch's gradients differ")
    out, grads = run(patched, model, row, None)
    if out.logits is not None:
        failures.append(f"{tower}/{case}: a labelled training forward built the logits plane")
    if not torch.allclose(out.loss, ref_out.loss, rtol=1e-5, atol=1e-6):
        failures.append(f"{tower}/{case}: fused loss {out.loss.item()} != {ref_out.loss.item()}")
    if grads.keys() != ref_grads.keys() or any(
        not torch.allclose(grads[n], g, rtol=1e-4, atol=1e-6) for n, g in ref_grads.items()
    ):
        failures.append(f"{tower}/{case}: the fused branch's gradients differ")
    if case == "image":
        if getattr(out, "image_outputs", None) is None:
            failures.append(f"{tower}/image: image_outputs missing from fused output")
        with torch.no_grad():
            pos_out = patched(
                model,
                row["input_ids"],
                row["pixel_values"],
                row["attention_mask"],
                image_sizes=row["image_sizes"],
                skip_logits=False,
            )
        if not torch.equal(pos_out.logits, ref_out.logits):
            failures.append(f"{tower}/image: positional pixel_values call diverged")
    if case == "S13":
        model.eval()
        with torch.no_grad():
            eval_out = patched(model, input_ids=row["input_ids"], attention_mask=row["attention_mask"], logits_to_keep=3)
            tup_out = patched(
                model, input_ids=row["input_ids"], attention_mask=row["attention_mask"], return_dict=False
            )
        model.train()
        if eval_out.logits is None or eval_out.logits.shape != (2, 3, model.config.text_config.vocab_size):
            failures.append(f"{tower}/S13: eval logits_to_keep=3 returned {getattr(eval_out.logits, 'shape', None)}")
        if not isinstance(tup_out, tuple) or not torch.equal(tup_out[0], ref_out.logits):
            failures.append(f"{tower}/S13: return_dict=False did not return the logits tuple")

# Same-process isolation: a later Mistral3ForConditionalGeneration wrapping a `mistral` tower or loaded with
# use_liger_kernel=False (no applied flag on its config) must stay on the unpatched forward and never invoke FLCE.
fused_calls.clear()
unfused_mistral4 = composite_model_and_rows("mistral3")[0].train()
unfused_mistral4.config.text_config.max_position_embeddings = 1024
ids = torch.randint(16, unfused_mistral4.config.text_config.vocab_size, (1, 7))
unfused_out = unfused_mistral4(input_ids=ids, labels=ids)
if unfused_out.logits is None or unfused_out.loss is None or fused_calls:
    failures.append(f"use_liger_kernel=False Mistral3(mistral4) leaked into FLCE (calls={len(fused_calls)})")

small3_cfg = Mistral3Config(
    vision_config=PixtralVisionConfig(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, image_size=28, patch_size=14
    ),
    text_config=MistralConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=2, head_dim=8,
    ),
    image_token_index=10,
)
dispatch.apply_liger_kernel(small3_cfg, {"rms_norm": False, "rope": False, "swiglu": False, "cross_entropy": False})
small3 = Mistral3ForConditionalGeneration(small3_cfg).train()
ids3 = torch.randint(16, 64, (1, 7))
small3_out = small3(input_ids=ids3, labels=ids3)
if small3_out.logits is None or small3_out.loss is None or fused_calls:
    failures.append(f"same-process Mistral3(mistral) leaked into FLCE (calls={len(fused_calls)})")
print("FAILURES:" + "|".join(failures))
"""


def test_the_fused_wrapper_head_scores_what_the_wrapper_scores():
    """Image and text rows on both Mistral 3 towers, lengths 1..1024, all-masked and single-token labels, positional
    ``pixel_values``, ``logits_to_keep`` and ``return_dict=False``."""
    failures = probe_findings(_PARITY_SCRIPT, "FAILURES:")
    assert not failures, "the fused wrapper head does not reproduce the wrapper's head:\n" + "\n".join(failures)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
