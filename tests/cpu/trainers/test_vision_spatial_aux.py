#!/usr/bin/env python3
"""CPU tests for VisionSpatialAuxModule, opt-in DistributedSelfDistillationTrainer hooks, per-component LR scaling,
stratified eval splits and RetentionCanaryCallback."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.utils.checkpoint as cp
from datasets import Dataset
from PIL import Image
from safetensors.torch import save_file as save_safetensors
from transformers import (
    GenerationConfig,
    Mistral3Config,
    Mistral3ForConditionalGeneration,
    MistralConfig,
    PixtralImageProcessor,
    PixtralProcessor,
    PixtralVisionConfig,
    PretrainedConfig,
    PreTrainedTokenizer,
)
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from trl import SFTConfig

from halo.callbacks.retention_canary import RetentionCanaryCallback
from halo.configs.distillation import SelfDistillScriptArguments, parse_concept_aux_layers
from halo.data.vlm_render import run_vlm_processor
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.trainers.distillation.self_distillation import DistributedSelfDistillationTrainer
from halo.trainers.distillation.vision_spatial import (
    VisionSpatialAuxConfig,
    VisionSpatialAuxModule,
    apply_component_lr_scales,
    build_stratified_eval_datasets,
)

IMAGE_TOKEN_ID = 10
VOCAB_SIZE = 32
VISION_DIM = 8
LLM_DIM = 16
TEACHER_DIM = 12
PATCH_SIZE = 4
MERGE_SIZE = 2


class _TinyTextConfig(PretrainedConfig):
    model_type = "tiny_ministral"

    def __init__(self, hidden_size: int = LLM_DIM, vocab_size: int = VOCAB_SIZE, num_hidden_layers: int = 4, **kwargs):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.num_hidden_layers = num_hidden_layers


class _TinyCompositeConfig(PretrainedConfig):
    model_type = "tiny_mistral3"

    def __init__(self, **kwargs):
        self.text_config = _TinyTextConfig()
        self.vision_config = SimpleNamespace(hidden_size=VISION_DIM, patch_size=PATCH_SIZE)
        self.spatial_merge_size = MERGE_SIZE
        self.image_token_index = IMAGE_TOKEN_ID
        self.hidden_size = LLM_DIM
        self.vocab_size = VOCAB_SIZE
        super().__init__(attn_implementation="eager", **kwargs)

    def get_text_config(self, decoder: bool = False):
        return self.text_config


class _TinyDecoderLayer(nn.Module):
    def __init__(self, dim: int, use_checkpoint: bool = False):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.use_checkpoint = use_checkpoint

    def _body(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(torch.relu(self.fc1(x)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        out = cp.checkpoint(self._body, x, use_reentrant=False) if (self.use_checkpoint and self.training) else self._body(x)
        return (out,)


class _TinyLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, dim: int, num_layers: int = 4, use_checkpoint: bool = False):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList([_TinyDecoderLayer(dim, use_checkpoint=use_checkpoint) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, inputs_embeds: torch.Tensor) -> BaseModelOutputWithPast:
        h = inputs_embeds
        for layer in self.layers:
            h = layer(h)[0]
        return BaseModelOutputWithPast(last_hidden_state=self.norm(h))


class _TinyVisionTower(nn.Module):
    def __init__(self, dim: int = VISION_DIM):
        super().__init__()
        self.proj = nn.Linear(3 * PATCH_SIZE * PATCH_SIZE, dim)

    def forward(self, pixel_values: torch.Tensor, image_sizes: torch.Tensor, return_dict: bool = True):
        # pixel_values: [N_imgs, 3, H, W] -> patches [N_imgs * H_raw * W_raw, dim]
        n, c, h, w = pixel_values.shape
        ph = h // PATCH_SIZE
        pw = w // PATCH_SIZE
        patches = pixel_values.unfold(2, PATCH_SIZE, PATCH_SIZE).unfold(3, PATCH_SIZE, PATCH_SIZE)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(n * ph * pw, c * PATCH_SIZE * PATCH_SIZE)
        return SimpleNamespace(last_hidden_state=self.proj(patches))


class _TinyProjector(nn.Module):
    def __init__(self, vis_dim: int = VISION_DIM, llm_dim: int = LLM_DIM):
        super().__init__()
        self.norm = nn.LayerNorm(vis_dim)
        self.patch_merger = nn.Linear(vis_dim * MERGE_SIZE * MERGE_SIZE, vis_dim, bias=False)
        self.linear_1 = nn.Linear(vis_dim, llm_dim, bias=False)
        self.act = nn.GELU()
        self.linear_2 = nn.Linear(llm_dim, llm_dim, bias=False)

    def forward(self, hidden: torch.Tensor, image_sizes: torch.Tensor) -> torch.Tensor:
        normed = self.norm(hidden)
        chunks = []
        offset = 0
        for h_px, w_px in image_sizes.tolist():
            h_raw = int(h_px) // PATCH_SIZE
            w_raw = int(w_px) // PATCH_SIZE
            n_raw = h_raw * w_raw
            grid = normed[offset : offset + n_raw].reshape(h_raw // MERGE_SIZE, MERGE_SIZE, w_raw // MERGE_SIZE, MERGE_SIZE, -1)
            merged_in = grid.permute(0, 2, 1, 3, 4).reshape(-1, normed.shape[-1] * MERGE_SIZE * MERGE_SIZE)
            chunks.append(self.patch_merger(merged_in))
            offset += n_raw
        merged = torch.cat(chunks, dim=0)
        return self.linear_2(self.act(self.linear_1(merged)))


class _TinyCompositeBackbone(nn.Module):
    def __init__(self, use_checkpoint: bool = False):
        super().__init__()
        self.vision_tower = _TinyVisionTower()
        self.multi_modal_projector = _TinyProjector()
        self.language_model = _TinyLanguageModel(VOCAB_SIZE, LLM_DIM, num_layers=4, use_checkpoint=use_checkpoint)

    def get_image_features(self, pixel_values: torch.Tensor, image_sizes: torch.Tensor) -> torch.Tensor:
        vis = self.vision_tower(pixel_values=pixel_values, image_sizes=image_sizes, return_dict=True)
        return self.multi_modal_projector(vis.last_hidden_state, image_sizes=image_sizes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_sizes: torch.Tensor | None = None,
        use_cache: bool = False,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        embeds = self.language_model.embed_tokens(input_ids).clone()
        if pixel_values is not None and image_sizes is not None and pixel_values.numel() > 0:
            img_feats = self.get_image_features(pixel_values=pixel_values, image_sizes=image_sizes)
            mask = input_ids == IMAGE_TOKEN_ID
            embeds[mask] = img_feats.to(dtype=embeds.dtype)
        return self.language_model(embeds)


class _TinyMistral3(nn.Module):
    def __init__(self, use_checkpoint: bool = False):
        super().__init__()
        self.config = _TinyCompositeConfig()
        self.generation_config = GenerationConfig(pad_token_id=0, eos_token_id=2)
        self.model = _TinyCompositeBackbone(use_checkpoint=use_checkpoint)
        self.lm_head = nn.Linear(LLM_DIM, VOCAB_SIZE, bias=False)
        self.base_model = self.model

    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def add_model_tags(self, tags):
        return None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_sizes: torch.Tensor | None = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_sizes=image_sizes,
        )
        return CausalLMOutputWithPast(logits=self.lm_head(out.last_hidden_state))


class _DummyTokenizer(PreTrainedTokenizer):
    def __init__(self):
        self._vocab = {"<pad>": 0, "<unk>": 1, "</s>": 2}
        super().__init__(pad_token="<pad>", eos_token="</s>", unk_token="<unk>")

    @property
    def vocab_size(self) -> int:
        return VOCAB_SIZE

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def _tokenize(self, text: str) -> list[str]:
        return text.split()

    def _convert_token_to_id(self, token: str) -> int:
        return self._vocab.get(token, 1)

    def _convert_id_to_token(self, index: int) -> str:
        return {0: "<pad>", 1: "<unk>", 2: "</s>"}.get(index, f"tok_{index}")

    def save_vocabulary(self, save_directory: str, filename_prefix: str | None = None):
        return ()


def _build_offline_store(tmp_path: Path, *, include_b5_and_fg: bool = False) -> Path:
    store_dir = tmp_path / "spatial_store"
    store_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    klal_maps = torch.zeros(2, 4, 4, dtype=torch.float16)
    klal_maps[0, 1:3, 1:3] = 0.25
    klal_maps[1, 0:2, 2:4] = 0.25
    radio_feats = torch.randn(2, 4, 4, TEACHER_DIM, dtype=torch.float16)
    target_tensors: dict[str, torch.Tensor] = {"klal_maps": klal_maps, "radio_features": radio_feats}

    w_pre = torch.randn(TEACHER_DIM, VISION_DIM, dtype=torch.float32) * 0.1
    b_pre = torch.randn(TEACHER_DIM, dtype=torch.float32) * 0.05
    w_post = torch.randn(TEACHER_DIM, LLM_DIM, dtype=torch.float32) * 0.1
    b_post = torch.randn(TEACHER_DIM, dtype=torch.float32) * 0.05
    ridge_tensors: dict[str, torch.Tensor] = {
        "h_pre_weight": w_pre,
        "h_pre_bias": b_pre,
        "h_post_weight": w_post,
        "h_post_bias": b_post,
    }
    manifest: dict[str, object] = {
        "radio_dim": TEACHER_DIM,
        "radio_grid_hw": [4, 4],
        "klal_grid_hw": [4, 4],
        "klal_index": {"row_gnd": 0, "row_det": 1},
        "presence_labels": {"row_gnd": 1.0, "row_abs": 0.0},
        "radio_index": {"img_gnd": 0, "img_abs": 1},
    }
    if include_b5_and_fg:
        fg_masks = torch.zeros(2, 4, 4, dtype=torch.float16)
        fg_masks[0, 1:3, 1:3] = 1.0
        fg_masks[1, 0:2, 2:4] = 0.8
        concept_dim = 10
        concept_embeds = torch.randn(2, concept_dim, dtype=torch.float16)
        target_tensors["radio_fg_masks"] = fg_masks
        target_tensors["concept_embeds"] = concept_embeds
        for depth in (1, 2, 3):
            ridge_tensors[f"h_concept_l{depth}_weight"] = torch.randn(concept_dim, LLM_DIM, dtype=torch.float32) * 0.1
            ridge_tensors[f"h_concept_l{depth}_bias"] = torch.randn(concept_dim, dtype=torch.float32) * 0.05
        manifest["concept_dim"] = concept_dim
        manifest["concept_index"] = {"row_gnd": 0, "row_det": 1}

    save_safetensors(target_tensors, str(store_dir / "targets.safetensors"))
    save_safetensors(ridge_tensors, str(store_dir / "ridge_warmstart.safetensors"))
    (store_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return store_dir


def _make_batch(include_image: bool = True, task_types: tuple[str, str] = ("grounding", "ocr_doc")) -> dict:
    # 16x16 px -> 4x4 raw patches -> 2x2=4 merged [IMG] tokens per image row
    if include_image:
        input_ids = torch.tensor(
            [
                [1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 4, 5, 6, 2],
                [1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 4, 7, 8, 2],
            ],
            dtype=torch.long,
        )
        labels = torch.tensor(
            [
                [LABEL_IGNORE_INDEX] * 6 + [5, 6, 2],
                [LABEL_IGNORE_INDEX] * 6 + [7, 8, 2],
            ],
            dtype=torch.long,
        )
        pixel_values = torch.randn(2, 3, 16, 16)
        image_sizes = torch.tensor([[16, 16], [16, 16]], dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "labels": labels,
            "pixel_values": pixel_values,
            "image_sizes": image_sizes,
            "spatial_row_keys": ["row_gnd", "row_ocr"],
            "spatial_image_keys": ["img_gnd", "img_ocr"],
            "spatial_task_types": list(task_types),
        }
    input_ids = torch.tensor([[1, 3, 4, 5, 6, 2], [1, 3, 4, 7, 8, 2]], dtype=torch.long)
    labels = torch.tensor(
        [[LABEL_IGNORE_INDEX, LABEL_IGNORE_INDEX, LABEL_IGNORE_INDEX, 5, 6, 2], [LABEL_IGNORE_INDEX, LABEL_IGNORE_INDEX, LABEL_IGNORE_INDEX, 7, 8, 2]],
        dtype=torch.long,
    )
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "labels": labels,
        "spatial_row_keys": ["row_txt_0", "row_txt_1"],
        "spatial_image_keys": ["", ""],
        "spatial_task_types": ["self_replay_text", "self_replay_text"],
    }


def _make_trainer(
    tmp_path: Path,
    model: _TinyMistral3,
    ref_model: _TinyMistral3 | None = None,
    aux: VisionSpatialAuxModule | None = None,
    *,
    vision_lr_scale: float = 1.0,
    projector_lr_scale: float = 1.0,
    use_chunked: bool = False,
    parallelism_config: ParallelismConfig | None = None,
) -> DistributedSelfDistillationTrainer:
    dummy_ds = Dataset.from_dict({"input_ids": [[1, 2]]})
    args = SFTConfig(
        output_dir=str(tmp_path / "out"),
        per_device_train_batch_size=2,
        learning_rate=1e-4,
        max_steps=1,
        use_cpu=True,
        bf16=False,
        report_to="none",
        dataset_kwargs={"skip_prepare_dataset": True},
    )
    return DistributedSelfDistillationTrainer(
        model=model,
        args=args,
        train_dataset=dummy_ds,
        processing_class=_DummyTokenizer(),
        parallelism_config=parallelism_config or ParallelismConfig(),
        sdpg_beta_base=0.0,
        reference_kl_coef=0.05 if ref_model is not None else 0.0,
        reference_kl_loss="unnormalized_kl",
        reference_model=ref_model,
        confidence_weight_opd=False,
        opd_exclude_eos=True,
        use_chunked_distillation_loss=use_chunked,
        vision_spatial_aux=aux,
        vision_lr_scale=vision_lr_scale,
        projector_lr_scale=projector_lr_scale,
    )


def test_trainer_parity_when_vision_spatial_aux_is_none(tmp_path: Path):
    torch.manual_seed(0)
    m1 = _TinyMistral3()
    m2 = copy.deepcopy(m1)
    ref1 = copy.deepcopy(m1).eval()
    ref2 = copy.deepcopy(m1).eval()

    t_stock = _make_trainer(tmp_path / "a", m1, ref1, aux=None)
    t_explicit_none = _make_trainer(tmp_path / "b", m2, ref2, aux=None, vision_lr_scale=1.0, projector_lr_scale=1.0)
    batch = _make_batch(include_image=True)
    batch_plain = {k: v for k, v in batch.items() if not k.startswith("spatial_")}

    loss_a = t_stock.compute_loss(m1, copy.deepcopy(batch_plain))
    loss_b = t_explicit_none.compute_loss(m2, copy.deepcopy(batch_plain))
    assert torch.allclose(loss_a, loss_b, atol=0.0, rtol=0.0)


def test_all_four_aux_terms_backprop_through_checkpointed_vlm_and_export_stays_clean(tmp_path: Path):
    torch.manual_seed(1)
    store_dir = _build_offline_store(tmp_path)
    model = _TinyMistral3(use_checkpoint=True)
    ref_model = copy.deepcopy(model).eval()
    # Perturb projector slightly so vis_anchor_loss is strictly > 0 on ocr_doc row.
    with torch.no_grad():
        model.model.multi_modal_projector.linear_2.weight.add_(0.05)

    aux = VisionSpatialAuxModule(
        model,
        VisionSpatialAuxConfig(
            spatial_targets_dir=str(store_dir),
            klal_coef=0.2,
            klal_layers=(1, 2),
            klal_proj_dim=8,
            presence_aux_coef=0.1,
            vfm_pre_coef=0.25,
            vfm_post_coef=0.25,
            vis_anchor_coef=0.2,
            aux_lr_scale=5.0,
        ),
    )
    trainer = _make_trainer(tmp_path, model, ref_model, aux=aux, vision_lr_scale=0.25, projector_lr_scale=1.0)

    # Verify Ridge warm-start loaded non-zero weights and aux params stay outside model.state_dict().
    assert not any("vfm_" in k or "klal_" in k or "presence_head" in k for k in model.state_dict())
    assert aux.vfm_pre_head is not None and float(aux.vfm_pre_head.weight.detach().abs().sum()) > 0.0

    batch = _make_batch(include_image=True, task_types=("grounding", "ocr_doc"))
    loss = trainer.compute_loss(model, copy.deepcopy(batch))
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    loss.backward()

    # Gradients must reach vision tower, projector, checkpointed LLM layers, and every auxiliary head.
    assert model.model.vision_tower.proj.weight.grad is not None
    assert float(model.model.vision_tower.proj.weight.grad.abs().sum()) > 0.0
    assert model.model.multi_modal_projector.patch_merger.weight.grad is not None
    assert float(model.model.multi_modal_projector.patch_merger.weight.grad.abs().sum()) > 0.0
    assert model.model.language_model.layers[1].fc1.weight.grad is not None
    assert float(model.model.language_model.layers[1].fc1.weight.grad.abs().sum()) > 0.0
    for head_name, param in aux.named_parameters():
        assert param.grad is not None and float(param.grad.abs().sum()) > 0.0, f"Zero grad on {head_name}"

    # Verify per-component LR groups + auxiliary head group in optimizer.
    opt = trainer.create_optimizer()
    lrs = sorted({round(g["lr"], 8) for g in opt.param_groups})
    assert lrs == [2.5e-5, 1e-4, 5e-4], f"Expected [vision 0.25x, lm/proj 1x, aux 5x], got {lrs}"


def test_task_gating_and_text_only_microbatch_stay_finite(tmp_path: Path):
    torch.manual_seed(2)
    store_dir = _build_offline_store(tmp_path)
    model = _TinyMistral3()
    ref_model = copy.deepcopy(model).eval()
    aux = VisionSpatialAuxModule(
        model,
        VisionSpatialAuxConfig(
            spatial_targets_dir=str(store_dir),
            klal_coef=0.2,
            klal_layers=(1, 2),
            klal_proj_dim=8,
            presence_aux_coef=0.1,
            vfm_pre_coef=0.25,
            vfm_post_coef=0.25,
            vis_anchor_coef=0.2,
        ),
    )
    trainer = _make_trainer(tmp_path, model, ref_model, aux=aux)
    txt_batch = _make_batch(include_image=False)
    loss = trainer.compute_loss(model, copy.deepcopy(txt_batch))
    assert torch.isfinite(loss)
    loss.backward()
    # On text-only batch, every spatial metric key is still logged (0.0) so WorldMetrics stays rank-uniform.
    stored = trainer._stored_metrics["train"].flush()
    assert {"sft_loss", "reference_kl", "klal_loss", "pres_loss", "vfm_pre_loss", "vfm_post_loss", "vis_anchor_loss"} <= set(stored)
    assert float(stored["vfm_pre_loss"]) == 0.0
    assert float(stored["vis_anchor_loss"]) == 0.0


def test_config_and_parallelism_refusals(tmp_path: Path):
    with pytest.raises(ValueError, match="spatial_targets_dir"):
        SelfDistillScriptArguments(sdpg_beta_base=0.0, klal_coef=0.1)
    with pytest.raises(ValueError, match="reference_kl_coef"):
        SelfDistillScriptArguments(sdpg_beta_base=0.0, vis_anchor_coef=0.2, spatial_task_type_field="task_type")
    with pytest.raises(ValueError, match="spatial_task_type_field"):
        SelfDistillScriptArguments(sdpg_beta_base=0.0, stratify_eval_by_task_type=True)

    store_dir = _build_offline_store(tmp_path)
    model = _TinyMistral3()
    aux = VisionSpatialAuxModule(
        model, VisionSpatialAuxConfig(spatial_targets_dir=str(store_dir), presence_aux_coef=0.1)
    )
    tp_cfg = ParallelismConfig()
    object.__setattr__(tp_cfg, "tp_size", 2)
    with pytest.raises(ValueError, match="unsupported parallelism axes"):
        _make_trainer(tmp_path / "tp", model, aux=aux, parallelism_config=tp_cfg)


def test_stratified_eval_split_and_retention_canary_callback(tmp_path: Path):
    ds = Dataset.from_dict(
        {
            "id": [0, 1, 2, 3, 4],
            "task_type": ["grounding", "detection", "ocr_doc", "self_replay_vqa", "self_replay_text"],
        }
    )
    splits = build_stratified_eval_datasets(ds, "task_type")
    assert set(splits) == {"grounding_det_cnt", "ocr_doc", "self_replay"}
    assert len(splits["grounding_det_cnt"]) == 2
    assert len(splits["ocr_doc"]) == 1
    assert len(splits["self_replay"]) == 2

    torch.manual_seed(3)
    model = _TinyMistral3()
    pv = torch.randn(1, 3, 16, 16)
    sz = torch.tensor([[16, 16]], dtype=torch.long)
    with torch.no_grad():
        base_feat = model.model.get_image_features(pixel_values=pv, image_sizes=sz)
    anchor_path = tmp_path / "doc_canary.pt"
    torch.save({"pixel_values": [pv], "image_sizes": [sz], "base_post_proj": [base_feat]}, anchor_path)

    cb = RetentionCanaryCallback(anchor_path)
    state = SimpleNamespace(global_step=10, log_history=[{"step": 10, "eval_loss": 1.0}])
    logs: dict[str, float] = {"eval_loss": 1.0}
    cb.on_log(None, state, None, logs=logs, model=model)
    assert logs["eval_canary_doc_proj_cos"] == pytest.approx(1.0, abs=1e-5)
    assert logs["eval_canary_doc_proj_rel_l2"] == pytest.approx(0.0, abs=1e-5)
    assert state.log_history[-1]["eval_canary_doc_proj_cos"] == pytest.approx(1.0, abs=1e-5)
    assert state.log_history[-1]["eval_canary_doc_proj_rel_l2"] == pytest.approx(0.0, abs=1e-5)

    # Perturb projector weights and confirm canary detects representation drift at next step.
    with torch.no_grad():
        model.model.multi_modal_projector.linear_2.weight.add_(0.5)
    logs2: dict[str, float] = {"eval_loss": 1.0}
    state2 = SimpleNamespace(global_step=20, log_history=[{"step": 20, "eval_loss": 1.0}])
    cb.on_log(None, state2, None, logs=logs2, model=model)
    assert logs2["eval_canary_doc_proj_cos"] < 0.99
    assert logs2["eval_canary_doc_proj_rel_l2"] > 0.1
    assert state2.log_history[-1]["eval_canary_doc_proj_cos"] == logs2["eval_canary_doc_proj_cos"]


def test_apply_component_lr_scales_preserves_param_names():
    model = _TinyMistral3()
    named = list(model.named_parameters())
    opt = torch.optim.SGD(
        [{"params": [p for _, p in named], "param_names": [n for n, _ in named], "lr": 1e-3}]
    )
    apply_component_lr_scales(opt, model, vision_lr_scale=0.25, projector_lr_scale=2.0)
    by_lr = {round(g["lr"], 6): set(g["param_names"]) for g in opt.param_groups}
    assert set(by_lr) == {0.00025, 0.001, 0.002}
    assert all("vision_tower" in n for n in by_lr[0.00025])
    assert all("multi_modal_projector" in n for n in by_lr[0.002])
    assert all("vision_tower" not in n and "multi_modal_projector" not in n for n in by_lr[0.001])


def test_chunked_vs_full_logits_parity_with_vision_spatial_aux(tmp_path: Path):
    """Exercise the real HuggingFace Mistral3ForConditionalGeneration architecture end-to-end on both full-logits
    and chunked-distillation paths, confirming bit-accurate loss parity and clean idempotent optimizer creation."""
    torch.manual_seed(11)
    store_dir = _build_offline_store(tmp_path)
    cfg = VisionSpatialAuxConfig(
        spatial_targets_dir=str(store_dir),
        klal_coef=0.2,
        klal_layers=(0, 1),
        klal_proj_dim=8,
        presence_aux_coef=0.1,
        vfm_pre_coef=0.25,
        vfm_post_coef=0.25,
        vis_anchor_coef=0.2,
    )
    m3_cfg = Mistral3Config(
        vision_config=PixtralVisionConfig(
            hidden_size=VISION_DIM,
            intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            head_dim=VISION_DIM // 2,
            image_size=16,
            patch_size=PATCH_SIZE,
        ),
        text_config=MistralConfig(
            vocab_size=VOCAB_SIZE,
            hidden_size=LLM_DIM,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=LLM_DIM // 2,
        ),
        image_token_index=IMAGE_TOKEN_ID,
        spatial_merge_size=MERGE_SIZE,
    )
    m_full = Mistral3ForConditionalGeneration(m3_cfg)
    m_chunk = copy.deepcopy(m_full)
    ref_full = copy.deepcopy(m_full).eval()
    ref_chunk = copy.deepcopy(m_full).eval()
    with torch.no_grad():
        m_full.model.multi_modal_projector.linear_2.weight.add_(0.05)
        m_chunk.model.multi_modal_projector.linear_2.weight.add_(0.05)

    torch.manual_seed(99)
    aux_full = VisionSpatialAuxModule(m_full, cfg)
    torch.manual_seed(99)
    aux_chunk = VisionSpatialAuxModule(m_chunk, cfg)

    t_full = _make_trainer(tmp_path / "full", m_full, ref_full, aux=aux_full, use_chunked=False)
    t_chunk = _make_trainer(tmp_path / "chunk", m_chunk, ref_chunk, aux=aux_chunk, use_chunked=True)

    batch = _make_batch(include_image=True, task_types=("grounding", "ocr_doc"))
    loss_full = t_full.compute_loss(m_full, copy.deepcopy(batch))
    loss_chunk = t_chunk.compute_loss(m_chunk, copy.deepcopy(batch))
    assert torch.isfinite(loss_full) and torch.isfinite(loss_chunk)
    assert torch.allclose(loss_full, loss_chunk, atol=1e-5, rtol=1e-5)

    # Confirm backward flows into real Mistral3 vision tower, projector, and LLM on chunked path.
    loss_chunk.backward()
    assert m_chunk.model.vision_tower.patch_conv.weight.grad is not None
    assert float(m_chunk.model.vision_tower.patch_conv.weight.grad.abs().sum()) > 0.0
    assert m_chunk.model.multi_modal_projector.patch_merger.merging_layer.weight.grad is not None
    assert float(m_chunk.model.multi_modal_projector.patch_merger.merging_layer.weight.grad.abs().sum()) > 0.0

    # Calling create_optimizer twice must not double-scale LRs or duplicate auxiliary param groups.
    opt1 = t_chunk.create_optimizer()
    n_groups = len(opt1.param_groups)
    opt2 = t_chunk.create_optimizer()
    assert opt1 is opt2 and len(opt2.param_groups) == n_groups


def test_run_vlm_processor_enables_do_pad_for_pixtral_mixed_aspect_ratios():
    """Ministral-3 ships PixtralImageProcessor with do_pad=None; run_vlm_processor must pad mixed aspect ratios."""
    img_proc = PixtralImageProcessor(do_pad=None, patch_size=14, size={"longest_edge": 224})
    tok = _DummyTokenizer()
    tok.add_special_tokens({"additional_special_tokens": ["[IMG]", "[IMG_BREAK]", "[IMG_END]"]})
    proc = PixtralProcessor(image_processor=img_proc, tokenizer=tok, patch_size=14, spatial_merge_size=2)
    img_wide = Image.new("RGB", (224, 112), color=(10, 20, 30))
    img_tall = Image.new("RGB", (112, 224), color=(40, 50, 60))

    batch = run_vlm_processor(proc, ["[IMG] hi", "[IMG] yo"], [[img_wide], [img_tall]], padding=True)
    assert batch["pixel_values"].shape == (2, 3, 224, 224)
    assert batch["image_sizes"].tolist() == [[112, 224], [224, 112]]


def test_b5_concept_aux_and_fg_vfm_zero_parity_and_active_grads(tmp_path: Path):
    """When concept_aux_coef=0 and vfm_fg_weight_alpha=0, loss is bit-identical to stock B2; when enabled, gradients
    flow through hooked decoder depths and concept heads while keeping model.state_dict() completely clean."""
    store_dir = _build_offline_store(tmp_path, include_b5_and_fg=True)
    torch.manual_seed(17)
    m_base = _TinyMistral3(use_checkpoint=True)
    m_zero = copy.deepcopy(m_base)
    m_b5 = copy.deepcopy(m_base)
    ref = copy.deepcopy(m_base).eval()

    base_cfg = VisionSpatialAuxConfig(
        spatial_targets_dir=str(store_dir),
        klal_coef=0.1,
        klal_layers=(1, 2),
        klal_proj_dim=8,
        presence_aux_coef=0.1,
        vfm_pre_coef=0.1,
        vfm_post_coef=0.1,
    )
    zero_cfg = VisionSpatialAuxConfig(
        spatial_targets_dir=str(store_dir),
        klal_coef=0.1,
        klal_layers=(1, 2),
        klal_proj_dim=8,
        presence_aux_coef=0.1,
        vfm_pre_coef=0.1,
        vfm_post_coef=0.1,
        vfm_fg_weight_alpha=0.0,
        concept_aux_coef=0.0,
    )
    torch.manual_seed(21)
    aux_base = VisionSpatialAuxModule(m_base, base_cfg)
    torch.manual_seed(21)
    aux_zero = VisionSpatialAuxModule(m_zero, zero_cfg)

    batch = _make_batch(include_image=True, task_types=("grounding", "ocr_doc"))
    loss_base = _make_trainer(tmp_path / "base", m_base, ref, aux=aux_base).compute_loss(m_base, copy.deepcopy(batch))
    loss_zero = _make_trainer(tmp_path / "zero", m_zero, ref, aux=aux_zero).compute_loss(m_zero, copy.deepcopy(batch))
    assert torch.allclose(loss_base, loss_zero, atol=0.0, rtol=0.0)

    # Enable B5 concept alignment at 1-based depths (1, 3) -> decoder layers[0] & layers[2] + fg-weighted VFM.
    b5_cfg = VisionSpatialAuxConfig(
        spatial_targets_dir=str(store_dir),
        klal_coef=0.1,
        klal_layers=(1, 2),
        klal_proj_dim=8,
        presence_aux_coef=0.1,
        vfm_pre_coef=0.1,
        vfm_post_coef=0.1,
        vfm_fg_weight_alpha=2.0,
        concept_aux_coef=0.15,
        concept_aux_layers=(1, 3),
    )
    torch.manual_seed(21)
    aux_b5 = VisionSpatialAuxModule(m_b5, b5_cfg)
    assert aux_b5.concept_layers == (1, 3)
    assert not any("concept_heads" in k for k in m_b5.state_dict())
    assert float(aux_b5.concept_heads["1"].weight.detach().abs().sum()) > 0.0
    assert float(aux_b5.concept_heads["3"].weight.detach().abs().sum()) > 0.0

    t_b5 = _make_trainer(tmp_path / "b5", m_b5, ref, aux=aux_b5)
    loss_b5 = t_b5.compute_loss(m_b5, copy.deepcopy(batch))
    assert torch.isfinite(loss_b5)
    assert not torch.allclose(loss_b5, loss_base)
    loss_b5.backward()

    # Depth 1 -> layers[0], depth 3 -> layers[2] must receive non-zero gradients, along with both concept heads.
    assert m_b5.model.language_model.layers[0].fc1.weight.grad is not None
    assert float(m_b5.model.language_model.layers[0].fc1.weight.grad.abs().sum()) > 0.0
    assert m_b5.model.language_model.layers[2].fc1.weight.grad is not None
    assert float(m_b5.model.language_model.layers[2].fc1.weight.grad.abs().sum()) > 0.0
    for head_name, param in aux_b5.concept_heads.named_parameters():
        assert param.grad is not None and float(param.grad.abs().sum()) > 0.0, f"Zero grad on concept head {head_name}"

    stored = t_b5._stored_metrics["train"].flush()
    assert "concept_loss" in stored and float(stored["concept_loss"]) > 0.0

    # Isolate vfm_fg_weight_alpha > 0 alone (concept_aux_coef=0): must differ from uniform alpha=0 on non-uniform mask.
    m_fg = copy.deepcopy(m_base)
    fg_cfg = VisionSpatialAuxConfig(
        spatial_targets_dir=str(store_dir),
        klal_coef=0.1,
        klal_layers=(1, 2),
        klal_proj_dim=8,
        presence_aux_coef=0.1,
        vfm_pre_coef=0.1,
        vfm_post_coef=0.1,
        vfm_fg_weight_alpha=2.0,
        concept_aux_coef=0.0,
    )
    torch.manual_seed(21)
    aux_fg = VisionSpatialAuxModule(m_fg, fg_cfg)
    loss_fg = _make_trainer(tmp_path / "fg", m_fg, ref, aux=aux_fg).compute_loss(m_fg, copy.deepcopy(batch))
    assert torch.isfinite(loss_fg)
    assert not torch.allclose(loss_fg, loss_base)

    # Text-only micro-batch stays finite and logs concept_loss == 0.0 for rank-uniform WorldMetrics.
    m_b5.zero_grad()
    txt_loss = t_b5.compute_loss(m_b5, _make_batch(include_image=False))
    assert torch.isfinite(txt_loss)
    txt_loss.backward()
    txt_stored = t_b5._stored_metrics["train"].flush()
    assert "concept_loss" in txt_stored and float(txt_stored["concept_loss"]) == 0.0


def test_b5_and_fg_weight_config_refusals(tmp_path: Path):
    assert parse_concept_aux_layers("24, 12, 12") == (12, 24)
    with pytest.raises(ValueError, match="1-based"):
        parse_concept_aux_layers("0,12")
    with pytest.raises(ValueError, match="non-integer"):
        parse_concept_aux_layers("12,foo")
    with pytest.raises(ValueError, match="concept_aux_layers"):
        SelfDistillScriptArguments(sdpg_beta_base=0.0, concept_aux_layers="8,16")
    with pytest.raises(ValueError, match="vfm_fg_weight_alpha"):
        SelfDistillScriptArguments(sdpg_beta_base=0.0, vfm_fg_weight_alpha=2.0)
    with pytest.raises(ValueError, match="spatial_targets_dir"):
        SelfDistillScriptArguments(sdpg_beta_base=0.0, concept_aux_coef=0.15)

    # Store without concept_embeds must fail loud when concept_aux_coef > 0.
    plain_store = _build_offline_store(tmp_path / "plain", include_b5_and_fg=False)
    with pytest.raises(ValueError, match="concept_embeds"):
        VisionSpatialAuxModule(
            _TinyMistral3(),
            VisionSpatialAuxConfig(
                spatial_targets_dir=str(plain_store), concept_aux_coef=0.15, concept_aux_layers=(1, 2)
            ),
        )

    # Out-of-range 1-based layer depth must fail loud.
    b5_store = _build_offline_store(tmp_path / "b5", include_b5_and_fg=True)
    with pytest.raises(ValueError, match="out of 1-based range"):
        VisionSpatialAuxModule(
            _TinyMistral3(),
            VisionSpatialAuxConfig(
                spatial_targets_dir=str(b5_store), concept_aux_coef=0.15, concept_aux_layers=(1, 99)
            ),
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
