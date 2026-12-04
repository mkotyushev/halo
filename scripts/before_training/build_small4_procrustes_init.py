#!/usr/bin/env python3
"""Materialize a 100% stock Ministral-3-8B checkpoint initialized with Mistral-Small-4-119B Pixtral ViT +
PatchMerger and uncentered orthogonal Procrustes folded into bias-free ``multi_modal_projector.linear_1``."""

from __future__ import annotations

import argparse
import gc
import io
import json
import logging
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_dataset
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoProcessor, Mistral3ForConditionalGeneration

from halo.log import configure_cli_logging
from halo.model_loading.dtype import DTYPE_BY_NAME
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import auto_load_model
from scripts.cli_arguments import add_dtype_arg, add_hub_source_args, add_trust_remote_code_arg

logger = logging.getLogger(__name__)

EXPECTED_MINISTRAL3_KEYS = 531


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for building the Arm B3 Small-4 Procrustes stock init checkpoint."""
    parser = argparse.ArgumentParser(
        description="Build stock 531-key Ministral-3-8B checkpoint with Small-4-119B ViT+PatchMerger + "
        "uncentered orthogonal Procrustes folded into bias-free multi_modal_projector.linear_1."
    )
    add_hub_source_args(
        parser,
        source="Base Ministral-3-8B checkpoint ID or path",
        default="mistralai/Ministral-3-8B-Instruct-2512-BF16",
    )
    add_dtype_arg(parser, help="Model compute/storage dtype (default: %(default)s).")
    add_trust_remote_code_arg(parser, default=False)
    parser.add_argument(
        "--donor_safetensors",
        type=str,
        required=True,
        help="Path to mistral_small4_119b_vision_bf16.safetensors (222 keys).",
    )
    parser.add_argument(
        "--train_parquet",
        type=str,
        required=True,
        help="Path to kill_test_5k/train.parquet for deterministic 500-image Procrustes fitting.",
    )
    parser.add_argument(
        "--test_parquet",
        type=str,
        required=True,
        help="Path to kill_test_5k/test.parquet for 10-item post-export sanity forward check.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory outside the repository tree for the materialized stock HF checkpoint.",
    )
    parser.add_argument("--num_align_images", type=int, default=500, help="Deterministic alignment image count.")
    parser.add_argument("--align_resolution", type=int, default=448, help="Square side for Procrustes fitting.")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for post-merger extraction.")
    parser.add_argument("--sanity_items", type=int, default=10, help="Held-out test items for post-reload check.")
    return parser.parse_args(argv)


def _decode_pil(raw: Any) -> Image.Image:
    if isinstance(raw, Image.Image):
        return raw.convert("RGB")
    if isinstance(raw, dict):
        if raw.get("bytes"):
            return Image.open(io.BytesIO(raw["bytes"])).convert("RGB")
        if raw.get("path"):
            return Image.open(raw["path"]).convert("RGB")
    raise TypeError(f"Unsupported image payload type: {type(raw).__name__}")


def _load_alignment_images(parquet_path: str, num_images: int) -> tuple[list[Image.Image], dict[str, int]]:
    ds = load_dataset("parquet", data_files=parquet_path, split="train")
    imgs: list[Image.Image] = []
    seen_buckets: dict[str, int] = {}
    cap = max(80, num_images // 4)
    for row in ds:
        raw_imgs = row.get("images") or []
        if not raw_imgs:
            continue
        tt = str(row.get("task_type") or "other")
        if seen_buckets.get(tt, 0) >= cap:
            continue
        seen_buckets[tt] = seen_buckets.get(tt, 0) + 1
        imgs.append(_decode_pil(raw_imgs[0]))
        if len(imgs) >= num_images:
            break
    return imgs, seen_buckets


@torch.inference_mode()
def _collect_post_merger(
    vision_tower: torch.nn.Module,
    projector: torch.nn.Module,
    img_proc: Any,
    imgs: list[Image.Image],
    *,
    resolution: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    outs: list[torch.Tensor] = []
    for start in range(0, len(imgs), batch_size):
        batch = [im.resize((resolution, resolution), Image.Resampling.BICUBIC) for im in imgs[start : start + batch_size]]
        proc = img_proc(images=batch, do_resize=False, return_tensors="pt")
        pv = proc["pixel_values"].to(device=device, dtype=dtype)
        sizes = proc["image_sizes"].to(device=device)
        hs = vision_tower(pixel_values=pv, image_sizes=sizes, return_dict=True).last_hidden_state
        h_flat = hs.squeeze(0) if hs.ndim == 3 and hs.shape[0] == 1 else hs.reshape(-1, hs.shape[-1])
        normed = projector.norm(h_flat)
        merged = projector.patch_merger(normed, image_sizes=sizes)
        outs.append(merged.reshape(len(batch), -1, merged.shape[-1]).cpu().float())
    return torch.cat(outs, dim=0)


@torch.inference_mode()
def _fit_uncentered_procrustes(
    x_all: torch.Tensor, y_all: torch.Tensor, *, device: torch.device
) -> tuple[torch.Tensor, dict[str, float]]:
    n_val = max(20, int(round(0.2 * len(x_all))))
    n_tr = len(x_all) - n_val
    x_tr = x_all[:n_tr].reshape(-1, x_all.shape[-1]).to(device=device, dtype=torch.float64)
    y_tr = y_all[:n_tr].reshape(-1, y_all.shape[-1]).to(device=device, dtype=torch.float64)
    x_va = x_all[n_tr:].reshape(-1, x_all.shape[-1]).to(device=device, dtype=torch.float64)
    y_va = y_all[n_tr:].reshape(-1, y_all.shape[-1]).to(device=device, dtype=torch.float64)

    xty = x_tr.T @ y_tr
    u, _, vt_svd = torch.linalg.svd(xty, full_matrices=False)
    q_orth = u @ vt_svd
    x_tr_rot = x_tr @ q_orth
    s_opt = float((q_orth * xty).sum().item() / max(float((x_tr_rot * x_tr_rot).sum().item()), 1e-12))

    pred = (x_va @ q_orth) * s_opt
    y_va_mean = y_va.mean(dim=0, keepdim=True)
    ss_tot = float(((y_va - y_va_mean) ** 2).sum().item())
    val_r2 = 1.0 - float(((y_va - pred) ** 2).sum().item()) / max(ss_tot, 1e-12)
    val_cos = float(F.cosine_similarity(pred, y_va, dim=-1).mean().item())
    eye = torch.eye(q_orth.shape[1], device=device, dtype=torch.float64)
    orth_err = float((q_orth.T @ q_orth - eye).abs().max().item())

    fold_weight = (q_orth.T * s_opt).detach().cpu().to(torch.float32)
    stats = {
        "scale": round(s_opt, 6),
        "val_r2": round(val_r2, 6),
        "val_cosine": round(val_cos, 6),
        "orth_err": round(orth_err, 8),
        "train_images": int(n_tr),
        "val_images": int(n_val),
    }
    return fold_weight, stats


@torch.inference_mode()
def _verify_exported_checkpoint(
    ckpt_dir: Path, test_parquet: str, *, sanity_items: int, device: torch.device, dtype: torch.dtype
) -> dict[str, Any]:
    shards = sorted(ckpt_dir.glob("*.safetensors"))
    if not shards:
        raise RuntimeError(f"No safetensors shards found in {ckpt_dir}")
    all_keys: list[str] = []
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as fh:
            for key in list(fh.keys()):
                all_keys.append(key)
                tensor = fh.get_tensor(key)
                if not torch.isfinite(tensor).all():
                    raise RuntimeError(f"Non-finite weights detected in exported key {key!r}")

    if len(all_keys) != EXPECTED_MINISTRAL3_KEYS:
        raise RuntimeError(f"Expected exactly {EXPECTED_MINISTRAL3_KEYS} stock keys, found {len(all_keys)}.")

    model, load_info = Mistral3ForConditionalGeneration.from_pretrained(
        str(ckpt_dir),
        dtype=dtype,
        device_map=None,
        trust_remote_code=False,
        output_loading_info=True,
    )
    if load_info.get("missing_keys") or load_info.get("unexpected_keys") or load_info.get("mismatched_keys"):
        raise RuntimeError(f"Stock reload reported key discrepancies: {load_info}")
    finalize_loaded_model(model)
    model = model.to(device=device, dtype=dtype).eval()
    processor = AutoProcessor.from_pretrained(str(ckpt_dir), trust_remote_code=False)
    tokenizer = getattr(processor, "tokenizer", processor)

    ds_test = load_dataset("parquet", data_files=test_parquet, split="train")
    checked = 0
    sample_outputs: list[dict[str, Any]] = []
    for row in ds_test:
        raw_imgs = row.get("images") or []
        if not raw_imgs:
            continue
        img = _decode_pil(raw_imgs[0])
        msgs = row["messages"]
        prompt_msgs = [m for m in msgs if m.get("role") != "assistant"]
        rendered = str(processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True))
        inputs = processor(text=[rendered], images=[[img]], return_tensors="pt", add_special_tokens=False)
        inputs = {
            k: (v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device))
            if isinstance(v, torch.Tensor)
            else v
            for k, v in inputs.items()
        }
        logits = model(**inputs, use_cache=False).logits
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"Non-finite forward logits on test item {checked}!")
        in_len = inputs["input_ids"].shape[1]
        gen_ids = model.generate(**inputs, max_new_tokens=24, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        text = tokenizer.decode(gen_ids[0, in_len:], skip_special_tokens=True).strip()
        sample_outputs.append({"task_type": str(row.get("task_type") or ""), "gen_preview": text[:120]})
        checked += 1
        if checked >= sanity_items:
            break

    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "num_keys": len(all_keys),
        "num_shards": len(shards),
        "missing_keys": len(load_info.get("missing_keys") or []),
        "unexpected_keys": len(load_info.get("unexpected_keys") or []),
        "mismatched_keys": len(load_info.get("mismatched_keys") or []),
        "finite_weights": True,
        "sanity_items_checked": checked,
        "sanity_outputs": sample_outputs,
    }


def main(argv: list[str] | None = None) -> None:
    """Build, save, and verify the Arm B3 stock Ministral-3-8B Small-4 Procrustes init checkpoint."""
    configure_cli_logging()
    args = parse_args(argv)
    t0 = time.perf_counter()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = DTYPE_BY_NAME[args.dtype]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    donor_sd = load_file(args.donor_safetensors)
    logger.info("Loaded Small-4 donor vision weights (%d keys) from %s", len(donor_sd), args.donor_safetensors)

    imgs, seen_buckets = _load_alignment_images(args.train_parquet, args.num_align_images)
    logger.info("Loaded %d alignment images across buckets %s", len(imgs), seen_buckets)

    model = auto_load_model(
        args.model_id,
        revision=args.revision,
        dtype=dtype,
        device_map="cpu",
        trust_remote_code=args.trust_remote_code,
    )
    finalize_loaded_model(model)
    processor = AutoProcessor.from_pretrained(
        args.model_id, revision=args.revision, trust_remote_code=args.trust_remote_code
    )

    backbone = getattr(model, "model", model)
    vt = backbone.vision_tower.to(device=device, dtype=dtype).eval()
    proj = backbone.multi_modal_projector.to(device=device, dtype=dtype).eval()

    # 1. Collect base Ministral-3 post_merger features.
    y_all = _collect_post_merger(
        vt, proj, processor.image_processor, imgs, resolution=args.align_resolution, batch_size=args.batch_size, device=device, dtype=dtype
    )

    # 2. Swap in Small-4-119B vision_tower + norm + patch_merger (exact 220 keys) and collect donor post_merger.
    vt_donor = {k[len("vision_tower.") :]: v.to(dtype=dtype) for k, v in donor_sd.items() if k.startswith("vision_tower.")}
    vt.load_state_dict(vt_donor, strict=True)
    proj.norm.weight.data.copy_(donor_sd["multi_modal_projector.norm.weight"].to(device=device, dtype=dtype))
    proj.patch_merger.merging_layer.weight.data.copy_(
        donor_sd["multi_modal_projector.patch_merger.merging_layer.weight"].to(device=device, dtype=dtype)
    )
    x_all = _collect_post_merger(
        vt, proj, processor.image_processor, imgs, resolution=args.align_resolution, batch_size=args.batch_size, device=device, dtype=dtype
    )

    # 3. Fit uncentered orthogonal Procrustes (bias-free) and fold W1' = W1 @ M into linear_1.weight.
    fold_weight, proc_stats = _fit_uncentered_procrustes(x_all, y_all, device=device)
    logger.info("Uncentered Procrustes fit: %s", json.dumps(proc_stats))

    base_w1 = proj.linear_1.weight.detach().cpu().float()
    folded_w1 = (base_w1 @ fold_weight.float()).to(dtype=dtype)
    assert proj.linear_1.bias is None and proj.linear_2.bias is None, "Stock Ministral-3 projector must remain bias-free."
    proj.linear_1.weight.data.copy_(folded_w1.to(device=device))

    # Move vision modules back to CPU and save full 531-key stock checkpoint.
    backbone.vision_tower = vt.to("cpu")
    backbone.multi_modal_projector = proj.to("cpu")
    del x_all, y_all, donor_sd, vt_donor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model.save_pretrained(str(out_dir), safe_serialization=True)
    processor.save_pretrained(str(out_dir))
    for path in out_dir.iterdir():
        if path.is_file():
            path.chmod(0o644)

    del model, processor
    gc.collect()

    verify = _verify_exported_checkpoint(
        out_dir, args.test_parquet, sanity_items=args.sanity_items, device=device, dtype=dtype
    )
    audit = {
        "base_model_id": args.model_id,
        "donor_safetensors": args.donor_safetensors,
        "output_dir": str(out_dir),
        "alignment_buckets": seen_buckets,
        "procrustes_uncentered": proc_stats,
        "verification": verify,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    audit_path = out_dir / "build_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    audit_path.chmod(0o644)
    logger.info("Built and verified Arm B3 init checkpoint in %.1fs -> %s", audit["elapsed_seconds"], out_dir)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
