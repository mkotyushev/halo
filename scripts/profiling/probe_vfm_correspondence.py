"""60-second closed-form Ridge correspondence probe from a VLM vision tower to native vision specialists."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_dataset
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoProcessor,
    DINOv3ViTImageProcessor,
    DINOv3ViTModel,
    RadioModel,
    Sam3ImageProcessor,
    Sam3Model,
)

from halo.log import configure_cli_logging
from halo.model_loading.dtype import DTYPE_BY_NAME
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import auto_load_model
from scripts.cli_arguments import add_dtype_arg, add_hub_source_args, add_trust_remote_code_arg

logger = logging.getLogger(__name__)

DEFAULT_PROBE_RESOLUTION = 448
DEFAULT_RIDGE_ALPHAS: tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0)

TEACHER_REPOS: dict[str, str] = {
    "c_radio_v4_h": "nvidia/C-RADIOv4-H",
    "dinov3_l": "facebook/dinov3-vitl16-pretrain-lvd1689m",
    "sam3": "facebook/sam3",
}


@dataclass
class RidgeStats:
    """Validation metrics for one directional closed-form Ridge fit."""

    best_alpha: float
    val_r2: float
    val_cosine: float
    train_r2: float
    num_train_tokens: int
    num_val_tokens: int


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the VLM-to-specialist Ridge correspondence probe."""
    parser = argparse.ArgumentParser(
        description="Measure patch-level linear predictability (R^2 and cosine similarity) between a VLM's "
        "vision tower and frozen native vision specialists across natural and document domains."
    )
    add_hub_source_args(
        parser,
        source="Student VLM checkpoint to probe",
        default="mistralai/Ministral-3-8B-Instruct-2512-BF16",
    )
    add_dtype_arg(parser, help="Compute dtype for feature extraction (default: %(default)s).")
    add_trust_remote_code_arg(parser, default=False)
    parser.add_argument(
        "--teachers",
        type=str,
        default="c_radio_v4_h,dinov3_l,sam3",
        help="Comma-separated specialist teachers from {c_radio_v4_h,dinov3_l,sam3} (default: %(default)s).",
    )
    parser.add_argument(
        "--num_natural",
        type=int,
        default=200,
        help="Number of non-COCO natural images streamed from OpenImages V7 (default: %(default)s).",
    )
    parser.add_argument(
        "--num_docs",
        type=int,
        default=200,
        help="Number of document/OCR images streamed from Docmatix (default: %(default)s).",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=DEFAULT_PROBE_RESOLUTION,
        help="Square probe image resolution divisible by lcm(28, 16) = 112 (default: %(default)s).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Batch size for vision encoder forward passes (default: %(default)s).",
    )
    parser.add_argument(
        "--val_fraction",
        type=float,
        default=0.2,
        help="Image-level validation split fraction (default: %(default)s).",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Output JSON file path outside the repository tree for probe results.",
    )
    return parser.parse_args(argv)


def _resize_square(img: Image.Image, resolution: int) -> Image.Image:
    return img.convert("RGB").resize((resolution, resolution), Image.Resampling.BICUBIC)


def _stream_probe_images(num_natural: int, num_docs: int, resolution: int) -> dict[str, list[Image.Image]]:
    """Stream non-COCO natural images and document images without downloading full archives."""
    domains: dict[str, list[Image.Image]] = {}
    if num_natural > 0:
        logger.info("Streaming %d natural images from vikhyatk/openimages-bbox (train)...", num_natural)
        ds_nat = load_dataset("vikhyatk/openimages-bbox", split="train", streaming=True)
        nat_imgs: list[Image.Image] = []
        for row in ds_nat:
            if len(nat_imgs) >= num_natural:
                break
            img = row.get("image")
            if img is not None:
                nat_imgs.append(_resize_square(img, resolution))
        domains["natural"] = nat_imgs

    if num_docs > 0:
        logger.info("Streaming %d document images from HuggingFaceM4/Docmatix (images/train)...", num_docs)
        ds_doc = load_dataset("HuggingFaceM4/Docmatix", "images", split="train", streaming=True)
        doc_imgs: list[Image.Image] = []
        for row in ds_doc:
            if len(doc_imgs) >= num_docs:
                break
            imgs = row.get("images") or []
            if imgs and imgs[0] is not None:
                doc_imgs.append(_resize_square(imgs[0], resolution))
        domains["documents"] = doc_imgs
    return domains


def _resample_grid(grid_bhwd: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    """Bilinearly resample ``[B, H, W, D]`` spatial feature maps to ``target_hw``."""
    if (grid_bhwd.shape[1], grid_bhwd.shape[2]) == target_hw:
        return grid_bhwd
    bchw = grid_bhwd.permute(0, 3, 1, 2).contiguous()
    resized = F.interpolate(bchw, size=target_hw, mode="bilinear", align_corners=False)
    return resized.permute(0, 2, 3, 1).contiguous()


def load_student_vision_modules(
    model_id: str,
    *,
    revision: str | None,
    dtype: torch.dtype,
    trust_remote_code: bool,
    device: torch.device,
) -> tuple[torch.nn.Module, torch.nn.Module, Any]:
    """Load the student VLM through Halo's verified loader, then keep only vision tower and projector on GPU."""
    model = auto_load_model(
        model_id,
        revision=revision,
        dtype=dtype,
        device_map="cpu",
        trust_remote_code=trust_remote_code,
    )
    finalize_loaded_model(model)
    backbone = getattr(model, "model", model)
    vision_tower = backbone.vision_tower.to(device=device, dtype=dtype).eval()
    projector = backbone.multi_modal_projector.to(device=device, dtype=dtype).eval()
    del model, backbone
    gc.collect()
    processor = AutoProcessor.from_pretrained(model_id, revision=revision, trust_remote_code=trust_remote_code)
    return vision_tower, projector, processor


def _extract_pixtral_features(
    vision_tower: torch.nn.Module,
    projector: torch.nn.Module,
    processor: Any,
    images: list[Image.Image],
    *,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract Pixtral pre-merge ``[N, H, W, D_v]`` and post-projector ``[N, H/2, W/2, D_lm]`` maps."""
    image_processor = processor.image_processor
    patch_size = int(getattr(vision_tower.config, "patch_size", 14))
    pre_chunks: list[torch.Tensor] = []
    post_chunks: list[torch.Tensor] = []

    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            proc = image_processor(images=batch, return_tensors="pt")
            pixel_values = proc["pixel_values"].to(device=device, dtype=dtype)
            image_sizes = proc["image_sizes"].to(device=device)
            vis_out = vision_tower(pixel_values=pixel_values, image_sizes=image_sizes, return_dict=True)
            hidden = vis_out.last_hidden_state  # [1, sum(h_i*w_i), D_v]
            hidden_flat = hidden.squeeze(0) if hidden.ndim == 3 and hidden.shape[0] == 1 else hidden.reshape(-1, hidden.shape[-1])
            proj_out = projector(hidden_flat, image_sizes=image_sizes)

            h_tok = int(image_sizes[0, 0].item()) // patch_size
            w_tok = int(image_sizes[0, 1].item()) // patch_size
            pre_grid = hidden_flat.reshape(len(batch), h_tok, w_tok, -1).to(device="cpu", dtype=torch.float32)
            post_grid = proj_out.reshape(len(batch), h_tok // 2, w_tok // 2, -1).to(
                device="cpu", dtype=torch.float32
            )
            pre_chunks.append(pre_grid)
            post_chunks.append(post_grid)

    return torch.cat(pre_chunks, dim=0), torch.cat(post_chunks, dim=0)


def _extract_teacher_features(
    teacher_name: str,
    images: list[Image.Image],
    *,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Load one frozen native vision specialist, extract ``[N, H_t, W_t, D_t]`` on CPU, and release VRAM."""
    repo_id = TEACHER_REPOS[teacher_name]
    logger.info("Extracting features from %s (%s)...", teacher_name, repo_id)
    chunks: list[torch.Tensor] = []

    if teacher_name == "c_radio_v4_h":
        model = RadioModel.from_pretrained(repo_id, trust_remote_code=False, dtype=dtype).to(device).eval()
        # C-RADIOv4 preprocessor sets do_normalize=false, do_rescale=true (internal InputConditioner normalizes).
        img_proc = AutoImageProcessor.from_pretrained(repo_id, trust_remote_code=False)
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                batch = images[start : start + batch_size]
                pv = img_proc(images=batch, return_tensors="pt")["pixel_values"].to(device=device, dtype=dtype)
                out = model(pixel_values=pv)
                feats = out.features  # [B, H*W, 1280]
                side = int(math.isqrt(feats.shape[1]))
                chunks.append(feats.reshape(len(batch), side, side, -1).to(device="cpu", dtype=torch.float32))
        del model

    elif teacher_name == "dinov3_l":
        model = DINOv3ViTModel.from_pretrained(repo_id, trust_remote_code=False, dtype=dtype).to(device).eval()
        img_proc = DINOv3ViTImageProcessor.from_pretrained(repo_id, trust_remote_code=False)
        n_prefix = 1 + int(getattr(model.config, "num_register_tokens", 0))
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                batch = images[start : start + batch_size]
                pv = img_proc(images=batch, do_resize=False, do_center_crop=False, return_tensors="pt")[
                    "pixel_values"
                ].to(device=device, dtype=dtype)
                out = model(pixel_values=pv)
                patches = out.last_hidden_state[:, n_prefix:, :]
                side = int(math.isqrt(patches.shape[1]))
                chunks.append(patches.reshape(len(batch), side, side, -1).to(device="cpu", dtype=torch.float32))
        del model

    elif teacher_name == "sam3":
        full_sam = Sam3Model.from_pretrained(repo_id, trust_remote_code=False, dtype=dtype)
        vision_enc = full_sam.vision_encoder.to(device=device, dtype=dtype).eval()
        del full_sam
        img_proc = Sam3ImageProcessor.from_pretrained(repo_id, trust_remote_code=False)
        sam_bs = max(1, min(batch_size, 4))
        with torch.inference_mode():
            for start in range(0, len(images), sam_bs):
                batch = images[start : start + sam_bs]
                pv = img_proc(images=batch, return_tensors="pt")["pixel_values"].to(device=device, dtype=dtype)
                out = vision_enc(pixel_values=pv, return_dict=True)
                # Prefer the backbone spatial feature map (1024-d) or deepest FPN map if exposed as [B, C, H, W].
                feat_map = getattr(out, "last_hidden_state", None)
                if feat_map is None and getattr(out, "fpn_hidden_states", None):
                    feat_map = out.fpn_hidden_states[-1]
                if feat_map is None:
                    raise RuntimeError("SAM 3 vision_encoder returned neither last_hidden_state nor fpn_hidden_states.")
                if feat_map.ndim == 4:
                    # Handle either [B, C, H, W] or [B, H, W, C] based on spatial symmetry.
                    if feat_map.shape[2] == feat_map.shape[3] and feat_map.shape[1] != feat_map.shape[2]:
                        feat_map = feat_map.permute(0, 2, 3, 1).contiguous()
                elif feat_map.ndim == 3:
                    side = int(math.isqrt(feat_map.shape[1]))
                    feat_map = feat_map.reshape(len(batch), side, side, -1)
                # Downsample SAM 3's dense 72x72 grid to 28x28 so memory stays compact and aligned with C-RADIOv4.
                feat_map = _resample_grid(feat_map.to(dtype=torch.float32), (28, 28)).to(device="cpu")
                chunks.append(feat_map)
        del vision_enc

    else:
        raise ValueError(f"Unknown teacher {teacher_name!r}. Choose from {sorted(TEACHER_REPOS)}.")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return torch.cat(chunks, dim=0)


def fit_closed_form_ridge(
    x_grid: torch.Tensor,
    y_grid: torch.Tensor,
    *,
    val_fraction: float,
    alphas: tuple[float, ...] = DEFAULT_RIDGE_ALPHAS,
    device: torch.device,
) -> RidgeStats:
    """Fit exact centered closed-form Ridge regression via image-level train/val split."""
    n_imgs = x_grid.shape[0]
    n_val = max(1, int(round(n_imgs * val_fraction)))
    n_train = n_imgs - n_val
    if n_train < 2:
        raise ValueError(f"Need at least 2 training images after val split, got {n_train} from {n_imgs}.")

    target_hw = (y_grid.shape[1], y_grid.shape[2])
    x_aligned = _resample_grid(x_grid, target_hw)

    x_tr = x_aligned[:n_train].reshape(-1, x_aligned.shape[-1]).to(device=device, dtype=torch.float64)
    y_tr = y_grid[:n_train].reshape(-1, y_grid.shape[-1]).to(device=device, dtype=torch.float64)
    x_va = x_aligned[n_train:].reshape(-1, x_aligned.shape[-1]).to(device=device, dtype=torch.float64)
    y_va = y_grid[n_train:].reshape(-1, y_grid.shape[-1]).to(device=device, dtype=torch.float64)

    x_mean = x_tr.mean(dim=0, keepdim=True)
    y_mean = y_tr.mean(dim=0, keepdim=True)
    xc_tr = x_tr - x_mean
    yc_tr = y_tr - y_mean
    xc_va = x_va - x_mean
    yc_va = y_va - y_mean

    xtx = xc_tr.T @ xc_tr
    xty = xc_tr.T @ yc_tr
    diag_idx = torch.arange(xtx.shape[0], device=device)
    ss_tot_va = float((yc_va * yc_va).sum().item())
    ss_tot_tr = float((yc_tr * yc_tr).sum().item())

    best_stats: RidgeStats | None = None
    for alpha in alphas:
        reg = xtx.clone()
        reg[diag_idx, diag_idx] += alpha * float(xc_tr.shape[0])
        w = torch.linalg.solve(reg, xty)
        pred_va_c = xc_va @ w
        ss_res_va = float(((yc_va - pred_va_c) ** 2).sum().item())
        val_r2 = 1.0 - (ss_res_va / max(ss_tot_va, 1e-12))

        if best_stats is None or val_r2 > best_stats.val_r2:
            pred_va = pred_va_c + y_mean
            val_cos = float(F.cosine_similarity(pred_va, y_va, dim=-1).mean().item())
            pred_tr_c = xc_tr @ w
            ss_res_tr = float(((yc_tr - pred_tr_c) ** 2).sum().item())
            train_r2 = 1.0 - (ss_res_tr / max(ss_tot_tr, 1e-12))
            best_stats = RidgeStats(
                best_alpha=float(alpha),
                val_r2=val_r2,
                val_cosine=val_cos,
                train_r2=train_r2,
                num_train_tokens=int(x_tr.shape[0]),
                num_val_tokens=int(x_va.shape[0]),
            )

    assert best_stats is not None
    return best_stats


def main(argv: list[str] | None = None) -> None:
    """Run the bidirectional Ridge correspondence probe and write JSON summary."""
    configure_cli_logging()
    args = parse_args(argv)
    if args.resolution % 112 != 0:
        logger.warning("Resolution %d is not a multiple of lcm(28, 16)=112; grids will be bilinearly resampled.", args.resolution)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = DTYPE_BY_NAME[args.dtype]
    teachers = [t.strip() for t in args.teachers.split(",") if t.strip()]

    t0 = time.perf_counter()
    domains = _stream_probe_images(args.num_natural, args.num_docs, args.resolution)
    if not domains:
        raise ValueError("At least one of --num_natural or --num_docs must be > 0.")

    logger.info("Loading student vision modules from %s", args.model_id)
    vision_tower, projector, processor = load_student_vision_modules(
        args.model_id,
        revision=args.revision,
        dtype=dtype,
        trust_remote_code=args.trust_remote_code,
        device=device,
    )

    student_feats: dict[str, dict[str, torch.Tensor]] = {}
    for domain_name, imgs in domains.items():
        pre_grid, post_grid = _extract_pixtral_features(
            vision_tower,
            projector,
            processor,
            imgs,
            batch_size=args.batch_size,
            device=device,
            dtype=dtype,
        )
        student_feats[domain_name] = {"pre_merge": pre_grid, "post_projector": post_grid}
        logger.info(
            "Student %-10s shapes: pre_merge=%s, post_projector=%s",
            domain_name,
            tuple(pre_grid.shape),
            tuple(post_grid.shape),
        )
    del vision_tower, projector
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    results: dict[str, Any] = {
        "student_model_id": args.model_id,
        "resolution": args.resolution,
        "val_fraction": args.val_fraction,
        "domains": {k: len(v) for k, v in domains.items()},
        "teachers": {},
    }

    for teacher_name in teachers:
        teacher_report: dict[str, Any] = {"repo_id": TEACHER_REPOS[teacher_name], "by_domain": {}}
        for domain_name, imgs in domains.items():
            t_grid = _extract_teacher_features(
                teacher_name, imgs, batch_size=args.batch_size, device=device, dtype=dtype
            )
            pre_grid = student_feats[domain_name]["pre_merge"]
            post_grid = student_feats[domain_name]["post_projector"]

            s2t_pre = fit_closed_form_ridge(pre_grid, t_grid, val_fraction=args.val_fraction, device=device)
            s2t_post = fit_closed_form_ridge(post_grid, t_grid, val_fraction=args.val_fraction, device=device)
            t2s_pre = fit_closed_form_ridge(t_grid, pre_grid, val_fraction=args.val_fraction, device=device)

            teacher_report["by_domain"][domain_name] = {
                "teacher_grid_shape": list(t_grid.shape),
                "student_pre_to_teacher": s2t_pre.__dict__,
                "student_post_to_teacher": s2t_post.__dict__,
                "teacher_to_student_pre": t2s_pre.__dict__,
            }
            logger.info(
                "[%s | %-9s] pre->T R2=%.4f (cos=%.4f) | post->T R2=%.4f (cos=%.4f) | T->pre R2=%.4f",
                teacher_name,
                domain_name,
                s2t_pre.val_r2,
                s2t_pre.val_cosine,
                s2t_post.val_r2,
                s2t_post.val_cosine,
                t2s_pre.val_r2,
            )
            del t_grid
        results["teachers"][teacher_name] = teacher_report

    results["elapsed_seconds"] = time.perf_counter() - t0
    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print("\n=== Ridge Correspondence Probe Summary ===")
    print(f"Student: {args.model_id} @ {args.resolution}x{args.resolution} ({results['elapsed_seconds']:.1f}s)")
    print(f"{'Teacher':<14s} {'Domain':<10s} {'Pre->T R2':>10s} {'Pre->T Cos':>11s} {'Post->T R2':>11s} {'T->Pre R2':>10s}")
    for teacher_name, trep in results["teachers"].items():
        for domain_name, drep in trep["by_domain"].items():
            print(
                f"{teacher_name:<14s} {domain_name:<10s} "
                f"{drep['student_pre_to_teacher']['val_r2']:10.4f} "
                f"{drep['student_pre_to_teacher']['val_cosine']:11.4f} "
                f"{drep['student_post_to_teacher']['val_r2']:11.4f} "
                f"{drep['teacher_to_student_pre']['val_r2']:10.4f}"
            )
    print(f"\nSaved probe report to {out_path}")


if __name__ == "__main__":
    main()
