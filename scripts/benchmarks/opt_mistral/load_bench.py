"""Standalone single-GPU or ``torchrun`` multi-GPU weight-load timing and parity benchmark (Stage 2 of ablation).

Measures BF16 eager vs lazy sharded NVLink broadcast load time and optional native static-FP8 direct load time under
``halo.model_loading.parallel.loader.load_distributed_model``, writing a structured JSON report to ``--out``.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from huggingface_hub import snapshot_download

if str(Path.cwd()) not in sys.path:
    sys.path.insert(0, str(Path.cwd()))

from halo.distributed.parallelism_config import ParallelismConfig  # noqa: E402
from halo.model_loading.parallel.loader import load_distributed_model  # noqa: E402


def _init_dist_if_launched() -> tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")
        else:
            dist.init_process_group(backend="gloo")
        return True, dist.get_rank(), dist.get_world_size(), local_rank
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    return False, 0, 1, 0


def _barrier(is_dist: bool) -> None:
    if is_dist:
        dist.barrier()


def _resolve_local_snapshot(model_id: str, revision: str | None, *, is_dist: bool, rank: int) -> str:
    if Path(model_id).exists():
        return str(Path(model_id).resolve())
    holder = [None]
    if rank == 0:
        try:
            holder[0] = snapshot_download(model_id, revision=revision, local_files_only=True)
        except Exception:
            holder[0] = snapshot_download(model_id, revision=revision)
    if is_dist:
        dist.broadcast_object_list(holder, src=0)
    return str(holder[0])


def _model_digest(model: torch.nn.Module) -> str:
    sha = hashlib.sha256()
    for kind, iterator in (("p", model.named_parameters()), ("b", model.named_buffers())):
        for name, tensor in iterator:
            if tensor.is_meta:
                raise RuntimeError(f"Stranded meta tensor {kind}:{name}")
            raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
            sha.update(f"{kind}|{name}|{tuple(tensor.shape)}|{tensor.dtype}|".encode())
            sha.update(hashlib.sha256(raw).digest())
    return sha.hexdigest()


def _verify_cross_rank_digest(digest: str, *, is_dist: bool, world_size: int) -> bool:
    if not is_dist:
        return True
    gathered = [None] * world_size
    dist.all_gather_object(gathered, digest)
    return len(set(gathered)) == 1


def _timed_load_once(
    local_dir: str,
    *,
    ep_lazy_loading: bool,
    dtype: torch.dtype,
    is_dist: bool,
    world_size: int,
    compute_digest: bool,
) -> dict:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    _barrier(is_dist)
    started = time.perf_counter()
    pc = ParallelismConfig(ep_lazy_loading=ep_lazy_loading)
    model, _ = load_distributed_model(local_dir, pc, dtype=dtype, trust_remote_code=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    _barrier(is_dist)
    elapsed_s = time.perf_counter() - started

    peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    peak_res_gib = torch.cuda.max_memory_reserved() / (1024**3) if torch.cuda.is_available() else 0.0
    if is_dist:
        allocs, reserves = [None] * world_size, [None] * world_size
        dist.all_gather_object(allocs, peak_alloc_gib)
        dist.all_gather_object(reserves, peak_res_gib)
        peak_alloc_gib = max(allocs)
        peak_res_gib = max(reserves)

    digest = _model_digest(model) if compute_digest else None
    cross_rank_ok = _verify_cross_rank_digest(digest, is_dist=is_dist, world_size=world_size) if digest else None
    quant_stripped = (
        getattr(model.config, "quantization_config", None) is None
        and getattr(getattr(model.config, "text_config", None), "quantization_config", None) is None
    )
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "elapsed_s": round(elapsed_s, 4),
        "peak_mem_allocated_gib": round(peak_alloc_gib, 3),
        "peak_mem_reserved_gib": round(peak_res_gib, 3),
        "digest": digest,
        "cross_rank_identical": cross_rank_ok,
        "quantization_config_stripped": quant_stripped,
    }


def _benchmark_mode(
    local_dir: str,
    *,
    ep_lazy_loading: bool,
    repeats: int,
    warm_up: bool,
    dtype: torch.dtype,
    is_dist: bool,
    world_size: int,
    verify_parity: bool,
) -> dict:
    warm = (
        _timed_load_once(
            local_dir,
            ep_lazy_loading=ep_lazy_loading,
            dtype=dtype,
            is_dist=is_dist,
            world_size=world_size,
            compute_digest=False,
        )
        if warm_up
        else None
    )
    runs = [
        _timed_load_once(
            local_dir,
            ep_lazy_loading=ep_lazy_loading,
            dtype=dtype,
            is_dist=is_dist,
            world_size=world_size,
            compute_digest=verify_parity and index == 0,
        )
        for index in range(repeats)
    ]
    times = [run["elapsed_s"] for run in runs]
    return {
        "warm_up_s": warm["elapsed_s"] if warm else None,
        "repeats_s": times,
        "median_s": round(statistics.median(times), 4),
        "peak_mem_allocated_gib": max(run["peak_mem_allocated_gib"] for run in runs),
        "peak_mem_reserved_gib": max(run["peak_mem_reserved_gib"] for run in runs),
        "digest": runs[0]["digest"],
        "cross_rank_identical": runs[0]["cross_rank_identical"],
        "quantization_config_stripped": all(run["quantization_config_stripped"] for run in runs),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Halo BF16 and native static-FP8 model loading.")
    parser.add_argument("--model", required=True, help="BF16 model Hub ID or local directory.")
    parser.add_argument("--revision", default=None, help="Pinned Hub revision for --model.")
    parser.add_argument("--fp8-model", default=None, help="Optional native static-FP8 model Hub ID or directory.")
    parser.add_argument("--fp8-revision", default=None, help="Pinned Hub revision for --fp8-model.")
    parser.add_argument(
        "--mode", choices=("lazy", "eager", "both"), default="lazy", help="BF16 loader mode to measure."
    )
    parser.add_argument("--repeats", type=int, default=1, help="Measured load repeats per mode (after 1 warm-up).")
    parser.add_argument("--no-warmup", action="store_true", help="Skip the discarded warm-up load.")
    parser.add_argument(
        "--verify-parity", action="store_true", help="Hash parameters/buffers and verify cross-rank parity."
    )
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path (rank 0 writes).")
    args = parser.parse_args(argv)

    is_dist, rank, world_size, local_rank = _init_dist_if_launched()
    try:
        bf16_dir = _resolve_local_snapshot(args.model, args.revision, is_dist=is_dist, rank=rank)
        payload: dict = {
            "model": args.model,
            "revision": args.revision,
            "world_size": world_size,
            "gpu": torch.cuda.get_device_name(local_rank) if torch.cuda.is_available() else "cpu",
            "bf16": {},
        }
        modes = ("eager", "lazy") if args.mode == "both" else (args.mode,)
        for mode in modes:
            payload["bf16"][mode] = _benchmark_mode(
                bf16_dir,
                ep_lazy_loading=(mode == "lazy"),
                repeats=args.repeats,
                warm_up=not args.no_warmup,
                dtype=torch.bfloat16,
                is_dist=is_dist,
                world_size=world_size,
                verify_parity=args.verify_parity,
            )
        if "eager" in payload["bf16"] and "lazy" in payload["bf16"]:
            eager = payload["bf16"]["eager"]
            lazy = payload["bf16"]["lazy"]
            payload["bf16"]["speedup_x"] = (
                round(eager["median_s"] / lazy["median_s"], 3) if lazy["median_s"] > 0 else None
            )
            if args.verify_parity:
                payload["bf16"]["bitwise_match_vs_eager"] = eager["digest"] == lazy["digest"]

        if args.fp8_model:
            fp8_dir = _resolve_local_snapshot(args.fp8_model, args.fp8_revision, is_dist=is_dist, rank=rank)
            payload["static_fp8"] = {
                "model": args.fp8_model,
                "revision": args.fp8_revision,
                **_benchmark_mode(
                    fp8_dir,
                    ep_lazy_loading=True,
                    repeats=args.repeats,
                    warm_up=not args.no_warmup,
                    dtype=torch.bfloat16,
                    is_dist=is_dist,
                    world_size=world_size,
                    verify_parity=args.verify_parity,
                ),
            }

        if rank == 0:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    finally:
        _barrier(is_dist)
        if is_dist:
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
