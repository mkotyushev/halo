"""Discovery and loading of evaluation runs (`summary.json` + `seed_*/*.jsonl`) and media manifests."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval_dashboard.catalog import (
    COMPOSITE_EXCLUDED_TASKS,
    CORE_TASK_ORDER,
    MODEL_PALETTE,
    TASK_BY_ID,
    TASK_ORDER,
)


@dataclass
class LoadedRun:
    """In-memory index of one evaluated model run discovered on disk."""

    run_id: str
    label: str
    model_id: str
    backend: str
    thinking_enabled: bool
    thinking_mode: str
    reasoning_effort: str | None
    dtype: str
    color: str
    root_dir: Path
    summary: dict[str, Any]
    seeds: list[str]
    primary_seed: str
    elapsed_seconds: float
    task_scores: dict[str, dict[str, float]]
    composites: dict[str, float]
    usage_totals: dict[str, int]
    is_partial: bool

    def load_task_records(self, task_id: str, seed: str | None = None) -> list[dict[str, Any]]:
        """Read per-item JSONL audit records (plain ``.jsonl`` or gzipped ``.jsonl.gz``) for one task and seed."""
        chosen_seed = seed or self.primary_seed
        seed_dir = self.root_dir / f"seed_{chosen_seed}"
        plain_path = seed_dir / f"{task_id}.jsonl"
        gz_path = seed_dir / f"{task_id}.jsonl.gz"
        rows: list[dict[str, Any]] = []
        if plain_path.is_file():
            with open(plain_path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
        elif gz_path.is_file():
            with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
        return rows


def _infer_label(run_dir: Path, summary: dict[str, Any]) -> str:
    explicit = summary.get("run_label")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    model_id = str(summary.get("model_id") or run_dir.name)
    short = model_id.split("/")[-1]
    short = short.replace("-2512-BF16", "").replace("-2512", "")
    thinking = summary.get("thinking_enabled")
    backend = str(summary.get("backend") or "hf")
    if thinking is True:
        suffix = " (Think)"
    elif thinking is False and any(k in short.lower() for k in ("qwen", "gemma", "inkling")):
        suffix = " (No-Think)"
    else:
        suffix = ""
    if "docker" in run_dir.name and backend == "hf":
        suffix += " [HF Base]"
    return f"{short}{suffix}"


def _extract_task_means(summary: dict[str, Any]) -> dict[str, dict[str, float]]:
    agg_tasks = (summary.get("aggregate") or {}).get("tasks") or {}
    out: dict[str, dict[str, float]] = {}
    for task_id, metrics in agg_tasks.items():
        if not isinstance(metrics, dict):
            continue
        out[task_id] = {}
        for m_name, stat in metrics.items():
            if isinstance(stat, dict) and "mean" in stat:
                out[task_id][m_name] = float(stat["mean"])
            elif isinstance(stat, (int, float)):
                out[task_id][m_name] = float(stat)
    return out


def _extract_composites(summary: dict[str, Any], task_scores: dict[str, dict[str, float]]) -> dict[str, float]:
    agg_comp = (summary.get("aggregate") or {}).get("composites") or {}
    out: dict[str, float] = {}
    for key, stat in agg_comp.items():
        if isinstance(stat, dict) and "mean" in stat:
            out[key] = float(stat["mean"])
        elif isinstance(stat, (int, float)):
            out[key] = float(stat)

    # Guarantee consistent Tier 1, Tier 2, Retention, Vision, and overall average values even on older summaries.
    tier_buckets = {"tier1": [], "tier2": [], "retention": []}
    all_vals: list[float] = []
    for task_id in TASK_ORDER:
        if task_id in COMPOSITE_EXCLUDED_TASKS:
            continue
        spec = TASK_BY_ID[task_id]
        val = (task_scores.get(task_id) or {}).get(spec.primary_metric)
        if val is not None:
            tier_buckets[spec.tier].append(val)
            all_vals.append(val)
    if tier_buckets["tier1"] and "tier1_perception" not in out:
        out["tier1_perception"] = sum(tier_buckets["tier1"]) / len(tier_buckets["tier1"])
    if tier_buckets["tier2"] and "tier2_fresh" not in out:
        out["tier2_fresh"] = sum(tier_buckets["tier2"]) / len(tier_buckets["tier2"])
    if tier_buckets["retention"] and "general_retention" not in out:
        out["general_retention"] = sum(tier_buckets["retention"]) / len(tier_buckets["retention"])
    if "tier1_perception" in out and "tier2_fresh" in out and "vision_overall" not in out:
        out["vision_overall"] = 0.5 * (out["tier1_perception"] + out["tier2_fresh"])
    if all_vals:
        out["all_tasks_avg"] = sum(all_vals) / len(all_vals)
    return out


def _sort_key_for_run(run_dir: Path, summary: dict[str, Any]) -> tuple[int, str]:
    """Order baseline Ministral Instruct first, then Reasoning, then Qwen, Gemma, Inkling, then alphabetical."""
    mid = str(summary.get("model_id") or run_dir.name).lower()
    thinking = bool(summary.get("thinking_enabled", False))
    if "ministral" in mid and "instruct" in mid:
        return (0 if summary.get("backend") == "openai" else 1, run_dir.name)
    if "ministral" in mid and "reasoning" in mid:
        return (2, run_dir.name)
    if "qwen3.5" in mid:
        return (3 if not thinking else 4, run_dir.name)
    if "gemma-4" in mid or "gemma4" in mid:
        return (5 if not thinking else 6, run_dir.name)
    if "qwen3.8" in mid:
        return (7 if not thinking else 8, run_dir.name)
    if "inkling" in mid:
        return (9 if not thinking else 10, run_dir.name)
    return (20, run_dir.name)


class EvalRunRepository:
    """Loads discovered eval runs and optional eval media manifest from disk."""

    def __init__(self, runs_dir: Path, media_dir: Path | None = None) -> None:
        self.runs_dir = runs_dir
        self.media_dir = media_dir
        self.runs: list[LoadedRun] = []
        self.runs_by_id: dict[str, LoadedRun] = {}
        self.media_manifest: dict[str, dict[str, Any]] = {}
        self.reload()

    def reload(self) -> None:
        """Rescan ``runs_dir`` for completed eval directories and reload ``media_manifest.json``."""
        discovered: list[tuple[Path, dict[str, Any]]] = []
        if self.runs_dir.is_dir():
            # Support either a parent folder holding many eval_* subdirs or a single run dir with summary.json.
            if (self.runs_dir / "summary.json").is_file():
                candidates = [self.runs_dir]
            else:
                candidates = sorted(p for p in self.runs_dir.iterdir() if p.is_dir())
            for cand in candidates:
                summary_path = cand / "summary.json"
                if not summary_path.is_file():
                    continue
                if "smoke" in cand.name.lower() or "probe" in cand.name.lower():
                    continue
                try:
                    with open(summary_path, encoding="utf-8") as fh:
                        summary = json.load(fh)
                except (OSError, json.JSONDecodeError):
                    continue
                if not isinstance(summary, dict) or "aggregate" not in summary:
                    continue
                discovered.append((cand, summary))

        discovered.sort(key=lambda pair: _sort_key_for_run(pair[0], pair[1]))

        loaded: list[LoadedRun] = []
        for idx, (run_dir, summary) in enumerate(discovered):
            task_scores = _extract_task_means(summary)
            composites = _extract_composites(summary, task_scores)
            seeds = [str(s) for s in (summary.get("seeds") or sorted((summary.get("per_seed") or {}).keys()) or ["42"])]
            model_id = str(summary.get("model_id") or run_dir.name)
            thinking_enabled = bool(summary.get("thinking_enabled", "reasoning" in model_id.lower()))
            is_partial = len([t for t in CORE_TASK_ORDER if t in task_scores]) < len(CORE_TASK_ORDER)
            run = LoadedRun(
                run_id=run_dir.name,
                label=_infer_label(run_dir, summary),
                model_id=model_id,
                backend=str(summary.get("backend") or "hf"),
                thinking_enabled=thinking_enabled,
                thinking_mode=str(summary.get("thinking_mode") or ("on" if thinking_enabled else "off")),
                reasoning_effort=summary.get("reasoning_effort"),
                dtype=str(summary.get("dtype") or "bfloat16"),
                color=MODEL_PALETTE[idx % len(MODEL_PALETTE)],
                root_dir=run_dir,
                summary=summary,
                seeds=seeds,
                primary_seed=seeds[0],
                elapsed_seconds=float(summary.get("elapsed_seconds") or 0.0),
                task_scores=task_scores,
                composites=composites,
                usage_totals={
                    k: int(v) for k, v in (summary.get("usage_totals") or {}).items() if isinstance(v, (int, float))
                },
                is_partial=is_partial,
            )
            loaded.append(run)

        self.runs = loaded
        self.runs_by_id = {r.run_id: r for r in loaded}

        self.media_manifest = {}
        if self.media_dir is not None:
            manifest_path = self.media_dir / "media_manifest.json"
            if manifest_path.is_file():
                try:
                    with open(manifest_path, encoding="utf-8") as fh:
                        data = json.load(fh)
                    if isinstance(data, dict):
                        self.media_manifest = data
                except (OSError, json.JSONDecodeError):
                    self.media_manifest = {}
