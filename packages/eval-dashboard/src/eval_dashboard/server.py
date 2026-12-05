"""Starlette ASGI server and JSON API for the Halo evaluation and experiment-graph dashboard."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from eval_dashboard.catalog import TASK_BY_ID, TIER_GROUPS, active_task_specs
from eval_dashboard.diagnostics import analyze_run_on_task, compute_cross_model_diff, query_task_samples
from eval_dashboard.experiments_store import ExperimentGraphRepository
from eval_dashboard.loader import EvalRunRepository

_STATIC_DIR = Path(__file__).resolve().parent / "static"


def _serialize_run_summary(repo: EvalRunRepository) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in repo.runs:
        rows.append(
            {
                "run_id": run.run_id,
                "label": run.label,
                "model_id": run.model_id,
                "backend": run.backend,
                "thinking_enabled": run.thinking_enabled,
                "thinking_mode": run.thinking_mode,
                "reasoning_effort": run.reasoning_effort,
                "dtype": run.dtype,
                "color": run.color,
                "seeds": run.seeds,
                "primary_seed": run.primary_seed,
                "elapsed_seconds": run.elapsed_seconds,
                "is_partial": run.is_partial,
                "usage_totals": run.usage_totals,
                "composites": run.composites,
                "tasks": run.task_scores,
            }
        )
    return rows


def _resolve_doc_target(rel_path: str, roots: list[Path]) -> Path | None:
    cleaned = rel_path.lstrip("/").replace("\\", "/")
    for root in roots:
        resolved_root = root.resolve()
        candidates = [resolved_root / cleaned]
        prefix = f"{resolved_root.name}/"
        if cleaned.startswith(prefix):
            candidates.append(resolved_root / cleaned[len(prefix) :])
        for cand in candidates:
            target = cand.resolve()
            if resolved_root in target.parents and target.is_file():
                return target
    return None


def create_app(
    *,
    runs_dir: Path,
    media_dir: Path | None = None,
    experiments_dir: Path | None = None,
    diagnostics_dir: Path | None = None,
    notes_dir: Path | None = None,
) -> Starlette:
    """Build the Starlette ASGI app serving the evaluation and experiment-graph dashboard."""
    repo = EvalRunRepository(runs_dir=runs_dir, media_dir=media_dir)
    exp_repo = ExperimentGraphRepository(
        experiments_dir=experiments_dir,
        eval_repo=repo,
        diagnostics_dir=diagnostics_dir,
        notes_dir=notes_dir,
    )

    doc_roots: list[Path] = []
    if notes_dir is not None and notes_dir.is_dir():
        doc_roots.append(notes_dir)
    if experiments_dir is not None and experiments_dir.is_dir():
        doc_roots.append(experiments_dir)

    async def index(_: Request) -> Response:
        return FileResponse(_STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})

    async def get_overview(_: Request) -> JSONResponse:
        present_tasks = {tid for run in repo.runs for tid in run.task_scores}
        specs = active_task_specs(present_tasks)
        active_ids = {s.id for s in specs}
        tier_groups = [
            {**g, "tasks": [t for t in g["tasks"] if t in active_ids]}
            for g in TIER_GROUPS
        ]
        pinned_runs = [
            binding.run_id
            for node in exp_repo.nodes
            if node.pin_in_overview
            for binding in node.eval_runs
            if binding.run_id in repo.runs_by_id
        ]
        return JSONResponse(
            {
                "runs_dir": str(repo.runs_dir),
                "has_media": bool(repo.media_manifest),
                "has_experiments": exp_repo.available,
                "run_to_experiment": exp_repo.run_to_experiment,
                "pinned_run_ids": pinned_runs,
                "tasks": [asdict(spec) for spec in specs],
                "task_order": [spec.id for spec in specs],
                "tier_groups": tier_groups,
                "runs": _serialize_run_summary(repo),
            },
            headers={"Cache-Control": "no-store"},
        )

    async def post_reload(_: Request) -> JSONResponse:
        repo.reload()
        exp_repo.reload()
        return JSONResponse(
            {
                "status": "reloaded",
                "num_runs": len(repo.runs),
                "has_media": bool(repo.media_manifest),
                "has_experiments": exp_repo.available,
                "num_experiments": len(exp_repo.nodes),
            },
            headers={"Cache-Control": "no-store"},
        )

    async def get_experiments(_: Request) -> JSONResponse:
        return JSONResponse(exp_repo.serialize_payload(), headers={"Cache-Control": "no-store"})

    async def get_doc(request: Request) -> JSONResponse:
        if not doc_roots:
            return JSONResponse({"error": "Notes directory not configured"}, status_code=404)
        rel_path = request.path_params["rel_path"]
        target = _resolve_doc_target(rel_path, doc_roots)
        if target is None:
            return JSONResponse({"error": f"Document not found: {rel_path}"}, status_code=404)
        text = target.read_text(encoding="utf-8-sig")
        return JSONResponse(
            {"path": rel_path, "name": target.name, "content": text},
            headers={"Cache-Control": "no-store"},
        )

    async def get_dataset_detail(request: Request) -> JSONResponse:
        task_id = request.path_params["task_id"]
        spec = TASK_BY_ID.get(task_id)
        if spec is None:
            return JSONResponse({"error": f"Unknown task: {task_id}"}, status_code=404)

        task_manifest = repo.media_manifest.get(task_id) or {}
        per_run = [analyze_run_on_task(run, task_id, task_manifest) for run in repo.runs]

        baseline_id = request.query_params.get("baseline")
        challenger_id = request.query_params.get("challenger")
        base_run = repo.runs_by_id.get(baseline_id) if baseline_id else (repo.runs[0] if repo.runs else None)
        chal_run = (
            repo.runs_by_id.get(challenger_id)
            if challenger_id
            else (repo.runs[1] if len(repo.runs) > 1 else None)
        )
        diff = None
        if base_run is not None and chal_run is not None and base_run.run_id != chal_run.run_id:
            diff = compute_cross_model_diff(base_run, chal_run, task_id)

        return JSONResponse(
            {
                "task": asdict(spec),
                "per_run": per_run,
                "diff": diff,
                "has_media": bool(task_manifest),
            },
            headers={"Cache-Control": "no-store"},
        )

    async def get_dataset_samples(request: Request) -> JSONResponse:
        task_id = request.path_params["task_id"]
        if task_id not in TASK_BY_ID:
            return JSONResponse({"error": f"Unknown task: {task_id}"}, status_code=404)

        qp = request.query_params
        focus_run_id = qp.get("run")
        baseline_run_id = qp.get("baseline")
        challenger_run_id = qp.get("challenger")
        failure_mode = qp.get("mode", "all")
        stratum = qp.get("stratum", "all")
        diff_quadrant = qp.get("quadrant", "all")
        search = qp.get("search", "")
        try:
            offset = max(0, int(qp.get("offset", "0")))
            limit = max(1, min(60, int(qp.get("limit", "18"))))
        except ValueError:
            return JSONResponse({"error": "Invalid offset/limit"}, status_code=400)

        task_manifest = repo.media_manifest.get(task_id) or {}
        payload = query_task_samples(
            repo.runs,
            task_id,
            task_manifest,
            focus_run_id=focus_run_id,
            baseline_run_id=baseline_run_id,
            challenger_run_id=challenger_run_id,
            failure_mode=failure_mode,
            stratum=stratum,
            diff_quadrant=diff_quadrant,
            search=search,
            offset=offset,
            limit=limit,
        )
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    async def get_media(request: Request) -> Response:
        if repo.media_dir is None:
            return JSONResponse({"error": "Media directory not configured"}, status_code=404)
        rel_path = request.path_params["rel_path"]
        target = (repo.media_dir / rel_path).resolve()
        root = repo.media_dir.resolve()
        if root not in target.parents or not target.is_file():
            return JSONResponse({"error": "Media file not found"}, status_code=404)
        return FileResponse(target, headers={"Cache-Control": "public, max-age=86400"})

    return Starlette(
        routes=[
            Route("/", index, methods=["GET"]),
            Route("/api/overview", get_overview, methods=["GET"]),
            Route("/api/experiments", get_experiments, methods=["GET"]),
            Route("/api/docs/{rel_path:path}", get_doc, methods=["GET"]),
            Route("/api/reload", post_reload, methods=["POST"]),
            Route("/api/dataset/{task_id}", get_dataset_detail, methods=["GET"]),
            Route("/api/dataset/{task_id}/samples", get_dataset_samples, methods=["GET"]),
            Route("/api/media/{rel_path:path}", get_media, methods=["GET"]),
            Mount("/static", app=StaticFiles(directory=_STATIC_DIR), name="static"),
        ]
    )
