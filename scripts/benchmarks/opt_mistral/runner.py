"""Kit-grade interleaved ``base_commit`` vs ``head`` benchmark and 4-stage ablation driver for ``opt-mistral``.

Mirrors ``scripts/benchmarks/reference/compare.py`` without modifying any file under ``scripts/benchmarks/reference/``.
Supports ``list``, ``show``, ``data``, ``run``, ``ablate`` (4-stage category ablation), and ``report``.
Run inside the Halo container from the checkout root:
``python scripts/benchmarks/opt_mistral/runner.py run ministral-3-8b-sft-lora-1gpu --seq-lens 2048 --repeats 1``
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import math
import os
import re
import socket
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
# Keep head free of freshly written bytecode so base and head start symmetrically.
sys.dont_write_bytecode = True

from scripts.benchmarks.reference import judging  # noqa: E402
from scripts.benchmarks.reference.launching import (  # noqa: E402
    FAILED,
    FITS,
    LAUNCH_RECORD,
    RECORDING_RESULT,
    STARTED,
    TIMED_OUT,
    classify_exit,
    launch_overrides,
    log_tail,
    require_cpus,
    require_gpus,
    resolve_model_dir,
    run_launch,
    search_max_batch,
)
from scripts.benchmarks.reference.provenance import (  # noqa: E402
    create_base_tree,
    head_state,
    require_data,
    tree_changes,
    tree_file_digests,
)
from scripts.benchmarks.reference.rows import (  # noqa: E402
    CANONICAL_FILE,
    CPU_UNITS,
    PREPARATION_SCRIPT,
    RATE_KEYS,
    RECORDING_SCRIPT,
    Point,
    data_dir,
    resolve_points,
    resolve_root,
    resolve_row_points,
    resolve_tree_script,
    sample_path,
)
from tests.common.equivalence.revisions import resolve_commit  # noqa: E402
from tests.common.ports import free_port  # noqa: E402

SUITE_DIR = Path(__file__).resolve().parent
ROWS_FILE = SUITE_DIR / "rows.yaml"
DATA_BUILDER_SCRIPT = SUITE_DIR / "data_builder.py"
LOAD_BENCH_SCRIPT = SUITE_DIR / "load_bench.py"
SUBMISSION_MANIFEST = REPO_ROOT / "competition" / "submission.yaml"
BASE_ENV_VARS = ("OPT_MISTRAL_BASE", "REF_BASE")
PLACEHOLDER = re.compile(r"\$\{((?:REF|OPT)_[A-Z0-9_]+)\}")
SIDES = ("base", "head")
LAUNCH_TIMEOUT_S = 1800
# Student's t at 99% two-sided with 2 df, matching competition/relaxed_repeats.py.
LOSS_MEAN_K_AT_TWO = 9.925
ABLATION_STAGES = ("prep", "load", "sft", "unlocked-max")
LOCAL_PATH_ENV_VARS = ("REF_MISTRAL4_BF16", "OPT_DEVSTRAL_BF16")


@dataclass(frozen=True)
class OptJob:
    """Shared state for every launch inside one ``opt_mistral`` run."""

    row: Mapping
    template: str
    overrides: tuple[str, ...]
    trees: Mapping[str, Path]
    root: Path
    out: Path
    timeout: float
    identity: str
    base_digests: Mapping[str, str] | None = None
    model_dir: str | None = None
    resume: bool = True
    warm_up: str = "run"
    seconds: list[float] = field(default_factory=list)
    warmed: set[tuple[str, str]] = field(default_factory=set)


def load_rows(rows_file: Path = ROWS_FILE) -> dict[str, dict]:
    """Load and merge ``defaults`` with every entry in ``rows_file``."""
    raw = yaml.safe_load(rows_file.read_text(encoding="utf-8"))
    defaults = raw.get("defaults") or {}
    return {row_id: {**defaults, **spec, "id": row_id} for row_id, spec in (raw.get("rows") or {}).items()}


def require_row(row_id: str, rows_file: Path = ROWS_FILE) -> dict:
    rows = load_rows(rows_file)
    if row_id not in rows:
        raise SystemExit(f"Unknown row {row_id!r}; available rows: {', '.join(sorted(rows))}")
    return rows[row_id]


def default_base_commit(manifest_path: Path = SUBMISSION_MANIFEST) -> str | None:
    """Read ``base_commit`` from ``competition/submission.yaml`` when present."""
    if not manifest_path.is_file():
        return None
    data = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    commit = data.get("base_commit")
    return str(commit) if isinstance(commit, str) and len(commit) == 40 else None


def resolve_base_commit(given: str | None, environ: Mapping[str, str]) -> str:
    requested = given or next((environ.get(var) for var in BASE_ENV_VARS if environ.get(var)), None)
    requested = requested or default_base_commit()
    if not requested:
        raise SystemExit("No base commit specified: pass --base <commit> or set OPT_MISTRAL_BASE / REF_BASE")
    return resolve_commit(REPO_ROOT, requested)


def ensure_outside_repo(path: Path, label: str, repo: Path = REPO_ROOT) -> Path:
    resolved = path.resolve()
    repo_resolved = repo.resolve()
    if resolved == repo_resolved or repo_resolved in resolved.parents:
        raise SystemExit(
            f"{label} ({resolved}) lies inside the repository tree ({repo_resolved}): "
            "pass a scratch directory outside the checkout"
        )
    return resolved


def parse_seq_lens(raw_values: Sequence[str] | None) -> list[int] | None:
    """Parse comma-separated or repeatable ``--seq-lens`` values into sorted unique integers."""
    if not raw_values:
        return None
    parsed: list[int] = []
    for item in raw_values:
        for token in item.split(","):
            token = token.strip()
            if not token:
                continue
            val = int(token)
            if val <= 0:
                raise ValueError(f"--seq-lens values must be positive integers, got {val}")
            parsed.append(val)
    return sorted(set(parsed)) or None


def parse_point_labels(raw_values: Sequence[str] | None) -> list[str] | None:
    """Parse comma-separated or repeatable ``--points`` values (e.g. ``2048x1,2048xmax``)."""
    if not raw_values:
        return None
    labels = [token.strip() for item in raw_values for token in item.split(",") if token.strip()]
    return labels or None


def filter_row_points(
    row: Mapping,
    *,
    seq_lens: Sequence[int] | None = None,
    point_labels: Sequence[str] | None = None,
) -> list[Point]:
    """Select points from ``row`` matching optional ``--seq-lens`` and ``--points`` filters."""
    all_points = resolve_row_points(row)
    selected = list(all_points)
    if seq_lens:
        available_seqs = sorted({p.seq for p in all_points})
        unknown_seqs = sorted(set(seq_lens) - set(available_seqs))
        if unknown_seqs:
            raise SystemExit(f"{row['id']} has no points at seq_lens {unknown_seqs}; valid: {available_seqs}")
        allowed = set(seq_lens)
        selected = [p for p in selected if p.seq in allowed]
    if point_labels:
        by_key = {p.key: p for p in selected}
        by_label = {p.label: p for p in selected}
        picked: list[Point] = []
        for token in point_labels:
            pt = by_key.get(token) or by_label.get(token)
            if pt is None:
                valid = [p.key for p in selected]
                raise SystemExit(f"{row['id']}: unknown point {token!r}; valid under current filter: {valid}")
            if pt not in picked:
                picked.append(pt)
        selected = picked
    if not selected:
        raise SystemExit(f"{row['id']}: no points selected")
    return selected


def launch_plan(points: Sequence[Point], repeats: int) -> list[tuple[Point, str, int]]:
    """Interleaved base/head launch schedule: alternates starting side across points and repeats."""
    if repeats < 1:
        raise ValueError(f"--repeats must be >= 1, got {repeats}")
    plan: list[tuple[Point, str, int]] = []
    for index, point in enumerate(points):
        for repeat in range(repeats):
            order = SIDES if (index + repeat) % 2 == 0 else SIDES[::-1]
            plan.extend((point, side, repeat) for side in order)
    return plan


def pick_free_port() -> int:
    """Pick a free localhost TCP port, falling back to ephemeral socket bind on gVisor/Modal."""
    try:
        return free_port()
    except RuntimeError:
        with contextlib.closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])


def render_config(text: str, values: Mapping[str, str]) -> str:
    """Substitute every ``${REF_...}`` and ``${OPT_...}`` placeholder in ``text``."""
    needed = set(PLACEHOLDER.findall(text))
    missing = sorted(needed - values.keys())
    if missing:
        raise ValueError(f"Unresolved config placeholders {missing}; export the required paths before launching")
    return PLACEHOLDER.sub(lambda match: str(values[match.group(1)]), text)


def _local_path_values(environ: Mapping[str, str]) -> dict[str, str]:
    return {var: environ[var] for var in LOCAL_PATH_ENV_VARS if environ.get(var)}


def build_launch_env(
    root: Path,
    row: Mapping,
    point: Point,
    steps: int,
    run_dir: Path,
    *,
    model_dir: str | None = None,
    environ: Mapping[str, str] = os.environ,
) -> dict[str, str]:
    out_file = run_dir / RECORDING_RESULT
    output_dir = run_dir / "output"
    values = {
        **_local_path_values(environ),
        "REF_ROOT": str(root),
        "REF_OUT": str(out_file),
        "REF_OUTPUT_DIR": str(output_dir),
    }
    if row["launcher"] == "preparation":
        if model_dir is None:
            raise ValueError(f"{row['id']} requires REF_MODEL_DIR for preparation")
        private_input = run_dir / "input" / sample_path(root, row).name
        return values | {"REF_DATA": str(private_input), "REF_MODEL_DIR": model_dir}
    seq_dir = data_dir(root, row["id"], point.seq)
    values |= {
        "REF_SEQ": str(point.seq),
        "REF_BATCH": str(point.batch),
        "REF_STEPS": str(steps),
        "REF_DATA": str(seq_dir / "halo"),
        "REF_CANON": str(seq_dir / CANONICAL_FILE),
    }
    return values


def build_launch_command(row: Mapping, tree: Path, config_path: Path, overrides: Sequence[str] = ()) -> list[str]:
    if row["launcher"] == "preparation":
        script = resolve_tree_script(tree, PREPARATION_SCRIPT)
        return [sys.executable, str(script), row["method"], str(config_path), *overrides]
    if row["launcher"] == "torchrun":
        launcher = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc_per_node={row['nproc']}",
            "--master_addr=127.0.0.1",
            f"--master_port={pick_free_port()}",
        ]
    elif row["launcher"] == "python":
        launcher = [sys.executable]
    else:
        raise ValueError(f"Unsupported launcher {row['launcher']!r} for {row['id']}")
    script = resolve_tree_script(tree, RECORDING_SCRIPT)
    return [*launcher, str(script), row["script"], str(config_path), *overrides]


def build_data(root: Path, row: Mapping, lengths: Sequence[int], base_tree: Path) -> dict[str, str]:
    """Build canonical data under ``root`` using ``base_tree``'s Halo and reference kit."""
    env = {
        **os.environ,
        "PYTHONPATH": str(base_tree),
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if row["launcher"] == "preparation":
        rows_count = row["dataset"]["rows"]
        script = resolve_tree_script(base_tree, PREPARATION_SCRIPT)
        command = [sys.executable, str(script), "fetch", str(sample_path(root, row)), f"--rows={rows_count}"]
    else:
        config_path = (REPO_ROOT / row["config"]).resolve()
        command = [
            sys.executable,
            str(DATA_BUILDER_SCRIPT),
            f"--rows={ROWS_FILE}",
            f"--config={config_path}",
            f"--row={row['id']}",
            f"--root={root}",
            *(f"--seq={length}" for length in lengths),
        ]
    rc = subprocess.run(command, cwd=base_tree, env=env, check=False).returncode
    if rc != 0:
        raise SystemExit(f"Building canonical data for {row['id']} failed with exit code {rc}")
    return require_data(root, row, lengths)


def ensure_data(root: Path, row: Mapping, lengths: Sequence[int], base_tree: Path) -> dict[str, str]:
    try:
        return require_data(root, row, lengths)
    except FileNotFoundError:
        return build_data(root, row, lengths, base_tree)


def _private_prep_input(root: Path, row: Mapping, run_dir: Path) -> None:
    src = sample_path(root, row)
    dst = run_dir / "input" / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        dst.write_bytes(src.read_bytes())


def _read_resumed_launch(run_dir: Path, identity: str) -> tuple[str, dict | None] | None:
    record_path = run_dir / LAUNCH_RECORD
    if not record_path.is_file():
        return None
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("identity") != identity or record.get("outcome") == STARTED:
        return None
    outcome = record["outcome"]
    if outcome != FITS:
        return outcome, None
    rec_path = run_dir / RECORDING_RESULT
    if not rec_path.is_file():
        return None
    return outcome, json.loads(rec_path.read_text(encoding="utf-8"))


def _execute_launch(
    job: OptJob, point: Point, side: str, run_dir: Path, *, is_warmup: bool = False
) -> tuple[str, dict | None]:
    if not is_warmup and job.warm_up:
        warm_key = (side, point.key if job.warm_up == "point" else "*")
        if warm_key not in job.warmed:
            warm_dir = job.out / "warm-up" / (f"{point.key}-{side}" if job.warm_up == "point" else side)
            _execute_launch(job, point, side, warm_dir, is_warmup=True)
            job.warmed.add(warm_key)

    if job.resume and not is_warmup:
        cached = _read_resumed_launch(run_dir, job.identity)
        if cached is not None:
            return cached

    if (
        job.base_digests is not None
        and side == "base"
        and (changes := tree_changes(job.trees["base"], job.base_digests))
    ):
        raise RuntimeError(f"Base tree changed before launch: {changes[:5]}")

    run_dir.mkdir(parents=True, exist_ok=True)
    if job.row["launcher"] == "preparation":
        _private_prep_input(job.root, job.row, run_dir)

    env_values = build_launch_env(job.root, job.row, point, job.row["steps"], run_dir, model_dir=job.model_dir)
    rendered = render_config(job.template, env_values)
    config_path = run_dir / "config.yaml"
    config_path.write_text(rendered, encoding="utf-8")

    launch_record = {"identity": job.identity, "side": side, "point": point.key, "outcome": STARTED}
    record_path = run_dir / LAUNCH_RECORD
    record_path.write_text(json.dumps(launch_record, indent=2) + "\n", encoding="utf-8")

    row_env = {str(k): str(v) for k, v in (job.row.get("env") or {}).items()}
    env = {**row_env, **env_values}
    command = build_launch_command(job.row, job.trees[side], config_path, job.overrides)
    log_path = run_dir / "launch.log"

    started = time.monotonic()
    outcome = run_launch(command, job.trees[side], env, log_path, job.timeout)
    elapsed = time.monotonic() - started
    job.seconds.append(elapsed)

    recording = None
    rec_path = run_dir / RECORDING_RESULT
    if outcome == FITS:
        if not rec_path.is_file():
            outcome = classify_exit(1, log_path.read_text(errors="replace"))
        else:
            recording = json.loads(rec_path.read_text(encoding="utf-8"))
            recording["launch_dir"] = str(run_dir)
            recording["launch_seconds"] = round(elapsed, 3)

    launch_record["outcome"] = outcome
    launch_record["elapsed_s"] = round(elapsed, 3)
    record_path.write_text(json.dumps(launch_record, indent=2) + "\n", encoding="utf-8")
    return outcome, recording


def _measure_launch(job: OptJob, point: Point, side: str, repeat: int) -> dict | None:
    run_dir = job.out / point.key / f"{side}-{repeat + 1}"
    outcome, recording = _execute_launch(job, point, side, run_dir)
    if outcome == TIMED_OUT:
        raise RuntimeError(f"{run_dir}: timed out after {job.timeout:.0f}s\n{log_tail(run_dir / 'launch.log')}")
    if outcome == FAILED:
        raise RuntimeError(f"{run_dir}: launch failed (non-OOM)\n{log_tail(run_dir / 'launch.log')}")
    return recording


def _probe_max_batch(job: OptJob, point: Point, side: str, history: list[dict], *, uncap: bool = False) -> Point:
    probes: list[dict] = []

    def fits(batch: int) -> bool:
        probe = Point(point.seq, batch)
        subdir = "max-batch" if side == "base" else "head-max-batch"
        run_dir = job.out / subdir / probe.key
        outcome, _ = _execute_launch(replace(job, warm_up=""), probe, side, run_dir)
        probes.append({"batch": batch, "outcome": outcome, "dir": str(run_dir)})
        return outcome == FITS

    tokens = None if uncap else job.row.get("max_batch_tokens")
    start = int(job.row.get("min_batch", 1))
    limit = None if tokens is None else max(start, int(tokens) // point.seq)
    found = search_max_batch(fits, int(job.row["max_batch_probe"]), limit, start)
    print(f"[opt-mistral] {point.label} ({side}): max fitting batch = {found or f'none (<{start})'}", flush=True)
    history.append({"side": side, "seq": point.seq, "found": found, "max_batch_tokens": tokens, "probes": probes})
    return Point(point.seq, max(found, start))


def check_loss_mean_relaxed(base: Sequence[Sequence[float | None]], head: Sequence[Sequence[float | None]]) -> dict:
    """Loss-mean check supporting both ``n == 2`` (``k=9.925``) and ``n >= 3`` (delegated to reference judging)."""
    n = len(base)
    if len(head) != n or n < 2:
        raise ValueError(f"loss_mean needs >= 2 equal-sized repeats per side, got {len(base)} and {len(head)}")
    if n >= judging.MIN_REPEATS:
        return judging.check_loss_mean(base, head)
    windows = [list(series[judging.LOSS_BAND_FROM_STEP - 1 :]) for series in (*base, *head)]
    if any(not w or None in w or not all(math.isfinite(v) for v in w) for w in windows):
        return {"pass": False, "outside": ["a launch has a step with no finite value"]}
    means = [statistics.fmean(window) for window in windows]
    base_mean, head_mean = statistics.fmean(means[:n]), statistics.fmean(means[n:])
    deviation = math.sqrt((statistics.variance(means[:n]) + statistics.variance(means[n:])) / 2)
    allowed = max(judging.LOSS_MEAN_FLOOR * abs(base_mean), LOSS_MEAN_K_AT_TWO * deviation * math.sqrt(2 / n))
    outside = (
        []
        if abs(head_mean - base_mean) <= allowed
        else [
            f"head mean {head_mean:.5f} differs by {head_mean - base_mean:+.5f} from base "
            f"{base_mean:.5f} (allowed {allowed:.5f})"
        ]
    )
    return {
        "pass": not outside,
        "base_mean": base_mean,
        "head_mean": head_mean,
        "allowed": allowed,
        "outside": outside,
    }


def judge_point_flexible(
    point: Point,
    base: Sequence[dict | None],
    head: Sequence[dict | None],
    checks: Sequence[str],
    unit: str,
    *,
    repeats: int,
    warm_ups: Mapping[str, Mapping | None] | None = None,
) -> dict:
    """Judge one point at ``repeats == 1`` (preview), ``2`` (relaxed floor), or ``>= 3`` (full reference kit)."""
    if repeats >= judging.MIN_REPEATS:
        return judging.judge_point(point, base, head, checks, unit, warm_ups=warm_ups)

    gpu = unit not in CPU_UNITS
    verdict: dict = {"point": point.label, "key": point.key, "fit_problems": []}
    fitting = {side: [r for r in results if r is not None] for side, results in (("base", base), ("head", head))}
    for side, results in fitting.items():
        total = len(base if side == "base" else head)
        verdict[f"{side}_fits"] = len(results) == total
        if gpu:
            verdict[f"{side}_peak_allocated_gib"] = max((r["peak_mem_allocated_gib"] for r in results), default=None)
        if 0 < len(results) < total:
            verdict["fit_problems"].append(f"{side} fits in {len(results)} of {total} repeats")

    rates: dict[str, list[float]] = {}
    rate_key = RATE_KEYS[unit]
    for side in (s for s in SIDES if verdict[f"{s}_fits"]):
        vals = [r[rate_key] for r in fitting[side]]
        if any(v is None or v <= 0 for v in vals):
            raise ValueError(f"{point.label}: invalid {rate_key} for {side}: {vals}")
        rates[side] = vals
        verdict[f"{side}_rate"] = statistics.median(vals)
        verdict[f"{side}_repeats"] = vals
        if gpu:
            for key in ("time_to_first_step_s", "time_to_window_s"):
                items = [r.get(key) for r in fitting[side]]
                verdict[f"{side}_{key}"] = None if None in items else statistics.median(items)
        verdict[f"{side}_launches"] = [judging._repeat_record(r, unit) for r in fitting[side]]

    if verdict["fit_problems"] or len(rates) < len(SIDES):
        return verdict

    if repeats == 1:
        verdict["noise_margin"] = None
        verdict["within_noise"] = None
        verdict["speedup"] = rates["head"][0] / rates["base"][0]
    else:
        margin = judging.noise_margin(rates["base"], rates["head"])
        within = judging.is_within_noise(rates["base"], rates["head"])
        verdict["noise_margin"] = margin
        verdict["within_noise"] = within
        verdict["speedup"] = 1.0 if within else statistics.median(rates["head"]) / statistics.median(rates["base"])

    base_runs, head_runs = fitting["base"], fitting["head"]
    results: dict = (
        {"finite_loss": judging.check_finite_losses(base_runs, head_runs)}
        if gpu
        else {"inputs": judging._preparation_inputs_check(base_runs, head_runs)}
    )
    if "batch_digests" in checks:
        results |= judging._digest_and_order_checks(base_runs, head_runs)
    if "step1_loss" in checks and all(r.get("losses") for r in (*base_runs, *head_runs)):
        results["step1_loss"] = judging.check_step1_loss(
            [r["losses"][0] for r in base_runs], [r["losses"][0] for r in head_runs]
        )
    if "loss_band" in checks:
        outside = [
            f"head repeat {i + 1}: {p}"
            for i, run in enumerate(head_runs)
            for p in judging.check_loss_band([r["losses"] for r in base_runs], run["losses"], None)["outside"]
        ]
        results["loss_band"] = {"pass": not outside, "outside": outside}
    if "loss_mean" in checks and repeats >= 2:
        results["loss_mean"] = check_loss_mean_relaxed(
            [r["losses"] for r in base_runs], [r["losses"] for r in head_runs]
        )
    verdict["checks"] = results
    if gpu:
        verdict["printed"] = {"update": judging.check_update(base_runs, head_runs)}
    return verdict


def judge_row_flexible(points: Sequence[dict], *, repeats: int) -> dict:
    measured = [p for p in points if p["base_fits"] and p["head_fits"]]
    never = {side: {p["point"] for p in points if not p[f"{side}_fits"] and not p["fit_problems"]} for side in SIDES}
    failed = [f"{p['point']}: {name}" for p in measured for name, c in p["checks"].items() if not c["pass"]]
    failed += [f"{p['point']}: {problem}" for p in points for problem in p["fit_problems"]]
    failed += [
        f"{p['point']}: fits on base, not on head" for p in points if p["point"] in never["head"] and p["base_fits"]
    ]
    raw_gain = judging.geometric_mean([p["speedup"] for p in measured]) if measured else None
    if repeats == 1:
        return {
            "gain": None,
            "preview_raw_gain": raw_gain,
            "preview": True,
            "points_measured": len(measured),
            "points_outside_noise": None,
            "points_fit_on_head_only": [p["point"] for p in points if p["point"] in never["base"] - never["head"]],
            "failed": failed,
            "pass": not failed and bool(measured),
        }
    return {
        "gain": raw_gain,
        "preview": repeats < judging.MIN_REPEATS,
        "points_measured": len(measured),
        "points_outside_noise": sum(not p["within_noise"] for p in measured),
        "points_fit_on_head_only": [p["point"] for p in points if p["point"] in never["base"] - never["head"]],
        "failed": failed,
        "pass": not failed and bool(measured),
    }


def _hardware_info() -> dict:
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    return {"gpu_count": count, "gpu_name": torch.cuda.get_device_name(0) if count else "cpu"}


def _identity_hash(payload: Mapping) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]


def _run_unlocked_head_max(job: OptJob, selected: Sequence[Point], repeats: int, *, uncap: bool) -> list[dict]:
    """Probe and measure head's own largest fitting batch for every ``batch == 'max'`` point."""
    unlocked_results: list[dict] = []
    for point in selected:
        if point.batch != "max":
            continue
        history: list[dict] = []
        head_pt = _probe_max_batch(job, point, "head", history, uncap=uncap)
        runs = []
        for rep in range(repeats):
            run_dir = job.out / "unlocked-head-max" / head_pt.key / f"head-{rep + 1}"
            outcome, rec = _execute_launch(job, head_pt, "head", run_dir)
            if outcome == FITS and rec is not None:
                runs.append(rec)
        rate_key = RATE_KEYS[job.row["unit"]]
        rates = [r[rate_key] for r in runs if r.get(rate_key)]
        unlocked_results.append(
            {
                "seq": point.seq,
                "head_max_batch": head_pt.batch,
                "head_fits": len(runs) == repeats,
                "head_rate": statistics.median(rates) if rates else None,
                "head_repeats": rates,
                "head_peak_allocated_gib": max((r["peak_mem_allocated_gib"] for r in runs), default=None),
                "probes": history,
            }
        )
    return unlocked_results


def run_row(
    row_id: str,
    *,
    base: str | None,
    root_arg: str | None,
    out_arg: str | None,
    repeats: int,
    seq_lens: Sequence[int] | None,
    point_labels: Sequence[str] | None,
    timeout: float,
    probe_head_max: bool = False,
    uncap_head_max: bool = False,
    no_resume: bool = False,
) -> dict:
    started = time.monotonic()
    row = require_row(row_id)
    require_gpus(row)
    cpus = require_cpus(row)
    base_commit = resolve_base_commit(base, os.environ)
    root_path, _ = resolve_root(root_arg)
    root = ensure_outside_repo(root_path, "--root")
    root.mkdir(parents=True, exist_ok=True)
    out = ensure_outside_repo(Path(out_arg) if out_arg else root / "opt-mistral" / row["id"], "--out")
    out.mkdir(parents=True, exist_ok=True)

    selected = filter_row_points(row, seq_lens=seq_lens, point_labels=point_labels)
    lengths = sorted({p.seq for p in selected})
    base_tree = create_base_tree(REPO_ROOT, base_commit, root / "trees" / base_commit)
    base_digests = tree_file_digests(base_tree)
    data_sha256 = ensure_data(root, row, lengths, base_tree)
    head = head_state(REPO_ROOT, exclude=(root, out))
    template = (REPO_ROOT / row["config"]).read_text(encoding="utf-8")
    overrides = tuple(launch_overrides(row, yaml.safe_load(template)))
    identity = _identity_hash(
        {
            "base": base_commit,
            "head": head,
            "config_sha256": hashlib.sha256(template.encode()).hexdigest(),
            "cpus": cpus,
            "row": row["id"],
        }
    )
    job = OptJob(
        row=row,
        template=template,
        overrides=overrides,
        trees={"base": base_tree, "head": REPO_ROOT},
        root=root,
        out=out,
        timeout=timeout,
        identity=identity,
        base_digests=base_digests,
        model_dir=resolve_model_dir(row),
        resume=not no_resume,
        warm_up="point" if row["launcher"] == "preparation" else "run",
    )

    max_batch_history: list[dict] = []
    resolved = resolve_points(
        selected, functools.partial(_probe_max_batch, job, side="base", history=max_batch_history)
    )
    points = list(dict.fromkeys(resolved.values()))

    launches: dict[tuple[str, str], list[dict | None]] = {}
    for point, side, repeat in launch_plan(points, repeats):
        launches.setdefault((point.key, side), []).append(_measure_launch(job, point, side, repeat))

    judged = [
        judge_point_flexible(
            pt,
            launches[pt.key, "base"],
            launches[pt.key, "head"],
            row["checks"],
            row["unit"],
            repeats=repeats,
        )
        for pt in points
    ]
    verdict = judge_row_flexible(judged, repeats=repeats)
    unlocked = _run_unlocked_head_max(job, selected, repeats, uncap=uncap_head_max) if probe_head_max else []

    result = {
        "schema": "opt-mistral-v1",
        "row": row["id"],
        "category": row["category"],
        "model": row["model"],
        "dataset": row["dataset"],
        "base_commit": base_commit,
        "head": head,
        "hardware": _hardware_info(),
        "repeats": repeats,
        "seq_lens": lengths,
        "data_sha256": data_sha256,
        "max_batch": max_batch_history,
        "unlocked_head_max": unlocked,
        "points": judged,
        "verdict": verdict,
        "elapsed_s": round(time.monotonic() - started, 2),
    }
    (out / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _run_load_stage(row: Mapping, base_tree: Path, out: Path, repeats: int, timeout: float) -> dict:
    """Stage 2 of 4-stage ablation: BF16 eager/lazy & native static-FP8 weight load timing + parity."""
    nproc = max(1, int(row.get("nproc", 1)))
    model = row["model"]
    fp8_model = row.get("fp8_model")
    out.mkdir(parents=True, exist_ok=True)
    stage_out: dict = {"nproc": nproc, "model": model, "fp8_model": fp8_model}
    for side, tree, mode, include_fp8 in (
        ("base", base_tree, "eager", False),
        ("head", REPO_ROOT, "both", fp8_model is not None),
    ):
        json_out = out / f"{side}-load.json"
        log_path = out / f"{side}-load.log"
        launcher = (
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                f"--nproc_per_node={nproc}",
                "--master_addr=127.0.0.1",
                f"--master_port={pick_free_port()}",
            ]
            if nproc > 1
            else [sys.executable]
        )
        cmd = [
            *launcher,
            str(LOAD_BENCH_SCRIPT),
            f"--model={model['id']}",
            *([] if not model.get("revision") else [f"--revision={model['revision']}"]),
            f"--mode={mode}",
            f"--repeats={repeats}",
            "--verify-parity",
            f"--out={json_out}",
        ]
        if include_fp8 and fp8_model:
            cmd.append(f"--fp8-model={fp8_model['id']}")
            if fp8_model.get("revision"):
                cmd.append(f"--fp8-revision={fp8_model['revision']}")
        outcome = run_launch(cmd, tree, {}, log_path, timeout)
        if outcome != FITS or not json_out.is_file():
            raise RuntimeError(f"Load stage ({side}) failed ({outcome}):\n{log_tail(log_path)}")
        stage_out[side] = json.loads(json_out.read_text(encoding="utf-8"))
    return stage_out


def format_report(result: Mapping) -> str:
    """Render a compact human-readable report for a ``result.json`` payload."""
    verdict = result["verdict"]
    gain = verdict.get("gain") if verdict.get("gain") is not None else verdict.get("preview_raw_gain")
    gain_str = f"{gain:.3f}x ({gain - 1:+.1%})" if gain is not None else "n/a"
    tag = "PREVIEW" if verdict.get("preview") else ("PASS" if verdict.get("pass") else "FAIL")
    lines = [
        f"Row: {result['row']} ({result['category']}) | Repeats: {result['repeats']} | Verdict: {tag} | Gain: {gain_str}",
        f"Base: {result['base_commit'][:12]} | GPU: {result['hardware']['gpu_count']}x {result['hardware']['gpu_name']}",
        "-" * 92,
        f"{'Point':<14} {'Base rate':>12} {'Head rate':>12} {'Speedup':>10} {'Base GiB':>10} {'Head GiB':>10} "
        f"{'Checks':>10}",
    ]
    for pt in result["points"]:
        b_rate = f"{pt['base_rate']:.1f}" if pt.get("base_rate") else "-"
        h_rate = f"{pt['head_rate']:.1f}" if pt.get("head_rate") else "-"
        spd = f"{pt['speedup']:.3f}x" if pt.get("speedup") else "-"
        b_mem = f"{pt['base_peak_allocated_gib']:.2f}" if pt.get("base_peak_allocated_gib") is not None else "-"
        h_mem = f"{pt['head_peak_allocated_gib']:.2f}" if pt.get("head_peak_allocated_gib") is not None else "-"
        checks = pt.get("checks") or {}
        chk = "PASS" if checks and all(c["pass"] for c in checks.values()) else "FAIL"
        lines.append(f"{pt['point']:<14} {b_rate:>12} {h_rate:>12} {spd:>10} {b_mem:>10} {h_mem:>10} {chk:>10}")
    if result.get("unlocked_head_max"):
        lines.append("-" * 92)
        lines.append("Unlocked head max-batch ablation:")
        for item in result["unlocked_head_max"]:
            rate = f"{item['head_rate']:.1f}" if item.get("head_rate") else "-"
            mem = f"{item['head_peak_allocated_gib']:.2f}" if item.get("head_peak_allocated_gib") is not None else "-"
            lines.append(f"  seq={item['seq']}: head_max_batch={item['head_max_batch']}, rate={rate}, peak_gib={mem}")
    if verdict.get("failed"):
        lines.append("Failures: " + "; ".join(verdict["failed"]))
    return "\n".join(lines)


def cmd_list(_args) -> int:
    for row_id, row in load_rows().items():
        print(f"{row_id:<36} {row['category']:<16} {row['launcher']}:{row['nproc']}  {row['model']['id']}")
    return 0


def cmd_show(args) -> int:
    print(yaml.safe_dump(require_row(args.row), sort_keys=False))
    return 0


def cmd_data(args) -> int:
    row = require_row(args.row)
    base_commit = resolve_base_commit(args.base, os.environ)
    root_path, _ = resolve_root(args.root)
    root = ensure_outside_repo(root_path, "--root")
    root.mkdir(parents=True, exist_ok=True)
    selected = filter_row_points(row, seq_lens=parse_seq_lens(args.seq_lens))
    lengths = sorted({p.seq for p in selected})
    base_tree = create_base_tree(REPO_ROOT, base_commit, root / "trees" / base_commit)
    digests = build_data(root, row, lengths, base_tree)
    print(json.dumps(digests, indent=2, sort_keys=True))
    return 0


def cmd_run(args) -> int:
    result = run_row(
        args.row,
        base=args.base,
        root_arg=args.root,
        out_arg=args.out,
        repeats=args.repeats,
        seq_lens=parse_seq_lens(args.seq_lens),
        point_labels=parse_point_labels(args.points),
        timeout=args.timeout,
        probe_head_max=args.probe_head_max,
        uncap_head_max=args.uncap_head_max,
        no_resume=args.no_resume,
    )
    print(format_report(result), flush=True)
    return 0 if result["verdict"]["pass"] else 1


def cmd_ablate(args) -> int:
    """4-Stage Category Ablation Mode: (1) CPU prep/tok, (2) weight load, (3) fixed-batch SFT, (4) unlocked max batch."""
    stages = [s.strip() for item in args.stages for s in item.split(",") if s.strip()]
    unknown = sorted(set(stages) - set(ABLATION_STAGES))
    if unknown:
        raise SystemExit(f"Unknown ablation stage(s) {unknown}; valid: {list(ABLATION_STAGES)}")

    row = require_row(args.row)
    base_commit = resolve_base_commit(args.base, os.environ)
    root_path, _ = resolve_root(args.root)
    root = ensure_outside_repo(root_path, "--root")
    root.mkdir(parents=True, exist_ok=True)
    out = ensure_outside_repo(Path(args.out) if args.out else root / "opt-mistral" / f"ablate-{row['id']}", "--out")
    out.mkdir(parents=True, exist_ok=True)
    base_tree = create_base_tree(REPO_ROOT, base_commit, root / "trees" / base_commit)

    ablation: dict = {
        "schema": "opt-mistral-ablation-v1",
        "row": row["id"],
        "base_commit": base_commit,
        "stages": stages,
        "results": {},
    }
    if "prep" in stages:
        prep_results = {}
        for prep_row in ("ministral-3-8b-data-processing", "ministral-3-8b-tokenization"):
            prep_results[prep_row] = run_row(
                prep_row,
                base=base_commit,
                root_arg=str(root),
                out_arg=str(out / "stage1-prep" / prep_row),
                repeats=args.repeats,
                seq_lens=None,
                point_labels=None,
                timeout=args.timeout,
                no_resume=args.no_resume,
            )
        ablation["results"]["prep"] = prep_results
    if "load" in stages:
        ablation["results"]["load"] = _run_load_stage(row, base_tree, out / "stage2-load", args.repeats, args.timeout)
    if "sft" in stages or "unlocked-max" in stages:
        ablation["results"]["sft"] = run_row(
            row["id"],
            base=base_commit,
            root_arg=str(root),
            out_arg=str(out / "stage3-sft"),
            repeats=args.repeats,
            seq_lens=parse_seq_lens(args.seq_lens),
            point_labels=parse_point_labels(args.points),
            timeout=args.timeout,
            probe_head_max="unlocked-max" in stages,
            uncap_head_max=args.uncap_head_max,
            no_resume=args.no_resume,
        )
    (out / "ablation.json").write_text(json.dumps(ablation, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[opt-mistral] Wrote 4-stage ablation summary to {out / 'ablation.json'}", flush=True)
    return 0


def cmd_report(args) -> int:
    target = Path(args.path)
    result_file = target / "result.json" if target.is_dir() else target
    result = json.loads(result_file.read_text(encoding="utf-8"))
    print(format_report(result))
    return 0 if result["verdict"]["pass"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="opt-mistral interleaved benchmark & 4-stage ablation runner.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List available opt-mistral benchmark rows.").set_defaults(func=cmd_list)

    p_show = sub.add_parser("show", help="Show the resolved specification for one row.")
    p_show.add_argument("row")
    p_show.set_defaults(func=cmd_show)

    p_data = sub.add_parser("data", help="Build canonical data using base_commit.")
    p_data.add_argument("row")
    p_data.add_argument("--base", default=None)
    p_data.add_argument("--root", default=None)
    p_data.add_argument("--seq-lens", action="append", default=None)
    p_data.set_defaults(func=cmd_data)

    for name, func, desc in (
        ("run", cmd_run, "Run interleaved base vs head benchmark for a row."),
        ("ablate", cmd_ablate, "Run 4-stage category ablation (prep, load, sft, unlocked-max)."),
    ):
        p = sub.add_parser(name, help=desc)
        p.add_argument("row")
        p.add_argument("--base", default=None, help="Base git commit (defaults to competition/submission.yaml).")
        p.add_argument("--root", default=None, help="Scratch directory outside the repo tree.")
        p.add_argument("--out", default=None, help="Output directory outside the repo tree.")
        p.add_argument("--repeats", type=int, default=3, help="Measured repeats per side (1, 2, or 3+).")
        p.add_argument(
            "--seq-lens", action="append", default=None, help="Comma-separated or repeatable sequence lengths."
        )
        p.add_argument(
            "--points", action="append", default=None, help="Comma-separated point keys (e.g. 2048x1,2048xmax)."
        )
        p.add_argument("--timeout", type=float, default=LAUNCH_TIMEOUT_S, help="Per-launch timeout in seconds.")
        p.add_argument(
            "--uncap-head-max", action="store_true", help="Uncap head's max-batch search beyond max_batch_tokens."
        )
        p.add_argument("--no-resume", action="store_true", help="Re-run even if matching launch records exist.")
        if name == "run":
            p.add_argument(
                "--probe-head-max", action="store_true", help="Also probe & time head's unlocked max batch."
            )
        else:
            p.add_argument(
                "--stages",
                action="append",
                default=["prep,load,sft,unlocked-max"],
                help="Subset of stages: prep,load,sft,unlocked-max.",
            )
        p.set_defaults(func=func)

    p_rep = sub.add_parser("report", help="Format a human-readable report from result.json.")
    p_rep.add_argument("path")
    p_rep.set_defaults(func=cmd_report)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
