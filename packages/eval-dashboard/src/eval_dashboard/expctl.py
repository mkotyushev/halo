"""CLI for validating, querying, scaffolding, and summarizing sharded experiment graphs."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

from eval_dashboard.experiments_store import ExperimentGraphRepository
from eval_dashboard.loader import EvalRunRepository

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(text: str) -> str:
    slug = _SLUG_RE.sub("-", text.lower()).strip("-")
    return slug[:48] or "item"


def _auto_detect_paths(args: argparse.Namespace) -> tuple[Path, Path | None, Path | None, Path | None]:
    exp_dir = Path(args.experiments_dir).resolve()
    root = exp_dir.parent
    runs_dir = Path(args.runs_dir).resolve() if getattr(args, "runs_dir", None) else None
    if runs_dir is None and (root / "results" / "evals").is_dir():
        runs_dir = root / "results" / "evals"
    diag_dir = Path(args.diagnostics_dir).resolve() if getattr(args, "diagnostics_dir", None) else None
    if diag_dir is None and (root / "results" / "diagnostics").is_dir():
        diag_dir = root / "results" / "diagnostics"
    notes_dir = Path(args.notes_dir).resolve() if getattr(args, "notes_dir", None) else None
    if notes_dir is None and (root / "ideas").is_dir():
        notes_dir = root / "ideas"
    return exp_dir, runs_dir, diag_dir, notes_dir


def _load_repo(args: argparse.Namespace) -> ExperimentGraphRepository:
    exp_dir, runs_dir, diag_dir, notes_dir = _auto_detect_paths(args)
    eval_repo = EvalRunRepository(runs_dir=runs_dir) if runs_dir is not None else None
    return ExperimentGraphRepository(
        experiments_dir=exp_dir,
        eval_repo=eval_repo,
        diagnostics_dir=diag_dir,
        notes_dir=notes_dir,
    )


def _next_id(exp_dir: Path, kind: str) -> str:
    if kind == "direction":
        prefix, width, folder = "D", 2, exp_dir / "directions"
    else:
        prefix, width, folder = "E", 3, exp_dir / "nodes"
    highest = 0
    pat = re.compile(rf"^{prefix}(\d+)")
    if folder.is_dir():
        for path in folder.glob("*.md"):
            match = pat.match(path.name)
            if match:
                highest = max(highest, int(match.group(1)))
    return f"{prefix}{highest + 1:0{width}d}"


def _cmd_validate(args: argparse.Namespace) -> int:
    repo = _load_repo(args)
    if not repo.available:
        for err in repo.validation.errors:
            sys.stderr.write(f"ERROR: {err}\n")
        return 1
    for warn in repo.validation.warnings:
        sys.stdout.write(f"WARN: {warn}\n")
    for err in repo.validation.errors:
        sys.stderr.write(f"ERROR: {err}\n")
    if repo.validation.ok:
        sys.stdout.write(
            f"OK: {len(repo.directions)} directions, {len(repo.nodes)} nodes, "
            f"{len(repo.validation.warnings)} warning(s).\n"
        )
        return 0
    sys.stderr.write(f"FAILED: {len(repo.validation.errors)} error(s).\n")
    return 1


def _cmd_next_id(args: argparse.Namespace) -> int:
    exp_dir = Path(args.experiments_dir).resolve()
    sys.stdout.write(_next_id(exp_dir, args.kind) + "\n")
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    repo = _load_repo(args)
    if not repo.available:
        sys.stderr.write("No valid experiment graph found.\n")
        return 1
    query = args.query.strip()
    if query.upper() in repo.directions_by_id:
        rollup = next(r for r in repo.compute_direction_rollups() if r["id"] == query.upper())
        if args.json:
            sys.stdout.write(json.dumps(rollup, indent=2) + "\n")
        else:
            sys.stdout.write(
                f"{rollup['id']} — {rollup['title']} [{rollup['status']} | {rollup['scope']}]\n"
                f"Nodes: {rollup['completed_count']}/{rollup['node_count']} · Spend: ${rollup['spend_usd']:.2f}\n"
            )
            for ins in rollup["insights"]:
                sys.stdout.write(f"  - [{ins['scope']}] {ins['text']}\n")
        return 0

    node = repo.find_node(query)
    if node is None:
        sys.stderr.write(f"Not found: {query!r}\n")
        return 1
    payload = next(n for n in repo.serialize_payload()["nodes"] if n["id"] == node.id)
    if args.json:
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return 0
    sys.stdout.write(
        f"{payload['id']} ({', '.join(payload['aliases']) or 'no alias'}) — {payload['title']}\n"
        f"Direction: {payload['direction']} · Kind: {payload['kind']} · Status: {payload['status']} "
        f"· Epistemic: {payload['epistemic']} · Scope: {payload['scope']}\n"
    )
    if payload["protocol"] and payload["protocol"].get("hypothesis"):
        sys.stdout.write(f"Hypothesis: {payload['protocol']['hypothesis']}\n")
    if payload["parents"]:
        parents_str = ", ".join(f"{e['id']} ({e['rel']})" for e in payload["parents"])
        sys.stdout.write(f"Parents: {parents_str}\n")
    if payload["metrics"]:
        sys.stdout.write("Metrics:\n")
        for m in payload["metrics"].values():
            sys.stdout.write(f"  - {m['label']} ({m['key']}): {m['value']} [{m['eval_version']}, {m['source']}]\n")
    if payload["body"]:
        sys.stdout.write(f"\n{payload['body']}\n")
    return 0


def _cmd_ready(args: argparse.Namespace) -> int:
    repo = _load_repo(args)
    if not repo.available:
        sys.stderr.write("No valid experiment graph found.\n")
        return 1
    items = repo.compute_ready_queue()
    if args.json:
        sys.stdout.write(json.dumps(items, indent=2) + "\n")
        return 0
    if not items:
        sys.stdout.write("No ready or stale-eval items.\n")
        return 0
    for item in items:
        cond = f" ({'; '.join(item['conditions'])})" if item["conditions"] else ""
        sys.stdout.write(f"{item['node_id']} [{item['direction']} · {item['kind']}] {item['title']}{cond}\n")
    return 0


def _cmd_build_state(args: argparse.Namespace) -> int:
    repo = _load_repo(args)
    if not repo.available:
        for err in repo.validation.errors:
            sys.stderr.write(f"ERROR: {err}\n")
        return 1
    md = repo.render_state_markdown()
    if args.write:
        assert repo.experiments_dir is not None
        out_path = repo.experiments_dir / "STATE.md"
        out_path.write_text(md, encoding="utf-8")
        sys.stdout.write(f"Wrote {out_path}\n")
    else:
        sys.stdout.write(md)
    return 0


def _cmd_add_direction(args: argparse.Namespace) -> int:
    exp_dir = Path(args.experiments_dir).resolve()
    dir_id = args.id or _next_id(exp_dir, "direction")
    out_dir = exp_dir / "directions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{dir_id}-{_slugify(args.title)}.md"
    if out_path.exists():
        sys.stderr.write(f"File already exists: {out_path}\n")
        return 1
    cap_line = f"budget_cap_usd: {args.budget_cap}\n" if args.budget_cap is not None else "budget_cap_usd: null\n"
    stop_line = f'stop_if: "{args.stop_if}"\n' if args.stop_if else "stop_if: null\n"
    content = (
        "---\n"
        f"id: {dir_id}\n"
        f'title: "{args.title}"\n'
        f"status: {args.status}\n"
        f"scope: {args.scope}\n"
        f"{cap_line}"
        f"{stop_line}"
        "docs: []\n"
        "insights: []\n"
        "---\n\n"
        f"Research direction `{dir_id}`.\n"
    )
    out_path.write_text(content, encoding="utf-8")
    sys.stdout.write(f"Created {out_path} ({dir_id})\n")
    return 0


def _cmd_add_node(args: argparse.Namespace) -> int:
    exp_dir = Path(args.experiments_dir).resolve()
    node_id = args.id or _next_id(exp_dir, "node")
    out_dir = exp_dir / "nodes"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{node_id}-{_slugify(args.title)}.md"
    if out_path.exists():
        sys.stderr.write(f"File already exists: {out_path}\n")
        return 1
    parent_lines = "\n".join(f'  - {{id: {p}, rel: builds_on, note: ""}}' for p in (args.parent or []))
    parents_block = f"parents:\n{parent_lines}\n" if parent_lines else "parents: []\n"
    content = (
        "---\n"
        f"id: {node_id}\n"
        "aliases: []\n"
        f"direction: {args.direction}\n"
        f"kind: {args.kind}\n"
        f"scope: {args.scope}\n"
        f"status: {args.status}\n"
        "epistemic: open\n"
        f'title: "{args.title}"\n'
        f'created: "{date.today().isoformat()}"\n'
        f"{parents_block}"
        "protocol:\n"
        f'  hypothesis: "{args.hypothesis or ""}"\n'
        f"  control: {args.control or 'null'}\n"
        '  data_split: ""\n'
        '  primary_metric: ""\n'
        "  confounder_risks: []\n"
        "  rescue_attempt: 0\n"
        "eval_runs: []\n"
        "metric_refs: {}\n"
        "docs: []\n"
        "---\n"
    )
    out_path.write_text(content, encoding="utf-8")
    sys.stdout.write(f"Created {out_path} ({node_id})\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argparse parser for `expctl`."""
    parser = argparse.ArgumentParser(description="Validate, query, and maintain sharded experiment graphs.")
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=Path("experiments"),
        help="Path to experiments/ directory containing project.yaml, directions/, and nodes/.",
    )
    parser.add_argument("--runs-dir", type=Path, default=None, help="Optional results/evals directory.")
    parser.add_argument("--diagnostics-dir", type=Path, default=None, help="Optional results/diagnostics directory.")
    parser.add_argument("--notes-dir", type=Path, default=None, help="Optional ideas/ markdown notes directory.")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("validate", help="Validate schema, references, acyclicity, and bound artifacts.")

    p_next = sub.add_parser("next-id", help="Preview the next monotonic E### or D## ID.")
    p_next.add_argument("--kind", choices=("node", "direction"), default="node")

    p_show = sub.add_parser("show", help="Show one node or direction by ID or alias.")
    p_show.add_argument("query", type=str)
    p_show.add_argument("--json", action="store_true")

    p_ready = sub.add_parser("ready", help="List unblocked planned/conditional nodes and stale-eval nodes.")
    p_ready.add_argument("--json", action="store_true")

    p_state = sub.add_parser("build-state", help="Generate compact one-screen STATE.md.")
    p_state.add_argument("--write", action="store_true", help="Write directly to <experiments-dir>/STATE.md.")

    p_dir = sub.add_parser("add-direction", help="Scaffold a new D## direction markdown file.")
    p_dir.add_argument("--title", required=True)
    p_dir.add_argument("--id", default=None)
    p_dir.add_argument("--status", default="active")
    p_dir.add_argument("--scope", default="agnostic")
    p_dir.add_argument("--budget-cap", type=float, default=None)
    p_dir.add_argument("--stop-if", default=None)

    p_node = sub.add_parser("add-node", help="Scaffold a new E### experiment/probe markdown file.")
    p_node.add_argument("--direction", required=True)
    p_node.add_argument("--title", required=True)
    p_node.add_argument("--id", default=None)
    p_node.add_argument("--kind", default="train")
    p_node.add_argument("--status", default="planned")
    p_node.add_argument("--scope", default="agnostic")
    p_node.add_argument("--parent", action="append", default=[])
    p_node.add_argument("--control", default=None)
    p_node.add_argument("--hypothesis", default="")

    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point for the `expctl` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "validate": _cmd_validate,
        "next-id": _cmd_next_id,
        "show": _cmd_show,
        "ready": _cmd_ready,
        "build-state": _cmd_build_state,
        "add-direction": _cmd_add_direction,
        "add-node": _cmd_add_node,
    }
    raise SystemExit(dispatch[args.command](args))


if __name__ == "__main__":
    main()
