"""Loading, validation, metric binding, frontier computation, and STATE.md rendering for experiment graphs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from eval_dashboard.catalog import TASK_BY_ID
from eval_dashboard.experiments_schema import (
    DiagnosticSidecar,
    DirectionRecord,
    ExperimentRecord,
    ProjectConfig,
)
from eval_dashboard.loader import EvalRunRepository

_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n(.*))?\Z", re.DOTALL)
_PATH_TOKEN_RE = re.compile(r"([^\.\[\]]+)|\[(-?\d+)\]|\[(?:'([^']+)'|\"([^\"]+)\")\]")

COMPOSITE_LABELS: dict[str, tuple[str, str]] = {
    "tier1_perception": ("Tier 1", "pct"),
    "tier2_fresh": ("Tier 2", "pct"),
    "vision_overall": ("Vision", "pct"),
    "general_retention": ("Retention", "pct"),
    "all_tasks_avg": ("All-11", "pct"),
}


def parse_markdown_frontmatter(path: Path) -> tuple[dict[str, Any], str]:
    """Read a YAML-frontmatter Markdown file and return `(frontmatter, body)`."""
    text = path.read_text(encoding="utf-8-sig")
    match = _FRONTMATTER_RE.match(text)
    if match is None:
        raise ValueError(f"{path}: missing YAML frontmatter delimited by '---'")
    raw_yaml, body = match.group(1), match.group(2) or ""
    parsed = yaml.safe_load(raw_yaml)
    if not isinstance(parsed, dict):
        raise ValueError(f"{path}: YAML frontmatter must parse to a mapping")
    return parsed, body.strip()


def resolve_json_path(payload: Any, path_expr: str) -> Any:
    """Resolve dot/index JSON path expression (e.g. `b2_b5.sam3.post_proj_r2` or `eval_history[-1].rel_l2`)."""
    current: Any = payload
    tokens = list(_PATH_TOKEN_RE.finditer(path_expr))
    if not tokens:
        raise KeyError(f"Empty JSON path expression: {path_expr!r}")
    for token in tokens:
        key = token.group(1) or token.group(3) or token.group(4)
        idx = token.group(2)
        if key is not None:
            if not isinstance(current, dict) or key not in current:
                raise KeyError(f"Key {key!r} not found while resolving {path_expr!r}")
            current = current[key]
        else:
            pos = int(idx)
            if not isinstance(current, list):
                raise KeyError(f"Expected list for [{pos}] while resolving {path_expr!r}")
            current = current[pos]
    return current


def _find_cycle(adjacency: dict[str, list[str]]) -> list[str] | None:
    """Return a cycle path if `adjacency` (node -> parents) contains a directed cycle, else None."""
    state: dict[str, int] = {}
    stack: list[str] = []

    def dfs(node: str) -> list[str] | None:
        state[node] = 1
        stack.append(node)
        for nxt in adjacency.get(node, []):
            if nxt not in adjacency:
                continue
            nxt_state = state.get(nxt, 0)
            if nxt_state == 1:
                idx = stack.index(nxt)
                return stack[idx:] + [nxt]
            if nxt_state == 0:
                found = dfs(nxt)
                if found is not None:
                    return found
        stack.pop()
        state[node] = 2
        return None

    for node_id in sorted(adjacency):
        if state.get(node_id, 0) == 0:
            found = dfs(node_id)
            if found is not None:
                return found
    return None


@dataclass
class ResolvedMetric:
    """One bound metric value attached to an experiment node."""

    key: str
    label: str
    value: float | int | str
    fmt: str
    eval_version: str
    source: str
    higher_is_better: bool = True
    external: bool = False
    run_id: str | None = None
    task_id: str | None = None
    checkpoint: str | None = None


@dataclass
class ValidationReport:
    """Result of validating an experiment store against schema, graph, and artifact invariants."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Return True when zero hard errors were detected."""
        return not self.errors


class ExperimentGraphRepository:
    """Loads, validates, binds, and summarizes a sharded experiment-graph directory."""

    def __init__(
        self,
        *,
        experiments_dir: Path | None,
        eval_repo: EvalRunRepository | None = None,
        diagnostics_dir: Path | None = None,
        notes_dir: Path | None = None,
    ) -> None:
        self.experiments_dir = experiments_dir
        self.eval_repo = eval_repo
        self.diagnostics_dir = diagnostics_dir
        self.notes_dir = notes_dir

        self.project: ProjectConfig | None = None
        self.directions: list[DirectionRecord] = []
        self.directions_by_id: dict[str, DirectionRecord] = {}
        self.nodes: list[ExperimentRecord] = []
        self.nodes_by_id: dict[str, ExperimentRecord] = {}
        self.alias_index: dict[str, str] = {}
        self.run_to_experiment: dict[str, dict[str, str]] = {}
        self.diagnostic_cache: dict[str, Any] = {}
        self.sidecars_by_experiment: dict[str, list[tuple[str, DiagnosticSidecar]]] = {}
        self.resolved_metrics: dict[str, dict[str, ResolvedMetric]] = {}
        self.resolved_checkpoints: dict[str, list[dict[str, Any]]] = {}
        self.root_base_by_node: dict[str, str | None] = {}
        self.validation: ValidationReport = ValidationReport()
        self.reload()

    @property
    def available(self) -> bool:
        """Return True when a valid experiments directory is configured and loaded."""
        return self.project is not None

    def reload(self) -> None:
        """Reload project.yaml, directions, nodes, diagnostic files, and derived indices."""
        self.project = None
        self.directions = []
        self.directions_by_id = {}
        self.nodes = []
        self.nodes_by_id = {}
        self.alias_index = {}
        self.run_to_experiment = {}
        self.diagnostic_cache = {}
        self.sidecars_by_experiment = {}
        self.resolved_metrics = {}
        self.resolved_checkpoints = {}
        self.root_base_by_node = {}
        self.validation = ValidationReport()

        if self.experiments_dir is None or not self.experiments_dir.is_dir():
            return

        project_path = self.experiments_dir / "project.yaml"
        if not project_path.is_file():
            self.validation.errors.append(f"Missing {project_path}")
            return

        try:
            raw_proj = yaml.safe_load(project_path.read_text(encoding="utf-8-sig")) or {}
            self.project = ProjectConfig.model_validate(raw_proj)
        except Exception as exc:
            self.validation.errors.append(f"{project_path}: {exc}")
            return

        self._load_directions()
        self._load_nodes()
        self._load_diagnostics()
        self._validate_references_and_cycles()
        self._resolve_root_bases()
        self._bind_all_metrics()

    def _load_directions(self) -> None:
        assert self.experiments_dir is not None
        dir_root = self.experiments_dir / "directions"
        if not dir_root.is_dir():
            return
        for path in sorted(dir_root.glob("*.md")):
            try:
                fm, body = parse_markdown_frontmatter(path)
                fm["body"] = body
                fm["source_path"] = path.relative_to(self.experiments_dir).as_posix()
                rec = DirectionRecord.model_validate(fm)
            except Exception as exc:
                self.validation.errors.append(f"{path.name}: {exc}")
                continue
            if rec.id in self.directions_by_id:
                self.validation.errors.append(f"Duplicate direction id {rec.id} in {path.name}")
                continue
            self.directions.append(rec)
            self.directions_by_id[rec.id] = rec
        self.directions.sort(key=lambda d: d.id)

    def _load_nodes(self) -> None:
        assert self.experiments_dir is not None
        node_root = self.experiments_dir / "nodes"
        if not node_root.is_dir():
            return
        for path in sorted(node_root.glob("*.md")):
            try:
                fm, body = parse_markdown_frontmatter(path)
                fm["body"] = body
                fm["source_path"] = path.relative_to(self.experiments_dir).as_posix()
                rec = ExperimentRecord.model_validate(fm)
            except Exception as exc:
                self.validation.errors.append(f"{path.name}: {exc}")
                continue
            if rec.id in self.nodes_by_id:
                self.validation.errors.append(f"Duplicate experiment id {rec.id} in {path.name}")
                continue
            self.nodes.append(rec)
            self.nodes_by_id[rec.id] = rec
            for alias in rec.aliases:
                norm = alias.strip().lower()
                if norm and norm in self.alias_index and self.alias_index[norm] != rec.id:
                    self.validation.warnings.append(
                        f"Alias {alias!r} maps to both {self.alias_index[norm]} and {rec.id}"
                    )
                elif norm:
                    self.alias_index[norm] = rec.id
            for binding in rec.eval_runs:
                self.run_to_experiment[binding.run_id] = {
                    "id": rec.id,
                    "title": rec.title,
                    "direction": rec.direction,
                }
        self.nodes.sort(key=lambda n: n.id)

    def _load_diagnostics(self) -> None:
        if self.diagnostics_dir is None or not self.diagnostics_dir.is_dir():
            return
        for path in sorted(self.diagnostics_dir.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, json.JSONDecodeError) as exc:
                self.validation.warnings.append(f"Diagnostics file {path.name} unreadable: {exc}")
                continue
            self.diagnostic_cache[path.name] = payload
            if isinstance(payload, dict) and payload.get("schema") == "halo.diagnostic/1":
                try:
                    sidecar = DiagnosticSidecar.model_validate(payload)
                except Exception as exc:
                    self.validation.errors.append(f"Invalid halo.diagnostic/1 sidecar {path.name}: {exc}")
                    continue
                self.sidecars_by_experiment.setdefault(sidecar.experiment_id, []).append((path.name, sidecar))

    def _validate_references_and_cycles(self) -> None:
        assert self.project is not None
        if self.project.active_base and self.project.active_base not in self.nodes_by_id:
            self.validation.errors.append(f"project.yaml active_base {self.project.active_base!r} not found")
        for target_id in self.project.active_targets:
            if target_id not in self.nodes_by_id:
                self.validation.errors.append(f"project.yaml active_targets {target_id!r} not found")
        for ver in self.project.eval_versions:
            if ver.introduced_by and ver.introduced_by not in self.nodes_by_id:
                self.validation.errors.append(
                    f"eval_versions.{ver.id}.introduced_by {ver.introduced_by!r} not found"
                )

        for d in self.directions:
            for ins in d.insights:
                for ev_id in ins.evidence:
                    if ev_id not in self.nodes_by_id:
                        self.validation.errors.append(f"{d.id}: insight references unknown node {ev_id}")
                if ins.doc:
                    self._check_doc_path(f"{d.id} insight", ins.doc)
            for doc in d.docs:
                self._check_doc_path(d.id, doc)

        research_adj: dict[str, list[str]] = {}
        model_adj: dict[str, list[str]] = {}
        for node in self.nodes:
            if node.direction not in self.directions_by_id:
                self.validation.errors.append(f"{node.id}: unknown direction {node.direction}")
            if node.scope.startswith("model:"):
                ref_model = node.scope.split(":", 1)[1]
                if ref_model not in self.nodes_by_id:
                    self.validation.errors.append(f"{node.id}: scope references unknown model {ref_model}")
            research_adj[node.id] = [edge.id for edge in node.parents]
            for edge in node.parents:
                if edge.id not in self.nodes_by_id:
                    self.validation.errors.append(f"{node.id}: parent {edge.id} not found")
            if node.model_lineage is not None:
                model_adj[node.id] = list(node.model_lineage.parents)
                for mp in node.model_lineage.parents:
                    if mp not in self.nodes_by_id:
                        self.validation.errors.append(f"{node.id}: model_lineage parent {mp} not found")
            if node.protocol and node.protocol.control and node.protocol.control not in self.nodes_by_id:
                self.validation.errors.append(f"{node.id}: protocol.control {node.protocol.control} not found")
            for doc in node.docs:
                self._check_doc_path(node.id, doc)

        r_cycle = _find_cycle(research_adj)
        if r_cycle is not None:
            self.validation.errors.append(f"Cycle detected in Research Graph: {' -> '.join(r_cycle)}")
        m_cycle = _find_cycle(model_adj)
        if m_cycle is not None:
            self.validation.errors.append(f"Cycle detected in Model Genealogy Graph: {' -> '.join(m_cycle)}")

    def _check_doc_path(self, owner: str, doc_ref: str) -> None:
        if self.notes_dir is None:
            return
        rel_str = doc_ref.split("#", 1)[0].strip()
        if not rel_str:
            return
        candidates = [self.notes_dir / rel_str]
        if rel_str.startswith(f"{self.notes_dir.name}/") or self.notes_dir.parent.is_dir():
            candidates.append(self.notes_dir.parent / rel_str)
        if not any(cand.is_file() for cand in candidates):
            self.validation.warnings.append(f"{owner}: linked doc not found: {rel_str}")

    def _resolve_root_bases(self) -> None:
        """Walk model_lineage (and fallback scope) to determine each node's root base model."""

        def resolve_one(node_id: str, seen: set[str]) -> str | None:
            if node_id in seen:
                return None
            seen.add(node_id)
            node = self.nodes_by_id.get(node_id)
            if node is None:
                return None
            if node.kind == "base":
                return node.id
            if node.model_lineage and node.model_lineage.parents:
                for pid in node.model_lineage.parents:
                    pnode = self.nodes_by_id.get(pid)
                    if pnode and pnode.kind == "base" and pnode.role == "target":
                        return pnode.id
                for pid in node.model_lineage.parents:
                    base = resolve_one(pid, seen)
                    if base is not None:
                        return base
            if node.scope.startswith("model:"):
                ref = node.scope.split(":", 1)[1]
                if ref in self.nodes_by_id:
                    return ref
            return None

        for node in self.nodes:
            self.root_base_by_node[node.id] = resolve_one(node.id, set())

    def _bind_all_metrics(self) -> None:
        assert self.project is not None
        default_ev = self.project.active_eval_version

        for node in self.nodes:
            metrics: dict[str, ResolvedMetric] = {}

            # 1. Bind eval runs (merging e.g. 11-task + _rf_odv2 companion folders cleanly).
            for binding in node.eval_runs:
                ev = binding.eval_version or default_ev
                if self.eval_repo is None:
                    continue
                run = self.eval_repo.runs_by_id.get(binding.run_id)
                if run is None:
                    self.validation.errors.append(
                        f"{node.id}: bound eval_run {binding.run_id!r} not found in {self.eval_repo.runs_dir}"
                    )
                    continue
                run_ev = str(run.summary.get("eval_version") or ev)
                for comp_key, comp_val in run.composites.items():
                    label, fmt = COMPOSITE_LABELS.get(comp_key, (comp_key, "pct"))
                    # Prefer full 11-task runs over partial companion runs for shared composites.
                    existing = metrics.get(comp_key)
                    if existing is not None and run.is_partial and existing.run_id != run.run_id:
                        continue
                    metrics[comp_key] = ResolvedMetric(
                        key=comp_key,
                        label=label,
                        value=comp_val,
                        fmt=fmt,
                        eval_version=run_ev,
                        source=f"eval:{run.run_id}",
                        higher_is_better=True,
                        run_id=run.run_id,
                        checkpoint=binding.checkpoint,
                    )
                for task_id, task_vals in run.task_scores.items():
                    spec = TASK_BY_ID.get(task_id)
                    if spec is None:
                        continue
                    primary = task_vals.get(spec.primary_metric)
                    if primary is None:
                        continue
                    metrics[task_id] = ResolvedMetric(
                        key=task_id,
                        label=spec.short_label,
                        value=primary,
                        fmt="pct",
                        eval_version=run_ev,
                        source=f"eval:{run.run_id}/{task_id}",
                        higher_is_better=True,
                        run_id=run.run_id,
                        task_id=task_id,
                        checkpoint=binding.checkpoint,
                    )

            # 2. Bind auto-discovered halo.diagnostic/1 sidecars.
            for filename, sidecar in self.sidecars_by_experiment.get(node.id, []):
                ev = sidecar.eval_version or default_ev
                for m_key, m_val in sidecar.metrics.items():
                    metrics[m_key] = ResolvedMetric(
                        key=m_key,
                        label=m_key.replace("_", " "),
                        value=m_val,
                        fmt="num" if isinstance(m_val, int | float) else "text",
                        eval_version=ev,
                        source=f"diagnostic:{filename}",
                        checkpoint=sidecar.checkpoint,
                    )

            # 3. Bind legacy diagnostic metric_refs (`file.json::path.to.value`).
            for m_key, ref_spec in node.metric_refs.items():
                val = self._resolve_metric_ref(node.id, m_key, ref_spec.ref)
                if val is None:
                    continue
                metrics[m_key] = ResolvedMetric(
                    key=m_key,
                    label=ref_spec.label or m_key.replace("_", " "),
                    value=val,
                    fmt=ref_spec.fmt,
                    eval_version=ref_spec.eval_version or default_ev,
                    source=f"diagnostic:{ref_spec.ref}",
                    higher_is_better=ref_spec.higher_is_better,
                    checkpoint=ref_spec.checkpoint,
                )

            # 4. Bind explicit external manual metrics (marked external=True).
            for m_key, manual in node.manual_metrics.items():
                if m_key in metrics:
                    continue
                metrics[m_key] = ResolvedMetric(
                    key=m_key,
                    label=manual.label or m_key.replace("_", " "),
                    value=manual.value,
                    fmt=manual.fmt,
                    eval_version=manual.eval_version or default_ev,
                    source=manual.source or "external",
                    external=manual.external,
                )

            self.resolved_metrics[node.id] = metrics

            # 5. Bind nested checkpoint sub-records.
            ckpts_out: list[dict[str, Any]] = []
            for ckpt in node.checkpoints:
                ckpt_metrics: dict[str, Any] = {}
                for m_key, ref_str in ckpt.metric_refs.items():
                    val = self._resolve_metric_ref(f"{node.id}@{ckpt.label}", m_key, ref_str)
                    if val is not None:
                        ckpt_metrics[m_key] = val
                ckpts_out.append(
                    {
                        "label": ckpt.label,
                        "step": ckpt.step,
                        "eval_runs": list(ckpt.eval_runs),
                        "metrics": ckpt_metrics,
                        "note": ckpt.note,
                    }
                )
            self.resolved_checkpoints[node.id] = ckpts_out

    def _resolve_metric_ref(self, owner: str, metric_key: str, ref_expr: str) -> Any:
        if "::" not in ref_expr:
            self.validation.errors.append(f"{owner}.{metric_key}: metric_ref must use 'file.json::path', got {ref_expr!r}")
            return None
        filename, path_expr = ref_expr.split("::", 1)
        if self.diagnostics_dir is None:
            return None
        payload = self.diagnostic_cache.get(filename)
        if payload is None:
            self.validation.errors.append(f"{owner}.{metric_key}: diagnostic file {filename!r} not found")
            return None
        try:
            return resolve_json_path(payload, path_expr)
        except (KeyError, IndexError, TypeError) as exc:
            self.validation.errors.append(f"{owner}.{metric_key}: failed to resolve {ref_expr!r} ({exc})")
            return None

    def find_node(self, query: str) -> ExperimentRecord | None:
        """Resolve an experiment node by exact ID (case-insensitive) or registered alias."""
        q = query.strip()
        if not q:
            return None
        upper = q.upper()
        if upper in self.nodes_by_id:
            return self.nodes_by_id[upper]
        alias_hit = self.alias_index.get(q.lower())
        if alias_hit:
            return self.nodes_by_id.get(alias_hit)
        return None

    def _compute_delta(
        self,
        node_id: str,
        ref_id: str | None,
        metric_key: str,
    ) -> dict[str, Any] | None:
        """Compute apples-to-apples delta only when both sides share eval_version and numeric values."""
        if not ref_id or ref_id == node_id:
            return None
        m_cur = self.resolved_metrics.get(node_id, {}).get(metric_key)
        m_ref = self.resolved_metrics.get(ref_id, {}).get(metric_key)
        if m_cur is None or m_ref is None:
            return None
        if not isinstance(m_cur.value, int | float) or not isinstance(m_ref.value, int | float):
            return None
        if m_cur.eval_version != m_ref.eval_version:
            return {
                "vs": ref_id,
                "version_mismatch": True,
                "cur_version": m_cur.eval_version,
                "ref_version": m_ref.eval_version,
                "diff": None,
            }
        return {
            "vs": ref_id,
            "version_mismatch": False,
            "diff": float(m_cur.value) - float(m_ref.value),
            "eval_version": m_cur.eval_version,
        }

    def compute_frontiers(self) -> dict[str, Any]:
        """Compute active-base best, per-base-model champions, and per-niche MAP-Elites champions."""
        if self.project is None:
            return {"active_base": None, "per_base": [], "niches": []}

        active_ev = self.project.active_eval_version
        primary = self.project.primary_metric

        def numeric_score(node_id: str, metric_key: str, req_ev: str | None) -> float | None:
            m = self.resolved_metrics.get(node_id, {}).get(metric_key)
            if m is None or not isinstance(m.value, int | float):
                return None
            if req_ev and m.eval_version != req_ev:
                return None
            return float(m.value)

        # Per-base-model frontier (only trained/merged models competing on primary metric).
        base_nodes = [n for n in self.nodes if n.kind == "base"]
        per_base: list[dict[str, Any]] = []
        for base in base_nodes:
            candidates: list[tuple[float, ExperimentRecord]] = []
            for node in self.nodes:
                if node.kind not in ("base", "train", "merge"):
                    continue
                if node.epistemic == "confounded":
                    continue
                if self.root_base_by_node.get(node.id) != base.id:
                    continue
                score = numeric_score(node.id, primary, active_ev)
                if score is not None:
                    candidates.append((score, node))
            if not candidates:
                continue
            candidates.sort(key=lambda pair: pair[0], reverse=True)
            best_score, best_node = candidates[0]
            base_score = numeric_score(base.id, primary, active_ev)
            per_base.append(
                {
                    "base_id": base.id,
                    "base_title": base.title,
                    "role": base.role,
                    "best_node_id": best_node.id,
                    "best_title": best_node.title,
                    "metric": primary,
                    "score": best_score,
                    "base_score": base_score,
                    "delta_vs_base": (best_score - base_score) if base_score is not None else None,
                    "is_active_base": base.id == self.project.active_base,
                }
            )

        # Per-niche MAP-Elites frontier (preserving stepping stones on specialized capability axes).
        niches: list[dict[str, Any]] = []
        active_base_id = self.project.active_base
        for axis in self.project.frontier_axes:
            axis_ev = axis.eval_version
            ranked: list[tuple[float, ExperimentRecord, ResolvedMetric]] = []
            for node in self.nodes:
                if node.kind not in axis.include_kinds:
                    continue
                if node.epistemic == "confounded":
                    continue
                # Exclude external reference bases (like Qwen3.8-27B) from our own trained-model niches
                # unless the node belongs to the active target family or is a probe/train/merge.
                if node.kind == "base" and node.role == "reference":
                    continue
                m = self.resolved_metrics.get(node.id, {}).get(axis.metric)
                if m is None or not isinstance(m.value, int | float):
                    continue
                if axis_ev and m.eval_version != axis_ev:
                    continue
                ranked.append((float(m.value), node, m))
            if not ranked:
                continue
            ranked.sort(key=lambda item: item[0], reverse=axis.higher_is_better)
            best_val, best_node, best_metric = ranked[0]
            delta = self._compute_delta(best_node.id, active_base_id, axis.metric)
            niches.append(
                {
                    "axis_id": axis.id,
                    "label": axis.label,
                    "metric": axis.metric,
                    "fmt": axis.fmt,
                    "node_id": best_node.id,
                    "node_title": best_node.title,
                    "epistemic": best_node.epistemic,
                    "value": best_val,
                    "eval_version": best_metric.eval_version,
                    "delta_vs_active_base": delta,
                }
            )

        active_entry = next((row for row in per_base if row["is_active_base"]), None)
        return {
            "active_base": active_entry,
            "per_base": per_base,
            "niches": niches,
        }

    def compute_ready_queue(self) -> list[dict[str, Any]]:
        """Return unblocked planned runs, triggered conditional runs, and stale-eval frontier nodes."""
        if self.project is None:
            return []
        items: list[dict[str, Any]] = []
        for node in self.nodes:
            if node.status in ("planned", "conditional"):
                unmet = [
                    e.id
                    for e in node.parents
                    if e.id in self.nodes_by_id and self.nodes_by_id[e.id].status != "completed"
                ]
                if not unmet:
                    conds = [e.condition for e in node.parents if e.rel == "triggers_if" and e.condition]
                    items.append(
                        {
                            "kind": "conditional_ready" if node.status == "conditional" else "planned_ready",
                            "node_id": node.id,
                            "direction": node.direction,
                            "title": node.title,
                            "conditions": conds,
                            "hypothesis": node.protocol.hypothesis if node.protocol else "",
                        }
                    )
            elif (
                node.status == "completed"
                and node.epistemic in ("verified_win", "stepping_stone")
                and node.kind in ("train", "merge")
                and node.eval_runs
            ):
                versions = {
                    m.eval_version
                    for m in self.resolved_metrics.get(node.id, {}).values()
                    if m.source.startswith("eval:")
                }
                if versions and self.project.active_eval_version not in versions:
                    items.append(
                        {
                            "kind": "needs_reeval",
                            "node_id": node.id,
                            "direction": node.direction,
                            "title": node.title,
                            "conditions": [
                                f"Has eval {sorted(versions)}; active is {self.project.active_eval_version}"
                            ],
                            "hypothesis": "",
                        }
                    )
        return items

    def compute_direction_rollups(self) -> list[dict[str, Any]]:
        """Aggregate node counts, spend, rescue counts, and local frontier per Direction."""
        if self.project is None:
            return []
        primary = self.project.primary_metric
        active_ev = self.project.active_eval_version
        active_base = self.nodes_by_id.get(self.project.active_base) if self.project.active_base else None
        active_family = active_base.family if active_base else None

        rollups: list[dict[str, Any]] = []
        for d in self.directions:
            members = [n for n in self.nodes if n.direction == d.id]
            spend = sum(float(n.cost_usd or 0.0) for n in members)
            wins = sum(1 for n in members if n.epistemic == "verified_win")
            stones = sum(1 for n in members if n.epistemic == "stepping_stone")
            rescues = sum(int(n.protocol.rescue_attempt) for n in members if n.protocol)
            completed = sum(1 for n in members if n.status == "completed")
            planned = sum(1 for n in members if n.status in ("planned", "conditional"))

            # Best local node on primary metric.
            best_local: tuple[float, ExperimentRecord] | None = None
            for n in members:
                if n.kind == "base" and n.role == "reference":
                    continue
                m = self.resolved_metrics.get(n.id, {}).get(primary)
                if m is None or not isinstance(m.value, int | float) or m.eval_version != active_ev:
                    continue
                if best_local is None or float(m.value) > best_local[0]:
                    best_local = (float(m.value), n)

            scope_match = self._scope_matches_active(d.scope, self.project.active_base, active_family)
            rollups.append(
                {
                    "id": d.id,
                    "title": d.title,
                    "status": d.status,
                    "scope": d.scope,
                    "scope_matches_active": scope_match,
                    "budget_cap_usd": d.budget_cap_usd,
                    "spend_usd": round(spend, 2),
                    "stop_if": d.stop_if,
                    "docs": list(d.docs),
                    "insights": [
                        {
                            "text": ins.text,
                            "scope": ins.scope,
                            "scope_matches_active": self._scope_matches_active(
                                ins.scope, self.project.active_base, active_family
                            ),
                            "evidence": list(ins.evidence),
                            "doc": ins.doc,
                        }
                        for ins in d.insights
                    ],
                    "body": d.body,
                    "node_count": len(members),
                    "completed_count": completed,
                    "planned_count": planned,
                    "wins_count": wins,
                    "stepping_stones_count": stones,
                    "rescue_count": rescues,
                    "frontier_node_id": best_local[1].id if best_local else None,
                    "frontier_score": best_local[0] if best_local else None,
                }
            )
        return rollups

    @staticmethod
    def _scope_matches_active(scope: str, active_base: str | None, active_family: str | None) -> bool:
        if scope == "agnostic" or active_base is None:
            return True
        if scope == f"model:{active_base}":
            return True
        return bool(active_family and scope == f"family:{active_family}")

    def render_state_markdown(self) -> str:
        """Deterministically compile a compact, one-screen STATE.md digest from the graph."""
        if self.project is None:
            return "# Project State\n\nNo experiment graph configured.\n"

        frontiers = self.compute_frontiers()
        rollups = self.compute_direction_rollups()
        ready = self.compute_ready_queue()
        active_base = self.nodes_by_id.get(self.project.active_base) if self.project.active_base else None
        active_family = active_base.family if active_base else None

        lines: list[str] = [
            f"# Project State — {self.project.title}",
            "",
            "> Auto-generated by `expctl build-state`. Do not hand-edit.",
            "",
            f"- **Active Base:** `{active_base.id}` ({active_base.title})" if active_base else "- **Active Base:** none",
            f"- **Active Eval Version:** `{self.project.active_eval_version}` · **Primary Metric:** `{self.project.primary_metric}`",
            f"- **Nodes:** {len(self.nodes)} across {len(self.directions)} directions · **Total Spend:** ${sum(r['spend_usd'] for r in rollups):.2f}",
            "",
            "## Next Queue (Unblocked Planned / Conditional / Re-eval)",
            "",
        ]

        if ready:
            for item in ready:
                cond = f" — *{'; '.join(item['conditions'])}*" if item["conditions"] else ""
                lines.append(f"- `{item['node_id']}` (`{item['direction']}`, `{item['kind']}`): {item['title']}{cond}")
        else:
            lines.append("- None currently queued.")

        lines.extend(
            [
                "",
                "## Frontier & Niche Champions",
                "",
                "| Axis / Niche | Champion | Verdict | Score | Δ vs Active Base | Eval |",
                "|---|---|---|---:|---:|---|",
            ]
        )

        def fmt_val(val: float | int | str, fmt: str) -> str:
            if not isinstance(val, int | float):
                return str(val)
            if fmt == "pct":
                return f"{val * 100:.2f}%"
            if fmt == "int":
                return f"{int(val)}"
            return f"{val:.4f}"

        def fmt_delta_str(delta_obj: dict[str, Any] | None, fmt: str) -> str:
            if not delta_obj:
                return "—"
            if delta_obj.get("version_mismatch"):
                return f"{delta_obj['cur_version']}≠{delta_obj['ref_version']}"
            diff = delta_obj.get("diff")
            if diff is None:
                return "—"
            if fmt == "pct":
                return f"{diff * 100:+.2f} pp"
            return f"{diff:+.4f}"

        for niche in frontiers["niches"]:
            lines.append(
                f"| {niche['label']} | `{niche['node_id']}` {niche['node_title']} | `{niche['epistemic']}` "
                f"| {fmt_val(niche['value'], niche['fmt'])} | {fmt_delta_str(niche['delta_vs_active_base'], niche['fmt'])} "
                f"| `{niche['eval_version']}` |"
            )

        lines.extend(
            [
                "",
                "## Directions",
                "",
                "| ID | Direction | Status | Scope | Nodes | Spend / Cap | Frontier |",
                "|---|---|---|---|---:|---:|---|",
            ]
        )
        for r in rollups:
            cap = f"${r['spend_usd']:.2f} / ${r['budget_cap_usd']:.0f}" if r["budget_cap_usd"] is not None else f"${r['spend_usd']:.2f}"
            fr = f"`{r['frontier_node_id']}` ({r['frontier_score'] * 100:.2f}%)" if r["frontier_node_id"] else "—"
            lines.append(
                f"| `{r['id']}` | {r['title']} | `{r['status']}` | `{r['scope']}` | {r['completed_count']}/{r['node_count']} | {cap} | {fr} |"
            )

        lines.extend(["", "## Key Verified Insights", ""])
        for d in self.directions:
            for ins in d.insights:
                active_tag = (
                    ""
                    if self._scope_matches_active(ins.scope, self.project.active_base, active_family)
                    else " *(other model/family)*"
                )
                ev_str = ", ".join(f"`{e}`" for e in ins.evidence)
                suffix = f" ({ev_str})" if ev_str else ""
                lines.append(f"- **[{d.id} · {ins.scope}]** {ins.text}{suffix}{active_tag}")

        revivable = [n for n in self.nodes if n.epistemic == "conditional_kill" and n.protocol and n.protocol.revive_if]
        if revivable:
            lines.extend(["", "## Conditionally Killed (Revivable)", ""])
            for n in revivable:
                assert n.protocol is not None
                lines.append(f"- `{n.id}` ({n.title}): revive if *{n.protocol.revive_if}*")

        return "\n".join(lines) + "\n"

    def serialize_payload(self) -> dict[str, Any]:
        """Serialize the full dual-graph API payload for Tab 3 (`GET /api/experiments`)."""
        if self.project is None:
            return {
                "available": False,
                "errors": list(self.validation.errors),
                "warnings": list(self.validation.warnings),
            }

        frontiers = self.compute_frontiers()
        rollups = self.compute_direction_rollups()
        ready = self.compute_ready_queue()
        active_base = self.nodes_by_id.get(self.project.active_base) if self.project.active_base else None
        active_family = active_base.family if active_base else None
        primary = self.project.primary_metric

        frontier_node_ids = {row["best_node_id"] for row in frontiers["per_base"]}
        niche_map: dict[str, list[str]] = {}
        for niche in frontiers["niches"]:
            niche_map.setdefault(niche["node_id"], []).append(niche["label"])

        nodes_out: list[dict[str, Any]] = []
        research_edges: list[dict[str, Any]] = []
        model_edges: list[dict[str, Any]] = []

        for node in self.nodes:
            metrics_dict = self.resolved_metrics.get(node.id, {})
            root_base = self.root_base_by_node.get(node.id)
            control_id = node.protocol.control if node.protocol else None
            primary_delta_base = self._compute_delta(node.id, root_base, primary)
            primary_delta_ctrl = self._compute_delta(node.id, control_id, primary)

            # Pick up to 3 compact metrics for node card display.
            preferred_keys = list(node.card_metrics) or [
                self.project.primary_metric,
                *self.project.secondary_metrics,
                *metrics_dict.keys(),
            ]
            card_chips: list[dict[str, Any]] = []
            seen_keys: set[str] = set()
            for key in preferred_keys:
                if key in seen_keys or key not in metrics_dict:
                    continue
                seen_keys.add(key)
                m = metrics_dict[key]
                card_chips.append(
                    {
                        "key": m.key,
                        "label": m.label,
                        "value": m.value,
                        "fmt": m.fmt,
                        "eval_version": m.eval_version,
                        "higher_is_better": m.higher_is_better,
                        "delta_vs_base": self._compute_delta(node.id, root_base, key),
                        "delta_vs_control": self._compute_delta(node.id, control_id, key),
                        "run_id": m.run_id,
                        "task_id": m.task_id,
                        "external": m.external,
                    }
                )
                if len(card_chips) >= 3:
                    break

            nodes_out.append(
                {
                    "id": node.id,
                    "aliases": list(node.aliases),
                    "direction": node.direction,
                    "kind": node.kind,
                    "role": node.role,
                    "family": node.family,
                    "scope": node.scope,
                    "scope_matches_active": self._scope_matches_active(
                        node.scope, self.project.active_base, active_family
                    ),
                    "status": node.status,
                    "epistemic": node.epistemic,
                    "verdict_reason": node.verdict_reason,
                    "title": node.title,
                    "created": node.created,
                    "root_base": root_base,
                    "is_frontier": node.id in frontier_node_ids,
                    "niche_badges": niche_map.get(node.id, []),
                    "parents": [e.model_dump() for e in node.parents],
                    "model_lineage": node.model_lineage.model_dump() if node.model_lineage else None,
                    "protocol": node.protocol.model_dump() if node.protocol else None,
                    "eval_runs": [b.model_dump() for b in node.eval_runs],
                    "checkpoints": self.resolved_checkpoints.get(node.id, []),
                    "docs": list(node.docs),
                    "pin_in_overview": node.pin_in_overview,
                    "cost_usd": node.cost_usd,
                    "body": node.body,
                    "source_path": node.source_path,
                    "card_metrics": card_chips,
                    "primary_delta_base": primary_delta_base,
                    "primary_delta_control": primary_delta_ctrl,
                    "metrics": {
                        k: {
                            "key": m.key,
                            "label": m.label,
                            "value": m.value,
                            "fmt": m.fmt,
                            "eval_version": m.eval_version,
                            "source": m.source,
                            "higher_is_better": m.higher_is_better,
                            "external": m.external,
                            "run_id": m.run_id,
                            "task_id": m.task_id,
                            "checkpoint": m.checkpoint,
                            "delta_vs_base": self._compute_delta(node.id, root_base, k),
                            "delta_vs_control": self._compute_delta(node.id, control_id, k),
                        }
                        for k, m in metrics_dict.items()
                    },
                }
            )

            for idx, edge in enumerate(node.parents):
                research_edges.append(
                    {
                        "id": f"r-{edge.id}-{node.id}-{idx}",
                        "source": edge.id,
                        "target": node.id,
                        "rel": edge.rel,
                        "note": edge.note,
                        "condition": edge.condition,
                    }
                )
            if node.model_lineage:
                for idx, parent_id in enumerate(node.model_lineage.parents):
                    model_edges.append(
                        {
                            "id": f"m-{parent_id}-{node.id}-{idx}",
                            "source": parent_id,
                            "target": node.id,
                            "relation": node.model_lineage.relation,
                            "note": node.model_lineage.note,
                            "recipe": node.model_lineage.recipe,
                        }
                    )

        base_models = [
            {"id": n.id, "title": n.title, "role": n.role, "family": n.family}
            for n in self.nodes
            if n.kind == "base"
        ]

        return {
            "available": True,
            "experiments_dir": str(self.experiments_dir),
            "has_notes": self.notes_dir is not None and self.notes_dir.is_dir(),
            "project": self.project.model_dump(),
            "base_models": base_models,
            "directions": rollups,
            "nodes": nodes_out,
            "research_edges": research_edges,
            "model_edges": model_edges,
            "frontiers": frontiers,
            "ready_queue": ready,
            "state_markdown": self.render_state_markdown(),
            "validation": {
                "ok": self.validation.ok,
                "errors": list(self.validation.errors),
                "warnings": list(self.validation.warnings),
            },
        }
