"""Pydantic schemas and graph invariants for the dual-view experiment tracking store."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DIRECTION_ID_RE = re.compile(r"^D\d{2,3}$")
EXPERIMENT_ID_RE = re.compile(r"^E\d{3,4}$")
SCOPE_RE = re.compile(r"^(agnostic|family:[a-z0-9._-]+|model:E\d{3,4})$")

DirectionStatus = Literal["active", "paused", "completed", "killed"]
ExperimentKind = Literal["base", "donor", "benchmark", "probe", "data", "train", "merge", "planned"]
BaseRole = Literal["target", "reference", "donor"]
ExperimentStatus = Literal["planned", "conditional", "running", "completed", "stopped"]
EpistemicVerdict = Literal["verified_win", "stepping_stone", "conditional_kill", "confounded", "falsified", "open"]
ResearchRel = Literal[
    "reuses",
    "tests",
    "builds_on",
    "fixes_confound",
    "merges",
    "transfers_method",
    "uses_data",
    "evaluates",
    "triggers_if",
]
ModelRelation = Literal["base", "finetune", "adapter", "merge", "transplant", "slerp", "quantized"]
MetricFormat = Literal["pct", "num", "ratio", "int", "text"]


class EvalVersionSpec(BaseModel):
    """One named evaluation protocol version recorded in project.yaml."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    introduced_by: str | None = None
    notes: str = ""


class FrontierAxisSpec(BaseModel):
    """One capability niche tracked in the per-niche MAP-Elites frontier strip."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    fmt: MetricFormat = "pct"
    higher_is_better: bool = True
    eval_version: str | None = None
    include_kinds: list[ExperimentKind] = Field(default_factory=lambda: ["base", "train", "merge", "probe"])


class ProjectConfig(BaseModel):
    """Top-level project configuration loaded from experiments/project.yaml."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    title: str = "Experiment Graph"
    description: str = ""
    active_base: str | None = None
    active_targets: list[str] = Field(default_factory=list)
    active_eval_version: str = "v1"
    primary_metric: str = "tier1_perception"
    secondary_metrics: list[str] = Field(
        default_factory=lambda: ["vision_overall", "general_retention", "all_tasks_avg", "rf_odv2_local"]
    )
    retention_guardrail: str | None = "general_retention"
    eval_versions: list[EvalVersionSpec] = Field(default_factory=list)
    frontier_axes: list[FrontierAxisSpec] = Field(default_factory=list)

    @field_validator("active_base")
    @classmethod
    def _check_active_base(cls, value: str | None) -> str | None:
        if value is not None and not EXPERIMENT_ID_RE.fullmatch(value):
            raise ValueError(f"active_base must match E###, got {value!r}")
        return value

    @field_validator("active_targets")
    @classmethod
    def _check_active_targets(cls, values: list[str]) -> list[str]:
        for value in values:
            if not EXPERIMENT_ID_RE.fullmatch(value):
                raise ValueError(f"active_targets entry must match E###, got {value!r}")
        return values


class InsightEntry(BaseModel):
    """One short, scope-tagged insight attributed to a research direction."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    scope: str = "agnostic"
    evidence: list[str] = Field(default_factory=list)
    doc: str | None = None

    @field_validator("scope")
    @classmethod
    def _check_scope(cls, value: str) -> str:
        if not SCOPE_RE.fullmatch(value):
            raise ValueError(f"scope must be agnostic, family:<name>, or model:E###; got {value!r}")
        return value

    @field_validator("evidence")
    @classmethod
    def _check_evidence(cls, values: list[str]) -> list[str]:
        for value in values:
            if not EXPERIMENT_ID_RE.fullmatch(value):
                raise ValueError(f"evidence entry must match E###, got {value!r}")
        return values


class DirectionRecord(BaseModel):
    """Foldable research direction container loaded from experiments/directions/D##-*.md."""

    model_config = ConfigDict(extra="forbid")

    id: str
    title: str = Field(min_length=1)
    status: DirectionStatus = "active"
    scope: str = "agnostic"
    budget_cap_usd: float | None = Field(default=None, ge=0.0)
    stop_if: str | None = None
    docs: list[str] = Field(default_factory=list)
    insights: list[InsightEntry] = Field(default_factory=list)
    body: str = ""
    source_path: str = ""

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        if not DIRECTION_ID_RE.fullmatch(value):
            raise ValueError(f"Direction id must match D##, got {value!r}")
        return value

    @field_validator("scope")
    @classmethod
    def _check_scope(cls, value: str) -> str:
        if not SCOPE_RE.fullmatch(value):
            raise ValueError(f"Direction scope must be agnostic, family:<name>, or model:E###; got {value!r}")
        return value

    @field_validator("insights", mode="before")
    @classmethod
    def _normalize_insights(cls, raw: Any) -> Any:
        if not isinstance(raw, list):
            return raw
        out: list[Any] = []
        for item in raw:
            if isinstance(item, str):
                out.append({"text": item})
            else:
                out.append(item)
        return out


class ResearchEdge(BaseModel):
    """Typed parent link in Graph 1 (Research / Hypothesis-Experiment DAG)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    rel: ResearchRel = "builds_on"
    note: str = ""
    condition: str | None = None

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        if not EXPERIMENT_ID_RE.fullmatch(value):
            raise ValueError(f"Parent edge id must match E###, got {value!r}")
        return value


class ModelLineage(BaseModel):
    """Exact weight ancestry in Graph 2 (HF Model Tree style Model Genealogy)."""

    model_config = ConfigDict(extra="forbid")

    parents: list[str] = Field(default_factory=list)
    relation: ModelRelation = "finetune"
    recipe: str | None = None
    checkpoint: str | None = None
    note: str = ""

    @field_validator("parents")
    @classmethod
    def _check_parents(cls, values: list[str]) -> list[str]:
        for value in values:
            if not EXPERIMENT_ID_RE.fullmatch(value):
                raise ValueError(f"model_lineage parent must match E###, got {value!r}")
        return values


class ProtocolSpec(BaseModel):
    """Hypothesis, controls, confounders, and decision rules for human steering."""

    model_config = ConfigDict(extra="forbid")

    hypothesis: str = ""
    control: str | None = None
    data_split: str = ""
    primary_metric: str = ""
    confounder_risks: list[str] = Field(default_factory=list)
    decision_rule: str | None = None
    revive_if: str | None = None
    rescue_attempt: int = Field(default=0, ge=0)
    choices: list[str] = Field(default_factory=list)

    @field_validator("control")
    @classmethod
    def _check_control(cls, value: str | None) -> str | None:
        if value is not None and not EXPERIMENT_ID_RE.fullmatch(value):
            raise ValueError(f"protocol.control must match E###, got {value!r}")
        return value


class EvalRunBinding(BaseModel):
    """Binding from one E### node to an eval run folder under --runs-dir."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1)
    eval_version: str | None = None
    checkpoint: str | None = None


class MetricRefSpec(BaseModel):
    """Binding from one metric key to a legacy JSON diagnostic path (`file.json::a.b[0].c`)."""

    model_config = ConfigDict(extra="forbid")

    ref: str = Field(min_length=1)
    label: str | None = None
    fmt: MetricFormat = "num"
    eval_version: str | None = None
    checkpoint: str | None = None
    higher_is_better: bool = True


class ManualMetricSpec(BaseModel):
    """Explicit external/unverified metric when no local JSON artifact exists."""

    model_config = ConfigDict(extra="forbid")

    value: float | int | str
    label: str | None = None
    fmt: MetricFormat = "num"
    eval_version: str | None = None
    source: str = ""
    external: bool = True


class CheckpointEntry(BaseModel):
    """Intermediate or multi-fidelity checkpoint record nested inside one E### node."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1)
    step: int | None = None
    eval_runs: list[str] = Field(default_factory=list)
    metric_refs: dict[str, str] = Field(default_factory=dict)
    note: str = ""


class ExperimentRecord(BaseModel):
    """Single empirical node (base, probe, train, merge, benchmark, data, planned)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    aliases: list[str] = Field(default_factory=list)
    direction: str
    kind: ExperimentKind = "train"
    role: BaseRole | None = None
    family: str | None = None
    scope: str = "agnostic"
    status: ExperimentStatus = "completed"
    epistemic: EpistemicVerdict = "open"
    verdict_reason: str = ""
    title: str = Field(min_length=1)
    created: str | None = None
    parents: list[ResearchEdge] = Field(default_factory=list)
    model_lineage: ModelLineage | None = None
    protocol: ProtocolSpec | None = None
    eval_runs: list[EvalRunBinding] = Field(default_factory=list)
    metric_refs: dict[str, MetricRefSpec] = Field(default_factory=dict)
    manual_metrics: dict[str, ManualMetricSpec] = Field(default_factory=dict)
    checkpoints: list[CheckpointEntry] = Field(default_factory=list)
    docs: list[str] = Field(default_factory=list)
    pin_in_overview: bool = False
    cost_usd: float | None = Field(default=None, ge=0.0)
    card_metrics: list[str] = Field(default_factory=list)
    body: str = ""
    source_path: str = ""

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        if not EXPERIMENT_ID_RE.fullmatch(value):
            raise ValueError(f"Experiment id must match E###, got {value!r}")
        return value

    @field_validator("direction")
    @classmethod
    def _check_direction(cls, value: str) -> str:
        if not DIRECTION_ID_RE.fullmatch(value):
            raise ValueError(f"Experiment direction must match D##, got {value!r}")
        return value

    @field_validator("scope")
    @classmethod
    def _check_scope(cls, value: str) -> str:
        if not SCOPE_RE.fullmatch(value):
            raise ValueError(f"Experiment scope must be agnostic, family:<name>, or model:E###; got {value!r}")
        return value

    @field_validator("parents", mode="before")
    @classmethod
    def _normalize_parents(cls, raw: Any) -> Any:
        if not isinstance(raw, list):
            return raw
        out: list[Any] = []
        for item in raw:
            if isinstance(item, str):
                out.append({"id": item})
            else:
                out.append(item)
        return out

    @field_validator("eval_runs", mode="before")
    @classmethod
    def _normalize_eval_runs(cls, raw: Any) -> Any:
        if not isinstance(raw, list):
            return raw
        out: list[Any] = []
        for item in raw:
            if isinstance(item, str):
                out.append({"run_id": item})
            else:
                out.append(item)
        return out

    @field_validator("metric_refs", mode="before")
    @classmethod
    def _normalize_metric_refs(cls, raw: Any) -> Any:
        if not isinstance(raw, dict):
            return raw
        out: dict[str, Any] = {}
        for key, val in raw.items():
            if isinstance(val, str):
                out[key] = {"ref": val}
            else:
                out[key] = val
        return out

    @field_validator("manual_metrics", mode="before")
    @classmethod
    def _normalize_manual_metrics(cls, raw: Any) -> Any:
        if not isinstance(raw, dict):
            return raw
        out: dict[str, Any] = {}
        for key, val in raw.items():
            if isinstance(val, dict):
                out[key] = val
            else:
                out[key] = {"value": val}
        return out

    @model_validator(mode="after")
    def _check_epistemic_invariants(self) -> ExperimentRecord:
        if self.epistemic == "conditional_kill":
            revive = (self.protocol.revive_if if self.protocol else None) or ""
            if not revive.strip():
                raise ValueError(f"{self.id}: epistemic='conditional_kill' requires protocol.revive_if")
        if self.status == "conditional":
            has_cond = any(edge.rel == "triggers_if" and (edge.condition or "").strip() for edge in self.parents)
            has_rule = bool(self.protocol and (self.protocol.decision_rule or "").strip())
            if not (has_cond or has_rule):
                raise ValueError(
                    f"{self.id}: status='conditional' requires a triggers_if edge condition or protocol.decision_rule"
                )
        return self


class DiagnosticSidecar(BaseModel):
    """Standardized common format (`halo.diagnostic/1`) auto-discovered in results/diagnostics/."""

    model_config = ConfigDict(extra="allow")

    schema_id: Literal["halo.diagnostic/1"] = Field(alias="schema")
    experiment_id: str
    eval_version: str | None = None
    kind: str = "probe"
    checkpoint: str | None = None
    metrics: dict[str, float | int | str] = Field(default_factory=dict)
    controls: dict[str, dict[str, float | int | str]] = Field(default_factory=dict)
    meta: dict[str, Any] = Field(default_factory=dict)

    @field_validator("experiment_id")
    @classmethod
    def _check_experiment_id(cls, value: str) -> str:
        if not EXPERIMENT_ID_RE.fullmatch(value):
            raise ValueError(f"diagnostic sidecar experiment_id must match E###, got {value!r}")
        return value
