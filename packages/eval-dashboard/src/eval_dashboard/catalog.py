"""Canonical benchmark dataset registry, tier definitions, and metric display specs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TaskSpec:
    """Display and scoring metadata for one evaluation dataset."""

    id: str
    label: str
    short_label: str
    tier: str  # "tier1" | "tier2" | "retention"
    tier_label: str
    primary_metric: str
    primary_label: str
    source: str
    has_images: bool
    has_boxes: bool
    description: str
    secondary_metrics: tuple[tuple[str, str, str], ...]  # (key, label, fmt: pct|num|int)
    optional: bool = False


TASK_SPECS: tuple[TaskSpec, ...] = (
    TaskSpec(
        id="refcoco_m",
        label="RefCOCO-M",
        short_label="RefCOCO",
        tier="tier1",
        tier_label="Tier 1: Perception",
        primary_metric="acc50",
        primary_label="Acc@0.5",
        source="moondream/refcoco-m (val, 250)",
        has_images=True,
        has_boxes=True,
        description="Single-object referring expression grounding in normalized [0, 1000] coordinates.",
        secondary_metrics=(
            ("acc75", "Acc@0.75", "pct"),
            ("mean_iou", "Mean IoU", "pct"),
            ("parse_rate", "Parse %", "pct"),
            ("thinking_truncated_rate", "Trunc %", "pct"),
        ),
    ),
    TaskSpec(
        id="countbench",
        label="CountBenchQA",
        short_label="Count",
        tier="tier1",
        tier_label="Tier 1: Perception",
        primary_metric="exact_match",
        primary_label="Exact Match",
        source="vikhyatk/CountBenchQA (test, 250)",
        has_images=True,
        has_boxes=False,
        description="Integer object counting stratified across ground-truth counts 2..10.",
        secondary_metrics=(
            ("mae", "MAE", "num"),
            ("parse_rate", "Parse %", "pct"),
            ("thinking_truncated_rate", "Trunc %", "pct"),
        ),
    ),
    TaskSpec(
        id="coco_det",
        label="COCO-Det",
        short_label="COCO-Det",
        tier="tier1",
        tier_label="Tier 1: Perception",
        primary_metric="f1_50",
        primary_label="F1@0.5",
        source="detection-datasets/coco (val, 150 imgs / 300 queries)",
        has_images=True,
        has_boxes=True,
        description="Multi-instance class detection (150 present + 150 absent distractor queries).",
        secondary_metrics=(
            ("cg_f1", "cgF1", "pct"),
            ("f1_75", "F1@0.75", "pct"),
            ("present_f1_50", "pmF1@50", "pct"),
            ("ap50", "AP@50", "pct"),
            ("absent_fp_rate", "Absent FP", "pct"),
        ),
    ),
    TaskSpec(
        id="ocrbench",
        label="OCRBench",
        short_label="OCR",
        tier="tier1",
        tier_label="Tier 1: Perception",
        primary_metric="accuracy",
        primary_label="Accuracy",
        source="echo840/OCRBench (test, 250 stratified)",
        has_images=True,
        has_boxes=False,
        description="Scene text, handwriting, KIE, math expressions (HME100K), and document OCR.",
        secondary_metrics=(("thinking_truncated_rate", "Trunc %", "pct"),),
    ),
    TaskSpec(
        id="cvbench",
        label="CV-Bench",
        short_label="CV-Bench",
        tier="tier1",
        tier_label="Tier 1: Perception",
        primary_metric="accuracy",
        primary_label="Accuracy",
        source="nyu-visionx/CV-Bench (2D + 3D, 300)",
        has_images=True,
        has_boxes=False,
        description="2D spatial relation/counting and 3D depth/distance multiple-choice reasoning.",
        secondary_metrics=(
            ("accuracy_2d", "2D Acc", "pct"),
            ("accuracy_3d", "3D Acc", "pct"),
            ("parse_rate", "Parse %", "pct"),
        ),
    ),
    TaskSpec(
        id="behavior_ground",
        label="BEHAVIOR-Ground",
        short_label="BEH-Gnd",
        tier="tier2",
        tier_label="Tier 2: Fresh (Oct 2026)",
        primary_metric="acc50",
        primary_label="Acc@0.5",
        source="BEHAVIOR-Spatial IR (Oct 2026, 150)",
        has_images=True,
        has_boxes=True,
        description="Post-Feb-2026 robotics egocentric spatial referring grounding across 14 VLA tasks.",
        secondary_metrics=(
            ("acc75", "Acc@0.75", "pct"),
            ("mean_iou", "Mean IoU", "pct"),
            ("parse_rate", "Parse %", "pct"),
            ("thinking_truncated_rate", "Trunc %", "pct"),
        ),
    ),
    TaskSpec(
        id="behavior_vqa",
        label="BEHAVIOR-VQA",
        short_label="BEH-VQA",
        tier="tier2",
        tier_label="Tier 2: Fresh (Oct 2026)",
        primary_metric="accuracy",
        primary_label="Accuracy",
        source="BEHAVIOR-Spatial VQA (Oct 2026, 150)",
        has_images=True,
        has_boxes=False,
        description="Post-Feb-2026 single-frame spatial relation & embodied reasoning MCQ.",
        secondary_metrics=(
            ("parse_rate", "Parse %", "pct"),
            ("thinking_truncated_rate", "Trunc %", "pct"),
        ),
    ),
    TaskSpec(
        id="rf_odv2_local",
        label="RF-ODv2 Local",
        short_label="RF-ODv2",
        tier="tier2",
        tier_label="Tier 2: Fresh (2026)",
        primary_metric="map50",
        primary_label="mAP@50",
        source="Curated 8-domain open 2026 OD (127 imgs, 8.5k boxes)",
        has_images=True,
        has_boxes=True,
        description="Dense multi-class small-object detection across 8 domains with axis-aligned coordinate-collapse stress scenes.",
        secondary_metrics=(
            ("map50_95", "mAP@50:95", "pct"),
            ("f1_50", "F1@0.5", "pct"),
            ("recall_50_sz_lt1", "Rec<1%", "pct"),
            ("recall_50_axis_aligned", "Aligned Rec", "pct"),
            ("loop_collapse_rate", "Loop %", "pct"),
            ("dup_box_rate", "Dup %", "pct"),
        ),
        optional=True,
    ),
    TaskSpec(
        id="rf_odv2_local_rot35",
        label="RF-ODv2 Rot35",
        short_label="RF-Rot35",
        tier="tier2",
        tier_label="Tier 2: Fresh (2026)",
        primary_metric="map50",
        primary_label="mAP@50",
        source="35-deg rotated axis-aligned control ablation (34 imgs)",
        has_images=True,
        has_boxes=True,
        description="35-degree rotated control counterparts of axis-aligned scenes to isolate repetitive-coordinate collapse.",
        secondary_metrics=(
            ("f1_50", "F1@0.5", "pct"),
            ("recall_50", "Recall@50", "pct"),
            ("loop_collapse_rate", "Loop %", "pct"),
            ("dup_box_rate", "Dup %", "pct"),
        ),
        optional=True,
    ),
    TaskSpec(
        id="mmmu",
        label="MMMU",
        short_label="MMMU",
        tier="retention",
        tier_label="Retention: General",
        primary_metric="accuracy",
        primary_label="Accuracy",
        source="MMMU/MMMU (val, 240 / 30 subjects)",
        has_images=True,
        has_boxes=False,
        description="College-level multi-discipline multimodal reasoning across all 30 subjects.",
        secondary_metrics=(
            ("parse_rate", "Parse %", "pct"),
            ("thinking_truncated_rate", "Trunc %", "pct"),
        ),
    ),
    TaskSpec(
        id="realworldqa",
        label="RealWorldQA",
        short_label="RWQA",
        tier="retention",
        tier_label="Retention: General",
        primary_metric="accuracy",
        primary_label="Accuracy",
        source="xai-org/RealworldQA (test, 250)",
        has_images=True,
        has_boxes=False,
        description="Real-world natural-scene spatial and factual VQA (MCQ + short answer).",
        secondary_metrics=(("thinking_truncated_rate", "Trunc %", "pct"),),
    ),
    TaskSpec(
        id="mmlu_pro",
        label="MMLU-Pro",
        short_label="MMLU-Pro",
        tier="retention",
        tier_label="Retention: General",
        primary_metric="accuracy",
        primary_label="Accuracy",
        source="TIGER-Lab/MMLU-Pro (test, 280 / 14 cats)",
        has_images=False,
        has_boxes=False,
        description="Pure-text 10-way academic & professional knowledge retention benchmark.",
        secondary_metrics=(
            ("parse_rate", "Parse %", "pct"),
            ("thinking_truncated_rate", "Trunc %", "pct"),
        ),
    ),
    TaskSpec(
        id="ifeval",
        label="IFEval",
        short_label="IFEval",
        tier="retention",
        tier_label="Retention: General",
        primary_metric="prompt_strict",
        primary_label="Prompt Strict",
        source="google/IFEval (200 verifiable prompts)",
        has_images=False,
        has_boxes=False,
        description="Pure-text strict instruction-following retention (detects JSON/format leakage).",
        secondary_metrics=(
            ("instruction_strict", "Inst Strict", "pct"),
            ("thinking_truncated_rate", "Trunc %", "pct"),
        ),
    ),
)

TASK_BY_ID: dict[str, TaskSpec] = {spec.id: spec for spec in TASK_SPECS}
TASK_ORDER: tuple[str, ...] = tuple(spec.id for spec in TASK_SPECS)
CORE_TASK_ORDER: tuple[str, ...] = tuple(spec.id for spec in TASK_SPECS if not spec.optional)
COMPOSITE_EXCLUDED_TASKS: frozenset[str] = frozenset({"rf_odv2_local_rot35"})


def active_task_specs(present_task_ids: set[str] | None = None) -> tuple[TaskSpec, ...]:
    """Return core tasks plus any optional tasks observed in loaded runs."""
    present = present_task_ids or set()
    return tuple(spec for spec in TASK_SPECS if (not spec.optional) or (spec.id in present))


TIER_GROUPS: tuple[dict[str, object], ...] = (
    {
        "id": "tier1_perception",
        "label": "Tier 1: Perception",
        "short_label": "Tier 1",
        "tasks": [s.id for s in TASK_SPECS if s.tier == "tier1"],
    },
    {
        "id": "tier2_fresh",
        "label": "Tier 2: Fresh (2026)",
        "short_label": "Tier 2",
        "tasks": [s.id for s in TASK_SPECS if s.tier == "tier2"],
    },
    {
        "id": "general_retention",
        "label": "General Retention",
        "short_label": "Retention",
        "tasks": [s.id for s in TASK_SPECS if s.tier == "retention"],
    },
)

MODEL_PALETTE: tuple[str, ...] = (
    "#1b4332",  # deep forest green (baseline Ministral Instruct)
    "#c2410c",  # burnt orange (Ministral Reasoning)
    "#1d4ed8",  # cobalt blue (Qwen3.5-9B / Qwen3.8-27B)
    "#7c3aed",  # violet (Gemma 4 E4B)
    "#0e7490",  # teal (Inkling-2-Mini / variant)
    "#be123c",  # crimson
    "#a16207",  # ochre
    "#334155",  # slate
)
