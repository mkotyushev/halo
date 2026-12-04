"""Tests for the two-page Halo evaluation dashboard loader, diagnostics, and Starlette API."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from starlette.testclient import TestClient

from eval_dashboard.server import create_app


def _write_fake_run(
    root: Path,
    name: str,
    *,
    model_id: str,
    run_label: str,
    thinking_enabled: bool,
    refcoco_iou: float,
    count_em: float,
    ifeval_strict: float,
    reasoning_text: str = "",
    budget_forced: bool = False,
) -> Path:
    run_dir = root / name
    seed_dir = run_dir / "seed_42"
    seed_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "model_id": model_id,
        "run_label": run_label,
        "backend": "openai",
        "thinking_enabled": thinking_enabled,
        "seeds": [42],
        "elapsed_seconds": 120.5,
        "aggregate": {
            "num_seeds": 1,
            "tasks": {
                "refcoco_m": {"acc50": {"mean": 1.0 if refcoco_iou >= 0.5 else 0.0, "std": 0.0}, "mean_iou": {"mean": refcoco_iou, "std": 0.0}},
                "countbench": {"exact_match": {"mean": count_em, "std": 0.0}, "mae": {"mean": 0.0 if count_em else 1.0, "std": 0.0}},
                "coco_det": {"f1_50": {"mean": 0.5, "std": 0.0}, "ap50": {"mean": 0.4, "std": 0.0}},
                "ocrbench": {"accuracy": {"mean": 0.8, "std": 0.0}},
                "cvbench": {"accuracy": {"mean": 0.7, "std": 0.0}},
                "behavior_ground": {"acc50": {"mean": 0.2, "std": 0.0}, "mean_iou": {"mean": 0.25, "std": 0.0}},
                "behavior_vqa": {"accuracy": {"mean": 0.5, "std": 0.0}},
                "mmmu": {"accuracy": {"mean": 0.55, "std": 0.0}},
                "realworldqa": {"accuracy": {"mean": 0.65, "std": 0.0}},
                "mmlu_pro": {"accuracy": {"mean": 0.45, "std": 0.0}},
                "ifeval": {"prompt_strict": {"mean": ifeval_strict, "std": 0.0}, "instruction_strict": {"mean": 0.5, "std": 0.0}},
            },
            "composites": {
                "tier1_perception": {"mean": 0.5, "std": 0.0},
                "tier2_fresh": {"mean": 0.35, "std": 0.0},
                "general_retention": {"mean": 0.54, "std": 0.0},
                "vision_overall": {"mean": 0.425, "std": 0.0},
            },
        },
        "per_seed": {"42": {}},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    (seed_dir / "refcoco_m.jsonl").write_text(
        json.dumps(
            {
                "id": "rc_1",
                "prompt": 'Locate "left cat".',
                "prediction": "[100, 150, 450, 500]",
                "pred_box": [100.0, 150.0, 450.0, 500.0],
                "target": [110.0, 140.0, 460.0, 510.0],
                "metrics": {"iou": refcoco_iou, "acc50": 1.0 if refcoco_iou >= 0.5 else 0.0, "parsed": 1.0},
                "metadata": {"category": "cat"},
                "reasoning": reasoning_text,
                "thinking_truncated": False,
                "budget_forced": budget_forced,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (seed_dir / "countbench.jsonl").write_text(
        json.dumps(
            {
                "id": "cb_1",
                "prompt": "How many dogs?",
                "prediction": "3" if count_em >= 1.0 else "4",
                "parsed_count": 3 if count_em >= 1.0 else 4,
                "target": 3,
                "metrics": {"exact_match": count_em, "abs_error": 0.0 if count_em >= 1.0 else 1.0, "parsed": 1.0},
                "reasoning": reasoning_text,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (seed_dir / "ifeval.jsonl").write_text(
        json.dumps(
            {
                "id": "if_1",
                "prompt": "Write without commas.",
                "prediction": "Hello world" if ifeval_strict >= 1.0 else "Hello, world",
                "target": {"instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
                "per_instruction": [{"instruction_id": "punctuation:no_comma", "passed": ifeval_strict >= 1.0}],
                "metrics": {"prompt_strict": ifeval_strict, "instruction_strict": ifeval_strict},
                "reasoning": reasoning_text,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return run_dir


def test_eval_dashboard_overview_detail_diff_and_samples(tmp_path: Path):
    _write_fake_run(
        tmp_path,
        "eval_oai_ministral_inst",
        model_id="mistralai/Ministral-3-8B-Instruct-2512-BF16",
        run_label="Ministral Instruct",
        thinking_enabled=False,
        refcoco_iou=0.38,
        count_em=0.0,
        ifeval_strict=1.0,
    )
    _write_fake_run(
        tmp_path,
        "eval_oai_ministral_reas",
        model_id="mistralai/Ministral-3-8B-Reasoning-2512",
        run_label="Ministral Reasoning",
        thinking_enabled=True,
        refcoco_iou=0.72,
        count_em=1.0,
        ifeval_strict=0.0,
        reasoning_text="Step 1: inspect image carefully.",
        budget_forced=True,
    )
    # Smoke folders must be ignored by discovery.
    _write_fake_run(
        tmp_path,
        "eval_smoke_ignore",
        model_id="mistralai/Ministral-3-8B-Instruct-2512-BF16",
        run_label="Smoke",
        thinking_enabled=False,
        refcoco_iou=0.0,
        count_em=0.0,
        ifeval_strict=0.0,
    )

    app = create_app(runs_dir=tmp_path)
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Halo Eval Dashboard" in r_home.text

    ov = client.get("/api/overview").json()
    assert len(ov["runs"]) == 2
    assert ov["runs"][0]["label"] == "Ministral Instruct"
    assert ov["runs"][1]["label"] == "Ministral Reasoning"
    assert "all_tasks_avg" in ov["runs"][0]["composites"]

    det = client.get("/api/dataset/refcoco_m?baseline=eval_oai_ministral_inst&challenger=eval_oai_ministral_reas").json()
    assert det["diff"]["challenger_only"] == 1
    assert det["diff"]["net_gain"] == 1
    assert det["per_run"][1]["thinking_stats"]["budget_forced_count"] == 1
    assert det["per_run"][1]["thinking_stats"]["budget_forced_rate"] == 1.0
    inst_diag = det["per_run"][0]
    assert inst_diag["failure_modes"][0]["id"] == "near_miss_tightness"
    assert inst_diag["diagnostics"]["coord_mult50_rate"] == 1.0
    assert any("near-miss" in o["title"].lower() for o in inst_diag["optimization_room"])

    samples = client.get(
        "/api/dataset/refcoco_m/samples?run=eval_oai_ministral_inst&baseline=eval_oai_ministral_inst"
        "&challenger=eval_oai_ministral_reas&mode=all&quadrant=challenger_only"
    ).json()
    assert samples["total"] == 1
    assert samples["items"][0]["outputs"][1]["reasoning"] == "Step 1: inspect image carefully."
    assert samples["items"][0]["outputs"][1]["budget_forced"] is True

    ifeval_det = client.get("/api/dataset/ifeval").json()
    assert ifeval_det["per_run"][1]["diagnostics"]["by_instruction"][0]["label"] == "punctuation:no_comma"
    assert ifeval_det["per_run"][1]["diagnostics"]["by_instruction"][0]["score"] == 0.0


def test_eval_dashboard_loads_gzipped_jsonl_archives(tmp_path: Path):
    run_dir = _write_fake_run(
        tmp_path,
        "eval_oai_ministral_gz",
        model_id="mistralai/Ministral-3-8B-Instruct-2512-BF16",
        run_label="Ministral GZ",
        thinking_enabled=False,
        refcoco_iou=0.62,
        count_em=1.0,
        ifeval_strict=1.0,
    )
    for path in (run_dir / "seed_42").glob("*.jsonl"):
        with gzip.open(path.with_suffix(".jsonl.gz"), "wt", encoding="utf-8") as gz_fh:
            gz_fh.write(path.read_text(encoding="utf-8"))
        path.unlink()

    app = create_app(runs_dir=tmp_path)
    client = TestClient(app)
    det = client.get("/api/dataset/refcoco_m").json()
    assert len(det["per_run"]) == 1
    assert det["per_run"][0]["diagnostics"]["coord_mult50_rate"] == 1.0
    samples = client.get("/api/dataset/refcoco_m/samples?run=eval_oai_ministral_gz&mode=all").json()
    assert samples["total"] == 1


def test_eval_dashboard_optional_rf_odv2_local_and_collapse_diagnostics(tmp_path: Path):
    run_dir = _write_fake_run(
        tmp_path,
        "eval_oai_ministral_rf",
        model_id="mistralai/Ministral-3-8B-Instruct-2512-BF16",
        run_label="Ministral RF",
        thinking_enabled=False,
        refcoco_iou=0.62,
        count_em=1.0,
        ifeval_strict=1.0,
    )
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["aggregate"]["tasks"]["rf_odv2_local"] = {
        "map50": {"mean": 0.42, "std": 0.0},
        "map50_95": {"mean": 0.25, "std": 0.0},
        "f1_50": {"mean": 0.48, "std": 0.0},
        "loop_collapse_rate": {"mean": 0.5, "std": 0.0},
    }
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    rf_rows = [
        {
            "id": "tr_oam_hay_cars_fw",
            "prompt": 'Detect every "car".',
            "prediction": '[{"label": "car", "bbox": [100, 100, 140, 140]}]',
            "tp": 1,
            "fp": 5,
            "fn": 19,
            "f1_50": 0.08,
            "precision_50": 0.17,
            "recall_50": 0.05,
            "parsed_clean": True,
            "num_gt": 20,
            "num_pred": 6,
            "dup_box_count": 5,
            "dup_box_rate": 5.0 / 6.0,
            "loop_collapse": True,
            "truncated": False,
            "early_stop": False,
            "size_hits_50": {"<1%": 1, "1-<3%": 0, "3-<10%": 0, ">=10%": 0},
            "size_totals": {"<1%": 20, "1-<3%": 0, "3-<10%": 0, ">=10%": 0},
            "pred_boxes": [[100.0, 100.0, 140.0, 140.0]],
            "target": [{"label": "car", "bbox": [100.0, 100.0, 140.0, 140.0]}],
            "metadata": {
                "domain": "transport_logistics_retail",
                "count_bucket": "0-50",
                "stress_axis_aligned": True,
            },
        },
        {
            "id": "fa_produce_01",
            "prompt": 'Detect every "apple".',
            "prediction": '[{"label": "apple", "bbox": [200, 200, 400, 400]}]',
            "tp": 8,
            "fp": 0,
            "fn": 0,
            "f1_50": 1.0,
            "precision_50": 1.0,
            "recall_50": 1.0,
            "parsed_clean": True,
            "num_gt": 8,
            "num_pred": 8,
            "dup_box_count": 0,
            "dup_box_rate": 0.0,
            "loop_collapse": False,
            "truncated": False,
            "early_stop": False,
            "size_hits_50": {"<1%": 0, "1-<3%": 0, "3-<10%": 4, ">=10%": 4},
            "size_totals": {"<1%": 0, "1-<3%": 0, "3-<10%": 4, ">=10%": 4},
            "pred_boxes": [[200.0, 200.0, 400.0, 400.0]],
            "target": [{"label": "apple", "bbox": [200.0, 200.0, 400.0, 400.0]}],
            "metadata": {
                "domain": "food_agriculture",
                "count_bucket": "0-50",
                "stress_axis_aligned": False,
            },
        },
    ]
    (run_dir / "seed_42" / "rf_odv2_local.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rf_rows) + "\n",
        encoding="utf-8",
    )

    app = create_app(runs_dir=tmp_path)
    client = TestClient(app)

    ov = client.get("/api/overview").json()
    task_ids = [t["id"] for t in ov["tasks"]]
    assert "rf_odv2_local" in task_ids
    assert "rf_odv2_local_rot35" not in task_ids

    det = client.get("/api/dataset/rf_odv2_local").json()
    run_diag = det["per_run"][0]
    assert run_diag["diagnostics"]["kind"] == "rf_odv2"
    assert run_diag["diagnostics"]["loop_collapse_rate"] == 0.5
    assert run_diag["diagnostics"]["axis_aligned_loop_rate"] == 1.0
    assert run_diag["diagnostics"]["non_aligned_loop_rate"] == 0.0
    assert any(m["id"] == "loop_collapse" for m in run_diag["failure_modes"])
    assert any("collapse" in o["title"].lower() for o in run_diag["optimization_room"])

    samples = client.get("/api/dataset/rf_odv2_local/samples?run=eval_oai_ministral_rf&mode=loop_collapse").json()
    assert samples["total"] == 1
    assert samples["items"][0]["id"] == "tr_oam_hay_cars_fw"
    assert samples["items"][0]["gt_boxes"] == [[100.0, 100.0, 140.0, 140.0]]
    assert samples["items"][0]["outputs"][0]["loop_collapse"] is True
