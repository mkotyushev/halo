"""Unit and API tests for the dual-view experiment graph store, CLI, and Starlette routes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from eval_dashboard.expctl import main as expctl_main
from eval_dashboard.experiments_store import ExperimentGraphRepository
from eval_dashboard.loader import EvalRunRepository
from eval_dashboard.server import create_app


def _write_eval_run(runs_dir: Path, run_id: str, scores: dict[str, dict[str, float]], *, eval_version: str | None = None) -> None:
    run_dir = runs_dir / run_id
    (run_dir / "seed_42").mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {
        "model_id": f"test/{run_id}",
        "run_label": run_id,
        "backend": "hf",
        "seeds": [42],
        "elapsed_seconds": 12.0,
        "aggregate": {
            "tasks": {
                tid: {m: {"mean": val, "std": 0.0} for m, val in metrics.items()}
                for tid, metrics in scores.items()
            },
            "composites": {},
        },
    }
    if eval_version is not None:
        summary["eval_version"] = eval_version
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def _seed_sample_workspace(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    runs_dir = tmp_path / "results" / "evals"
    diag_dir = tmp_path / "results" / "diagnostics"
    notes_dir = tmp_path / "ideas"
    exp_dir = tmp_path / "experiments"
    (exp_dir / "directions").mkdir(parents=True)
    (exp_dir / "nodes").mkdir(parents=True)
    diag_dir.mkdir(parents=True)
    notes_dir.mkdir(parents=True)

    _write_eval_run(runs_dir, "eval_base_a", {"refcoco_m": {"acc50": 0.20}, "ocrbench": {"accuracy": 0.70}}, eval_version="v2")
    _write_eval_run(runs_dir, "eval_base_b", {"refcoco_m": {"acc50": 0.50}, "ocrbench": {"accuracy": 0.80}}, eval_version="v2")
    _write_eval_run(runs_dir, "eval_cand_a", {"refcoco_m": {"acc50": 0.45}, "ocrbench": {"accuracy": 0.72}}, eval_version="v2")
    _write_eval_run(runs_dir, "eval_cand_a_rf", {"rf_odv2_local": {"map50": 0.04}}, eval_version="v2")
    _write_eval_run(runs_dir, "eval_old_v1", {"refcoco_m": {"acc50": 0.35}, "ocrbench": {"accuracy": 0.71}}, eval_version="v1")

    # Legacy diagnostic JSON with UTF-8 BOM, nested array, and dotted key.
    (diag_dir / "legacy_probe.json").write_text(
        json.dumps({"b2": {"sam3_r2": 0.3125, "tau_0.50": {"f1": 0.78}, "history": [{"cos": 0.91}, {"cos": 0.96}]}}),
        encoding="utf-8-sig",
    )
    # Auto-discovered halo.diagnostic/1 sidecar.
    (diag_dir / "E003_sidecar.json").write_text(
        json.dumps(
            {
                "schema": "halo.diagnostic/1",
                "experiment_id": "E003",
                "eval_version": "v2",
                "kind": "probe",
                "metrics": {"auto_r2": 0.42},
            }
        ),
        encoding="utf-8",
    )
    (notes_dir / "26-12-05-note.md").write_text("# Research Note\n\nInsight referencing `E003`.\n", encoding="utf-8")

    (exp_dir / "project.yaml").write_text(
        "\n".join(
            [
                "schema_version: 1",
                'title: "Test Project"',
                "active_base: E001",
                "active_eval_version: v2",
                "primary_metric: tier1_perception",
                "eval_versions:",
                '  - {id: v1, label: "Initial Eval"}',
                '  - {id: v2, label: "Fixed Eval", introduced_by: E001}',
                "frontier_axes:",
                '  - {id: tier1, label: "Tier 1", metric: tier1_perception, fmt: pct, eval_version: v2}',
                '  - {id: sam3_r2, label: "SAM3 R2", metric: sam3_r2, fmt: num, include_kinds: [probe, train, merge]}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (exp_dir / "directions" / "D01-core.md").write_text(
        "\n".join(
            [
                "---",
                "id: D01",
                'title: "Core Direction"',
                "status: active",
                "scope: agnostic",
                "budget_cap_usd: 20.0",
                'stop_if: "Zero gain after 2 runs"',
                'docs: ["ideas/26-12-05-note.md"]',
                "insights:",
                '  - {text: "Shared teacher sink is model-agnostic", scope: agnostic, evidence: [E003]}',
                '  - {text: "Model-A specific quirk", scope: "model:E001", evidence: [E003]}',
                "---",
                "Direction notes.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (exp_dir / "nodes" / "E001-base-a.md").write_text(
        "\n".join(
            [
                "---",
                "id: E001",
                'aliases: ["base-a"]',
                "direction: D01",
                "kind: base",
                "role: target",
                "family: fam_a",
                "scope: model:E001",
                "status: completed",
                "epistemic: open",
                'title: "Base Model A"',
                'eval_runs: ["eval_base_a"]',
                "pin_in_overview: true",
                "---",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (exp_dir / "nodes" / "E002-base-b.md").write_text(
        "\n".join(
            [
                "---",
                "id: E002",
                'aliases: ["base-b"]',
                "direction: D01",
                "kind: base",
                "role: reference",
                "family: fam_b",
                "scope: model:E002",
                "status: completed",
                "epistemic: open",
                'title: "Base Model B"',
                'eval_runs: ["eval_base_b"]',
                "---",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (exp_dir / "nodes" / "E003-cand-a.md").write_text(
        "\n".join(
            [
                "---",
                "id: E003",
                'aliases: ["B2+B5"]',
                "direction: D01",
                "kind: train",
                "scope: model:E001",
                "status: completed",
                "epistemic: verified_win",
                'title: "Candidate A (B2+B5)"',
                'parents: [{id: E001, rel: builds_on, note: "Trained on 5k"}]',
                'model_lineage: {parents: [E001], relation: finetune, recipe: "configs/a.yaml"}',
                "protocol:",
                '  hypothesis: "Aux loss improves grounding"',
                "  control: E001",
                "  rescue_attempt: 0",
                'eval_runs: ["eval_cand_a", "eval_cand_a_rf"]',
                "metric_refs:",
                '  sam3_r2: {ref: "legacy_probe.json::b2.sam3_r2", label: "SAM3 R2", fmt: num}',
                '  last_cos: {ref: "legacy_probe.json::b2.history[-1].cos", label: "Doc Cos", fmt: num}',
                '  tau50_f1: {ref: "legacy_probe.json::b2[\'tau_0.50\'].f1", label: "F1@0.5", fmt: pct}',
                'docs: ["ideas/26-12-05-note.md"]',
                "cost_usd: 4.5",
                "pin_in_overview: true",
                "---",
                "Worked well.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (exp_dir / "nodes" / "E004-v1-stale.md").write_text(
        "\n".join(
            [
                "---",
                "id: E004",
                "direction: D01",
                "kind: train",
                "scope: model:E001",
                "status: completed",
                "epistemic: stepping_stone",
                'title: "Stale v1 Stepping Stone"',
                'parents: [{id: E001, rel: builds_on}]',
                'model_lineage: {parents: [E001], relation: finetune}',
                'eval_runs: [{run_id: "eval_old_v1", eval_version: "v1"}]',
                "---",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (exp_dir / "nodes" / "E005-transfer-b.md").write_text(
        "\n".join(
            [
                "---",
                "id: E005",
                "direction: D01",
                "kind: train",
                "scope: model:E002",
                "status: conditional",
                "epistemic: open",
                'title: "Transfer Recipe to Model B"',
                "parents:",
                '  - {id: E002, rel: builds_on}',
                '  - {id: E003, rel: triggers_if, condition: "E003 Tier 1 > 50%"}',
                'model_lineage: {parents: [E002], relation: finetune}',
                "---",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    return exp_dir, runs_dir, diag_dir, notes_dir


def test_store_multi_root_eval_versions_and_diagnostics(tmp_path: Path) -> None:
    exp_dir, runs_dir, diag_dir, notes_dir = _seed_sample_workspace(tmp_path)
    eval_repo = EvalRunRepository(runs_dir=runs_dir)
    graph = ExperimentGraphRepository(
        experiments_dir=exp_dir,
        eval_repo=eval_repo,
        diagnostics_dir=diag_dir,
        notes_dir=notes_dir,
    )
    assert graph.validation.ok, graph.validation.errors

    payload = graph.serialize_payload()
    by_id = {n["id"]: n for n in payload["nodes"]}

    # Companion runs (11-task + _rf_odv2), legacy JSON-path + BOM + [-1], and halo.diagnostic/1 sidecar all bound!
    e3 = by_id["E003"]
    assert e3["metrics"]["refcoco_m"]["value"] == pytest.approx(0.45)
    assert e3["metrics"]["rf_odv2_local"]["value"] == pytest.approx(0.04)
    assert e3["metrics"]["sam3_r2"]["value"] == pytest.approx(0.3125)
    assert e3["metrics"]["last_cos"]["value"] == pytest.approx(0.96)
    assert e3["metrics"]["tau50_f1"]["value"] == pytest.approx(0.78)
    assert e3["metrics"]["auto_r2"]["value"] == pytest.approx(0.42)
    assert e3["metrics"]["refcoco_m"]["delta_vs_base"]["diff"] == pytest.approx(0.25)

    # Apples-to-apples eval-version guard catches v1 vs v2 mismatch instead of fake delta!
    e4 = by_id["E004"]
    delta_v1_vs_v2 = e4["metrics"]["refcoco_m"]["delta_vs_base"]
    assert delta_v1_vs_v2["version_mismatch"] is True
    assert delta_v1_vs_v2["diff"] is None

    # Model Genealogy cleanly roots E005 under E002 (separate from E001) despite cross-model transfer edge.
    assert by_id["E005"]["root_base"] == "E002"
    assert by_id["E003"]["root_base"] == "E001"

    # Ready queue surfaces both triggered conditional E005 and stale-eval stepping stone E004.
    ready_kinds = {(item["node_id"], item["kind"]) for item in payload["ready_queue"]}
    assert ("E005", "conditional_ready") in ready_kinds
    assert ("E004", "needs_reeval") in ready_kinds

    # Switching active_base to E002 flips scope_matches_active cleanly without breaking IDs.
    proj_path = exp_dir / "project.yaml"
    proj_path.write_text(proj_path.read_text(encoding="utf-8").replace("active_base: E001", "active_base: E002"), encoding="utf-8")
    graph.reload()
    switched = graph.serialize_payload()
    d1_insights = {ins["text"]: ins["scope_matches_active"] for ins in switched["directions"][0]["insights"]}
    assert d1_insights["Shared teacher sink is model-agnostic"] is True
    assert d1_insights["Model-A specific quirk"] is False


def test_invariants_catch_cycles_and_missing_revive_if(tmp_path: Path) -> None:
    exp_dir, runs_dir, diag_dir, notes_dir = _seed_sample_workspace(tmp_path)

    # 1. conditional_kill without protocol.revive_if must fail validation.
    (exp_dir / "nodes" / "E006-bad-kill.md").write_text(
        "---\nid: E006\ndirection: D01\nkind: train\nstatus: completed\nepistemic: conditional_kill\ntitle: Bad Kill\n---\n",
        encoding="utf-8",
    )
    graph = ExperimentGraphRepository(
        experiments_dir=exp_dir,
        eval_repo=EvalRunRepository(runs_dir=runs_dir),
        diagnostics_dir=diag_dir,
        notes_dir=notes_dir,
    )
    assert not graph.validation.ok
    assert any("revive_if" in err for err in graph.validation.errors)
    (exp_dir / "nodes" / "E006-bad-kill.md").unlink()

    # 2. Research DAG cycle E007 <-> E008 must fail validation.
    (exp_dir / "nodes" / "E007-a.md").write_text(
        "---\nid: E007\ndirection: D01\nkind: probe\nstatus: completed\nepistemic: open\ntitle: A\nparents: [{id: E008, rel: builds_on}]\n---\n",
        encoding="utf-8",
    )
    (exp_dir / "nodes" / "E008-b.md").write_text(
        "---\nid: E008\ndirection: D01\nkind: probe\nstatus: completed\nepistemic: open\ntitle: B\nparents: [{id: E007, rel: builds_on}]\n---\n",
        encoding="utf-8",
    )
    graph.reload()
    assert not graph.validation.ok
    assert any("Cycle detected" in err for err in graph.validation.errors)


def test_api_routes_doc_security_and_expctl_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exp_dir, runs_dir, diag_dir, notes_dir = _seed_sample_workspace(tmp_path)
    (tmp_path / "secret.md").write_text("TOP SECRET", encoding="utf-8")

    app = create_app(
        runs_dir=runs_dir,
        experiments_dir=exp_dir,
        diagnostics_dir=diag_dir,
        notes_dir=notes_dir,
    )
    client = TestClient(app)

    ov = client.get("/api/overview").json()
    assert ov["has_experiments"] is True
    assert ov["run_to_experiment"]["eval_cand_a"]["id"] == "E003"
    assert "eval_cand_a" in ov["pinned_run_ids"]

    exp = client.get("/api/experiments").json()
    assert exp["available"] is True
    assert exp["validation"]["ok"] is True
    assert len(exp["nodes"]) == 5

    doc_ok = client.get("/api/docs/ideas/26-12-05-note.md")
    assert doc_ok.status_code == 200
    assert "E003" in doc_ok.json()["content"]

    # Path traversal outside notes_dir/experiments_dir must be rejected.
    doc_escape = client.get("/api/docs/../secret.md")
    assert doc_escape.status_code == 404

    # expctl CLI validate, next-id, show by alias, ready, and build-state --write.
    with pytest.raises(SystemExit) as exc:
        expctl_main(["--experiments-dir", str(exp_dir), "validate"])
    assert exc.value.code == 0

    with pytest.raises(SystemExit) as exc:
        expctl_main(["--experiments-dir", str(exp_dir), "next-id"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip().endswith("E006")

    with pytest.raises(SystemExit) as exc:
        expctl_main(["--experiments-dir", str(exp_dir), "show", "B2+B5", "--json"])
    assert exc.value.code == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["id"] == "E003"

    with pytest.raises(SystemExit) as exc:
        expctl_main(["--experiments-dir", str(exp_dir), "build-state", "--write"])
    assert exc.value.code == 0
    state_md = (exp_dir / "STATE.md").read_text(encoding="utf-8")
    assert "# Project State — Test Project" in state_md
    assert "`E003`" in state_md
    assert state_md.index("## Next Queue") < state_md.index("## Frontier & Niche Champions")
