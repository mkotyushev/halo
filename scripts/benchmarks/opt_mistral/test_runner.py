"""CPU unit tests for the ``opt_mistral`` benchmark suite (configs, base-commit compatibility, CLI, judging, ablation)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest
import torch
import yaml
from trl import SFTConfig

from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments
from scripts.benchmarks.opt_mistral import runner
from scripts.benchmarks.reference.launching import DOES_NOT_FIT, FITS
from scripts.benchmarks.reference.provenance import create_base_tree
from scripts.benchmarks.reference.rows import Point

pytestmark = pytest.mark.cpu

BASE_COMMIT = "70cd62be9e925056afac9b8fa005bb72573079f8"


def _dummy_env_values(tmp_path: Path) -> dict[str, str]:
    return {
        "REF_SEQ": "2048",
        "REF_BATCH": "1",
        "REF_STEPS": "25",
        "REF_DATA": str(tmp_path / "data"),
        "REF_OUTPUT_DIR": str(tmp_path / "output"),
        "REF_MODEL_DIR": str(tmp_path / "model"),
        "REF_MISTRAL4_BF16": str(tmp_path / "mistral4-bf16"),
        "OPT_DEVSTRAL_BF16": str(tmp_path / "devstral-bf16"),
    }


def _fake_recording(
    rate: float,
    *,
    losses: list[float] | None = None,
    digests: dict[str, list[str]] | None = None,
    peak_gib: float = 24.5,
) -> dict:
    seq_losses = losses if losses is not None else [2.5 - 0.02 * i for i in range(25)]
    return {
        "tokens_per_second_per_gpu": rate,
        "input_rows_per_second": rate,
        "tokens_per_second": rate,
        "total_s": 10.0,
        "tokenize_s": 5.0,
        "cpu_seconds": 12.0,
        "cpus_pinned": [0, 1],
        "launch_seconds": 11.0,
        "peak_mem_allocated_gib": peak_gib,
        "peak_mem_reserved_gib": peak_gib + 2.0,
        "time_to_first_step_s": 4.2,
        "time_to_window_s": 8.0,
        "losses": seq_losses,
        "grad_norms": [1.0] * len(seq_losses),
        "batch_digests": digests if digests is not None else {"0": ["abcd1234"] * 25},
        "order_verification": {"canonical_rows_by_rank": {"0": list(range(25))}},
        "data_verification": {"result": "exact match"},
        "stepped_parameters": {"0": [100] * 25},
        "parameter_steps": {"0": [1] * 25},
        "num_steps": 25,
        "tokenizer_sha256": "toksha",
        "sample": {"file_sha256": "samplesha"},
        "workers": 2,
        "digest_columns": ["input_ids"],
    }


def test_reference_kit_untouched_and_no_forbidden_init_files() -> None:
    """opt_mistral must never touch scripts/benchmarks/reference/* or add scripts/__init__.py."""
    assert not (runner.REPO_ROOT / "scripts" / "__init__.py").exists()
    assert not (runner.REPO_ROOT / "scripts" / "benchmarks" / "__init__.py").exists()
    diff = subprocess.run(
        ["git", "diff", "--name-only", BASE_COMMIT, "--", "scripts/benchmarks/reference/"],
        cwd=runner.REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert diff.stdout.strip() == ""


def test_rows_yaml_schema_and_pinned_revisions() -> None:
    rows = runner.load_rows()
    expected = {
        "ministral-3-8b-sft-full-1gpu",
        "ministral-3-8b-sft-lora-1gpu",
        "ministral-3-8b-sft-fsdp8",
        "devstral-small-2-24b-sft-fsdp8",
        "devstral-small-2-24b-sft-lora-fsdp8",
        "mistral-small-4-119b-sft-lora-ep8",
        "ministral-3-8b-data-processing",
        "ministral-3-8b-tokenization",
    }
    assert expected.issubset(rows)
    for row_id, row in rows.items():
        assert (runner.REPO_ROOT / row["config"]).is_file(), f"missing config for {row_id}"
        assert row["model"]["revision"], f"unpinned model revision for {row_id}"
        assert row["dataset"]["revision"], f"unpinned dataset revision for {row_id}"
        if row["category"] == "sft-step-time":
            seqs = sorted({int(p["seq"]) for p in row["points"]})
            assert seqs == [1024, 2048, 4096, 8192, 16384, 32768]
            batches = {p["batch"] for p in row["points"]}
            assert batches == {1, "max"}


def test_all_configs_parse_cleanly_on_head_and_base_commit(tmp_path: Path) -> None:
    """Every YAML config must use only keys declared at base_commit AND head."""
    rows = runner.load_rows()
    dummy = _dummy_env_values(tmp_path)
    rendered_sft_paths: list[Path] = []
    seen_configs: set[str] = set()

    for row_id, row in rows.items():
        cfg_rel = row["config"]
        if cfg_rel in seen_configs:
            continue
        seen_configs.add(cfg_rel)
        text = (runner.REPO_ROOT / cfg_rel).read_text(encoding="utf-8")
        rendered = runner.render_config(text, dummy)
        cfg_path = tmp_path / f"{row_id}.yaml"
        cfg_path.write_text(rendered, encoding="utf-8")
        raw = yaml.safe_load(rendered)
        if row["launcher"] == "preparation":
            parser = HaloArgumentParser((PrepareDatasetArguments, PreprocessingConfig))
            _prep_args, prep_cfg = parser.parse_yaml_file(str(cfg_path))
            assert prep_cfg.pack_sequences is True
        else:
            assert raw["report_to"] == "none"
            assert raw["use_liger_kernel"] is True
            if not torch.cuda.is_available():
                raw["use_cpu"] = True
                cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
            parser = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
            args, sft_cfg, model_args, _dist_args = parser.parse_yaml_file(str(cfg_path))
            assert sft_cfg.max_steps == 25
            assert model_args.model_name_or_path
            assert args.train_on_completions_only is True
            rendered_sft_paths.append(cfg_path)

    # Verify every SFT config also parses on the unmodified base_commit tree.
    base_tree = create_base_tree(runner.REPO_ROOT, BASE_COMMIT, tmp_path / "base-tree")
    check_code = (
        "import sys\n"
        "from trl import SFTConfig\n"
        "from halo.configs.parser import HaloArgumentParser\n"
        "from halo.configs.sft import SFTScriptArguments\n"
        "from halo.configs.script_arguments import ModelArguments\n"
        "from halo.configs.parallelism_arguments import ParallelismArguments\n"
        "p = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))\n"
        "for path in sys.argv[1:]:\n"
        "    p.parse_yaml_file(path)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", check_code, *(str(p) for p in rendered_sft_paths)],
        cwd=base_tree,
        env={**os.environ, "PYTHONPATH": str(base_tree), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"base_commit config parse failed:\n{proc.stdout}\n{proc.stderr}"


def test_seq_lens_points_filtering_and_launch_plan() -> None:
    row = runner.require_row("ministral-3-8b-sft-lora-1gpu")
    assert runner.parse_seq_lens(["2048,8192", "32768"]) == [2048, 8192, 32768]

    pts = runner.filter_row_points(row, seq_lens=[2048, 8192])
    assert [p.key for p in pts] == ["2048x1", "2048xmax", "8192x1", "8192xmax"]

    single = runner.filter_row_points(row, seq_lens=[2048], point_labels=["2048x1"])
    assert single == [Point(2048, 1)]

    with pytest.raises(SystemExit):
        runner.filter_row_points(row, seq_lens=[9999])
    with pytest.raises(SystemExit):
        runner.filter_row_points(row, seq_lens=[2048], point_labels=["4096x1"])

    plan = runner.launch_plan([Point(2048, 1), Point(8192, 1)], repeats=2)
    assert [(p.seq, side, rep) for p, side, rep in plan] == [
        (2048, "base", 0),
        (2048, "head", 0),
        (2048, "head", 1),
        (2048, "base", 1),
        (8192, "head", 0),
        (8192, "base", 0),
        (8192, "base", 1),
        (8192, "head", 1),
    ]


def test_ensure_outside_repo_and_safe_port_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert runner.ensure_outside_repo(tmp_path / "out", "--out") == (tmp_path / "out").resolve()
    with pytest.raises(SystemExit):
        runner.ensure_outside_repo(runner.REPO_ROOT / "competition" / "tmp_out", "--out")

    monkeypatch.setattr(runner, "free_port", mock.Mock(side_effect=RuntimeError("gVisor low ephemeral range")))
    port = runner.pick_free_port()
    assert isinstance(port, int) and port > 0


@pytest.mark.parametrize("repeats", [1, 2, 3])
def test_judge_point_and_row_across_repeats(repeats: int) -> None:
    pt = Point(2048, 1)
    base_runs = [_fake_recording(1000.0 + i) for i in range(repeats)]
    head_runs = [_fake_recording(1250.0 + i) for i in range(repeats)]
    checks = ("batch_digests", "step1_loss", "loss_band", "loss_mean")

    verdict = runner.judge_point_flexible(pt, base_runs, head_runs, checks, "tokens", repeats=repeats)
    assert verdict["base_fits"] and verdict["head_fits"]
    assert verdict["speedup"] == pytest.approx(1.25, rel=0.01)
    assert verdict["checks"]["batch_digests"]["pass"]
    assert verdict["checks"]["finite_loss"]["pass"]
    assert verdict["checks"]["step1_loss"]["pass"]
    assert verdict["checks"]["loss_band"]["pass"]
    if repeats == 1:
        assert "loss_mean" not in verdict["checks"]
    else:
        assert verdict["checks"]["loss_mean"]["pass"]

    row_verdict = runner.judge_row_flexible([verdict], repeats=repeats)
    assert row_verdict["pass"] is True
    assert row_verdict["preview"] is (repeats < 3)


def test_judge_catches_digest_and_loss_failures() -> None:
    pt = Point(2048, 1)
    base = [_fake_recording(1000.0), _fake_recording(1001.0)]
    bad_head = [
        _fake_recording(1200.0, digests={"0": ["deadbeef"] * 25}, losses=[5.0] + [2.0] * 24),
        _fake_recording(1201.0, digests={"0": ["deadbeef"] * 25}, losses=[5.0] + [2.0] * 24),
    ]
    verdict = runner.judge_point_flexible(
        pt, base, bad_head, ("batch_digests", "step1_loss", "loss_band", "loss_mean"), "tokens", repeats=2
    )
    assert not verdict["checks"]["batch_digests"]["pass"]
    assert not verdict["checks"]["step1_loss"]["pass"]
    row_verdict = runner.judge_row_flexible([verdict], repeats=2)
    assert row_verdict["pass"] is False


def test_mocked_run_row_with_unlocked_head_max_and_ablate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base_tree = tmp_path / "base-tree"
    (base_tree / "scripts" / "benchmarks" / "reference").mkdir(parents=True)
    (base_tree / "scripts" / "benchmarks" / "reference" / "recording.py").write_text("# stub\n", encoding="utf-8")
    (base_tree / "scripts" / "benchmarks" / "reference" / "preparation.py").write_text("# stub\n", encoding="utf-8")

    monkeypatch.setattr(runner, "create_base_tree", lambda _repo, _commit, _dest: base_tree)
    monkeypatch.setattr(runner, "ensure_data", lambda _root, _row, lengths, _tree: {str(s): "sha" for s in lengths})
    monkeypatch.setattr(runner, "require_gpus", lambda _row: 1)
    monkeypatch.setattr(runner, "require_cpus", lambda _row: [0, 1])
    monkeypatch.setattr(runner, "resolve_model_dir", lambda _row: str(tmp_path / "tok"))
    monkeypatch.setattr(runner, "resolve_base_commit", lambda _given, _env: BASE_COMMIT)
    monkeypatch.setattr(runner, "head_state", lambda _repo, exclude=(): {"commit": "headsha", "dirty": False})
    monkeypatch.setattr(runner, "_private_prep_input", lambda _root, _row, _run_dir: None)

    def fake_run_launch(command, tree, env, log_path, _timeout):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("ok\n", encoding="utf-8")
        if "load_bench.py" in " ".join(command):
            out_arg = next(a.split("=", 1)[1] for a in command if a.startswith("--out="))
            Path(out_arg).write_text(
                json.dumps({"bf16": {"lazy": {"median_s": 1.2}}, "static_fp8": {"median_s": 0.9}}), encoding="utf-8"
            )
            return FITS
        batch = int(env.get("REF_BATCH", "1"))
        side_is_head = Path(tree) == runner.REPO_ROOT
        # Simulate base fitting up to batch=2, head fitting up to batch=4.
        max_fit = 4 if side_is_head else 2
        if batch > max_fit:
            log_path.write_text("CUDA out of memory\n", encoding="utf-8")
            return DOES_NOT_FIT
        rate = (1200.0 if side_is_head else 1000.0) * (1.0 + 0.1 * batch)
        Path(env["REF_OUT"]).write_text(json.dumps(_fake_recording(rate)), encoding="utf-8")
        return FITS

    monkeypatch.setattr(runner, "run_launch", fake_run_launch)

    out_dir = tmp_path / "out-run"
    result = runner.run_row(
        "ministral-3-8b-sft-lora-1gpu",
        base=BASE_COMMIT,
        root_arg=str(tmp_path / "scratch"),
        out_arg=str(out_dir),
        repeats=1,
        seq_lens=[2048],
        point_labels=None,
        timeout=60,
        probe_head_max=True,
    )
    assert result["verdict"]["pass"] is True
    assert result["max_batch"][0]["found"] == 2
    assert result["unlocked_head_max"][0]["head_max_batch"] == 4
    assert (out_dir / "result.json").is_file()
    report = runner.format_report(result)
    assert "ministral-3-8b-sft-lora-1gpu" in report
    assert "head_max_batch=4" in report

    # Verify 4-stage ablation writes ablation.json cleanly.
    ablate_out = tmp_path / "out-ablate"
    rc = runner.main(
        [
            "ablate",
            "ministral-3-8b-sft-lora-1gpu",
            "--base",
            BASE_COMMIT,
            "--root",
            str(tmp_path / "scratch"),
            "--out",
            str(ablate_out),
            "--seq-lens",
            "2048",
            "--repeats",
            "1",
            "--stages",
            "prep,load,sft,unlocked-max",
        ]
    )
    assert rc == 0
    ablation = json.loads((ablate_out / "ablation.json").read_text(encoding="utf-8"))
    assert set(ablation["results"]) == {"prep", "load", "sft"}
    assert ablation["results"]["sft"]["unlocked_head_max"][0]["head_max_batch"] == 4


def test_phase2b_suite_yaml_references_valid_rows() -> None:
    suite_path = runner.REPO_ROOT / "scripts" / "benchmarks" / "opt_mistral" / "phase2b_suite.yaml"
    suite = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    assert suite["base_commit"] == BASE_COMMIT
    opt_rows = runner.load_rows()
    ref_raw = yaml.safe_load(
        (runner.REPO_ROOT / "scripts" / "benchmarks" / "reference" / "rows.yaml").read_text(encoding="utf-8")
    )
    ref_rows = {r["id"] for r in ref_raw["rows"]}

    run_ids = set()
    for entry in suite["runs"]:
        run_ids.add(entry["id"])
        kind = entry["kind"]
        if kind in ("opt_mistral_runner", "load_bench"):
            assert entry["row"] in opt_rows, f"Unknown opt_mistral row: {entry['row']}"
        elif kind in ("reference_compare", "reference_preview"):
            assert entry["row"] in ref_rows, f"Unknown reference row: {entry['row']}"
        elif kind == "reference_compare_completed":
            for rid in entry["rows"]:
                assert rid in ref_rows, f"Unknown reference row: {rid}"
            for art in entry["artifacts"]:
                assert (runner.REPO_ROOT / art).is_file(), f"Missing artifact: {art}"
    assert "ep8-fp32-experts-qwen35-35b" in run_ids
    assert "modularity-qwen3-4b-1gpu" in run_ids
    assert "headline-ministral3-8b-full-1gpu" in run_ids
