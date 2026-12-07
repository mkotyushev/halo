"""Unit tests for deterministic vision evaluation parsers, Hungarian matching, AP@50, and IFEval verifiers."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from PIL import Image

from halo.data.pipeline.vlm_rows import build_vlm_history
from scripts.eval.thinking import resolve_task_max_tokens
from scripts.eval.vision_benchmarks import (
    decode_pil_image,
    has_image_payload,
    load_task_items,
    parse_mcq_options,
)
from scripts.eval.vision_dedup import (
    DEFAULT_TRAIN_SYSTEM_PROMPT,
    HALO_VLM_FEATURES,
    EvalDedupIndex,
    compute_image_fingerprints,
    make_halo_row,
)
from scripts.eval.vision_metrics import (
    LabeledBox,
    check_ifeval_instruction,
    compute_anls,
    compute_ap50_from_records,
    compute_box_area_fraction,
    compute_il_mcc,
    compute_iou,
    detect_repetition_collapse,
    extract_mcq_letter,
    match_boxes_hungarian,
    parse_boxes,
    parse_count,
    parse_labeled_boxes,
    pixel_xywh_to_norm1000,
    pixel_xyxy_to_norm1000,
    resolve_box_area_stratum,
    resolve_rf_odv2_size_bucket,
    score_coco_det_dataset,
    score_counting,
    score_grounding,
    score_grounding_dataset,
    score_ifeval_row,
    score_mcq,
    score_ocrbench,
    score_realworldqa,
    score_rf_odv2_dataset,
)


def test_parse_boxes_handles_json_brackets_and_unit_scale():
    assert parse_boxes("[[100, 200, 300, 400]]") == [(100.0, 200.0, 300.0, 400.0)]
    assert parse_boxes('```json\n{"boxes": [[10, 20, 50, 80], [0, 0, 0, 0]]}\n```') == [(10.0, 20.0, 50.0, 80.0)]
    assert parse_boxes('{"boxes": []}') == []
    assert parse_boxes("[]") == []
    assert parse_boxes("Target is at [0.1, 0.2, 0.5, 0.8].") == [(100.0, 200.0, 500.0, 800.0)]
    assert parse_boxes("<box>12, 34, 560, 780</box>") == [(12.0, 34.0, 560.0, 780.0)]
    assert parse_boxes("No object found in this image.") == []


def test_pixel_to_norm1000_conversions_and_iou():
    box = pixel_xywh_to_norm1000([50.0, 100.0, 250.0, 100.0], width=500, height=400)
    assert box == pytest.approx((100.0, 250.0, 600.0, 500.0))
    box_xyxy = pixel_xyxy_to_norm1000([50.0, 100.0, 300.0, 200.0], width=500, height=400)
    assert box_xyxy == pytest.approx(box)
    assert compute_iou(box, box) == pytest.approx(1.0)
    assert compute_iou((0.0, 0.0, 100.0, 100.0), (50.0, 0.0, 150.0, 100.0)) == pytest.approx(1.0 / 3.0)
    assert compute_iou((0.0, 0.0, 10.0, 10.0), (20.0, 20.0, 30.0, 30.0)) == 0.0


def test_score_grounding_threshold_and_parse_failure():
    gt = (100.0, 100.0, 300.0, 300.0)
    exact = score_grounding("[100, 100, 300, 300]", gt)
    assert exact["acc50"] == 1.0 and exact["acc75"] == 1.0 and exact["iou"] == pytest.approx(1.0) and exact["parsed"] == 1.0
    coarse = score_grounding("[100, 100, 260, 260]", gt)
    assert coarse["acc50"] == 1.0 and coarse["acc75"] == 0.0
    miss = score_grounding("[500, 500, 700, 700]", gt)
    assert miss["acc50"] == 0.0 and miss["acc75"] == 0.0 and miss["iou"] == 0.0 and miss["parsed"] == 1.0
    unparsed = score_grounding("I cannot tell.", gt)
    assert unparsed["acc50"] == 0.0 and unparsed["acc75"] == 0.0 and unparsed["parsed"] == 0.0


def test_grounding_dataset_acc75_and_box_area_strata():
    small_gt = (10.0, 10.0, 60.0, 60.0)  # 0.25% area
    med_gt = (100.0, 100.0, 300.0, 300.0)  # 4% area
    large_gt = (0.0, 0.0, 500.0, 500.0)  # 25% area
    assert compute_box_area_fraction(small_gt) == pytest.approx(0.0025)
    assert resolve_box_area_stratum(small_gt) == "small"
    assert resolve_box_area_stratum(med_gt) == "medium"
    assert resolve_box_area_stratum(large_gt) == "large"

    summary = score_grounding_dataset(
        [(10.0, 10.0, 60.0, 60.0), (100.0, 100.0, 260.0, 260.0), None],
        [small_gt, med_gt, large_gt],
    )
    assert summary["acc50"] == pytest.approx(2.0 / 3.0)
    assert summary["acc75"] == pytest.approx(1.0 / 3.0)
    assert summary["acc50_small"] == 1.0 and summary["acc75_small"] == 1.0
    assert summary["acc50_medium"] == 1.0 and summary["acc75_medium"] == 0.0
    assert summary["acc50_large"] == 0.0 and summary["acc75_large"] == 0.0
    assert summary["n_small"] == 1.0 and summary["n_medium"] == 1.0 and summary["n_large"] == 1.0


def test_coco_det_folds_absent_fps_and_computes_cg_f1_and_f1_75():
    gt_small = (0.0, 0.0, 50.0, 50.0)  # 0.25%
    gt_large = (200.0, 200.0, 600.0, 600.0)  # 16%
    # Query 0 (present): tight match on gt_small, coarse (IoU ~0.64) match on gt_large, plus 1 duplicate FP on gt_small
    # Query 1 (absent): correctly returns []
    # Query 2 (absent): hallucinates 2 boxes -> MUST penalize overall f1_50, f1_75, ap50, and il_mcc!
    preds = [
        [(0.0, 0.0, 50.0, 50.0), (200.0, 200.0, 520.0, 520.0), (2.0, 2.0, 48.0, 48.0)],
        [],
        [(10.0, 10.0, 100.0, 100.0), (300.0, 300.0, 400.0, 400.0)],
    ]
    gts = [[gt_small, gt_large], [], []]
    is_absent = [False, True, True]

    summary, details = score_coco_det_dataset(preds, gts, is_absent)
    # Present-only: TP@50=2, FP@50=1, FN@50=0 -> present_prec=2/3, present_rec=1.0, present_f1=0.8
    assert summary["present_f1_50"] == pytest.approx(0.8)
    # Overall with 2 absent FP boxes folded in: TP@50=2, FP@50=3, FN@50=0 -> prec=2/5, rec=1.0, f1=4/7
    assert summary["f1_50"] == pytest.approx(4.0 / 7.0)
    assert summary["f1_50"] < summary["present_f1_50"]
    assert summary["ap50"] < summary["present_ap50"]
    # Tight IoU@75: only gt_small matches -> TP@75=1, present FP=2, overall FP=4, FN=1
    assert summary["present_f1_75"] == pytest.approx(2.0 * (1.0 / 3.0) * 0.5 / ((1.0 / 3.0) + 0.5))
    assert summary["f1_75"] == pytest.approx(2.0 * (1.0 / 5.0) * 0.5 / ((1.0 / 5.0) + 0.5))
    # IL_MCC: img_tp=1, img_fp=1, img_fn=0, img_tn=1 -> (1*1 - 1*0) / sqrt(2*1*2*1) = 0.5
    assert compute_il_mcc(1, 1, 0, 1) == pytest.approx(0.5)
    assert summary["il_mcc"] == pytest.approx(0.5)
    assert summary["cg_f1"] == pytest.approx(0.5 * 0.8)
    assert summary["absent_fp_rate"] == pytest.approx(0.5)
    assert summary["absent_fp_boxes"] == 2.0
    assert summary["duplicate_fp_rate"] == pytest.approx(1.0 / 3.0)
    assert summary["recall_50_small"] == 1.0 and summary["recall_75_small"] == 1.0
    assert summary["recall_50_large"] == 1.0 and summary["recall_75_large"] == 0.0
    assert details[0]["duplicate_fp"] == 1 and details[2]["absent_fp"] == 1.0


def test_hungarian_matching_and_ap50():
    gt = [(0.0, 0.0, 100.0, 100.0), (200.0, 200.0, 300.0, 300.0)]
    preds = [(205.0, 200.0, 300.0, 300.0), (500.0, 500.0, 600.0, 600.0), (0.0, 0.0, 95.0, 100.0)]
    match = match_boxes_hungarian(preds, gt, iou_threshold=0.5)
    assert match.tp == 2
    assert match.fp == 1
    assert match.fn == 0
    assert match.matched_flags == (True, False, True)
    assert match.mean_matched_iou > 0.9

    ap_perfect = compute_ap50_from_records([(1.0, True), (0.9, True)], total_gt=2)
    assert ap_perfect == pytest.approx(1.0)
    ap_half = compute_ap50_from_records([(1.0, True), (0.9, False)], total_gt=2)
    assert ap_half == pytest.approx(51.0 / 101.0)


def test_counting_parser_and_scorer():
    assert parse_count("7") == 7
    assert parse_count('{"count": 12}') == 12
    assert parse_count("There are three cats in the image.") == 3
    assert parse_count("Answer: 0") == 0
    assert parse_count("Final answer: \\boxed{14}") == 14
    assert parse_count("unclear") is None
    assert score_counting("5", 5) == {"exact_match": 1.0, "abs_error": 0.0, "parsed": 1.0}
    assert score_counting("4", 6) == {"exact_match": 0.0, "abs_error": 2.0, "parsed": 1.0}


def test_mcq_and_realworldqa_avoid_article_false_positives():
    assert extract_mcq_letter("A", "ABCD") == "A"
    assert extract_mcq_letter("(C)", "ABCD") == "C"
    assert extract_mcq_letter("Looking closely, the answer is B.", "ABCD") == "B"
    assert extract_mcq_letter("A cat sits on a mat and looks left.", "ABCD") is None
    assert score_mcq("Final answer: J", "J", valid_letters="ABCDEFGHIJ")["accuracy"] == 1.0
    assert score_mcq("(B)", "(B)", valid_letters="ABCD")["accuracy"] == 1.0

    q_mcq = "Which is closer? A. Car B. Truck C. Bus"
    assert score_realworldqa("B", "B", question=q_mcq)["accuracy"] == 1.0
    assert score_realworldqa("Yes.", "Yes", question="Is the truck red?")["accuracy"] == 1.0
    assert score_realworldqa("three", "3", question="How many cones?")["accuracy"] == 1.0


def test_ocrbench_and_anls():
    assert score_ocrbench("The sign reads CENTRE.", ["CENTRE"], dataset_name="IIIT5K")["accuracy"] == 1.0
    assert score_ocrbench("centre", ["CENTRE"], dataset_name="IIIT5K")["accuracy"] == 1.0
    assert score_ocrbench("x + y = 2", ["x+y=2"], dataset_name="HME100K")["accuracy"] == 1.0
    assert score_ocrbench("X+Y=2", ["x+y=2"], dataset_name="HME100K")["accuracy"] == 0.0
    assert compute_anls("Total: 42", ["total: 42"]) == pytest.approx(1.0)
    assert compute_anls("completely different", ["total: 42"]) == 0.0


def test_ifeval_strict_verifiers_cover_core_constraints():
    assert check_ifeval_instruction("No commas here at all.", "punctuation:no_comma", {}) is True
    assert check_ifeval_instruction("Wait, comma!", "punctuation:no_comma", {}) is False
    assert (
        check_ifeval_instruction(
            "*Section A* and *Section B* and **Section C**",
            "detectable_format:number_highlighted_sections",
            {"num_highlights": 3},
        )
        is True
    )
    assert (
        check_ifeval_instruction(
            '{"key": "val"}',
            "detectable_format:json_format",
            {},
        )
        is True
    )
    assert (
        check_ifeval_instruction(
            "not json",
            "detectable_format:json_format",
            {},
        )
        is False
    )
    assert (
        check_ifeval_instruction(
            "One two three four five.",
            "length_constraints:number_words",
            {"relation": "at least", "num_words": 5},
        )
        is True
    )
    assert (
        check_ifeval_instruction(
            "First response\n******\nSecond response",
            "combination:two_responses",
            {},
        )
        is True
    )
    row_score = score_ifeval_row(
        "Hello world [name] [city]",
        ["punctuation:no_comma", "detectable_content:number_placeholders"],
        [{}, {"num_placeholders": 2}],
    )
    assert row_score == {"prompt_strict": 1.0, "instruction_strict": 1.0}
    row_fail = score_ifeval_row(
        "Hello, world [name]",
        ["punctuation:no_comma", "detectable_content:number_placeholders"],
        [{}, {"num_placeholders": 2}],
    )
    assert row_fail == {"prompt_strict": 0.0, "instruction_strict": 0.0}

    # Verify all 25 official google/IFEval instruction IDs are recognized without ValueError.
    all_25 = [
        ("change_case:capital_word_frequency", {"capital_frequency": 1, "capital_relation": "at least"}),
        ("change_case:english_capital", {}),
        ("change_case:english_lowercase", {}),
        ("combination:repeat_prompt", {"prompt_to_repeat": "hi"}),
        ("combination:two_responses", {}),
        ("detectable_content:number_placeholders", {"num_placeholders": 1}),
        ("detectable_content:postscript", {"postscript_marker": "P.S."}),
        ("detectable_format:constrained_response", {}),
        ("detectable_format:json_format", {}),
        ("detectable_format:multiple_sections", {"section_spliter": "Section", "num_sections": 2}),
        ("detectable_format:number_bullet_lists", {"num_bullets": 1}),
        ("detectable_format:number_highlighted_sections", {"num_highlights": 1}),
        ("detectable_format:title", {}),
        ("keywords:existence", {"keywords": ["hello"]}),
        ("keywords:forbidden_words", {"forbidden_words": ["bad"]}),
        ("keywords:frequency", {"keyword": "hello", "frequency": 1, "relation": "at least"}),
        ("keywords:letter_frequency", {"letter": "a", "let_frequency": 1, "let_relation": "at least"}),
        ("language:response_language", {"language": "en"}),
        ("length_constraints:nth_paragraph_first_word", {"num_paragraphs": 1, "nth_paragraph": 1, "first_word": "hi"}),
        ("length_constraints:number_paragraphs", {"num_paragraphs": 1}),
        ("length_constraints:number_sentences", {"num_sentences": 1, "relation": "at least"}),
        ("length_constraints:number_words", {"num_words": 1, "relation": "at least"}),
        ("punctuation:no_comma", {}),
        ("startend:end_checker", {"end_phrase": "bye"}),
        ("startend:quotation", {}),
    ]
    for inst_id, kw in all_25:
        assert isinstance(check_ifeval_instruction("HELLO WORLD", inst_id, kw), bool)
    assert check_ifeval_instruction("ALL CAPS TEXT", "change_case:english_capital", {}) is True


def test_eval_dedup_index_catches_exact_and_near_duplicate_images():
    rng = np.random.default_rng(7)
    base_arr = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    eval_img = Image.fromarray(base_arr, mode="RGB")
    sha, dh, ph = compute_image_fingerprints(eval_img)
    index = EvalDedupIndex(sha256s={sha}, dhashes=[dh], phashes=[ph], per_task_counts={"test": 1})

    assert index.check_collision(sha, dh, ph, threshold=6) == "exact_sha256"

    # Slightly resized / perturbed copy changes SHA-256 but must still trigger perceptual hash collision.
    perturbed = eval_img.resize((120, 120), Image.Resampling.BILINEAR).resize((128, 128), Image.Resampling.BILINEAR)
    p_sha, p_dh, p_ph = compute_image_fingerprints(perturbed)
    assert p_sha != sha
    assert index.check_collision(p_sha, p_dh, p_ph, threshold=6) in ("dhash_collision", "phash_collision")

    # Distinct structured image must pass cleanly.
    other_arr = np.zeros((128, 128, 3), dtype=np.uint8)
    other_arr[:64, :, :] = 255
    other_arr[:, :64, 1] = 180
    other_sha, other_dh, other_ph = compute_image_fingerprints(Image.fromarray(other_arr, mode="RGB"))
    assert index.check_collision(other_sha, other_dh, other_ph, threshold=6) is None


def test_halo_vlm_dataset_schema_supports_mixed_image_and_text_rows():
    img = Image.new("RGB", (64, 64), color=(12, 34, 56))
    row_img = make_halo_row(
        system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
        user_text="Locate the box.",
        assistant_text="[10, 20, 30, 40]",
        images=[img],
        answer="[10, 20, 30, 40]",
        solution="",
        confidence=1.0,
        source="openimages_det",
        task_type="detection",
    )
    row_txt = make_halo_row(
        system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
        user_text="Explain recursion.",
        assistant_text="Recursion is a function calling itself.",
        images=[],
        answer="",
        solution="",
        confidence=0.5,
        source="self_replay_magpie_text",
        task_type="self_replay_text",
    )
    ds = Dataset.from_list([row_img, row_txt], features=HALO_VLM_FEATURES)
    assert len(ds) == 2
    assert len(ds[0]["images"]) == 1
    assert ds[0]["images"][0].size == (64, 64)
    assert ds[1]["images"] == []
    assert ds[0]["messages"][0]["role"] == "system"
    assert ds[0]["confidence"] == pytest.approx(1.0)
    assert ds[1]["confidence"] == pytest.approx(0.5)

    # Verify both image and text-only rows pass directly through Halo's VLM history builder.
    conv_img, imgs_0 = build_vlm_history(ds[0]["messages"], ds[0]["images"])
    assert len(imgs_0) == 1 and getattr(imgs_0[0], "pixels", imgs_0[0]).size == (64, 64)
    assert conv_img[0]["role"] == "system"

    conv_txt, imgs_1 = build_vlm_history(ds[1]["messages"], ds[1]["images"])
    assert imgs_1 == []
    assert conv_txt[-1]["role"] == "assistant"


def test_decode_pil_image_handles_raw_parquet_image_structs():
    buf = io.BytesIO()
    Image.new("RGBA", (32, 24), color=(10, 20, 30, 255)).save(buf, format="PNG")
    assert not has_image_payload(None)
    assert not has_image_payload({"bytes": None, "path": None})
    assert has_image_payload({"bytes": buf.getvalue(), "path": None})
    decoded = decode_pil_image({"bytes": buf.getvalue(), "path": None})
    assert decoded.mode == "RGB"
    assert decoded.size == (32, 24)
    assert parse_mcq_options({"A": "3x1", "B": "3x2"}) == {"A": "3x1", "B": "3x2"}
    assert parse_mcq_options("A: left, B: back, C: right, D: below") == {
        "A": "left",
        "B": "back",
        "C": "right",
        "D": "below",
    }


def test_parse_labeled_boxes_and_rf_odv2_collapse_scoring():
    classes = ["car", "hard hat"]
    clean_text = '```json\n[{"label": "Cars", "bbox": [10, 20, 60, 70]}, {"label": "hard_hat", "bbox": [100, 100, 160, 160]}]\n```'
    dets, parsed_clean = parse_labeled_boxes(clean_text, valid_classes=classes)
    assert parsed_clean is True
    assert len(dets) == 2
    assert dets[0].label == "car" and dets[1].label == "hard hat"

    # Truncated mid-array JSON still recovers emitted complete objects while flagging parsed_clean=False.
    trunc_text = '[{"label": "car", "bbox": [10, 20, 60, 70]}, {"label": "car", "bbox": [10, 20, 60, 70]}, {"label": "car", "bbox": [10, 20,'
    rec_dets, rec_clean = parse_labeled_boxes(trunc_text, valid_classes=classes)
    assert rec_clean is False
    assert len(rec_dets) == 2

    # Repetition collapse detection flags repeated near-identical boxes.
    loop_pred = json.dumps([{"label": "car", "bbox": [100, 100, 140, 140]}] * 6)
    loop_dets, _ = parse_labeled_boxes(loop_pred, valid_classes=["car"])
    col = detect_repetition_collapse(loop_pred, loop_dets, parsed_clean=True)
    assert col["loop_collapse"] is True
    assert col["dup_box_count"] == 5

    # Full RF-ODv2 dataset scoring across 2 scenes (1 non-aligned perfect, 1 axis-aligned loop collapse).
    assert resolve_rf_odv2_size_bucket((0.0, 0.0, 50.0, 50.0)) == "<1%"
    assert resolve_rf_odv2_size_bucket((0.0, 0.0, 150.0, 150.0)) == "1-<3%"
    assert resolve_rf_odv2_size_bucket((0.0, 0.0, 250.0, 250.0)) == "3-<10%"
    assert resolve_rf_odv2_size_bucket((0.0, 0.0, 400.0, 400.0)) == ">=10%"

    gt_0 = [
        LabeledBox("car", (10.0, 20.0, 60.0, 70.0)),  # 0.25% -> <1%
        LabeledBox("hard hat", (200.0, 200.0, 600.0, 600.0)),  # 16% -> >=10%
    ]
    gt_1 = [LabeledBox("car", (100.0, 100.0 + i * 35.0, 140.0, 130.0 + i * 35.0)) for i in range(16)]
    pred_0 = json.dumps(
        [
            {"label": "car", "bbox": [10, 20, 60, 70]},
            {"label": "hard hat", "bbox": [200, 200, 600, 600]},
        ]
    )
    summary, details = score_rf_odv2_dataset(
        [pred_0, loop_pred],
        [gt_0, gt_1],
        [["car", "hard hat"], ["car"]],
        [
            {"domain": "health_safety", "count_bucket": "0-50", "tier": "tier1_post_2025", "stress_axis_aligned": False},
            {"domain": "transport_logistics_retail", "count_bucket": "0-50", "tier": "tier1_post_2025", "stress_axis_aligned": True},
        ],
    )
    assert summary["map50"] > 0.5
    assert summary["recall_50_sz_ge10"] == 1.0
    assert summary["loop_collapse_rate"] == pytest.approx(0.5)
    assert summary["loop_collapse_rate_axis_aligned"] == pytest.approx(1.0)
    assert summary["loop_collapse_rate_non_aligned"] == pytest.approx(0.0)
    assert summary["f1_50_non_aligned_count_matched"] == pytest.approx(1.0)
    assert details[0]["f1_50"] == pytest.approx(1.0)
    assert details[1]["loop_collapse"] is True


def test_load_rf_odv2_local_parquet_and_dynamic_token_budget(tmp_path: Path):
    buf = io.BytesIO()
    Image.new("RGB", (2000, 1000), color=(40, 80, 120)).save(buf, format="PNG")
    img_bytes = buf.getvalue()

    small_anns = [{"ann_id": 1, "label": "car", "bbox_xyxy_px": [100, 100, 200, 200], "bbox_norm1000": [50, 100, 100, 200]}]
    dense_anns = [
        {"ann_id": i + 1, "label": "panel", "bbox_xyxy_px": [10, 10, 30, 30], "bbox_norm1000": [5, 10, 15, 30]}
        for i in range(210)
    ]
    rows = [
        {
            "image_id": "img_small",
            "image_bytes": img_bytes,
            "width": 2000,
            "height": 1000,
            "domain": "transport_logistics_retail",
            "task_id": "cars",
            "task_classes_json": json.dumps(["car", "truck"]),
            "annotations_json": json.dumps(small_anns),
            "auto_stats_json": json.dumps({"count_bucket": "0-50", "axis_alignment": {"stress_axis_aligned": True, "max_collinear_run": 12}}),
            "provenance_json": json.dumps({"tier": "tier1_post_2025", "license": "CC-BY-4.0", "source": "openaerialmap"}),
            "tags_json": json.dumps([]),
        },
        {
            "image_id": "img_dense",
            "image_bytes": img_bytes,
            "width": 2000,
            "height": 1000,
            "domain": "industry_infrastructure",
            "task_id": "solar",
            "task_classes_json": json.dumps(["panel"]),
            "annotations_json": json.dumps(dense_anns),
            "auto_stats_json": json.dumps({"count_bucket": "201-400", "axis_alignment": {"stress_axis_aligned": False}}),
            "provenance_json": json.dumps({"tier": "tier1_post_2025", "license": "CC-BY-4.0", "source": "pvis"}),
            "tags_json": json.dumps([]),
        },
    ]
    pq_path = tmp_path / "rf_odv2_local_v1.parquet"
    pq.write_table(pa.Table.from_pylist(rows), pq_path)

    rot_rows = [
        {
            "image_id": "img_small_rot35",
            "source_image_id": "img_small",
            "angle_deg": 35.0,
            "image_bytes": img_bytes,
            "width": 2000,
            "height": 1000,
            "domain": "transport_logistics_retail",
            "task_id": "cars",
            "task_classes_json": json.dumps(["car", "truck"]),
            "annotations_json": json.dumps(small_anns),
            "auto_stats_json": json.dumps({"count_bucket": "0-50", "axis_alignment": {"stress_axis_aligned": False}}),
        }
    ]
    pq.write_table(pa.Table.from_pylist(rot_rows), tmp_path / "rf_odv2_local_v1_rot35.parquet")

    items = load_task_items("rf_odv2_local", max_image_side=1540, rf_odv2_dataset=str(pq_path))
    assert len(items) == 2
    assert items[0].images[0].size == (1540, 770)
    assert items[0].max_new_tokens == 4096
    assert items[1].max_new_tokens == 8192
    assert items[0].metadata["stress_axis_aligned"] is True
    assert resolve_task_max_tokens("rf_odv2_local", thinking_enabled=False, base_override=8192) == 8192
    assert resolve_task_max_tokens("rf_odv2_local", thinking_enabled=True, thinking_budget=1536, base_override=8192) == 9728

    rot_items = load_task_items("rf_odv2_local_rot35", max_image_side=1540, rf_odv2_dataset=str(pq_path))
    assert len(rot_items) == 1
    assert rot_items[0].metadata["source_image_id"] == "img_small"


def test_load_rf_odv2_local_hub_resolves_test_and_rot35_splits(monkeypatch: pytest.MonkeyPatch):
    buf = io.BytesIO()
    Image.new("RGB", (640, 480), color=(10, 20, 30)).save(buf, format="PNG")
    img_bytes = buf.getvalue()
    seen: list[tuple[str, str]] = []

    def _fake_load_dataset(repo_id: str, *, split: str):
        seen.append((repo_id, split))
        return [
            {
                "image_id": f"hub_{split}_0",
                "source_image_id": "hub_test_0" if split == "rot35" else "",
                "angle_deg": 35.0 if split == "rot35" else 0.0,
                "image_bytes": img_bytes,
                "width": 640,
                "height": 480,
                "domain": "transport_logistics_retail",
                "task_id": "cars",
                "task_classes_json": json.dumps(["car"]),
                "annotations_json": json.dumps([{"ann_id": 1, "label": "car", "bbox_norm1000": [10, 10, 50, 50]}]),
                "auto_stats_json": json.dumps({"count_bucket": "0-50", "axis_alignment": {"stress_axis_aligned": False}}),
            }
        ]

    monkeypatch.setattr("scripts.eval.vision_benchmarks.load_dataset", _fake_load_dataset)
    base_items = load_task_items("rf_odv2_local", rf_odv2_dataset="mkotyushev/rf-odv2-local")
    rot_items = load_task_items("rf_odv2_local_rot35", rf_odv2_dataset="mkotyushev/rf-odv2-local")
    assert seen == [("mkotyushev/rf-odv2-local", "test"), ("mkotyushev/rf-odv2-local", "rot35")]
    assert len(base_items) == 1 and base_items[0].item_id == "hub_test_0"
    assert len(rot_items) == 1 and rot_items[0].metadata["source_image_id"] == "hub_test_0"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
