"""Unit tests for deterministic vision evaluation parsers, Hungarian matching, AP@50, and IFEval verifiers."""

from __future__ import annotations

import io

import numpy as np
import pytest
from datasets import Dataset
from PIL import Image

from halo.data.pipeline.vlm_rows import build_vlm_history
from scripts.eval.vision_benchmarks import decode_pil_image, has_image_payload, parse_mcq_options
from scripts.eval.vision_dedup import (
    DEFAULT_TRAIN_SYSTEM_PROMPT,
    HALO_VLM_FEATURES,
    EvalDedupIndex,
    compute_image_fingerprints,
    make_halo_row,
)
from scripts.eval.vision_metrics import (
    check_ifeval_instruction,
    compute_anls,
    compute_ap50_from_records,
    compute_iou,
    extract_mcq_letter,
    match_boxes_hungarian,
    parse_boxes,
    parse_count,
    pixel_xywh_to_norm1000,
    pixel_xyxy_to_norm1000,
    score_counting,
    score_grounding,
    score_ifeval_row,
    score_mcq,
    score_ocrbench,
    score_realworldqa,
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
    assert exact["acc50"] == 1.0 and exact["iou"] == pytest.approx(1.0) and exact["parsed"] == 1.0
    miss = score_grounding("[500, 500, 700, 700]", gt)
    assert miss["acc50"] == 0.0 and miss["iou"] == 0.0 and miss["parsed"] == 1.0
    unparsed = score_grounding("I cannot tell.", gt)
    assert unparsed["acc50"] == 0.0 and unparsed["parsed"] == 0.0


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
    assert len(imgs_0) == 1 and imgs_0[0].size == (64, 64)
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
