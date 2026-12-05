#!/usr/bin/env python3
"""CPU tests for scale_20k dense OD geometry, count stratification, visual QA validation, nested slice5k, and targets."""

from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from datasets import Features, load_dataset, load_from_disk
from PIL import Image

from halo.data.collators.self_distill import spatial_image_key, spatial_row_key
from halo.data.pipeline.vlm_rows import (
    build_vlm_history,
    build_vlm_row_processor,
    raw_image_map_view,
    vlm_map_features,
)
from scripts.before_training.build_vision_dataset import (
    SCALE20K_DENSE_SIDES,
    _compute_format_and_count_audit,
    build_box_grounded_count_row,
    build_count_mcq_row,
    build_dense_collage_2x2,
    build_dense_crop,
    build_disk_backed_dataset,
    build_multiclass_detection_row,
    build_nested_stratified_slice,
    build_rotated_dense_scene,
    decode_row_image,
    encode_row_images,
    parse_visual_qa_json,
    resolve_adaptive_side,
    resolve_count_bucket,
)
from scripts.before_training.precompute_spatial_targets import (
    _extract_query_phrase,
    _is_multiclass_detection_row,
    _override_sam3_presence_for_positive_gt,
    _parse_gt_boxes_1000,
)
from scripts.eval.vision_dedup import DEFAULT_TRAIN_SYSTEM_PROMPT, HALO_VLM_FEATURES, make_halo_row


def test_resolve_count_bucket_and_adaptive_side_cap_dense_square_tokens():
    assert resolve_count_bucket(0) == "0"
    assert resolve_count_bucket(7) == "7"
    assert resolve_count_bucket(11) == "11-12"
    assert resolve_count_bucket(15) == "13-15"
    assert resolve_count_bucket(24) == "16+"

    rng = random.Random(42)
    for _ in range(30):
        assert resolve_adaptive_side(1000, 1000, SCALE20K_DENSE_SIDES, num_boxes=95, rng=rng) <= 1008
        assert resolve_adaptive_side(1000, 1000, SCALE20K_DENSE_SIDES, num_boxes=55, rng=rng) <= 1344
    wide_sides = {resolve_adaptive_side(1600, 900, SCALE20K_DENSE_SIDES, num_boxes=60, rng=rng) for _ in range(40)}
    assert 1540 in wide_sides


def test_dense_crop_collage_and_rotation_preserve_valid_normalized_boxes():
    rng = random.Random(123)
    img = Image.new("RGB", (800, 600), color=(40, 80, 120))
    boxes = [
        ("car", (100, 100, 180, 180)),
        ("car", (200, 120, 270, 200)),
        ("person", (140, 220, 190, 320)),
        ("person", (260, 240, 310, 340)),
        ("wheel", (110, 150, 125, 170)),
        ("wheel", (210, 170, 225, 190)),
    ]

    cropped = build_dense_crop(img, boxes, rng, min_boxes=4)
    assert cropped is not None
    c_img, c_boxes = cropped
    assert c_img.size[0] < img.size[0] and c_img.size[1] < img.size[1]
    assert len(c_boxes) >= 4
    for _, (x1, y1, x2, y2) in c_boxes:
        assert 0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000

    # 2x2 collage maps tile 0 into top-left quadrant [0..500, 0..500] and tile 3 into bottom-right [500..1000, 500..1000].
    sq = Image.new("RGB", (400, 400), color=(20, 30, 40))
    tiles = [
        (sq, [("dog", (100, 100, 500, 500))]),
        (sq, [("cat", (100, 100, 500, 500))]),
        (sq, [("bird", (100, 100, 500, 500))]),
        (sq, [("car", (200, 200, 800, 800))]),
    ]
    canvas, col_boxes = build_dense_collage_2x2(tiles, cell_side=504)
    assert canvas.size == (1008, 1008)
    by_lbl = dict(col_boxes)
    assert by_lbl["dog"] == (50, 50, 250, 250)
    assert by_lbl["cat"] == (550, 50, 750, 250)
    assert by_lbl["bird"] == (50, 550, 250, 750)
    assert by_lbl["car"] == (600, 600, 900, 900)

    # Rotation by 35 deg keeps a centered square box centered and tighter than 4-corner expansion.
    rot_img, rot_boxes = build_rotated_dense_scene(sq, [("box", (400, 400, 600, 600))], angle_deg=35.0)
    assert rot_img.size[0] > sq.size[0]
    assert len(rot_boxes) == 1
    rx1, ry1, rx2, ry2 = rot_boxes[0][1]
    assert abs((rx1 + rx2) / 2.0 - 500.0) <= 2.0
    assert abs((ry1 + ry2) / 2.0 - 500.0) <= 2.0
    assert (rx2 - rx1) < 200  # rotated image expands canvas while inscribed ellipse stays tight


def test_counting_mcq_box_count_and_multiclass_targets_parse_cleanly():
    rng = random.Random(7)
    img = Image.new("RGB", (320, 240), color=(100, 100, 100))

    mcq_row = build_count_mcq_row(img, "bicycles", 7, rng, source="pixmo_count_mcq")
    assert mcq_row["task_type"] == "counting"
    assert mcq_row["answer"] in {"A", "B", "C", "D"}
    assert mcq_row["solution"] == "7"
    prompt_mcq = mcq_row["messages"][1]["content"][-1]["text"]
    assert f"({mcq_row['answer']}) 7" in prompt_mcq
    assert _extract_query_phrase(prompt_mcq) == "bicycles"

    cbox_row = build_box_grounded_count_row(img, "apple", [(10, 10, 80, 80), (100, 100, 200, 200)], source="openimages_count_boxes")
    parsed_cbox = json.loads(cbox_row["answer"])
    assert parsed_cbox["count"] == 2 and len(parsed_cbox["boxes"]) == 2
    assert len(_parse_gt_boxes_1000(cbox_row["answer"])) == 2

    dense_row = build_multiclass_detection_row(
        img,
        [("Person", (10, 20, 50, 80)), ("Car", (300, 300, 600, 500))],
        ["Car", "Person", "Dog"],
        source="openimages_dense_det",
    )
    prompt_dense = dense_row["messages"][1]["content"][-1]["text"]
    assert _is_multiclass_detection_row(prompt_dense, dense_row["answer"], dense_row["source"]) is True
    assert _extract_query_phrase(prompt_dense) == ""
    assert _parse_gt_boxes_1000(dense_row["answer"]) == [(10.0, 20.0, 50.0, 80.0), (300.0, 300.0, 600.0, 500.0)]

    assert _extract_query_phrase("Count the number of wild ducks visible in the image. Respond with ONLY the integer count.") == "wild ducks"


def test_parse_visual_qa_json_validates_mcq_yesno_and_rejects_digit_leaks():
    good_yn = json.dumps(
        {
            "mcq": {
                "question": "Where is the wooden chair located relative to the table?",
                "options": {"A": "To the left", "B": "To the right", "C": "On top", "D": "Behind"},
                "answer": "b",
            },
            "short": {"question": "Is there a laptop on the desk?", "answer": "No."},
        }
    )
    mcq, short = parse_visual_qa_json(good_yn, require_yesno=True)
    assert mcq is not None and mcq["answer"] == "B"
    assert short == {"kind": "yesno", "question": "Is there a laptop on the desk?", "answer": "No"}

    # Bare digits in short-word mode or Yes/No mode must be rejected so bare-digit collapse cannot leak in.
    bad_digit = json.dumps(
        {
            "mcq": {
                "question": "What color is the jacket?",
                "options": {"A": "Red", "B": "Red", "C": "Blue", "D": "Green"},
                "answer": "A",
            },
            "short": {"question": "How many cars?", "answer": "3"},
        }
    )
    mcq_bad, short_bad = parse_visual_qa_json(bad_digit, require_yesno=False)
    assert mcq_bad is None  # duplicate option "Red" rejected
    assert short_bad is None  # digit answer rejected

    good_sw = json.dumps(
        {
            "mcq": {
                "question": "Which weather condition is visible outside?",
                "options": {"A": "Sunny", "B": "Snowy", "C": "Foggy", "D": "Rainy"},
                "answer": "D",
            },
            "short": {"question": "What color is the bus?", "answer": "yellow"},
        }
    )
    mcq_sw, short_sw = parse_visual_qa_json(good_sw, require_yesno=False)
    assert mcq_sw is not None and mcq_sw["answer"] == "D"
    assert short_sw == {"kind": "short_word", "question": "What color is the bus?", "answer": "yellow"}


def test_nested_stratified_slice_and_format_audit_enforce_split_isolation():
    rng = random.Random(99)
    train_rows, train_gkeys = [], []
    test_rows, test_gkeys = [], []
    sources = ["openimages_dense_det", "pixmo_count_mcq", "self_replay_yesno_vqa", "docmatix"]
    for idx in range(200):
        src = sources[idx % len(sources)]
        ans = "A" if src == "pixmo_count_mcq" else ("Yes" if src == "self_replay_yesno_vqa" else '[{"label":"car","bbox":[10,10,50,50]}]')
        tt = "counting" if src == "pixmo_count_mcq" else ("self_replay_vqa" if src == "self_replay_yesno_vqa" else "detection")
        row = make_halo_row(
            system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
            user_text=f"Prompt {idx}",
            assistant_text=ans,
            images=[],
            answer=ans,
            solution="7" if src == "pixmo_count_mcq" else "",
            confidence=1.0,
            source=src,
            task_type=tt,
        )
        if idx < 180:
            train_rows.append(row)
            train_gkeys.append(f"tr_{idx // 2}")
        else:
            test_rows.append(row)
            test_gkeys.append(f"te_{idx}")

    s_train, s_test = build_nested_stratified_slice(
        train_rows,
        test_rows,
        train_group_keys=train_gkeys,
        test_group_keys=test_gkeys,
        total_rows=60,
        test_fraction=0.10,
        rng=rng,
    )
    assert len(s_test) == 6
    assert 50 <= len(s_train) <= 54
    train_prompts = {r["messages"][1]["content"][-1]["text"] for r in s_train}
    test_prompts = {r["messages"][1]["content"][-1]["text"] for r in s_test}
    full_train_prompts = {r["messages"][1]["content"][-1]["text"] for r in train_rows}
    full_test_prompts = {r["messages"][1]["content"][-1]["text"] for r in test_rows}
    assert train_prompts <= full_train_prompts
    assert test_prompts <= full_test_prompts
    assert train_prompts.isdisjoint(test_prompts)
    assert {r["source"] for r in s_train} == set(sources)

    fmt_audit = _compute_format_and_count_audit(s_train)
    assert fmt_audit["bare_int_rows"] == 0
    assert fmt_audit["mcq_letter_rows"] > 0
    assert fmt_audit["yes_no_rows"] > 0
    assert fmt_audit["counting_bucket_counts"]["7"] > 0
    assert fmt_audit["dense_multiclass_stats"]["rows"] > 0
    assert fmt_audit["dense_multiclass_stats"]["tiny_lt1pct_rate"] == 1.0


def test_disk_backed_jpeg_dataset_roundtrip_and_unveil_presence_override(tmp_path: Path):
    img = Image.new("RGB", (320, 240), color=(45, 90, 180))
    rows = [
        make_halo_row(
            system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
            user_text=f"Row {i}",
            assistant_text="A",
            images=[img],
            answer="A",
            solution="",
            confidence=1.0,
            source="unit_test",
            task_type="self_replay_vqa",
        )
        for i in range(6)
    ]
    encode_row_images(rows, quality=95)
    assert isinstance(rows[0]["images"][0], dict)
    assert rows[0]["images"][0]["bytes"][:2] == b"\xff\xd8"  # JPEG magic bytes
    assert decode_row_image(rows[0]["images"][0]).size == (320, 240)

    cache_dir = tmp_path / "arrow_cache"
    ds_a = build_disk_backed_dataset(rows[:4], HALO_VLM_FEATURES, cache_dir=cache_dir, tag="train", writer_batch_size=2)
    ds_b = build_disk_backed_dataset(rows[4:], HALO_VLM_FEATURES, cache_dir=cache_dir, tag="test", writer_batch_size=2)
    assert len(ds_a) == 4 and len(ds_b) == 2

    disk_path = tmp_path / "saved_ds"
    pq_path = tmp_path / "saved.parquet"
    ds_a.save_to_disk(str(disk_path), max_shard_size="1MB")
    ds_a.to_parquet(str(pq_path), batch_size=2)

    reloaded = load_from_disk(str(disk_path))
    assert len(reloaded) == 4 and reloaded[0]["images"][0].size == (320, 240)
    reloaded_pq = load_dataset("parquet", data_files=str(pq_path), split="train")
    assert len(reloaded_pq) == 4 and reloaded_pq[0]["images"][0].size == (320, 240)

    # Verify raw_image_map_view + preserve_encoded_images keeps JPEG bytes lossless across VLM map so spatial keys match.
    noisy_img = Image.effect_noise((224, 224), 45.0).convert("RGB")
    jpeg_rows = [
        make_halo_row(
            system_prompt=DEFAULT_TRAIN_SYSTEM_PROMPT,
            user_text=f"Noisy JPEG row {i}",
            assistant_text="A",
            images=[noisy_img],
            answer="A",
            solution="",
            confidence=1.0,
            source="unit_test",
            task_type="detection",
        )
        for i in range(3)
    ]
    encode_row_images(jpeg_rows, quality=95)
    jpeg_ds = build_disk_backed_dataset(jpeg_rows, HALO_VLM_FEATURES, cache_dir=cache_dir, tag="jpeg_rt", writer_batch_size=2)
    direct = []
    for row in jpeg_ds:
        h, ims = build_vlm_history(row["messages"], row["images"], model_supports_system_role=True)
        direct.append((spatial_row_key(h, ims), spatial_image_key(ims[0])))
    pfn = build_vlm_row_processor(
        conversation_field="messages",
        model_supports_system_role=True,
        images_field="images",
        preserve_encoded_images=True,
    )
    dropped = sorted(set(jpeg_ds.column_names) - {"task_type"})
    mapped_jpeg = raw_image_map_view(jpeg_ds, "images").map(
        pfn,
        remove_columns=dropped,
        features=Features({"task_type": jpeg_ds.features["task_type"], **vlm_map_features()}),
    )
    for idx, row in enumerate(mapped_jpeg):
        assert (spatial_row_key(row["history"], row["images"]), spatial_image_key(row["images"][0])) == direct[idx]

    # UNVEIL presence override disables presence_logits on positive-GT rows and leaves it untouched when disabled.
    out_on = SimpleNamespace(presence_logits=torch.tensor([[-5.0]]))
    _override_sam3_presence_for_positive_gt(out_on, enabled=True)
    assert out_on.presence_logits is None

    out_off = SimpleNamespace(presence_logits=torch.tensor([[-5.0]]))
    _override_sam3_presence_for_positive_gt(out_off, enabled=False)
    assert out_off.presence_logits is not None and float(out_off.presence_logits.item()) == -5.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
