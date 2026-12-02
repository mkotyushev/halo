"""Pure-Python SHA-256 and 64-bit dHash/pHash image deduplication and Halo VLM Parquet schema helpers."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from datasets import Features, Sequence, Value
from datasets import Image as HFImage
from PIL import Image
from scipy.fft import dctn

DEFAULT_TRAIN_SYSTEM_PROMPT = "You are a helpful and precise vision-language assistant."

# Pinned Halo unified VLM Parquet schema compatible with sft.py, self_distill.py, and smpo.py.
HALO_VLM_FEATURES = Features(
    {
        "messages": Sequence(
            {
                "role": Value("string"),
                "content": Sequence(
                    {
                        "type": Value("string"),
                        "text": Value("string"),
                    }
                ),
            }
        ),
        "images": Sequence(HFImage()),
        "answer": Value("string"),
        "solution": Value("string"),
        "confidence": Value("float32"),
        "source": Value("string"),
        "task_type": Value("string"),
    }
)

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def resize_rgb_image(img: Image.Image, max_side: int) -> Image.Image:
    """Convert image to RGB and aspect-preserving resize so longest edge <= ``max_side``."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    longest = max(w, h)
    if max_side > 0 and longest > max_side:
        scale = float(max_side) / float(longest)
        rgb = rgb.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BICUBIC)
    return rgb


def compute_image_fingerprints(img: Image.Image) -> tuple[str, int, int]:
    """Compute exact normalized RGB SHA-256, 64-bit dHash, and 64-bit DCT pHash using PIL/NumPy/SciPy."""
    rgb = img.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    sha256 = hashlib.sha256(buf.getvalue()).hexdigest()

    gray_d = np.asarray(rgb.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    diff = (gray_d[:, 1:] > gray_d[:, :-1]).reshape(-1)
    dhash = 0
    for bit in diff:
        dhash = (dhash << 1) | int(bit)

    gray_p = np.asarray(rgb.convert("L").resize((32, 32), Image.Resampling.BICUBIC), dtype=np.float64)
    dct_low = dctn(gray_p, type=2, norm="ortho")[:8, :8].reshape(-1)
    median = float(np.median(dct_low[1:]))
    phash = 0
    for val in dct_low:
        phash = (phash << 1) | int(val > median)
    return sha256, dhash, phash


def hamming_min_u64(query: int, bank: np.ndarray) -> int:
    """Compute minimum 64-bit Hamming distance from ``query`` to a NumPy uint64 array."""
    if bank.size == 0:
        return 64
    xor_vals = np.bitwise_xor(bank, np.uint64(query))
    byte_view = xor_vals.view(np.uint8).reshape(-1, 8)
    dists = _POPCOUNT_LUT[byte_view].sum(axis=1)
    return int(dists.min())


class EvalDedupIndex:
    """In-memory exact SHA-256 and 64-bit dHash/pHash index over all evaluation images."""

    def __init__(self, sha256s: set[str], dhashes: list[int], phashes: list[int], per_task_counts: dict[str, int]):
        self.sha256s = sha256s
        self.dhashes = np.array(dhashes, dtype=np.uint64)
        self.phashes = np.array(phashes, dtype=np.uint64)
        self.per_task_counts = per_task_counts

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "sha256s": sorted(self.sha256s),
            "dhashes": [int(x) for x in self.dhashes.tolist()],
            "phashes": [int(x) for x in self.phashes.tolist()],
            "per_task_counts": self.per_task_counts,
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)

    @classmethod
    def load(cls, path: Path) -> EvalDedupIndex:
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        return cls(
            sha256s=set(payload["sha256s"]),
            dhashes=payload["dhashes"],
            phashes=payload["phashes"],
            per_task_counts=payload["per_task_counts"],
        )

    def check_collision(
        self, sha256: str, dhash: int, phash: int, *, threshold: int, raw_url_sha256: str | None = None
    ) -> str | None:
        """Return collision reason string if the candidate overlaps any eval image, else ``None``."""
        if sha256 in self.sha256s or (raw_url_sha256 and raw_url_sha256 in self.sha256s):
            return "exact_sha256"
        if hamming_min_u64(dhash, self.dhashes) <= threshold:
            return "dhash_collision"
        if hamming_min_u64(phash, self.phashes) <= threshold:
            return "phash_collision"
        return None


def make_halo_row(
    *,
    system_prompt: str,
    user_text: str,
    assistant_text: str,
    images: list[Image.Image],
    answer: str,
    solution: str,
    confidence: float,
    source: str,
    task_type: str,
) -> dict[str, Any]:
    """Assemble one row conforming strictly to ``HALO_VLM_FEATURES``."""
    user_parts: list[dict[str, Any]] = [{"type": "image", "text": None} for _ in images]
    user_parts.append({"type": "text", "text": user_text})
    return {
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": user_parts},
            {"role": "assistant", "content": [{"type": "text", "text": assistant_text}]},
        ],
        "images": images,
        "answer": str(answer),
        "solution": str(solution),
        "confidence": float(min(1.0, max(0.0, confidence))),
        "source": source,
        "task_type": task_type,
    }
