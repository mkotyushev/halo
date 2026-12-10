"""VLM render primitives: the chat render, the processor call, the over-length refusal, image decoding and storage,
and the placeholder token ids, shared by every VLM path so a runtime batch and an offline bake tokenize alike."""

import base64
import dataclasses
import io
import json
import logging
import math
import weakref
from typing import Any, NamedTuple, get_type_hints

import torch
from datasets import Features, Sequence, Value
from datasets import Image as ImageFeature
from datasets.utils.file_utils import is_local_path, xopen
from PIL import ExifTags, Image
from transformers.image_processing_utils import BatchFeature
from transformers.models.gemma4 import image_processing_gemma4 as gemma4_image_proc

from halo.data.chat_render import (
    has_open_final_assistant_turn,
    render_chat_template,
    resolve_final_turn_closer,
    supports_string_content,
)
from halo.data.conversation import (
    IMAGE_PART_PAYLOAD_KEY,
    IMAGE_PART_SOURCE_KEYS,
    IMAGE_PART_TYPE,
    fold_system_into_conversation,
    reject_unsupported_media_parts,
)

logger = logging.getLogger(__name__)

_CANONICAL_GEMMA4_SOFT_TOKENS = (70, 140, 280, 560, 1120)
_GEMMA4_DYNAMIC_SPEC_ATTR = "_halo_dynamic_spec"
_gemma4_orig_preprocess = None
_gemma4_orig_to_dict = None


# The per-image patch grid a processor emits beside ``pixel_values``: Qwen's (temporal, height, width), Nemotron's
# (height, width).
VLM_GRID_COLUMNS = ("image_grid_thw", "image_grid_hw")
# A preprocessed VLM dataset's schema, pinned on the bake (an all-None batch infers null columns).
VLM_OUTPUT_FEATURES = Features(
    {
        "input_ids": Sequence(Value("int64")),
        "attention_mask": Sequence(Value("int64")),
        "labels": Sequence(Value("int64")),
        "pixel_values": Value("binary"),
        "pixel_values_shape": Sequence(Value("int64")),
        **dict.fromkeys(VLM_GRID_COLUMNS, Sequence(Sequence(Value("int64")))),
    }
)

# Per-token processor tensors (M-RoPE): padded and swapped with ``input_ids``, never row-major concatenated.
SEQUENCE_ALIGNED_VISION_KEYS = frozenset({"mm_token_type_ids", "token_type_ids"})
# The history message key holding, as JSON text, every key the message carries beside its role and content (tool calls,
# reasoning, a tool reply's call id and name): the mapped schema pins one struct for every message, which would drop a
# key it does not name, and JSON text keeps a call's arguments exact.
MESSAGE_FIELDS_KEY = "fields_json"
# An image column's read with no mode: the file's own mode, turned by its orientation tag. The VLM row schemas store
# their images under such a column, so a map reading through it sees what collation reads back.
_IMAGE_FEATURE = ImageFeature()
# The turn the image column's read gives each orientation value, as Pillow's ``ImageOps.exif_transpose`` maps them.
_ORIENTATION_TRANSPOSES = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


class ConversationImage(NamedTuple):
    """An image a conversation carries: its pixels, and the ``Image`` column value of the encoded file they decode from,
    ``None`` where they came decoded, were converted or were read past metadata the column's read fails on."""

    pixels: Image.Image
    source: dict[str, Any] | None


def vlm_row_template_kwargs(row: dict[str, Any]) -> dict[str, Any]:
    """The template variables a mapped VLM row carries, each only when it has one."""
    template_kwargs = {}
    tools = json.loads(row["tools_json"]) if row.get("tools_json") else None
    # ``is None``, not truthiness: a row declaring ``tools: []`` renders under ``tools is defined``.
    if tools is not None:
        template_kwargs["tools"] = tools
    if row.get("reasoning_effort") is not None:
        template_kwargs["reasoning_effort"] = row["reasoning_effort"]
    return template_kwargs


def _decode_message_fields(message: dict[str, Any]) -> dict[str, Any]:
    """The message with the keys :func:`_encode_message_fields` folded restored; a mapped row's null slot drops."""
    fields = message.get(MESSAGE_FIELDS_KEY)
    restored = {key: value for key, value in message.items() if key != MESSAGE_FIELDS_KEY}
    return {**restored, **json.loads(fields)} if fields else restored


def _as_text_part(message: dict[str, Any]) -> dict[str, Any]:
    """The message with a non-empty string content as one text part. An empty or absent one stays, as a template
    testing the content would read an empty part as content."""
    content = message.get("content")
    return (
        {**message, "content": [{"type": "text", "text": content}]}
        if isinstance(content, str) and content
        else message
    )


def render_vlm_text(processor, history: list[dict[str, Any]], **template_kwargs) -> str:
    """Every VLM path renders here, so an artifact, a runtime batch and a preference pair tokenize alike: each message
    whole again, its content as the row holds it, a string as a text part only under a template that writes no string
    (:func:`~halo.data.chat_render.supports_string_content`), and its tool calls' arguments as the processor's
    template takes them (:func:`render_chat_template`)."""
    messages = [_decode_message_fields(message) for message in history]
    if not supports_string_content(processor):
        messages = [_as_text_part(message) for message in messages]
    return render_chat_template(processor, messages, **template_kwargs)


def render_vlm_training_text(
    processor, tokenizer, history: list[dict[str, Any]], eos_token_ids: frozenset[int], **template_kwargs
) -> str:
    """A training row's render, its closing token (:func:`~halo.data.chat_render.resolve_final_turn_closer`, probed on
    the processor's template) appended where the row ends on an assistant turn the template leaves open
    (:func:`~halo.data.chat_render.has_open_final_assistant_turn`). The text takes it, not the ids: a processor
    tokenizes and pads in one call, so only there does the token reach every per-token column it builds."""
    text = render_vlm_text(processor, history, **template_kwargs)
    # The verdict the processor's ids would give: expanding a placeholder changes no token after it.
    input_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if has_open_final_assistant_turn(input_ids, history, tokenizer, eos_token_ids):
        closer = resolve_final_turn_closer(
            tokenizer,
            _decode_message_fields(history[-1]),
            eos_token_ids,
            with_tools=template_kwargs.get("tools") is not None,
            template_owner=processor,
        )
        text += tokenizer.convert_ids_to_tokens(closer)
    return text


def apply_image_pixel_bounds(processor, min_pixels: int | None, max_pixels: int | None) -> None:
    """On the loaded processor, so every collator and the exported processor config read one geometry. A smart-resize
    image processor keeps them as ``size``'s edges; anything else would ignore them in silence."""
    if min_pixels is None and max_pixels is None:
        return
    image_processor = getattr(processor, "image_processor", None)
    declared = get_type_hints(image_processor.valid_kwargs) if hasattr(image_processor, "valid_kwargs") else {}
    size = getattr(image_processor, "size", None)
    if not ({"min_pixels", "max_pixels"} <= declared.keys() and getattr(size, "longest_edge", None)):
        raise ValueError(
            f"min_pixels/max_pixels bound a smart-resize image processor's pixel count, and "
            f"{type(image_processor).__name__} resizes no such way, so it would ignore them. Drop them for this model."
        )
    image_processor.size = dataclasses.replace(
        size,
        shortest_edge=size.shortest_edge if min_pixels is None else min_pixels,
        longest_edge=size.longest_edge if max_pixels is None else max_pixels,
    )


class _TrainingModeProbe:
    """Weak reference to a model's ``training`` flag that snapshots to a bool across pickle/deepcopy."""

    def __init__(self, model: Any | None = None, *, fallback: bool = False):
        self._model_ref = weakref.ref(model) if model is not None else None
        self._fallback = bool(fallback)

    def __call__(self) -> bool:
        if self._model_ref is None:
            return self._fallback
        model = self._model_ref()
        return bool(model.training) if model is not None else self._fallback

    def __getstate__(self) -> dict[str, bool]:
        return {"fallback": self()}

    def __setstate__(self, state: dict[str, bool]) -> None:
        self._model_ref = None
        self._fallback = bool(state.get("fallback", False))

    def __deepcopy__(self, memo: dict[int, Any]) -> "_TrainingModeProbe":
        return _TrainingModeProbe(None, fallback=self())


@dataclasses.dataclass
class _Gemma4DynamicSpec:
    min_soft_tokens: int
    max_soft_tokens: int
    jitter_prob: float = 0.0
    training_probe: _TrainingModeProbe = dataclasses.field(default_factory=_TrainingModeProbe)

    def is_training(self) -> bool:
        return bool(self.training_probe())


def parse_soft_token_range(spec: str | tuple[int, int] | None) -> tuple[int, int] | None:
    """Parse an optional ``'MIN,MAX'`` (or single ``'N'``) Gemma-4 soft-token range."""
    if spec is None:
        return None
    if isinstance(spec, tuple):
        if len(spec) != 2 or isinstance(spec[0], bool) or isinstance(spec[1], bool):
            raise ValueError(f"Expected (min, max) int tuple for image_soft_token_range, got {spec!r}")
        lo, hi = int(spec[0]), int(spec[1])
        if lo <= 0 or hi < lo:
            raise ValueError(f"Invalid image_soft_token_range [{lo}, {hi}] from {spec!r}")
        return (lo, hi)
    raw = str(spec).strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.replace(":", ",").split(",") if p.strip()]
    if len(parts) == 1:
        val = int(parts[0])
        if val <= 0:
            raise ValueError(f"image_soft_token_range must be positive, got {spec!r}")
        return (val, val)
    if len(parts) != 2:
        raise ValueError(f"Expected 'MIN,MAX' for image_soft_token_range (e.g. '280,1120'), got {spec!r}")
    lo, hi = int(parts[0]), int(parts[1])
    if lo <= 0 or hi < lo:
        raise ValueError(f"Invalid image_soft_token_range [{lo}, {hi}] from {spec!r}")
    return (lo, hi)


def _canonical_export_soft_tokens(max_toks: int) -> int:
    for val in _CANONICAL_GEMMA4_SOFT_TOKENS:
        if val >= max_toks:
            return val
    return _CANONICAL_GEMMA4_SOFT_TOKENS[-1]


def _resolve_gemma4_buckets(lo_toks: int, hi_toks: int) -> tuple[int, ...]:
    """Return Gemma-4's pretrained discrete soft-token budgets inside ``[lo_toks, hi_toks]``.
    Gemma-4 injects <|image|> soft tokens as a flat 1D stream with no row-separator tokens, so X-coordinate readout
    is calibrated exclusively on its discrete pretrained budgets (70, 140, 280, 560, 1120); intermediate continuous
    patch budgets distort horizontal coordinates."""
    buckets = tuple(b for b in _CANONICAL_GEMMA4_SOFT_TOKENS if lo_toks <= b <= hi_toks)
    if not buckets:
        raise ValueError(
            f"image_soft_token_range=[{lo_toks}, {hi_toks}] contains none of Gemma-4's pretrained discrete "
            f"soft-token buckets {_CANONICAL_GEMMA4_SOFT_TOKENS}."
        )
    return buckets


def _snap_gemma4_bucket(native_toks: int, buckets: tuple[int, ...]) -> int:
    """Smallest discrete bucket in ``buckets`` covering ``native_toks`` (or the ceiling bucket)."""
    for b in buckets:
        if b >= native_toks:
            return b
    return buckets[-1]


def _gemma4_dynamic_to_dict(self_ip: Any) -> dict[str, Any]:
    out = _gemma4_orig_to_dict(self_ip)
    out.pop(_GEMMA4_DYNAMIC_SPEC_ATTR, None)
    if "max_soft_tokens" in out and out["max_soft_tokens"] not in _CANONICAL_GEMMA4_SOFT_TOKENS:
        out["max_soft_tokens"] = _canonical_export_soft_tokens(int(out["max_soft_tokens"]))
    return out


def _gemma4_dynamic_preprocess(
    self_ip: Any,
    images: list[torch.Tensor],
    do_resize: bool,
    resample: Any,
    do_rescale: bool,
    rescale_factor: float,
    do_normalize: bool,
    image_mean: Any,
    image_std: Any,
    return_tensors: Any,
    patch_size: int | None = None,
    max_soft_tokens: int | None = None,
    pooling_kernel_size: int | None = None,
    **kwargs: Any,
):
    spec: _Gemma4DynamicSpec | None = getattr(self_ip, _GEMMA4_DYNAMIC_SPEC_ATTR, None)
    if spec is None or not images:
        return _gemma4_orig_preprocess(
            self_ip,
            images,
            do_resize,
            resample,
            do_rescale,
            rescale_factor,
            do_normalize,
            image_mean,
            image_std,
            return_tensors,
            patch_size=patch_size,
            max_soft_tokens=max_soft_tokens,
            pooling_kernel_size=pooling_kernel_size,
            **kwargs,
        )

    p_size = int(patch_size or self_ip.patch_size)
    pool_k = int(pooling_kernel_size or self_ip.pooling_kernel_size)
    pool_sq = pool_k * pool_k
    hi_toks = int(max_soft_tokens or spec.max_soft_tokens)
    lo_toks = min(spec.min_soft_tokens, hi_toks)
    buckets = _resolve_gemma4_buckets(lo_toks, hi_toks)

    batch_target_patches: int | None = None
    if (
        spec.jitter_prob > 0.0
        and len(buckets) > 1
        and spec.is_training()
        and float(torch.rand(()).item()) < spec.jitter_prob
    ):
        sampled_toks = buckets[int(torch.randint(len(buckets), ()).item())]
        batch_target_patches = sampled_toks * pool_sq

    raw_patches: list[torch.Tensor] = []
    raw_positions: list[torch.Tensor] = []
    num_soft_tokens_per_image: list[int] = []

    for image in images:
        if do_resize:
            if batch_target_patches is not None:
                eff_patches = batch_target_patches
            else:
                h, w = int(image.shape[-2]), int(image.shape[-1])
                native_toks = max(1, math.ceil((h * w) / float(p_size * p_size * pool_sq)))
                eff_patches = _snap_gemma4_bucket(native_toks, buckets) * pool_sq
            image = self_ip.aspect_ratio_preserving_resize(
                image=image,
                patch_size=p_size,
                max_patches=eff_patches,
                pooling_kernel_size=pool_k,
                resample=resample,
            )

        image = self_ip.rescale_and_normalize(image, do_rescale, rescale_factor, do_normalize, image_mean, image_std)

        patch_height = int(image.shape[-2]) // p_size
        patch_width = int(image.shape[-1]) // p_size
        patches = gemma4_image_proc.convert_image_to_patches(image, p_size)
        num_soft_tokens_per_image.append(int(patches.shape[0]) // pool_sq)

        device = image.device
        patch_grid = torch.meshgrid(
            torch.arange(patch_width, device=device),
            torch.arange(patch_height, device=device),
            indexing="xy",
        )
        real_positions = torch.stack(patch_grid, dim=-1).reshape(patches.shape[0], 2)
        raw_patches.append(patches)
        raw_positions.append(real_positions)

    batch_max_patches = max((int(p.shape[0]) for p in raw_patches), default=pool_sq)
    if batch_max_patches % pool_sq != 0:
        batch_max_patches = ((batch_max_patches + pool_sq - 1) // pool_sq) * pool_sq

    padded_pixels: list[torch.Tensor] = []
    padded_pos: list[torch.Tensor] = []
    for patches, real_positions in zip(raw_patches, raw_positions, strict=True):
        p_pad, pos_pad = gemma4_image_proc.pad_along_first_dim(patches, real_positions, batch_max_patches)
        padded_pixels.append(p_pad)
        padded_pos.append(pos_pad)

    data = {
        "pixel_values": torch.stack(padded_pixels, dim=0),
        "image_position_ids": torch.stack(padded_pos, dim=0),
        "num_soft_tokens_per_image": num_soft_tokens_per_image,
    }
    return BatchFeature(data=data, tensor_type=return_tensors)


def _install_gemma4_dynamic_hooks() -> None:
    global _gemma4_orig_preprocess, _gemma4_orig_to_dict
    if _gemma4_orig_preprocess is None:
        _gemma4_orig_preprocess = gemma4_image_proc.Gemma4ImageProcessor._preprocess
        gemma4_image_proc.Gemma4ImageProcessor._preprocess = _gemma4_dynamic_preprocess
    if _gemma4_orig_to_dict is None:
        _gemma4_orig_to_dict = gemma4_image_proc.Gemma4ImageProcessor.to_dict
        gemma4_image_proc.Gemma4ImageProcessor.to_dict = _gemma4_dynamic_to_dict


def configure_gemma4_dynamic_soft_tokens(
    processor: Any,
    soft_token_range: str | tuple[int, int] | None,
    *,
    jitter_prob: float = 0.0,
    model: Any | None = None,
) -> tuple[int, int] | None:
    """Configure per-image dynamic soft-token scaling ``[min_soft_tokens, max_soft_tokens]`` on a Gemma-4 processor.

    Each image's native patch count is clamped to ``[min * pool^2, max * pool^2]`` with tight per-batch ViT patch
    padding. When ``jitter_prob > 0`` and ``model.training`` is active, that fraction of micro-batches samples a
    shared log-uniform soft-token target across ``[min, max]`` so training spans the full range while evaluation
    remains deterministic. Class-level hooks keep ``save_pretrained`` and dataloader pickling clean."""
    parsed = parse_soft_token_range(soft_token_range)
    if parsed is None:
        if jitter_prob > 0.0:
            raise ValueError("image_soft_token_jitter_prob requires image_soft_token_range to be set.")
        return None
    if (
        isinstance(jitter_prob, bool)
        or not math.isfinite(float(jitter_prob))
        or not (0.0 <= float(jitter_prob) <= 1.0)
    ):
        raise ValueError(f"image_soft_token_jitter_prob must be in [0.0, 1.0], got {jitter_prob!r}")
    min_toks, max_toks = parsed
    buckets = _resolve_gemma4_buckets(min_toks, max_toks)
    if float(jitter_prob) > 0.0 and len(buckets) < 2:
        raise ValueError(
            f"image_soft_token_jitter_prob={jitter_prob} requires at least two discrete Gemma-4 buckets inside "
            f"[{min_toks}, {max_toks}], got {buckets}."
        )

    image_processor = getattr(processor, "image_processor", None)
    if image_processor is None or type(image_processor).__name__ != "Gemma4ImageProcessor":
        raise ValueError(
            f"image_soft_token_range applies to Gemma4ImageProcessor, and {type(image_processor).__name__} resizes "
            f"no such way, so it would ignore it. Drop image_soft_token_range for this model."
        )

    _install_gemma4_dynamic_hooks()
    snap_min, snap_max = buckets[0], buckets[-1]
    image_processor.max_soft_tokens = snap_max
    if hasattr(processor, "image_seq_length"):
        processor.image_seq_length = snap_max
    setattr(
        image_processor,
        _GEMMA4_DYNAMIC_SPEC_ATTR,
        _Gemma4DynamicSpec(
            min_soft_tokens=snap_min,
            max_soft_tokens=snap_max,
            jitter_prob=float(jitter_prob),
            training_probe=_TrainingModeProbe(model, fallback=False),
        ),
    )
    logger.info(
        "Configured Gemma4 discrete dynamic soft-token buckets %s from range [%d, %d] "
        "(tight per-batch patch padding, train_jitter_prob=%.2f)",
        buckets,
        min_toks,
        max_toks,
        float(jitter_prob),
    )
    return (min_toks, max_toks)


def apply_image_soft_token_range(
    processor: Any,
    soft_token_range: str | tuple[int, int] | None,
    *,
    jitter_prob: float = 0.0,
    model: Any | None = None,
) -> tuple[int, int] | None:
    """Apply ``image_soft_token_range`` / ``image_soft_token_jitter_prob`` on a loaded VLM processor."""
    return configure_gemma4_dynamic_soft_tokens(processor, soft_token_range, jitter_prob=jitter_prob, model=model)


def run_vlm_processor(processor, texts, row_images, **overrides):
    """``add_special_tokens=False``, as the render carries them. ``row_images`` holds one image list per text: Gemma
    3/4 read a flat list as one text's images and refuse a batch. A ``StopIteration`` (placeholder vs image count
    mismatch) re-raises as ``ValueError``, since one leaked from a collator ends the dataloader silently."""
    kwargs = {"text": texts, "return_tensors": "pt", "add_special_tokens": False, **overrides}
    if any(row_images):
        kwargs["images"] = [list(images) for images in row_images]
        # PixtralImageProcessorFast ships do_pad=None on Ministral-3 checkpoints, causing torch.stack to fail when a
        # batch mixes aspect ratios even though PixtralVisionModel slices each image cleanly by image_sizes.
        image_processor = getattr(processor, "image_processor", None)
        if (
            image_processor is not None
            and hasattr(image_processor, "_pad_for_batching")
            and getattr(image_processor, "do_pad", False) is None
        ):
            kwargs.setdefault("do_pad", True)
    try:
        return processor(**kwargs)
    except StopIteration as exc:
        raise ValueError(
            "Processor raised StopIteration — the text's image placeholder count does not match the provided images."
        ) from exc


def reject_over_length_vlm_batch(encoded, max_length: int | None, subject: str) -> None:
    """The only point that sees the length once image placeholders expand; ``None`` disables."""
    if max_length is None:
        return
    attention_mask = encoded.get("attention_mask")
    longest = int(attention_mask.sum(dim=-1).max()) if attention_mask is not None else encoded["input_ids"].shape[-1]
    if longest <= max_length:
        return
    raise ValueError(
        f"VLM {subject} contains a {longest}-token sequence, {longest - max_length} tokens over "
        f"max_length={max_length}, and image expansion happens at collation so a text-only pre-filter "
        f"could not see it. VLM sequences cannot be truncated at collation (cutting expanded image "
        f"placeholder tokens desyncs them from pixel_values and their grid), and a runtime batch cannot "
        f"drop rows without desyncing DP ranks. Raise max_length, pre-filter over-length rows (e.g. via "
        f"dataset preprocessing), or use smaller images."
    )


def _upright(image: Image.Image) -> Image.Image:
    """``image`` turned by the orientation Pillow reads from it, its metadata left unwritten; as read where Pillow
    cannot read one."""
    try:
        orientation = image.getexif().get(ExifTags.Base.Orientation)
    except Exception:  # metadata that does not parse holds no orientation to turn by
        return image
    transpose = _ORIENTATION_TRANSPOSES.get(orientation)
    return image if transpose is None else image.transpose(transpose)


def _decode_stored(source: dict[str, Any]) -> ConversationImage:
    """``source`` read as an image column reads it. That read fails on metadata Pillow cannot read, or cannot write back
    after turning the image, and would fail again at collation, so such a file's pixels are read as stored, turned by
    their orientation where Pillow reads one, and kept as pixels; pixels that do not decode, or a missing file, raise
    in that read too."""
    try:
        return ConversationImage(_IMAGE_FEATURE.decode_example(source), source)
    except Exception:  # Pillow's metadata errors take many types; the plain read below judges the pixels
        image = Image.open(io.BytesIO(source["bytes"]) if source["bytes"] is not None else source["path"])
        image.load()
        return ConversationImage(_upright(image), None)


def _decode_image_file(path: str) -> ConversationImage:
    """The file's image in RGB, its bytes kept as the source unless the conversion changed the pixels."""
    with open(path, "rb") as file:
        image = _decode_stored({"bytes": file.read(), "path": None})
    return image if image.pixels.mode == "RGB" else ConversationImage(image.pixels.convert("RGB"), None)


def _decode_column_value(value: dict[str, Any]) -> ConversationImage:
    """An ``Image`` column's ``{"bytes", "path"}``: its bytes where present, the only part of such a value the column
    reads; else the file at its path, a local one kept as that reference, a remote one fetched here and stored."""
    if value.get("bytes") is not None:
        return _decode_stored({"bytes": value["bytes"], "path": None})
    path = value.get("path")
    if path is None:
        raise ValueError(
            f"An image given as a dict needs the encoded file under 'bytes' or its location under 'path', the keys an "
            f"Image column stores, and this one sets neither (its keys: {sorted(value)}). Give the image as such a "
            f"dict, a data URI, a file path or raw bytes."
        )
    if is_local_path(path):
        return _decode_stored({"bytes": None, "path": path})
    # Fetched once here and stored, so collation fetches nothing.
    with xopen(path, "rb") as file:
        return _decode_stored({"bytes": file.read(), "path": None})


def decode_image(image_data) -> ConversationImage:
    """A data URI, a file path (read in RGB), raw bytes, an ``Image`` column's ``{"bytes", "path"}`` or a PIL image. A
    PIL image opened from a file is read from that file and kept as its reference, as an image column stores one; any
    other is taken as decoded."""
    if isinstance(image_data, Image.Image):
        if getattr(image_data, "filename", ""):
            return _decode_column_value({"bytes": None, "path": image_data.filename})
        return ConversationImage(image_data, None)
    if isinstance(image_data, str):
        if image_data.startswith("data:image"):
            return _decode_stored({"bytes": base64.b64decode(image_data.split(",")[1]), "path": None})
        return _decode_image_file(image_data)
    if isinstance(image_data, bytes):
        return _decode_stored({"bytes": image_data, "path": None})
    if isinstance(image_data, dict):
        return _decode_column_value(image_data)
    raise ValueError(f"Unsupported image format: {type(image_data)}")


def _decode_chat_format_source(key: str, source: str) -> ConversationImage:
    """The transformers chat format's ``path``, ``base64`` and ``url``. An ``http(s)`` link in ``url`` is refused, not
    downloaded; only an ``Image`` value naming a remote file is fetched, as the column's own read fetches it."""
    if key == "base64":
        return decode_image(source if source.startswith("data:image") else base64.b64decode(source))
    if key == "url" and source.startswith(("http://", "https://")):
        raise ValueError(
            f"An image part points at the remote URL {source!r} in 'url', which the map does not download. Download the "
            f"images and point 'path' at them, or embed them in '{IMAGE_PART_PAYLOAD_KEY}' or 'base64'."
        )
    return decode_image(source.removeprefix("file://"))


def decode_image_part(part: dict[str, Any]) -> ConversationImage:
    """Presence, not truthiness, so an empty payload reaches the decoder and raises. By now the images column has filled
    every placeholder, so a part with no source has no pixels anywhere."""
    if part.get(IMAGE_PART_PAYLOAD_KEY) is not None:
        return decode_image(part[IMAGE_PART_PAYLOAD_KEY])
    for key in IMAGE_PART_SOURCE_KEYS:
        if part.get(key) is not None:
            return _decode_chat_format_source(key, part[key])
    raise ValueError(
        f"An image part carries no source ('{IMAGE_PART_PAYLOAD_KEY}' or one of {list(IMAGE_PART_SOURCE_KEYS)}) and no "
        f"images column filled it, so its placeholder would train with no pixels. Name the column with images_field."
    )


def resolve_image_token_ids(tokenizer, processor=None) -> set:
    """Image/video placeholder token ids to mask out of labels, unioned over every source: a missed one
    raises nothing, its tokens just train as text. A processor that looks up a token its tokenizer lacks holds the
    unknown token's id, which no placeholder is."""
    image_token_ids = set()
    unknown_token_id = getattr(tokenizer, "unk_token_id", None)

    for obj in (processor, getattr(processor, "tokenizer", None), tokenizer):
        for attr in ("image_token_id", "video_token_id"):
            token_id = getattr(obj, attr, None)
            if token_id is not None and token_id != unknown_token_id:
                image_token_ids.add(token_id)

    vocab = tokenizer.get_vocab()
    common_image_tokens = [
        "<image>",
        "<img>",
        "</img>",
        "<|image|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<image_soft_token>",
    ]
    for token in common_image_tokens:
        if token in vocab:
            image_token_ids.add(vocab[token])

    for obj in (processor, tokenizer):
        token = getattr(obj, "image_token", None)
        if isinstance(token, str) and token in vocab:
            image_token_ids.add(vocab[token])

    return image_token_ids


def _encode_message_fields(message: dict[str, Any]) -> dict[str, str]:
    """A null key is Arrow's padding of one a sibling message carries, so it is no field of this message."""
    fields = {key: value for key, value in message.items() if key not in ("role", "content") and value is not None}
    if not fields:
        return {}
    try:
        return {MESSAGE_FIELDS_KEY: json.dumps(fields)}
    except TypeError as exc:
        raise ValueError(
            f"A '{message.get('role')}' message carries {sorted(fields)} beside its role and content, which the VLM "
            f"row map hands the chat template as JSON, and one holds a value JSON cannot write ({exc}). Store that "
            f"value as JSON text or drop the key from the conversation column."
        ) from exc


def extract_conversation_images(
    conversation: list[dict[str, Any]],
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
) -> tuple[list[dict[str, Any]], list[ConversationImage]]:
    """The conversation with each image replaced by a bare placeholder, and its images, each decoded here so a broken one
    raises in the map. Each message keeps its content as given and every key it carries, those beside its role and
    content under :data:`MESSAGE_FIELDS_KEY`."""
    reject_unsupported_media_parts(conversation, "This row")
    # Without a system role the prompt is folded into the first turn, not emitted as one the template drops.
    conversation = fold_system_into_conversation(
        conversation, system_prompt, model_supports_system_role, demote_existing_system=False
    )

    history = []
    images = []

    for msg in conversation:
        role = msg["role"]
        content = msg.get("content")
        fields = _encode_message_fields(msg)

        if content is None or isinstance(content, str):
            # As the text path hands it over: a template may write a string apart from the same text as a part
            # (Ministral 3's tool reply, Gemma 4's system turn).
            history.append({"role": role, "content": content, **fields})
        elif isinstance(content, list):
            new_content = []
            for item in content:
                if item.get("type") == IMAGE_PART_TYPE:
                    images.append(decode_image_part(item))
                    new_content.append({"type": IMAGE_PART_TYPE})  # processor expects this placeholder
                else:
                    # Arrow pads a text part with a null image key, which templates test for (Qwen-VL).
                    new_content.append({key: value for key, value in item.items() if value is not None})

            history.append({"role": role, "content": new_content, **fields})
        else:
            raise ValueError(f"Unsupported message content type {type(content).__name__} for role '{role}'")

    return history, images


def _lossless_file(pixels: Image.Image) -> dict[str, Any]:
    """PNG for every mode it holds whole, a palette's transparency included, else TIFF. Neither writes an orientation:
    Pillow writes an EXIF block only when handed one, and the save is of a copy, since TIFF's writer copies a TIFF
    file's own tags, its XMP among them, by which that file's load already turned the pixels."""
    buffer = io.BytesIO()
    pixels.copy().save(buffer, format="PNG" if pixels.mode in {"1", "L", "LA", "P", "RGB", "RGBA"} else "TIFF")
    return {"bytes": buffer.getvalue(), "path": None}


def encode_conversation_images(images: list[ConversationImage]) -> list[dict[str, Any]]:
    """The ``Image`` column values storing exactly these pixels: each image's source file, else a lossless file of its
    pixels. The column's own encode would save a decoded image in its source's format, a JPEG or WebP at that encoder's
    lossy default, and a palette image with no format as TIFF, which drops the palette's transparency."""
    return [image.source if image.source is not None else _lossless_file(image.pixels) for image in images]
