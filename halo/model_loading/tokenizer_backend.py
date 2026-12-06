"""Pluggable text→ids backend for dataset tokenization: ``hf`` (default), or ``gigatoken`` (optional extra), a proxy
encoding through gigatoken's Rust encoder after verifying on a probe set that both produce identical ids."""

from __future__ import annotations

import contextlib
import logging
import os
import weakref
from typing import TYPE_CHECKING, Any, Literal, get_args

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

try:
    import gigatoken
except ImportError:
    gigatoken = None

logger = logging.getLogger(__name__)

TokenizerBackend = Literal["hf", "gigatoken"]
TOKENIZER_BACKENDS: tuple[str, ...] = get_args(TokenizerBackend)

_PROBE_TEXTS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)
# Cap the special-token join probe (a tokenizer can declare hundreds of specials).
_MAX_SPECIAL_TOKEN_PROBES = 8
# Shorter than every probe, so the comparison truncates; production paths encode with truncation=True.
_TRUNCATION_PROBE_LENGTH = 4
# Extra whitespace-only probe for bulk-encoder equivalence verification.
_WHITESPACE_PROBE = "   \n\t\r\n   "

_bulk_encoders: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()


def _rebuild_proxy(tokenizer: Any) -> GigatokenTokenizerProxy:
    """Unpickle hook: recreate the proxy with the Rust backend dropped (rebuilt lazily)."""
    proxy = GigatokenTokenizerProxy.__new__(GigatokenTokenizerProxy)
    object.__setattr__(proxy, "_wrapped", tokenizer)
    object.__setattr__(proxy, "_compat", None)
    return proxy


class GigatokenTokenizerProxy:
    """Stand-in for an HF tokenizer encoding via gigatoken. Only ``__call__`` reaches Rust; ``__class__`` reports the
    wrapped type so ``isinstance`` checks behave. The backend is dropped on pickling and rebuilt lazily in map
    workers."""

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        if gigatoken is None:
            raise ImportError(
                "tokenizer_backend='gigatoken' requires the gigatoken package. "
                "Install the extra: uv pip install 'halo[gigatoken]'."
            )
        object.__setattr__(self, "_wrapped", tokenizer)
        object.__setattr__(self, "_compat", gigatoken.Tokenizer(tokenizer).as_hf())

    def __call__(self, text: Any = None, **kwargs: Any) -> Any:
        if self._compat is None:
            object.__setattr__(self, "_compat", gigatoken.Tokenizer(self._wrapped).as_hf())
        return self._compat(text, **kwargs)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return type(self._wrapped)

    def __getattr__(self, name: str) -> Any:
        if name in ("_wrapped", "_compat"):
            raise AttributeError(name)
        return getattr(self._wrapped, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_wrapped", "_compat"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._wrapped, name, value)

    def __len__(self) -> int:
        return len(self._wrapped)

    def __reduce__(self):
        return (_rebuild_proxy, (self._wrapped,))


def _equivalence_probes(tokenizer: PreTrainedTokenizer) -> list[str]:
    probes = list(_PROBE_TEXTS)
    special_tokens = [tok for tok in tokenizer.all_special_tokens if isinstance(tok, str)]
    if special_tokens:
        probes.append(" text between ".join(special_tokens[:_MAX_SPECIAL_TOKEN_PROBES]))
    if getattr(tokenizer, "chat_template", None):
        try:
            probes.append(
                tokenizer.apply_chat_template(
                    [
                        {"role": "user", "content": "backend probe?"},
                        {"role": "assistant", "content": "backend probe."},
                    ],
                    tokenize=False,
                )
            )
        except Exception as exc:  # a template needing extra kwargs is not a backend defect
            logger.debug("Skipping chat-template equivalence probe (render failed: %s)", exc)
    return probes


def _verify_backend_equivalence(tokenizer: PreTrainedTokenizer, proxy: GigatokenTokenizerProxy) -> None:
    """Raise if the proxy and the HF tokenizer disagree on any probe's token IDs, untruncated or truncated."""
    for text in _equivalence_probes(tokenizer):
        for add_special_tokens in (False, True):
            for extra in ({}, {"truncation": True, "max_length": _TRUNCATION_PROBE_LENGTH}):
                expected = tokenizer(text, add_special_tokens=add_special_tokens, **extra)["input_ids"]
                actual = list(proxy(text, add_special_tokens=add_special_tokens, **extra)["input_ids"])
                if expected != actual:
                    raise ValueError(
                        f"gigatoken backend diverges from the HF tokenizer "
                        f"({tokenizer.name_or_path}) on probe {text[:60]!r} "
                        f"(add_special_tokens={add_special_tokens}, {extra or 'untruncated'}): "
                        f"{expected[:10]}... != {actual[:10]}... "
                        f"This tokenizer is not gigatoken-compatible; use tokenizer_backend='hf'."
                    )


def unwrap_tokenizer_proxy(tokenizer: Any) -> Any:
    """Return the underlying HF tokenizer when wrapped in :class:`GigatokenTokenizerProxy`."""
    if type(tokenizer) is GigatokenTokenizerProxy:
        return object.__getattribute__(tokenizer, "_wrapped")
    return tokenizer


def _verify_bulk_encoder_equivalence(tokenizer: PreTrainedTokenizer, encoder: Any) -> bool:
    """Verify ``encoder.encode_batch`` matches ``tokenizer(..., add_special_tokens=False)`` on every probe."""
    probes = [*_equivalence_probes(tokenizer), _WHITESPACE_PROBE]
    encoded = encoder.encode_batch(probes, parallel=False)
    offsets = encoded.layout.offsets.data
    content = encoded.layout.content.data
    for idx, text in enumerate(probes):
        expected = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        actual = content[int(offsets[idx]) : int(offsets[idx + 1])].tolist()
        if actual != expected:
            logger.debug(
                "gigatoken bulk encoder diverges from HF tokenizer (%s) on probe %r: %s... != %s...",
                getattr(tokenizer, "name_or_path", type(tokenizer).__name__),
                text[:60],
                expected[:10],
                actual[:10],
            )
            return False
    return True


def load_bulk_encoder_from_path(model_name_or_path: str | None) -> Any | None:
    """Build a ``gigatoken.Tokenizer`` directly from a local ``tokenizer.json``, or ``None`` if unavailable."""
    if gigatoken is None or not model_name_or_path or not os.path.isdir(model_name_or_path):
        return None
    tokenizer_json = os.path.join(model_name_or_path, "tokenizer.json")
    if not os.path.isfile(tokenizer_json) or not hasattr(gigatoken.Tokenizer, "from_json"):
        return None
    try:
        with open(tokenizer_json, encoding="utf-8") as handle:
            encoder = gigatoken.Tokenizer.from_json(handle.read())
    except Exception as exc:
        logger.debug("gigatoken from_json init failed for %s: %s", tokenizer_json, exc)
        return None
    return encoder if hasattr(encoder, "encode_batch") else None


def _is_verified_bulk_encoder(inner: PreTrainedTokenizer, encoder: Any | None) -> bool:
    if encoder is None or not hasattr(encoder, "encode_batch"):
        return False
    try:
        return _verify_bulk_encoder_equivalence(inner, encoder)
    except Exception as exc:
        logger.debug("gigatoken bulk encoder probe failed for %s: %s", getattr(inner, "name_or_path", None), exc)
        return False


def find_bulk_encoder(tokenizer: PreTrainedTokenizer, *, preloaded_encoder: Any | None = None) -> Any | None:
    """Return a probe-verified ``gigatoken.Tokenizer`` for bulk Arrow encoding, or ``None`` if unavailable."""
    if gigatoken is None:
        return None
    inner = unwrap_tokenizer_proxy(tokenizer)
    if getattr(inner, "backend_tokenizer", None) is None:
        return None
    with contextlib.suppress(TypeError):
        if inner in _bulk_encoders:
            return _bulk_encoders[inner]

    resolved: Any | None = None
    candidate = preloaded_encoder or load_bulk_encoder_from_path(getattr(inner, "name_or_path", None))
    if _is_verified_bulk_encoder(inner, candidate):
        resolved = candidate
    else:
        try:
            fallback = gigatoken.Tokenizer(inner)
        except Exception as exc:
            logger.debug("gigatoken bulk encoder init failed for %s: %s", getattr(inner, "name_or_path", None), exc)
            fallback = None
        if _is_verified_bulk_encoder(inner, fallback):
            resolved = fallback

    with contextlib.suppress(TypeError):
        _bulk_encoders[inner] = resolved
    return resolved


def resolve_tokenizer_backend(tokenizer: PreTrainedTokenizer, backend: str) -> PreTrainedTokenizer:
    """Return the tokenizer to encode with under ``backend`` ("hf" passes through)."""
    if backend == "hf":
        return tokenizer
    if backend != "gigatoken":
        raise ValueError(f"Unknown tokenizer_backend {backend!r}; expected one of {TOKENIZER_BACKENDS}.")
    # type(), not isinstance(): the proxy spoofs __class__ to the wrapped type.
    if type(tokenizer) is GigatokenTokenizerProxy:
        return tokenizer
    proxy = GigatokenTokenizerProxy(tokenizer)
    _verify_backend_equivalence(tokenizer, proxy)
    logger.info("Tokenizing with the gigatoken backend (IDs verified against %s).", tokenizer.name_or_path)
    return proxy


def install_processor_backend(processor: Any, backend: str) -> Any:
    """Install the ``backend`` tokenizer as ``processor.tokenizer`` on a VLM processor, which tokenizes internally."""
    if backend == "hf":
        return processor
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise ValueError(f"tokenizer_backend={backend!r} requires a processor with a .tokenizer attribute.")
    processor.tokenizer = resolve_tokenizer_backend(tokenizer, backend)
    return processor
