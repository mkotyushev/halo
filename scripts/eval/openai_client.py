"""OpenAI-compatible multimodal evaluation client supporting local Halo servers, OpenRouter, and Nebius."""

from __future__ import annotations

import base64
import concurrent.futures
import io
import logging
import os
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError
from PIL import Image

from scripts.eval.thinking import ThinkingPolicy, compose_system_prompt, extract_thinking
from scripts.eval.vision_benchmarks import EvalItem

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PredictionResult:
    """Structured single-item completion with separated final answer, reasoning trace, and token usage."""

    text: str
    reasoning: str = ""
    thinking_truncated: bool = False
    budget_forced: bool = False
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0


def infer_api_key_env(api_base: str, explicit_env: str | None = None) -> str | None:
    """Select the environment variable holding the bearer token for an OpenAI-compatible endpoint."""
    if explicit_env:
        return explicit_env
    host = (urlparse(api_base).hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "0.0.0.0", "::1"):
        return None
    if "openrouter.ai" in host:
        return "OPENROUTER_API_KEY"
    if "nebius.com" in host:
        return "NEBIUS_API_KEY"
    if "mistral.ai" in host:
        return "MISTRAL_API_KEY"
    if "baseten.co" in host:
        return "BASETEN_API_KEY"
    return "OPENAI_API_KEY"


def is_local_endpoint(api_base: str) -> bool:
    """Return True if ``api_base`` targets a loopback local inference server."""
    host = (urlparse(api_base).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "0.0.0.0", "::1")


def encode_pil_data_url(image: Image.Image, *, fmt: str = "png") -> str:
    """Encode an RGB PIL image as an inline base64 data URL."""
    rgb = image.convert("RGB")
    buf = io.BytesIO()
    if fmt == "jpeg":
        rgb.save(buf, format="JPEG", quality=95)
        mime = "image/jpeg"
    else:
        rgb.save(buf, format="PNG")
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_openai_messages(
    item: EvalItem,
    *,
    system_prompt: str,
    image_encoding: str = "png",
) -> list[dict[str, Any]]:
    """Build OpenAI Chat Completions messages for either text-only or multimodal EvalItems."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    if item.images:
        user_parts: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": encode_pil_data_url(img, fmt=image_encoding)}}
            for img in item.images
        ]
        user_parts.append({"type": "text", "text": item.prompt})
        messages.append({"role": "user", "content": user_parts})
    else:
        messages.append({"role": "user", "content": item.prompt})
    return messages


def _extract_choice_reasoning(message: Any) -> str:
    """Read reasoning text from OpenAI-compatible vendor fields (`reasoning_content` or `reasoning`)."""
    for attr in ("reasoning_content", "reasoning"):
        val = getattr(message, attr, None)
        if isinstance(val, str) and val.strip():
            return val
    model_extra = getattr(message, "model_extra", None)
    if isinstance(model_extra, dict):
        for key in ("reasoning_content", "reasoning"):
            val = model_extra.get(key)
            if isinstance(val, str) and val.strip():
                return val
    return ""


def _extract_retry_after_seconds(exc: Exception) -> float | None:
    """Read Retry-After header or OpenRouter error metadata retry_after_seconds when rate-limited."""
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None)
    if headers is not None:
        raw_hdr = headers.get("retry-after") or headers.get("Retry-After")
        if raw_hdr is not None:
            try:
                return max(1.0, min(90.0, float(raw_hdr)))
            except (TypeError, ValueError):
                pass
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        meta = err.get("metadata") if isinstance(err, dict) else None
        if isinstance(meta, dict):
            raw_sec = meta.get("retry_after_seconds")
            if raw_sec is not None:
                try:
                    return max(1.0, min(90.0, float(raw_sec)))
                except (TypeError, ValueError):
                    pass
    return None


class OpenAIEvalClient:
    """Concurrent OpenAI-compatible client for evaluating VLMs over HTTP."""

    def __init__(
        self,
        *,
        api_base: str,
        model_id: str,
        thinking_policy: ThinkingPolicy,
        api_key_env: str | None = None,
        provider_order: tuple[str, ...] = (),
        allow_fallbacks: bool = False,
        image_encoding: str = "auto",
        thinking_budget: int | None = None,
        timeout_seconds: float = 600.0,
        max_retries: int = 8,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.model_id = model_id
        self.thinking_policy = thinking_policy
        self.provider_order = provider_order
        self.allow_fallbacks = allow_fallbacks
        self.thinking_budget = thinking_budget if (thinking_budget and thinking_budget > 0) else None
        self.max_retries = max_retries
        host = (urlparse(self.api_base).hostname or "").lower()
        self._is_openrouter = "openrouter.ai" in host
        self._is_mistral = "mistral.ai" in host
        self._is_local = is_local_endpoint(self.api_base)
        if image_encoding == "auto":
            self.image_encoding = "png" if self._is_local else "jpeg"
        else:
            self.image_encoding = image_encoding

        resolved_env = infer_api_key_env(self.api_base, api_key_env)
        if resolved_env is None:
            api_key = "EMPTY"
        else:
            api_key = os.environ.get(resolved_env, "").strip()
            if not api_key:
                raise RuntimeError(
                    f"Missing API key in environment variable {resolved_env!r} for endpoint {self.api_base!r}."
                )

        default_headers: dict[str, str] = {}
        if self._is_openrouter:
            default_headers["HTTP-Referer"] = "https://github.com/whitecircle/halo"
            default_headers["X-Title"] = "Halo Vision Eval"

        self._client = OpenAI(
            base_url=self.api_base,
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=0,
            default_headers=default_headers or None,
        )

    def _build_extra_body(self, *, answer_max_tokens: int) -> dict[str, Any]:
        """Build vendor-specific reasoning and routing kwargs for the request payload."""
        extra: dict[str, Any] = {}
        if self._is_openrouter:
            if self.provider_order:
                extra["provider"] = {
                    "order": list(self.provider_order),
                    "allow_fallbacks": self.allow_fallbacks,
                }
            if self.thinking_policy.api_reasoning_effort is not None:
                extra["reasoning"] = {"effort": self.thinking_policy.api_reasoning_effort}
                extra["include_reasoning"] = True
        else:
            if self.thinking_policy.template_kwargs:
                extra["chat_template_kwargs"] = dict(self.thinking_policy.template_kwargs)
            if self.thinking_policy.api_reasoning_effort is not None:
                extra["reasoning_effort"] = self.thinking_policy.api_reasoning_effort
            if self._is_local and self.thinking_policy.enabled and self.thinking_budget is not None:
                extra["thinking_budget"] = self.thinking_budget
                extra["answer_max_tokens"] = answer_max_tokens
        return extra

    def generate_one(
        self,
        item: EvalItem,
        *,
        system_prompt: str,
        max_new_tokens: int,
        answer_max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> PredictionResult:
        """Send one chat completion request with exponential-backoff retry on transient failures."""
        full_system = compose_system_prompt(system_prompt, self.thinking_policy)
        messages = build_openai_messages(item, system_prompt=full_system, image_encoding=self.image_encoding)
        req_kwargs: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": max_new_tokens,
            "temperature": temperature,
        }
        if not self._is_mistral:
            req_kwargs["seed"] = seed
        if temperature > 0.0:
            req_kwargs["top_p"] = top_p
        extra_body = self._build_extra_body(answer_max_tokens=answer_max_tokens)
        if self._is_mistral:
            extra_body["random_seed"] = seed
        if extra_body:
            req_kwargs["extra_body"] = extra_body

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.chat.completions.create(**req_kwargs)
                choice = resp.choices[0]
                raw_content = choice.message.content or ""
                api_reasoning = _extract_choice_reasoning(choice.message)
                model_extra = getattr(choice.message, "model_extra", None)
                budget_forced = bool(model_extra.get("budget_forced")) if isinstance(model_extra, dict) else False
                extracted = extract_thinking(raw_content, existing_reasoning=api_reasoning)
                finish_reason = str(choice.finish_reason or "stop")
                truncated = extracted.truncated or (finish_reason == "length" and not extracted.content)
                usage = getattr(resp, "usage", None)
                prompt_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                comp_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                return PredictionResult(
                    text=extracted.content,
                    reasoning=extracted.reasoning,
                    thinking_truncated=truncated,
                    budget_forced=budget_forced,
                    finish_reason=finish_reason,
                    prompt_tokens=prompt_tok,
                    completion_tokens=comp_tok,
                )
            except (RateLimitError, APIConnectionError, APITimeoutError) as exc:
                last_err = exc
            except APIStatusError as exc:
                if exc.status_code not in (408, 409, 429, 500, 502, 503, 504):
                    raise
                last_err = exc

            retry_after = _extract_retry_after_seconds(last_err) if last_err is not None else None
            sleep_s = (retry_after + 1.0) if retry_after is not None else min(45.0, (2.0**attempt) + 0.25)
            logger.warning(
                "Retry %d/%d for item %s after %s (sleeping %.1fs)",
                attempt + 1,
                self.max_retries,
                item.item_id,
                type(last_err).__name__,
                sleep_s,
            )
            time.sleep(sleep_s)

        raise RuntimeError(f"Failed OpenAI request for {item.item_id} after {self.max_retries} attempts") from last_err

    def generate_task(
        self,
        items: list[EvalItem],
        *,
        task: str,
        system_prompt: str,
        max_new_tokens: int,
        answer_max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        concurrency: int,
        max_new_tokens_per_item: list[int] | None = None,
        answer_max_tokens_per_item: list[int] | None = None,
    ) -> list[PredictionResult]:
        """Evaluate all items of a task concurrently while preserving deterministic item order."""
        if not items:
            return []
        workers = max(1, min(concurrency, len(items)))
        results: list[PredictionResult | None] = [None] * len(items)
        t0 = time.perf_counter()
        log_every = max(20, len(items) // 5)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            fut_to_idx = {
                pool.submit(
                    self.generate_one,
                    item,
                    system_prompt=system_prompt,
                    max_new_tokens=(
                        max_new_tokens_per_item[idx] if max_new_tokens_per_item is not None else max_new_tokens
                    ),
                    answer_max_tokens=(
                        answer_max_tokens_per_item[idx] if answer_max_tokens_per_item is not None else answer_max_tokens
                    ),
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                ): idx
                for idx, item in enumerate(items)
            }
            for done, fut in enumerate(concurrent.futures.as_completed(fut_to_idx), start=1):
                idx = fut_to_idx[fut]
                results[idx] = fut.result()
                if done % log_every == 0 or done == len(items):
                    elapsed = time.perf_counter() - t0
                    rate = done / max(elapsed, 1e-6)
                    eta = (len(items) - done) / max(rate, 1e-6)
                    logger.info(
                        "[%s] %d/%d completed (%.2f items/s, elapsed %.0fs, ETA %.0fs)",
                        task,
                        done,
                        len(items),
                        rate,
                        elapsed,
                        eta,
                    )

        return [res for res in results if res is not None]
