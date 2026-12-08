"""Thinking-tag extraction and model-family reasoning policy helpers for VLM evaluation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from scripts.eval.vision_benchmarks import TASK_MAX_NEW_TOKENS

# Official system prompt shipped in mistralai/Ministral-3-8B-Reasoning-2512/SYSTEM_PROMPT.txt.
MISTRAL_REASONING_SYSTEM_PROMPT = (
    "# HOW YOU SHOULD THINK AND ANSWER\n\n"
    "First draft your thinking process (inner monologue) until you arrive at a response. "
    "Format your response using Markdown, and use LaTeX for any mathematical equations. "
    "Write both your thoughts and the response in the same language as the input.\n\n"
    "Your thinking process must follow the template below:"
    "[THINK]Your thoughts or/and draft, like working through an exercise on scratch paper. "
    "Be as casual and as long as you want until you are confident to generate the response to the user.[/THINK]"
    "Here, provide a self-contained response."
)

# Ordered (open_pattern, close_pattern) pairs covering Mistral, Qwen, Gemma 4, and Inkling 2.
_THINK_TAG_PAIRS: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (re.compile(r"\[THINK\]"), re.compile(r"\[/THINK\]")),
    (re.compile(r"<think>"), re.compile(r"</think>")),
    (re.compile(r"<\|channel>thought\s*"), re.compile(r"<channel\|>")),
    (re.compile(r"<\|content_thinking\|>"), re.compile(r"<\|end_message\|>")),
)

_SPECIAL_CONTROL_RE = re.compile(
    r"(?:</s>|<s>|<\|im_end\|>|<\|im_start\|>|<\|endoftext\|>|<\|end_message\|>|<turn\|>|<\|turn>|<eos>|<pad>|<bos>)"
)


@dataclass(frozen=True)
class ThinkingExtraction:
    """Separated final answer and reasoning trace extracted from a model completion."""

    content: str
    reasoning: str
    truncated: bool


@dataclass(frozen=True)
class ThinkingPolicy:
    """Resolved model-family reasoning settings for template rendering and API payloads."""

    enabled: bool
    family: str
    template_kwargs: dict[str, Any]
    system_prompt_prefix: str | None
    api_reasoning_effort: str | None


def strip_control_tokens(text: str) -> str:
    """Remove trailing or stray EOS/turn special tokens left by skip_special_tokens=False decoding."""
    return _SPECIAL_CONTROL_RE.sub("", text).strip()


_CLOSE_TAG_BY_OPEN: tuple[tuple[re.Pattern[str], re.Pattern[str], str], ...] = (
    (re.compile(r"\[THINK\]"), re.compile(r"\[/THINK\]"), "[/THINK]"),
    (re.compile(r"<think>"), re.compile(r"</think>"), "\n</think>\n\n"),
    (re.compile(r"<\|channel>thought\s*"), re.compile(r"<channel\|>"), "\n<channel|>"),
    (re.compile(r"<\|content_thinking\|>"), re.compile(r"<\|end_message\|>"), "<|end_message|>"),
)


def find_unclosed_thinking_close_tag(rendered_prompt: str, raw_completion: str) -> str | None:
    """Return the closing delimiter if prompt+completion entered a thinking block without closing it."""
    tail_prompt = rendered_prompt[-64:]
    combined = tail_prompt + raw_completion
    for open_re, close_re, close_tag in _CLOSE_TAG_BY_OPEN:
        open_matches = list(open_re.finditer(combined))
        if not open_matches:
            continue
        last_open = open_matches[-1]
        if close_re.search(combined[last_open.end() :]) is None:
            return close_tag
    return None


def ends_with_open_thinking(rendered_prompt: str) -> bool:
    """Return True if a rendered chat prompt opens a thinking block left for completion to close."""
    tail = rendered_prompt[-64:]
    for open_re, close_re in _THINK_TAG_PAIRS:
        open_matches = list(open_re.finditer(tail))
        if not open_matches:
            continue
        last_open = open_matches[-1]
        if close_re.search(tail[last_open.end() :]) is None:
            return True
    return False


def extract_thinking(
    raw_text: str,
    *,
    existing_reasoning: str = "",
    prefilled_thinking: bool = False,
) -> ThinkingExtraction:
    """Split a model completion into clean answer content, reasoning text, and truncation status."""
    cleaned_existing = strip_control_tokens(existing_reasoning) if existing_reasoning else ""
    text = raw_text or ""

    for open_re, close_re in _THINK_TAG_PAIRS:
        open_match = open_re.search(text)
        if open_match is None:
            continue
        after_open = text[open_match.end() :]
        close_match = close_re.search(after_open)
        if close_match is not None:
            thought_body = strip_control_tokens(after_open[: close_match.start()])
            before_open = strip_control_tokens(text[: open_match.start()])
            after_close = strip_control_tokens(after_open[close_match.end() :])
            final_content = "\n".join(part for part in (before_open, after_close) if part).strip()
            merged_reasoning = thought_body or cleaned_existing
            return ThinkingExtraction(content=final_content, reasoning=merged_reasoning, truncated=False)

        # Unclosed thinking tag means generation hit max_tokens before finishing its reasoning block.
        thought_body = strip_control_tokens(after_open)
        merged_reasoning = thought_body or cleaned_existing
        return ThinkingExtraction(content="", reasoning=merged_reasoning, truncated=True)

    # Catch closing tags where the prompt itself prefilled the opening tag (e.g. Qwen `<think>\n`).
    for _, close_re in _THINK_TAG_PAIRS:
        close_match = close_re.search(text)
        if close_match is not None:
            thought_body = strip_control_tokens(text[: close_match.start()])
            final_content = strip_control_tokens(text[close_match.end() :])
            merged_reasoning = thought_body or cleaned_existing
            return ThinkingExtraction(content=final_content, reasoning=merged_reasoning, truncated=False)

    if prefilled_thinking:
        thought_body = strip_control_tokens(text)
        merged_reasoning = thought_body or cleaned_existing
        return ThinkingExtraction(content="", reasoning=merged_reasoning, truncated=True)

    final_content = strip_control_tokens(text)
    truncated = bool(cleaned_existing) and not final_content
    return ThinkingExtraction(content=final_content, reasoning=cleaned_existing, truncated=truncated)


def detect_model_thinking_family(model_id: str, *, chat_template: str = "") -> str:
    """Identify the reasoning convention of a model from its Hub ID and optional Jinja template."""
    low = model_id.lower()
    if "ministral" in low or "mistral" in low:
        if "reasoning" in low or "[THINK]" in chat_template:
            return "mistral_reasoning"
        return "non_thinking"
    if "gemma-4" in low or "gemma4" in low or "nemotron-3.5-bolt" in low or "<|channel>thought" in chat_template:
        return "gemma4"
    if "inkling-2" in low or "inkling2" in low or "Thinking effort level:" in chat_template:
        return "inkling2"
    if "qwen3.8" in low or "qwen-3.8" in low:
        return "qwen3_8"
    if "qwen3.5" in low or "qwen3_5" in low or "qwen3.6" in low or "enable_thinking" in chat_template:
        return "qwen3_5"
    return "non_thinking"


def resolve_thinking_policy(
    model_id: str,
    thinking_mode: str = "auto",
    *,
    chat_template: str = "",
    reasoning_effort: str | None = None,
) -> ThinkingPolicy:
    """Resolve chat-template kwargs, system prompt prefix, and API effort for a model and mode."""
    if thinking_mode not in ("auto", "on", "off"):
        raise ValueError(f"Unsupported thinking_mode {thinking_mode!r}; expected 'auto', 'on', or 'off'.")

    family = detect_model_thinking_family(model_id, chat_template=chat_template)
    if family == "non_thinking":
        return ThinkingPolicy(
            enabled=False,
            family=family,
            template_kwargs={},
            system_prompt_prefix=None,
            api_reasoning_effort=None,
        )

    if family == "mistral_reasoning":
        enabled = thinking_mode != "off"
        return ThinkingPolicy(
            enabled=enabled,
            family=family,
            template_kwargs={},
            system_prompt_prefix=MISTRAL_REASONING_SYSTEM_PROMPT if enabled else None,
            api_reasoning_effort=reasoning_effort if enabled else None,
        )

    if family == "gemma4":
        enabled = thinking_mode == "on"
        return ThinkingPolicy(
            enabled=enabled,
            family=family,
            template_kwargs={"enable_thinking": enabled},
            system_prompt_prefix=None,
            api_reasoning_effort=(reasoning_effort or "medium") if enabled else "none",
        )

    if family == "qwen3_5":
        enabled = thinking_mode != "off"
        return ThinkingPolicy(
            enabled=enabled,
            family=family,
            template_kwargs={"enable_thinking": enabled},
            system_prompt_prefix=None,
            api_reasoning_effort=(reasoning_effort or "medium") if enabled else "none",
        )

    if family == "qwen3_8":
        enabled = thinking_mode != "off"
        effort = reasoning_effort or "medium"
        if enabled and effort not in ("low", "medium", "xhigh"):
            effort = "medium"
        kwargs: dict[str, Any] = {"enable_thinking": enabled}
        if enabled:
            kwargs["reasoning_effort"] = effort
        return ThinkingPolicy(
            enabled=enabled,
            family=family,
            template_kwargs=kwargs,
            system_prompt_prefix=None,
            api_reasoning_effort=effort if enabled else "none",
        )

    # Inkling 2 (`inkling2_loop` / `inkling2`): thinking controlled via reasoning_effort in [0.0, 0.99].
    enabled = thinking_mode != "off"
    effort = reasoning_effort if enabled else "none"
    if enabled and effort is None:
        effort = "medium"
    return ThinkingPolicy(
        enabled=enabled,
        family=family,
        template_kwargs={"reasoning_effort": effort},
        system_prompt_prefix=None,
        api_reasoning_effort=effort,
    )


def compose_system_prompt(base_system_prompt: str, policy: ThinkingPolicy) -> str:
    """Combine a model-required reasoning preamble with the evaluation system instruction."""
    if not policy.system_prompt_prefix:
        return base_system_prompt
    if policy.system_prompt_prefix in base_system_prompt:
        return base_system_prompt
    return f"{policy.system_prompt_prefix}\n\n{base_system_prompt}"


def resolve_task_max_tokens(
    task: str,
    *,
    thinking_enabled: bool,
    thinking_budget: int = 1536,
    max_cap: int = 2560,
    base_override: int | None = None,
) -> int:
    """Return per-task (or per-item) completion token limit, expanding cleanly when thinking traces are active."""
    base_limit = base_override if base_override is not None else TASK_MAX_NEW_TOKENS.get(task, 128)
    if not thinking_enabled:
        return base_limit
    extra = max(256, thinking_budget)
    if base_limit >= max_cap:
        return min(12288, base_limit + extra)
    return min(max_cap, base_limit + extra)
