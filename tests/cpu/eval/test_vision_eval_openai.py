"""Unit tests for thinking extraction, OpenAI-compatible eval backend, and Halo local OAI server helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from PIL import Image

from scripts.eval.openai_client import (
    OpenAIEvalClient,
    PredictionResult,
    build_openai_messages,
    encode_pil_data_url,
    infer_api_key_env,
    is_local_endpoint,
)
from scripts.eval.serve_halo_openai import decode_data_url_image, parse_openai_messages
from scripts.eval.thinking import (
    MISTRAL_REASONING_SYSTEM_PROMPT,
    compose_system_prompt,
    ends_with_open_thinking,
    extract_thinking,
    find_unclosed_thinking_close_tag,
    resolve_task_max_tokens,
    resolve_thinking_policy,
)
from scripts.eval.vision_benchmarks import EvalItem
from scripts.eval.vision_metrics import extract_mcq_letter


def test_extract_thinking_handles_all_model_formats_and_truncation():
    # Mistral Reasoning [THINK]...[/THINK]
    m = extract_thinking("[THINK]Checking left side.[/THINK][100, 200, 300, 400]</s>")
    assert m.content == "[100, 200, 300, 400]"
    assert m.reasoning == "Checking left side."
    assert m.truncated is False

    m_trunc = extract_thinking("[THINK]Still thinking about the coordinates")
    assert m_trunc.content == ""
    assert "Still thinking" in m_trunc.reasoning
    assert m_trunc.truncated is True

    # Qwen3.5 / Qwen3.8 with prefilled <think>\n in prompt
    q = extract_thinking("Step 1: count 4 dogs.\n</think>\n\n4<|im_end|>", prefilled_thinking=True)
    assert q.content == "4"
    assert q.reasoning == "Step 1: count 4 dogs."
    assert q.truncated is False

    q_trunc = extract_thinking("Step 1: scanning top-left corner...", prefilled_thinking=True)
    assert q_trunc.content == ""
    assert q_trunc.reasoning == "Step 1: scanning top-left corner..."
    assert q_trunc.truncated is True

    # Gemma 4 <|channel>thought ... <channel|>
    g = extract_thinking("<|channel>thought\nOption C is closer.<channel|>C<turn|>")
    assert g.content == "C"
    assert g.reasoning == "Option C is closer."
    assert g.truncated is False

    # Inkling 2 <|content_thinking|> ... <|end_message|>
    ink = extract_thinking("<|content_thinking|>Look at sign.<|end_message|>STOP")
    assert ink.content == "STOP"
    assert ink.reasoning == "Look at sign."
    assert ink.truncated is False

    # Pre-separated OpenAI reasoning_content
    api = extract_thinking("B", existing_reasoning="Eliminate A and D.")
    assert api.content == "B"
    assert api.reasoning == "Eliminate A and D."
    assert api.truncated is False


def test_ends_with_open_thinking_detects_prefilled_tags():
    assert ends_with_open_thinking("<|im_start|>assistant\n<think>\n") is True
    assert ends_with_open_thinking("<|im_start|>assistant\n<think>\n\n</think>\n\n") is False
    assert ends_with_open_thinking("[/INST][THINK]") is True
    assert ends_with_open_thinking("[/INST]") is False
    assert ends_with_open_thinking("<|turn>model\n<|channel>thought\n") is True
    assert find_unclosed_thinking_close_tag("[/INST]", "[THINK]still reasoning") == "[/THINK]"
    assert find_unclosed_thinking_close_tag("[/INST]", "[THINK]done[/THINK]42") is None
    assert find_unclosed_thinking_close_tag("<|im_start|>assistant\n<think>\n", "reasoning...") == "\n</think>\n\n"
    assert find_unclosed_thinking_close_tag("<|turn>model\n", "<|channel>thought\nstill thinking") == "\n<channel|>"


def test_resolve_thinking_policy_covers_all_target_families():
    inst = resolve_thinking_policy("mistralai/Ministral-3-8B-Instruct-2512-BF16", "auto")
    assert inst.enabled is False
    assert inst.family == "non_thinking"
    assert inst.system_prompt_prefix is None

    reas = resolve_thinking_policy("mistralai/Ministral-3-8B-Reasoning-2512", "auto")
    assert reas.enabled is True
    assert reas.family == "mistral_reasoning"
    assert reas.system_prompt_prefix == MISTRAL_REASONING_SYSTEM_PROMPT
    composed = compose_system_prompt("Follow instructions.", reas)
    assert MISTRAL_REASONING_SYSTEM_PROMPT in composed
    assert composed.endswith("Follow instructions.")

    q_on = resolve_thinking_policy("Qwen/Qwen3.5-9B", "on")
    assert q_on.enabled is True and q_on.template_kwargs == {"enable_thinking": True}
    q_off = resolve_thinking_policy("Qwen/Qwen3.5-9B", "off")
    assert q_off.enabled is False and q_off.template_kwargs == {"enable_thinking": False}

    g_auto = resolve_thinking_policy("google/gemma-4-E4B-it", "auto")
    assert g_auto.enabled is False and g_auto.template_kwargs == {"enable_thinking": False}
    g_on = resolve_thinking_policy("google/gemma-4-E4B-it", "on")
    assert g_on.enabled is True and g_on.template_kwargs == {"enable_thinking": True}

    ink_off = resolve_thinking_policy("thinkingmachines/Inkling-2-Mini", "off")
    assert ink_off.enabled is False and ink_off.api_reasoning_effort == "none"

    assert resolve_task_max_tokens("countbench", thinking_enabled=False) == 32
    assert resolve_task_max_tokens("countbench", thinking_enabled=True, thinking_budget=1536) == 1568


def test_openai_multimodal_message_round_trip():
    img = Image.new("RGB", (40, 30), color=(20, 120, 220))
    url = encode_pil_data_url(img, fmt="png")
    decoded = decode_data_url_image(url)
    assert decoded.size == (40, 30)
    assert decoded.getpixel((5, 5)) == (20, 120, 220)

    item = EvalItem(task="countbench", item_id="cb_1", prompt="How many?", images=[img], target=3)
    msgs = build_openai_messages(item, system_prompt="Be concise.", image_encoding="png")
    hf_msgs, extracted_imgs = parse_openai_messages(msgs)
    assert len(extracted_imgs) == 1
    assert extracted_imgs[0].size == (40, 30)
    assert hf_msgs[0]["role"] == "system"
    assert hf_msgs[1]["content"][0] == {"type": "image"}
    assert hf_msgs[1]["content"][1] == {"type": "text", "text": "How many?"}

    assert is_local_endpoint("http://127.0.0.1:8000/v1") is True
    assert infer_api_key_env("http://127.0.0.1:8000/v1") is None
    assert infer_api_key_env("https://openrouter.ai/api/v1") == "OPENROUTER_API_KEY"
    assert infer_api_key_env("https://api.tokenfactory.nebius.com/v1") == "NEBIUS_API_KEY"
    assert infer_api_key_env("https://api.mistral.ai/v1") == "MISTRAL_API_KEY"
    assert PredictionResult(text="3").text == "3"
    assert extract_mcq_letter("The answer is: B") == "B"
    assert extract_mcq_letter("The correct option is: **C**", valid_letters="ABCDEFGHIJ") == "C"
    assert extract_mcq_letter("The answer is: A.") == "A"


def test_mistral_client_uses_random_seed_in_extra_body(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "dummy-key")
    client = OpenAIEvalClient(
        api_base="https://api.mistral.ai/v1",
        model_id="mistral-small-2603",
        thinking_policy=resolve_thinking_policy("mistral-small-2603", "off"),
    )
    captured: dict[str, object] = {}

    def _fake_create(**kwargs: object):
        captured.update(kwargs)
        msg = SimpleNamespace(content="[]", model_extra={})
        choice = SimpleNamespace(message=msg, finish_reason="stop")
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=2)
        return SimpleNamespace(choices=[choice], usage=usage)

    monkeypatch.setattr(client._client.chat.completions, "create", _fake_create)
    item = EvalItem(task="rf_odv2_local", item_id="x1", prompt="Detect", images=[], target=[])
    res = client.generate_one(
        item,
        system_prompt="Be concise.",
        max_new_tokens=64,
        answer_max_tokens=64,
        temperature=0.0,
        top_p=1.0,
        seed=42,
    )
    assert res.text == "[]"
    assert "seed" not in captured
    assert captured["extra_body"] == {"random_seed": 42}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
