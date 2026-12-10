"""Local OpenAI-compatible BF16 VLM inference server backed by Halo's verified model loader."""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import logging
import os
import threading
import time
import uuid
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch
import uvicorn
from peft import PeftModel
from PIL import Image
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from transformers import AutoProcessor

from halo.data.vlm_render import configure_gemma4_dynamic_soft_tokens, parse_soft_token_range
from halo.env import env_pinned, env_str
from halo.log import configure_cli_logging
from halo.model_loading.dtype import DTYPE_BY_NAME
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config
from halo.models.attention.selection import has_head_dim_beyond_flash
from scripts.cli_arguments import add_dtype_arg, add_hub_source_args, add_trust_remote_code_arg
from scripts.eval.thinking import ends_with_open_thinking, extract_thinking, find_unclosed_thinking_close_tag

logger = logging.getLogger(__name__)


def resolve_eval_attn_implementation(config: Any, requested: str) -> str:
    """Pick the safest high-throughput attention backend for single-GPU VLM inference."""
    if requested != "auto":
        return requested
    if has_head_dim_beyond_flash(config):
        return "sdpa"
    model_type = str(getattr(config, "model_type", "") or "").lower()
    if "gemma4" in model_type or "inkling" in model_type:
        return "sdpa"
    try:
        import flash_attn  # noqa: F401, PLC0415

        return "flash_attention_2"
    except ImportError:
        return "sdpa"


def load_halo_vlm(
    model_id: str,
    *,
    revision: str | None,
    dtype_name: str,
    attn_implementation: str,
    trust_remote_code: bool,
    adapter_dir: str | None,
    bolt_soft_token_range: str | tuple[int, int] | None = None,
) -> tuple[torch.nn.Module, Any, str]:
    """Load and finalize a Halo-compatible VLM checkpoint and its processor for inference."""
    dtype = DTYPE_BY_NAME[dtype_name]
    config = resolve_build_config(model_id, revision=revision, trust_remote_code=trust_remote_code)
    chosen_attn = resolve_eval_attn_implementation(config, attn_implementation)
    disable_flex_sliding = (
        chosen_attn == "sdpa"
        and env_str("HALO_FLEX_SLIDING") is None
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] < 9
    )
    # FlexAttention sliding tiles (head_dim=256) exceed Ampere SM86 101 KB shared memory.
    with env_pinned("HALO_FLEX_SLIDING", "0") if disable_flex_sliding else nullcontext():
        resolved_attn = apply_family_patches(config, chosen_attn)
        load_attn: Any = resolved_attn
        if (
            getattr(config, "audio_config", None) is not None
            and "gemma4" in str(getattr(config, "model_type", "")).lower()
        ):
            # Gemma4AudioModel only supports eager attention; keep fast SDPA/flex on text + vision towers.
            load_attn = {
                "": str(resolved_attn or chosen_attn),
                "text_config": str(resolved_attn or chosen_attn),
                "vision_config": "sdpa",
                "audio_config": "eager",
            }
        model = auto_load_model(
            model_id,
            revision=revision,
            config=config,
            dtype=dtype,
            attn_implementation=load_attn,
            device_map="cuda" if torch.cuda.is_available() else "cpu",
            trust_remote_code=trust_remote_code,
        )
        finalize_loaded_model(model)
    if adapter_dir is not None:
        logger.info("Loading PEFT adapter from %s", adapter_dir)
        model = PeftModel.from_pretrained(model, adapter_dir)
        model = model.merge_and_unload()
    model.eval()

    processor_src = (
        adapter_dir if adapter_dir and os.path.isfile(os.path.join(adapter_dir, "processor_config.json")) else model_id
    )
    processor = AutoProcessor.from_pretrained(
        processor_src,
        revision=None if processor_src == adapter_dir else revision,
        trust_remote_code=trust_remote_code,
    )
    tokenizer = getattr(processor, "tokenizer", processor)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is not None and hasattr(image_processor, "do_pad") and image_processor.do_pad is None:
        image_processor.do_pad = True
    parsed_range = (
        bolt_soft_token_range
        if isinstance(bolt_soft_token_range, tuple)
        else parse_soft_token_range(bolt_soft_token_range)
    )
    if parsed_range is not None:
        configure_gemma4_dynamic_soft_tokens(processor, parsed_range)
    return model, processor, str(resolved_attn or chosen_attn)


def decode_data_url_image(url: str) -> Image.Image:
    """Decode a ``data:image/...;base64,...`` URL into an RGB PIL image."""
    if not url.startswith("data:") or ";base64," not in url:
        raise ValueError("Only inline base64 data URLs are accepted by the local Halo OpenAI server.")
    _, b64_payload = url.split(";base64,", 1)
    raw_bytes = base64.b64decode(b64_payload)
    with Image.open(io.BytesIO(raw_bytes)) as img:
        return img.convert("RGB")


def parse_openai_messages(raw_messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[Image.Image]]:
    """Convert OpenAI Chat Completions messages into HF processor messages and extracted PIL images."""
    hf_messages: list[dict[str, Any]] = []
    images: list[Image.Image] = []
    for msg in raw_messages:
        role = str(msg.get("role", "user"))
        content = msg.get("content", "")
        if isinstance(content, str):
            hf_messages.append({"role": role, "content": [{"type": "text", "text": content}]})
            continue
        if isinstance(content, list):
            parts: list[dict[str, Any]] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "text":
                    parts.append({"type": "text", "text": str(part.get("text", ""))})
                elif ptype == "image_url":
                    img_obj = part.get("image_url") or {}
                    url = img_obj.get("url") if isinstance(img_obj, dict) else str(img_obj)
                    images.append(decode_data_url_image(str(url)))
                    parts.append({"type": "image"})
                elif ptype == "image" and part.get("url"):
                    images.append(decode_data_url_image(str(part["url"])))
                    parts.append({"type": "image"})
            hf_messages.append({"role": role, "content": parts})
            continue
        hf_messages.append({"role": role, "content": [{"type": "text", "text": str(content)}]})
    return hf_messages, images


@dataclass
class GenerationJob:
    """One queued OpenAI chat completion request waiting for micro-batched GPU execution."""

    messages: list[dict[str, Any]]
    images: list[Image.Image]
    max_tokens: int
    thinking_budget: int | None
    answer_max_tokens: int
    temperature: float
    top_p: float
    seed: int | None
    template_kwargs: dict[str, Any]
    future: asyncio.Future[dict[str, Any]]
    loop: asyncio.AbstractEventLoop

    @property
    def batch_key(self) -> tuple[Any, ...]:
        """Group requests that share compatible generation and chat-template settings."""
        return (
            bool(self.images),
            self.max_tokens,
            self.thinking_budget,
            self.answer_max_tokens,
            round(self.temperature, 4),
            round(self.top_p, 4),
            tuple(sorted(self.template_kwargs.items())),
        )


class HaloInferenceEngine:
    """Micro-batching inference runner wrapping a loaded Halo VLM and processor."""

    def __init__(
        self,
        model: torch.nn.Module,
        processor: Any,
        *,
        model_id: str,
        max_batch_size: int = 4,
        max_text_batch_size: int = 8,
        batch_wait_ms: float = 350.0,
    ) -> None:
        self.model = model
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.model_id = model_id
        self.max_batch_size = max(1, max_batch_size)
        self.max_text_batch_size = max(1, max_text_batch_size)
        self.batch_wait_s = max(0.0, batch_wait_ms / 1000.0)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._queue: list[GenerationJob] = []
        self._stop = False
        self._worker = threading.Thread(target=self._worker_loop, name="halo-oai-worker", daemon=True)
        self._worker.start()

    def stop(self) -> None:
        """Stop the background micro-batch worker cleanly."""
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._worker.join(timeout=5.0)

    def submit(self, job: GenerationJob) -> None:
        """Enqueue a generation job for the GPU worker thread."""
        with self._cond:
            self._queue.append(job)
            self._cond.notify()

    def _take_batch(self) -> list[GenerationJob]:
        with self._cond:
            while not self._queue and not self._stop:
                self._cond.wait(timeout=0.5)
            if self._stop and not self._queue:
                return []
            first = self._queue[0]
            limit = self.max_batch_size if first.images else self.max_text_batch_size
            deadline = time.monotonic() + self.batch_wait_s
            while len(self._queue) < limit and not self._stop:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                self._cond.wait(timeout=remaining)

            key = first.batch_key
            batch: list[GenerationJob] = []
            leftover: list[GenerationJob] = []
            for job in self._queue:
                if len(batch) < limit and job.batch_key == key:
                    batch.append(job)
                else:
                    leftover.append(job)
            self._queue = leftover
            return batch

    def _render_chat_prompt(self, job: GenerationJob) -> str:
        kwargs: dict[str, Any] = {"add_generation_prompt": True, "tokenize": False}
        if job.template_kwargs:
            kwargs.update(job.template_kwargs)
        try:
            return str(self.processor.apply_chat_template(job.messages, **kwargs))
        except TypeError:
            # Some chat templates reject unrecognized kwargs; retry with base signature.
            return str(self.processor.apply_chat_template(job.messages, add_generation_prompt=True, tokenize=False))

    def _run_batch(self, batch: list[GenerationJob]) -> list[dict[str, Any]]:
        first = batch[0]
        rendered = [self._render_chat_prompt(job) for job in batch]
        has_images = bool(first.images)

        if has_images:
            nested_images = [job.images for job in batch]
            inputs = self.processor(
                text=rendered,
                images=nested_images,
                padding=True,
                add_special_tokens=False,
                return_tensors="pt",
            )
        else:
            inputs = self.tokenizer(rendered, padding=True, add_special_tokens=False, return_tensors="pt")

        device = next(self.model.parameters()).device
        model_dtype = next(self.model.parameters()).dtype
        moved: dict[str, Any] = {}
        for key, val in inputs.items():
            if isinstance(val, torch.Tensor):
                moved[key] = val.to(device=device, dtype=model_dtype) if val.is_floating_point() else val.to(device)
            else:
                moved[key] = val

        attention_mask = moved.get("attention_mask")
        prompt_lengths = (
            [int(attention_mask[i].sum().item()) for i in range(len(batch))]
            if isinstance(attention_mask, torch.Tensor)
            else [int(moved["input_ids"].shape[1])] * len(batch)
        )

        if first.temperature > 0.0 and first.seed is not None:
            torch.manual_seed(first.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(first.seed)

        phase1_limit = (
            min(first.max_tokens, first.thinking_budget)
            if first.thinking_budget is not None and first.thinking_budget > 0
            else first.max_tokens
        )
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": phase1_limit,
            "pad_token_id": self.tokenizer.pad_token_id,
            "do_sample": first.temperature > 0.0,
        }
        if first.temperature > 0.0:
            gen_kwargs["temperature"] = first.temperature
            gen_kwargs["top_p"] = first.top_p

        with torch.inference_mode():
            output_ids = self.model.generate(**moved, **gen_kwargs)

        prompt_padded_len = int(moved["input_ids"].shape[1])
        pad_id = self.tokenizer.pad_token_id
        eos_set: set[int] = set()
        for src in (
            self.tokenizer.eos_token_id,
            getattr(getattr(self.model, "generation_config", None), "eos_token_id", None),
        ):
            if isinstance(src, (list, tuple, set)):
                eos_set.update(int(x) for x in src if x is not None)
            elif src is not None:
                eos_set.add(int(src))

        phase1_raws: list[str] = []
        phase1_counts: list[int] = []
        phase1_done: list[bool] = []
        budget_forced_flags = [False] * len(batch)
        cont_indices: list[int] = []
        cont_texts: list[str] = []

        for idx in range(len(batch)):
            comp_list = output_ids[idx, prompt_padded_len:].tolist()
            non_pad = [tok for tok in comp_list if pad_id is None or tok != pad_id]
            ended_with_eos = bool(non_pad) and non_pad[-1] in eos_set
            raw_text = self.tokenizer.decode(non_pad, skip_special_tokens=False)
            phase1_raws.append(raw_text)
            phase1_counts.append(len(non_pad))
            phase1_done.append(ended_with_eos or len(non_pad) < phase1_limit)

            if (
                not phase1_done[idx]
                and first.thinking_budget is not None
                and first.thinking_budget > 0
                and first.answer_max_tokens > 0
            ):
                close_tag = find_unclosed_thinking_close_tag(rendered[idx], raw_text)
                if close_tag is not None:
                    budget_forced_flags[idx] = True
                    phase1_raws[idx] = (
                        raw_text
                        + "\n\nConsidering the limited thinking budget, I should provide the final answer concisely now."
                        + close_tag
                    )
                cont_indices.append(idx)
                cont_texts.append(rendered[idx] + phase1_raws[idx])

        del moved, output_ids

        # Phase 2: let items that hit thinking_budget commit to a clean final answer.
        if cont_indices:
            if has_images:
                cont_images = [batch[i].images for i in cont_indices]
                cont_inputs = self.processor(
                    text=cont_texts,
                    images=cont_images,
                    padding=True,
                    add_special_tokens=False,
                    return_tensors="pt",
                )
            else:
                cont_inputs = self.tokenizer(cont_texts, padding=True, add_special_tokens=False, return_tensors="pt")
            cont_moved: dict[str, Any] = {}
            for key, val in cont_inputs.items():
                if isinstance(val, torch.Tensor):
                    cont_moved[key] = (
                        val.to(device=device, dtype=model_dtype) if val.is_floating_point() else val.to(device)
                    )
                else:
                    cont_moved[key] = val
            p2_kwargs = dict(gen_kwargs)
            p2_kwargs["max_new_tokens"] = first.answer_max_tokens
            with torch.inference_mode():
                p2_ids = self.model.generate(**cont_moved, **p2_kwargs)
            p2_prompt_len = int(cont_moved["input_ids"].shape[1])
            for local_i, orig_idx in enumerate(cont_indices):
                p2_list = p2_ids[local_i, p2_prompt_len:].tolist()
                p2_non_pad = [tok for tok in p2_list if pad_id is None or tok != pad_id]
                p2_raw = self.tokenizer.decode(p2_non_pad, skip_special_tokens=False)
                phase1_raws[orig_idx] = phase1_raws[orig_idx] + p2_raw
                phase1_counts[orig_idx] += len(p2_non_pad)
                phase1_done[orig_idx] = (bool(p2_non_pad) and p2_non_pad[-1] in eos_set) or len(
                    p2_non_pad
                ) < first.answer_max_tokens
            del cont_moved, p2_ids

        responses: list[dict[str, Any]] = []
        created = int(time.time())
        for idx, _job in enumerate(batch):
            finish_reason = "stop" if phase1_done[idx] else "length"
            extracted = extract_thinking(
                phase1_raws[idx],
                prefilled_thinking=ends_with_open_thinking(rendered[idx]),
            )
            message_payload: dict[str, Any] = {
                "role": "assistant",
                "content": extracted.content,
            }
            if extracted.reasoning:
                message_payload["reasoning_content"] = extracted.reasoning
            if budget_forced_flags[idx]:
                message_payload["budget_forced"] = True
            responses.append(
                {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
                    "object": "chat.completion",
                    "created": created,
                    "model": self.model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": message_payload,
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_lengths[idx],
                        "completion_tokens": phase1_counts[idx],
                        "total_tokens": prompt_lengths[idx] + phase1_counts[idx],
                    },
                }
            )
        return responses

    def _worker_loop(self) -> None:
        while True:
            batch = self._take_batch()
            if not batch:
                if self._stop:
                    return
                continue
            try:
                results = self._run_batch(batch)
                for job, res in zip(batch, results, strict=True):
                    job.loop.call_soon_threadsafe(job.future.set_result, res)
            except torch.cuda.OutOfMemoryError:
                logger.warning("CUDA OOM on batch of %d; retrying items individually at batch_size=1.", len(batch))
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                for job in batch:
                    try:
                        single_res = self._run_batch([job])[0]
                        job.loop.call_soon_threadsafe(job.future.set_result, single_res)
                    except Exception as exc:
                        job.loop.call_soon_threadsafe(job.future.set_exception, exc)
            except Exception as exc:
                logger.exception("Generation batch failed: %s", exc)
                for job in batch:
                    job.loop.call_soon_threadsafe(job.future.set_exception, exc)


def create_server_app(engine: Any, *, model_id: str, attn_implementation: str) -> Starlette:
    """Create the Starlette ASGI app exposing OpenAI-compatible chat completion routes."""

    async def health(_: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "model": model_id, "attn_implementation": attn_implementation})

    async def list_models(_: Request) -> JSONResponse:
        return JSONResponse(
            {
                "object": "list",
                "data": [{"id": model_id, "object": "model", "owned_by": "halo-local"}],
            }
        )

    async def chat_completions(request: Request) -> JSONResponse:
        body = await request.json()
        if not isinstance(body, dict):
            return JSONResponse({"error": "JSON object body required."}, status_code=400)
        raw_messages = body.get("messages")
        if not isinstance(raw_messages, list) or not raw_messages:
            return JSONResponse({"error": "Non-empty messages list required."}, status_code=400)
        try:
            hf_messages, images = parse_openai_messages(raw_messages)
        except Exception as exc:
            return JSONResponse({"error": f"Invalid messages payload: {exc}"}, status_code=400)

        max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 256)
        raw_budget = body.get("thinking_budget")
        thinking_budget = int(raw_budget) if isinstance(raw_budget, int) and raw_budget > 0 else None
        answer_max_tokens = int(body.get("answer_max_tokens") or min(max_tokens, 256))
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 0.95))
        seed = body.get("seed")
        seed_int = int(seed) if isinstance(seed, int) else None
        template_kwargs = dict(body.get("chat_template_kwargs") or {})
        if "reasoning_effort" in body and "reasoning_effort" not in template_kwargs:
            template_kwargs["reasoning_effort"] = body["reasoning_effort"]

        loop = asyncio.get_running_loop()
        future: asyncio.Future[dict[str, Any]] = loop.create_future()
        job = GenerationJob(
            messages=hf_messages,
            images=images,
            max_tokens=max_tokens,
            thinking_budget=thinking_budget,
            answer_max_tokens=answer_max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed_int,
            template_kwargs=template_kwargs,
            future=future,
            loop=loop,
        )
        engine.submit(job)
        try:
            result = await future
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=500)
        return JSONResponse(result)

    return Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/v1/models", list_models, methods=["GET"]),
            Route("/v1/chat/completions", chat_completions, methods=["POST"]),
        ]
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the local Halo OpenAI-compatible server."""
    parser = argparse.ArgumentParser(description="Serve a Halo-loaded BF16 VLM over an OpenAI-compatible HTTP API.")
    add_hub_source_args(
        parser,
        source="Model checkpoint to serve",
        default="mistralai/Ministral-3-8B-Instruct-2512-BF16",
    )
    add_dtype_arg(parser, help="Compute dtype for model inference (default: %(default)s).")
    add_trust_remote_code_arg(parser, default=False)
    parser.add_argument("--adapter_dir", type=str, default=None, help="Optional PEFT adapter to merge on load.")
    parser.add_argument(
        "--bolt_soft_token_range",
        type=str,
        default=None,
        help="Optional Gemma-4 / Bolt dynamic soft-token range 'MIN,MAX' (e.g. '70,1120' or '280,1120').",
    )
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default="auto",
        choices=["auto", "sdpa", "eager", "flash_attention_2"],
        help="Attention backend passed to Halo's loader (default: %(default)s).",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: %(default)s).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: %(default)s).")
    parser.add_argument("--max_batch_size", type=int, default=4, help="Max vision micro-batch size.")
    parser.add_argument("--max_text_batch_size", type=int, default=8, help="Max pure-text micro-batch size.")
    parser.add_argument("--batch_wait_ms", type=float, default=350.0, help="Micro-batch coalescing window in ms.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load the model through Halo and serve OpenAI Chat Completions until interrupted."""
    configure_cli_logging()
    args = parse_args(argv)
    logger.info("Loading %s (dtype=%s, attn=%s)...", args.model_id, args.dtype, args.attn_implementation)
    t0 = time.perf_counter()
    model, processor, resolved_attn = load_halo_vlm(
        args.model_id,
        revision=args.revision,
        dtype_name=args.dtype,
        attn_implementation=args.attn_implementation,
        trust_remote_code=args.trust_remote_code,
        adapter_dir=args.adapter_dir,
        bolt_soft_token_range=args.bolt_soft_token_range,
    )
    logger.info("Loaded %s in %.1fs (attn=%s)", args.model_id, time.perf_counter() - t0, resolved_attn)
    engine = HaloInferenceEngine(
        model,
        processor,
        model_id=args.model_id,
        max_batch_size=args.max_batch_size,
        max_text_batch_size=args.max_text_batch_size,
        batch_wait_ms=args.batch_wait_ms,
    )
    app = create_server_app(engine, model_id=args.model_id, attn_implementation=resolved_attn)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        engine.stop()


if __name__ == "__main__":
    main()
