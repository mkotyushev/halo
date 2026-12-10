"""Start the local Halo BF16 OpenAI-compatible server, run run_vision_eval.py against it, and clean up."""

from __future__ import annotations

import argparse
import logging
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from halo.log import configure_cli_logging

logger = logging.getLogger(__name__)


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_health(url: str, proc: subprocess.Popen[bytes], *, timeout_s: float = 900.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"Halo OpenAI server exited early with code {rc}.")
        try:
            with urllib.request.urlopen(url, timeout=3.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Timed out after {timeout_s:.0f}s waiting for {url}.")


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    """Parse server lifecycle flags and forward remaining flags to run_vision_eval.py."""
    parser = argparse.ArgumentParser(
        description="Launch serve_halo_openai.py for one model, run run_vision_eval.py --backend=openai, and stop it."
    )
    parser.add_argument("--model_id", type=str, required=True, help="HF Hub ID or local path to serve and evaluate.")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Compute dtype for the server.")
    parser.add_argument("--attn_implementation", type=str, default="auto", help="Attention backend for the server.")
    parser.add_argument("--adapter_dir", type=str, default=None, help="Optional PEFT adapter directory.")
    parser.add_argument(
        "--bolt_soft_token_range",
        type=str,
        default=None,
        help="Optional Gemma-4 / Bolt dynamic soft-token range 'MIN,MAX' forwarded to server and eval metadata.",
    )
    parser.add_argument("--trust_remote_code", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--max_batch_size", type=int, default=4, help="Server vision micro-batch size.")
    parser.add_argument("--max_text_batch_size", type=int, default=8, help="Server text micro-batch size.")
    parser.add_argument("--port", type=int, default=0, help="Server port (0 chooses a free localhost port).")
    parser.add_argument("--startup_timeout", type=float, default=1200.0, help="Max seconds to wait for model load.")
    return parser.parse_known_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Manage local Halo BF16 OAI server around a single run_vision_eval.py invocation."""
    configure_cli_logging()
    args, eval_passthrough = parse_args(argv)
    port = args.port or _pick_free_port()

    server_cmd = [
        sys.executable,
        "scripts/eval/serve_halo_openai.py",
        "--model_id",
        args.model_id,
        "--dtype",
        args.dtype,
        "--attn_implementation",
        args.attn_implementation,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--max_batch_size",
        str(args.max_batch_size),
        "--max_text_batch_size",
        str(args.max_text_batch_size),
    ]
    if args.adapter_dir:
        server_cmd.extend(["--adapter_dir", args.adapter_dir])
    if args.bolt_soft_token_range:
        server_cmd.extend(["--bolt_soft_token_range", args.bolt_soft_token_range])
        eval_passthrough = ["--bolt_soft_token_range", args.bolt_soft_token_range, *eval_passthrough]
    if args.trust_remote_code:
        server_cmd.append("--trust_remote_code")

    logger.info("Starting Halo BF16 OAI server on 127.0.0.1:%d for %s", port, args.model_id)
    server_proc = subprocess.Popen(server_cmd)
    try:
        _wait_for_health(f"http://127.0.0.1:{port}/health", server_proc, timeout_s=args.startup_timeout)
        logger.info("Server healthy; launching run_vision_eval.py --backend=openai")
        eval_cmd = [
            sys.executable,
            "scripts/eval/run_vision_eval.py",
            "--backend",
            "openai",
            "--api_base",
            f"http://127.0.0.1:{port}/v1",
            "--model_id",
            args.model_id,
            "--dtype",
            args.dtype,
            "--attn_implementation",
            args.attn_implementation,
            *eval_passthrough,
        ]
        subprocess.run(eval_cmd, check=True)
    finally:
        logger.info("Stopping Halo BF16 OAI server (pid=%s)", server_proc.pid)
        server_proc.terminate()
        try:
            server_proc.wait(timeout=15.0)
        except subprocess.TimeoutExpired:
            server_proc.kill()
            server_proc.wait(timeout=5.0)


if __name__ == "__main__":
    main()
