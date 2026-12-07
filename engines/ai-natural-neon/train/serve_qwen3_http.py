"""OpenAI-compatible HTTP server for Qwen/Qwen3-4B (Thinking) + optional LoRA.

Exposes POST /v1/chat/completions and GET /healthz so llm_reasoner.py can
connect directly via:
  --backend http --http-url http://<host>:<port>/v1/chat/completions

Strictly zero fallback moves: returns only the model's generated text.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

MOVE_LINE_RE = re.compile(r"^\s*MOVE\s*[:=]\s*([a-h][1-8][a-h][1-8][qrbn]?)\b", re.IGNORECASE | re.MULTILINE)
BEST_MOVE_RE = re.compile(r"^\s*BEST_MOVE\s*[:=]\s*\S+", re.IGNORECASE | re.MULTILINE)


def normalize_qwen3_reply(raw_text: str) -> str:
    """Preserve <think> + MOVE + REASON and mirror MOVE into BEST_MOVE for llm_reasoner.py."""
    text = (raw_text or "").replace("\u2014", " - ").replace("\u2013", "-").strip()
    if not text:
        return ""
    if not BEST_MOVE_RE.search(text):
        tail = text.split("</think>")[-1] if "</think>" in text else text
        match = MOVE_LINE_RE.search(tail)
        if match:
            uci = match.group(1).lower()
            text = f"{text}\nBEST_MOVE: {uci}"
    return text


class Qwen3Runtime:
    """Thread-safe Qwen3-4B + optional LoRA inference wrapper."""

    def __init__(
        self,
        *,
        model_name: str,
        lora_dir: Path | None,
        max_new_tokens: int,
        enable_thinking: bool,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.lora_dir = str(lora_dir) if lora_dir else None
        self.max_new_tokens = max_new_tokens
        self.enable_thinking = enable_thinking
        self._lock = threading.Lock()

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if use_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
        if lora_dir is not None:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(base_model, str(lora_dir))
        else:
            self.model = base_model
        self.model.eval()
        self._torch = torch

    def generate(self, messages: list[dict[str, str]], temperature: float = 0.2, max_tokens: int | None = None) -> str:
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_len = int(inputs["input_ids"].shape[-1])
        gen_tokens = max_tokens if (max_tokens and max_tokens > 0) else self.max_new_tokens
        do_sample = temperature > 0.0

        with self._lock, self._torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=gen_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        generated = output_ids[0][input_len:]
        raw = self.tokenizer.decode(generated, skip_special_tokens=True)
        return normalize_qwen3_reply(raw)


def make_handler(runtime: Qwen3Runtime):
    """Create HTTP handler bound to the loaded Qwen3Runtime."""

    class ChatHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/healthz":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "model": runtime.model_name,
                        "lora_dir": runtime.lora_dir,
                        "enable_thinking": runtime.enable_thinking,
                    },
                )
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send_json(404, {"error": "not_found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
                raw_body = self.rfile.read(length)
                req = json.loads(raw_body.decode("utf-8"))
            except (ValueError, UnicodeDecodeError) as exc:
                self._send_json(400, {"error": f"invalid_json: {exc}"})
                return

            messages = req.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": "messages must be a non-empty list"})
                return

            temperature = float(req.get("temperature", 0.2))
            max_tokens = req.get("max_tokens")
            if max_tokens is not None:
                max_tokens = int(max_tokens)

            try:
                content = runtime.generate(messages, temperature=temperature, max_tokens=max_tokens)
            except Exception as exc:  # noqa: BLE001
                self._send_json(500, {"error": f"generation_failed: {exc}"})
                return

            if not content:
                self._send_json(502, {"error": "empty_model_output"})
                return

            self._send_json(
                200,
                {
                    "id": f"chatcmpl-qwen3-{int(time.time())}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": req.get("model") or runtime.model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

        def log_message(self, format: str, *args: Any) -> None:
            sys.stderr.write(f"[qwen3-http] {format % args}\n")

    return ChatHandler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve Qwen/Qwen3-4B (Thinking) + optional LoRA on /v1/chat/completions."
    )
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--lora-dir", type=Path, default=None)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--no-thinking", action="store_true", help="Disable Qwen3 thinking mode.")
    args = parser.parse_args(argv)

    runtime = Qwen3Runtime(
        model_name=args.model,
        lora_dir=args.lora_dir,
        max_new_tokens=args.max_new_tokens,
        enable_thinking=not args.no_thinking,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runtime))
    print(f"[qwen3-http] Listening on http://{args.host}:{args.port}/v1/chat/completions")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[qwen3-http] Shutting down.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
