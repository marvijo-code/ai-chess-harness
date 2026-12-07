#!/usr/bin/env python3
"""Unified lazy-load GPU HTTP model server for Queen and Qwen3-4B (+ LoRA).

Designed for Linux CUDA 13 GPU hosts (Colab Pro+ L4/A100 or GCP Spot L4) using
pre-baked image ghcr.io/marvijo-code/ai-chess-gpu-runner:latest.

Models are NOT loaded at startup and weights are NOT baked into Docker layers.
Each model is downloaded on demand into --cache-dir (if missing) and loaded on
first request. Switching models cleanly unloads the active model, runs
gc.collect(), and calls torch.cuda.empty_cache() so 24 GB L4 VRAM never OOMs.
"""

from __future__ import annotations

import argparse
import gc
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

import chess

REPO_ROOT = Path(__file__).resolve().parents[2]
QUEEN_COMPETITOR_DIR = REPO_ROOT / "engines" / "queen-competitor"
NEON_DIR = REPO_ROOT / "engines" / "ai-natural-neon"
NEON_TRAIN_DIR = NEON_DIR / "train"

for _p in (str(QUEEN_COMPETITOR_DIR), str(NEON_DIR), str(NEON_TRAIN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

MODEL_ALIASES: dict[str, str] = {
    "queen": "queen_pawn-8",
    "queen_pawn-8": "queen_pawn-8",
    "princeton-nlp/queen_pawn-8": "queen_pawn-8",
    "qwen": "qwen3-4b",
    "qwen3": "qwen3-4b",
    "qwen3-4b": "qwen3-4b",
    "qwen/qwen3-4b": "qwen3-4b",
    "ai_natural_neon": "qwen3-4b",
}

AVAILABLE_MODELS = ["queen_pawn-8", "qwen3-4b"]
HF_REPOS = {
    "queen_pawn-8": "princeton-nlp/queen_pawn-8",
    "qwen3-4b": "Qwen/Qwen3-4B",
}


def canonical_model_name(raw: str | None, default: str = "queen_pawn-8") -> str:
    key = (raw or default).strip().lower()
    if key in MODEL_ALIASES:
        return MODEL_ALIASES[key]
    raise ValueError(f"Unsupported model '{raw}'. Available: {AVAILABLE_MODELS}")


def _cuda_status() -> tuple[bool, str | None]:
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            return True, str(torch.cuda.get_device_name(0))
        return False, None
    except Exception:
        return False, None


def _clear_cuda_cache() -> None:
    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def _ensure_hf_model_dir(repo_id: str, cache_dir: Path, subdir_name: str) -> Path:
    """Ensure repo_id is present under cache_dir/subdir_name, downloading if missing."""
    target_dir = cache_dir / subdir_name
    if target_dir.is_dir() and (target_dir / "config.json").is_file():
        return target_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    snapshot_download(repo_id=repo_id, local_dir=str(target_dir))
    return target_dir


def _build_qwen_chess_prompt(fen: str, history: list[str] | None = None) -> list[dict[str, str]]:
    """Build pure python-chess reasoning prompt for Qwen3-4B (zero Stockfish/Leela)."""
    from llm_reasoner import build_board_facts, render_ascii_board  # type: ignore[import-not-found]

    board = chess.Board(fen)
    side = "White" if board.turn == chess.WHITE else "Black"
    legal_uci = " ".join(m.uci() for m in board.legal_moves)
    history_text = ", ".join(history[-12:]) if history else "none"

    system_msg = (
        "You are ai_natural_neon, a disciplined chess player reasoning from first principles. "
        "Never invent illegal moves. Always end your reply with:\n"
        "MOVE: <uci>\n"
        "REASON: <one concise sentence>"
    )
    user_msg = (
        f"Side to move: {side}\n"
        f"FEN: {fen}\n"
        f"Recent history: {history_text}\n\n"
        f"Board:\n{render_ascii_board(board)}\n\n"
        f"Objective Board Facts:\n{build_board_facts(board)}\n\n"
        f"Legal moves (UCI): {legal_uci}\n\n"
        "Pick the strongest legal move from the list above."
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


class LazyModelManager:
    """Thread-safe lazy loader/unloader ensuring at most one GPU model occupies VRAM."""

    def __init__(
        self,
        *,
        cache_dir: Path,
        default_model: str = "queen_pawn-8",
        default_lora_dir: Path | None = None,
        queen_prompt: str | None = None,
        max_new_tokens: int = 1024,
        enable_thinking: bool = True,
    ) -> None:
        self.cache_dir = cache_dir
        self.default_model = canonical_model_name(default_model)
        self.default_lora_dir = default_lora_dir
        self.queen_prompt = queen_prompt
        self.max_new_tokens = max_new_tokens
        self.enable_thinking = enable_thinking

        self._lock = threading.Lock()
        self._loaded_name: str | None = None
        self._loaded_lora_dir: str | None = None
        self._runtime: Any = None

    def status(self) -> dict[str, Any]:
        cuda_ok, device_name = _cuda_status()
        with self._lock:
            return {
                "ok": True,
                "loaded_model": self._loaded_name,
                "loaded_lora_dir": self._loaded_lora_dir,
                "available_models": list(AVAILABLE_MODELS),
                "default_model": self.default_model,
                "cuda_available": cuda_ok,
                "device": device_name,
                "cache_dir": str(self.cache_dir),
            }

    def _unload_locked(self) -> str | None:
        prev = self._loaded_name
        if self._runtime is None and prev is None:
            return None

        if prev == "queen_pawn-8" and self._runtime is not None:
            gen = getattr(self._runtime, "_generator", None)
            if gen is not None:
                for attr in ("llm", "engine", "llm_engine"):
                    if hasattr(gen, attr):
                        try:
                            setattr(gen, attr, None)
                        except Exception:
                            pass
                try:
                    setattr(self._runtime, "_generator", None)
                except Exception:
                    pass
            try:
                from vllm.distributed.parallel_state import (  # type: ignore[import-not-found]
                    destroy_model_parallel,
                )

                destroy_model_parallel()
            except Exception:
                pass
        elif prev == "qwen3-4b" and self._runtime is not None:
            for attr in ("model", "tokenizer"):
                if hasattr(self._runtime, attr):
                    try:
                        setattr(self._runtime, attr, None)
                    except Exception:
                        pass

        self._runtime = None
        self._loaded_name = None
        self._loaded_lora_dir = None
        _clear_cuda_cache()
        return prev

    def unload(self) -> str | None:
        with self._lock:
            return self._unload_locked()

    def _load_queen_locked(self) -> Any:
        from queen_server import (  # type: ignore[import-not-found]
            DEFAULT_PROMPT,
            QueenModelRuntime,
            configure_vllm_env,
        )

        configure_vllm_env()
        model_dir = _ensure_hf_model_dir(
            HF_REPOS["queen_pawn-8"], self.cache_dir, "queen_pawn-8"
        )
        model_dir_str = str(model_dir)
        if model_dir_str not in sys.path:
            sys.path.insert(0, model_dir_str)

        prompt = self.queen_prompt or DEFAULT_PROMPT
        return QueenModelRuntime(model_dir=model_dir_str, prompt=prompt)

    def _load_qwen_locked(self, lora_dir: Path | None) -> Any:
        from serve_qwen3_http import Qwen3Runtime  # type: ignore[import-not-found]

        model_dir = _ensure_hf_model_dir(HF_REPOS["qwen3-4b"], self.cache_dir, "Qwen3-4B")
        return Qwen3Runtime(
            model_name=str(model_dir),
            lora_dir=lora_dir,
            max_new_tokens=self.max_new_tokens,
            enable_thinking=self.enable_thinking,
        )

    def ensure_loaded(
        self,
        model_name: str | None = None,
        *,
        lora_dir: str | Path | None = None,
    ) -> tuple[str, Any, int]:
        canonical = canonical_model_name(model_name, default=self.default_model)
        resolved_lora: Path | None = None
        if canonical == "qwen3-4b":
            if lora_dir:
                resolved_lora = Path(lora_dir)
            elif self.default_lora_dir is not None:
                resolved_lora = self.default_lora_dir
        lora_str = str(resolved_lora) if resolved_lora is not None else None

        with self._lock:
            if (
                self._loaded_name == canonical
                and self._runtime is not None
                and (canonical != "qwen3-4b" or self._loaded_lora_dir == lora_str)
            ):
                return canonical, self._runtime, 0

            started = time.monotonic()
            self._unload_locked()
            if canonical == "queen_pawn-8":
                self._runtime = self._load_queen_locked()
                self._loaded_lora_dir = None
            elif canonical == "qwen3-4b":
                self._runtime = self._load_qwen_locked(resolved_lora)
                self._loaded_lora_dir = lora_str
            else:
                raise ValueError(f"Unsupported model: {canonical}")

            self._loaded_name = canonical
            load_ms = int((time.monotonic() - started) * 1000)
            return canonical, self._runtime, load_ms

    def infer_move(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        fen = req.get("fen")
        if not isinstance(fen, str) or not fen.strip():
            return 400, {"error": "missing_fen"}

        history = req.get("history") or []
        if not isinstance(history, list) or not all(isinstance(x, str) for x in history):
            return 400, {"error": "invalid_history"}

        model_req = req.get("model")
        lora_dir = req.get("lora_dir")
        try:
            canonical, runtime, _ = self.ensure_loaded(model_req, lora_dir=lora_dir)
        except ValueError as exc:
            return 400, {"error": str(exc)}

        if canonical == "queen_pawn-8":
            game_id = int(req.get("game_id") or 0)
            max_tokens = int(req.get("max_tokens") or 900)
            return runtime.infer_move(
                fen=fen,
                history=history,
                game_id=game_id,
                max_tokens=max_tokens,
            )

        from llm_reasoner import parse_llm_move  # type: ignore[import-not-found]

        try:
            board = chess.Board(fen)
        except ValueError as exc:
            return 400, {"error": f"invalid_fen: {exc}"}

        messages = req.get("messages")
        if not isinstance(messages, list) or not messages:
            messages = _build_qwen_chess_prompt(fen, history=history)

        temperature = float(req.get("temperature", 0.2))
        max_tokens = req.get("max_tokens")
        max_tok_int = int(max_tokens) if max_tokens is not None else None

        started = time.monotonic()
        decoded_text = runtime.generate(
            messages,
            temperature=temperature,
            max_tokens=max_tok_int,
        )
        elapsed_ms = int((time.monotonic() - started) * 1000)

        move = parse_llm_move(decoded_text, board)
        if move is None or move not in board.legal_moves:
            return 422, {
                "error": "qwen3_illegal_or_missing_move",
                "reason": "no_legal_move_parsed",
                "move_source": "qwen3-4b",
                "best_move_uci": None,
                "decoded_text": decoded_text,
            }

        return 200, {
            "best_move_uci": move.uci(),
            "move_source": "qwen3-4b",
            "decoded_text": decoded_text,
            "elapsed_ms": elapsed_ms,
        }

    def chat_completions(self, req: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        messages = req.get("messages")
        if not isinstance(messages, list) or not messages:
            return 400, {"error": "messages must be a non-empty list"}

        lora_dir = req.get("lora_dir")
        _, runtime, _ = self.ensure_loaded("qwen3-4b", lora_dir=lora_dir)

        temperature = float(req.get("temperature", 0.2))
        max_tokens = req.get("max_tokens")
        max_tok_int = int(max_tokens) if max_tokens is not None else None

        content = runtime.generate(
            messages,
            temperature=temperature,
            max_tokens=max_tok_int,
        )
        if not content:
            return 502, {"error": "empty_model_output"}

        now_ts = int(time.time())
        return 200, {
            "id": f"chatcmpl-qwen3-{now_ts}",
            "object": "chat.completion",
            "created": now_ts,
            "model": req.get("model") or "qwen3-4b",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
        }


def _extract_auth_token(headers: Any) -> str:
    queen_tok = headers.get("X-Queen-Token", "")
    if queen_tok:
        return str(queen_tok).strip()
    auth = str(headers.get("Authorization", "")).strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def make_handler(
    manager: LazyModelManager,
    auth_token: str | None = None,
) -> type[BaseHTTPRequestHandler]:
    """Create a ThreadingHTTPServer handler bound to LazyModelManager."""
    expected_token = (auth_token or "").strip()

    class LazyRunnerHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            if not expected_token:
                return True
            provided = _extract_auth_token(self.headers)
            return hmac.compare_digest(
                provided.encode("utf-8"),
                expected_token.encode("utf-8"),
            )

        def _read_json_body(self) -> tuple[dict[str, Any] | None, tuple[int, dict[str, Any]] | None]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return None, (400, {"error": "invalid_content_length"})
            raw_body = self.rfile.read(max(0, length))
            if not raw_body:
                return {}, None
            try:
                parsed = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return None, (400, {"error": f"invalid_json: {exc}"})
            if not isinstance(parsed, dict):
                return None, (400, {"error": "json_body_must_be_object"})
            return parsed, None

        def log_message(self, format: str, *args: Any) -> None:
            sys.stderr.write(f"[lazy_server] {format % args}\n")

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path in ("/health", "/healthz"):
                self._send_json(200, manager.status())
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path not in ("/load", "/unload", "/move", "/v1/chat/completions"):
                self._send_json(404, {"error": "not_found"})
                return

            if not self._authorized():
                self._send_json(401, {"error": "unauthorized"})
                return

            req, err = self._read_json_body()
            if err is not None:
                self._send_json(err[0], err[1])
                return
            assert req is not None

            try:
                if path == "/load":
                    model_name = req.get("model")
                    lora_dir = req.get("lora_dir")
                    canonical, _, load_ms = manager.ensure_loaded(
                        model_name, lora_dir=lora_dir
                    )
                    status_payload = manager.status()
                    status_payload["load_ms"] = load_ms
                    status_payload["loaded_model"] = canonical
                    self._send_json(200, status_payload)
                    return

                if path == "/unload":
                    prev = manager.unload()
                    self._send_json(200, {"ok": True, "unloaded_model": prev})
                    return

                if path == "/move":
                    status, payload = manager.infer_move(req)
                    self._send_json(status, payload)
                    return

                if path == "/v1/chat/completions":
                    status, payload = manager.chat_completions(req)
                    self._send_json(status, payload)
                    return
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(500, {"error": f"server_error: {exc}"})

    return LazyRunnerHandler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unified lazy-load GPU HTTP server for Queen and Qwen3-4B."
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("GPU_RUNNER_HOST", "0.0.0.0"),
        help="Bind address.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("GPU_RUNNER_PORT", "8787")),
        help="Listen port.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.environ.get("CHESS_MODEL_CACHE", "/cache/models")),
        help="Shared directory for downloaded HuggingFace model weights.",
    )
    parser.add_argument(
        "--default-model",
        default=os.environ.get("GPU_RUNNER_DEFAULT_MODEL", "queen_pawn-8"),
        help="Default model for POST /move when 'model' is omitted.",
    )
    parser.add_argument(
        "--lora-dir",
        type=Path,
        default=(
            Path(os.environ["GPU_RUNNER_LORA_DIR"])
            if os.environ.get("GPU_RUNNER_LORA_DIR")
            else None
        ),
        help="Optional default LoRA adapter directory for qwen3-4b.",
    )
    parser.add_argument(
        "--auth-token",
        default=os.environ.get("GPU_RUNNER_TOKEN")
        or os.environ.get("QUEEN_AUTH_TOKEN", ""),
        help="Optional shared secret for X-Queen-Token or Authorization: Bearer.",
    )
    parser.add_argument(
        "--queen-prompt",
        default=os.environ.get("QUEEN_PROMPT", ""),
        help="Optional prompt override passed to ChessFlamingoGenerator.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=int(os.environ.get("GPU_RUNNER_MAX_NEW_TOKENS", "1024")),
        help="Default max_new_tokens for qwen3-4b.",
    )
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="Disable Qwen3 thinking mode.",
    )
    args = parser.parse_args(argv)

    manager = LazyModelManager(
        cache_dir=args.cache_dir,
        default_model=args.default_model,
        default_lora_dir=args.lora_dir,
        queen_prompt=args.queen_prompt.strip() or None,
        max_new_tokens=args.max_new_tokens,
        enable_thinking=not args.no_thinking,
    )
    auth_token = args.auth_token.strip() or None
    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(manager, auth_token=auth_token),
    )
    sys.stderr.write(
        f"[lazy_server] Listening on http://{args.host}:{args.port} "
        f"(default_model={manager.default_model}, cache_dir={manager.cache_dir})\n"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
