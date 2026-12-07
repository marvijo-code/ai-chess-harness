#!/usr/bin/env python3
"""Persistent GPU HTTP inference server for Queen (princeton-nlp/queen_pawn-8).

Designed for Linux CUDA 13 GPU hosts (Google Colab Pro+ L4/A100 or GCP Spot L4).
Pure parsing/validation/response helpers are importable without torch/vLLM/GPU.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import sys
import threading
import time
from typing import Any
import uuid

import chess

DEFAULT_MODEL_DIR = "princeton-nlp/queen_pawn-8"
DEFAULT_PROMPT = "Analyze the position carefully and find the best move for player."
SECTION_NAMES = (
    "ANALYSIS",
    "BEST_MOVE",
    "CRITICAL_LINE",
    "PROMISING_MOVES",
    "EVALUATION",
)
_SECTION_RE = re.compile(
    r"(?m)^\s*(ANALYSIS|BEST_MOVE|CRITICAL_LINE|PROMISING_MOVES|EVALUATION)\s*:\s*"
)
_FAST_STOP_STRINGS = ["\nPROMISING_MOVES:", "PROMISING_MOVES:"]


def _strip_incomplete_pov_tail(raw_text: str) -> str:
    """Hold back any trailing unclosed '<...' POV token before Translator decoding."""
    last_lt = raw_text.rfind("<")
    last_gt = raw_text.rfind(">")
    if last_lt > last_gt:
        return raw_text[:last_lt]
    return raw_text


def _extract_chosen_move(
    choose_move_fn: Any,
    board_fen: str,
    raw_text: str,
    game_id: int,
) -> tuple[str | None, str, Any]:
    """Normalize eval_policy.choose_move return values."""
    chosen = choose_move_fn(board_fen, raw_text, int(game_id), "structured")
    best_move_uci: str | None = None
    move_source = "unknown"
    critical_line: Any = None
    if isinstance(chosen, tuple):
        if len(chosen) >= 1:
            best_move_uci = chosen[0]
        if len(chosen) >= 2:
            move_source = str(chosen[1])
        if len(chosen) >= 3:
            critical_line = chosen[2]
    elif isinstance(chosen, dict):
        best_move_uci = chosen.get("best_move_uci") or chosen.get("move")
        move_source = str(chosen.get("move_source") or "structured")
        critical_line = chosen.get("critical_line")
    return best_move_uci, move_source, critical_line


def _extract_generate_result(result: Any) -> tuple[str, int]:
    """Normalize ChessFlamingoGenerator.generate return values."""
    raw_text = ""
    generated_tokens = 0
    if isinstance(result, list) and result:
        item = result[0]
        if isinstance(item, dict):
            raw_text = str(item.get("text") or item.get("raw_text") or "")
            generated_tokens = int(item.get("generated_tokens") or 0)
        else:
            raw_text = str(getattr(item, "text", item))
            generated_tokens = int(getattr(item, "generated_tokens", 0) or 0)
    elif isinstance(result, dict):
        raw_text = str(result.get("text") or result.get("raw_text") or "")
        generated_tokens = int(result.get("generated_tokens") or 0)
    else:
        raw_text = str(result)
    return raw_text, generated_tokens


def configure_vllm_env() -> None:
    """Set mandatory vLLM v1 environment flags before importing Queen/vLLM."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_DISABLE_REQUEST_ID_RANDOMIZATION"] = "1"


def _normalize_critical_line(raw_line: Any) -> list[str]:
    if raw_line is None:
        return []
    if isinstance(raw_line, list):
        return [str(tok).strip() for tok in raw_line if str(tok).strip()]
    if isinstance(raw_line, dict):
        for key in ("moves", "uci", "san", "line"):
            val = raw_line.get(key)
            if isinstance(val, list):
                return [str(tok).strip() for tok in val if str(tok).strip()]
            if isinstance(val, str) and val.strip():
                return [tok.strip() for tok in val.replace(",", " ").split() if tok.strip()]
        return []
    text = str(raw_line).strip()
    if not text:
        return []
    return [tok.strip() for tok in text.replace(",", " ").split() if tok.strip()]


def parse_queen_sections(decoded_text: str) -> dict[str, Any]:
    """Extract ANALYSIS, BEST_MOVE, CRITICAL_LINE, PROMISING_MOVES, and EVALUATION."""
    sections: dict[str, str] = {name: "" for name in SECTION_NAMES}
    if not decoded_text:
        return {
            "analysis": "",
            "best_move": "",
            "critical_line": [],
            "promising_moves": "",
            "evaluation_text": "",
        }

    matches = list(_SECTION_RE.finditer(decoded_text))
    for idx, match in enumerate(matches):
        name = match.group(1)
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(decoded_text)
        sections[name] = decoded_text[start:end].strip()

    return {
        "analysis": sections["ANALYSIS"],
        "best_move": sections["BEST_MOVE"],
        "critical_line": _normalize_critical_line(sections["CRITICAL_LINE"]),
        "promising_moves": sections["PROMISING_MOVES"],
        "evaluation_text": sections["EVALUATION"],
    }


def validate_queen_move(
    fen: str,
    best_move_uci: str | None,
    move_source: str,
) -> tuple[bool, str]:
    """Strictly enforce the no-fallback-move boundary on Queen outputs."""
    if str(move_source or "").strip() == "random_legal_fallback":
        return False, "queen_random_legal_fallback_rejected"
    if not best_move_uci or not isinstance(best_move_uci, str):
        return False, "missing_best_move_uci"

    uci_clean = best_move_uci.strip().lower()
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        return False, f"invalid_fen: {exc}"

    try:
        move = chess.Move.from_uci(uci_clean)
    except ValueError as exc:
        return False, f"invalid_uci: {exc}"

    if move not in board.legal_moves:
        return False, f"illegal_move: {uci_clean}"

    return True, "ok"


def build_move_response(
    fen: str,
    best_move_uci: str | None,
    move_source: str,
    decoded_text: str,
    *,
    critical_line: list[str] | dict[str, Any] | str | None = None,
    evaluation_text: str | None = None,
    generated_tokens: int = 0,
    elapsed_ms: int = 0,
) -> tuple[int, dict[str, Any]]:
    """Build the HTTP status code and JSON payload for POST /move."""
    parsed = parse_queen_sections(decoded_text)
    eval_out = evaluation_text if evaluation_text is not None else parsed["evaluation_text"]
    crit_out = (
        _normalize_critical_line(critical_line)
        if critical_line is not None
        else parsed["critical_line"]
    )

    ok, reason = validate_queen_move(fen, best_move_uci, move_source)
    if not ok:
        return 422, {
            "error": "queen_fallback_or_illegal",
            "reason": reason,
            "move_source": str(move_source or ""),
            "best_move_uci": best_move_uci,
            "decoded_text": decoded_text,
        }

    return 200, {
        "best_move_uci": best_move_uci.strip().lower(),
        "move_source": str(move_source or "structured"),
        "decoded_text": decoded_text,
        "evaluation_text": eval_out,
        "critical_line": crit_out,
        "generated_tokens": int(generated_tokens),
        "elapsed_ms": int(elapsed_ms),
    }


class QueenModelRuntime:
    """Lazy-free persistent GPU runtime wrapping ChessFlamingoGenerator."""

    def __init__(self, model_dir: str, prompt: str = DEFAULT_PROMPT) -> None:
        configure_vllm_env()
        import torch  # type: ignore[import-not-found]

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; Queen requires a Linux CUDA GPU.")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "Native bfloat16 is unsupported on this GPU; use L4, A100, or H100."
            )

        self.model_dir = model_dir
        self.prompt = prompt
        self.device = torch.cuda.get_device_name(0)
        self.dtype = "bfloat16"
        self._lock = threading.Lock()

        from eval_policy import choose_move  # type: ignore[import-not-found]
        from flamingo_generate import ChessFlamingoGenerator  # type: ignore[import-not-found]
        from translator import Translator  # type: ignore[import-not-found]

        self._choose_move = choose_move
        self._translator_cls = Translator
        self._generator = ChessFlamingoGenerator(
            model_dir,
            max_num_seqs=1,
            gpu_memory_utilization=0.72,
            enforce_eager=True,
            use_v1_vllm=True,
        )

    def _add_vllm_request(
        self,
        engine: Any,
        req_id: str,
        prompt_ids: list[int],
        sampling_params: Any,
    ) -> None:
        try:
            from vllm.inputs import TokensPrompt  # type: ignore[import-not-found]
        except ImportError:
            from vllm import TokensPrompt  # type: ignore[import-not-found]

        prompt_obj = TokensPrompt(prompt_token_ids=prompt_ids)
        try:
            engine.add_request(req_id, prompt_obj, sampling_params)
        except TypeError:
            try:
                engine.add_request(
                    request_id=req_id, prompt=prompt_obj, params=sampling_params
                )
            except TypeError:
                engine.add_request(req_id, prompt=prompt_obj, params=sampling_params)

    def _build_sampling_params(
        self,
        max_tokens: int,
        fast_stop: bool,
    ) -> Any:
        from vllm import SamplingParams  # type: ignore[import-not-found]

        kwargs: dict[str, Any] = {
            "temperature": 0.6,
            "top_k": 20,
            "top_p": 0.95,
            "max_tokens": max_tokens,
            "stop_token_ids": [self._generator.im_end],
        }
        if fast_stop:
            kwargs["stop"] = list(_FAST_STOP_STRINGS)
        return SamplingParams(**kwargs)

    def _stream_vllm_tokens(
        self,
        *,
        fen: str,
        history: list[str],
        turn: chess.Color,
        max_tokens: int,
        fast_stop: bool,
    ) -> Iterator[tuple[str, str, int]]:
        """Yield ('delta', text, tokens) chunks, then ('final', raw_text, tokens)."""
        gen = self._generator
        translator = self._translator_cls(turn)
        engine = getattr(getattr(gen, "llm", None), "llm_engine", None)
        if engine is None:
            result = gen.generate(
                fens=[fen],
                histories=[history],
                prompts=[self.prompt],
                max_tokens=max_tokens,
            )
            raw_text, generated_tokens = _extract_generate_result(result)
            decoded_text = translator.decode_absolute(raw_text)
            if decoded_text:
                yield ("delta", decoded_text, generated_tokens)
            yield ("final", raw_text, generated_tokens)
            return

        req_id = f"queen-stream-{uuid.uuid4().hex}"
        enc = gen._encode([fen], [history])
        gen.fl.set_encoder_states(req_id, enc[0])
        completed = False
        try:
            try:
                prompt_ids = gen._prompt_ids(self.prompt)
                sp = self._build_sampling_params(max_tokens=max_tokens, fast_stop=fast_stop)
                self._add_vllm_request(engine, req_id, prompt_ids, sp)
            except (AttributeError, TypeError):
                gen.fl.drop_encoder_states([req_id])
                result = gen.generate(
                    fens=[fen],
                    histories=[history],
                    prompts=[self.prompt],
                    max_tokens=max_tokens,
                )
                raw_text, generated_tokens = _extract_generate_result(result)
                decoded_text = translator.decode_absolute(raw_text)
                if decoded_text:
                    yield ("delta", decoded_text, generated_tokens)
                completed = True
                yield ("final", raw_text, generated_tokens)
                return

            last_sent_decoded = ""
            last_emit_tokens = 0
            last_emit_time = time.monotonic()
            final_ids: list[int] = []
            im_end = getattr(gen, "im_end", None)

            while engine.has_unfinished_requests():
                step_outs = engine.step()
                if not step_outs:
                    continue
                out = None
                for candidate in step_outs:
                    if getattr(candidate, "request_id", req_id) == req_id:
                        out = candidate
                        break
                if out is None or not getattr(out, "outputs", None):
                    continue
                ids = list(out.outputs[0].token_ids)
                while ids and im_end is not None and ids[-1] == im_end:
                    ids.pop()
                final_ids = ids
                now = time.monotonic()
                if ids and (len(ids) - last_emit_tokens >= 8 or now - last_emit_time >= 0.35):
                    raw_so_far = gen.tok.decode(ids, skip_special_tokens=False)
                    safe_raw = _strip_incomplete_pov_tail(raw_so_far)
                    decoded_so_far = translator.decode_absolute(safe_raw)
                    if (
                        len(decoded_so_far) > len(last_sent_decoded)
                        and decoded_so_far.startswith(last_sent_decoded)
                    ):
                        delta = decoded_so_far[len(last_sent_decoded) :]
                        last_sent_decoded = decoded_so_far
                        last_emit_tokens = len(ids)
                        last_emit_time = now
                        yield ("delta", delta, len(ids))

            raw_text = (
                gen.tok.decode(final_ids, skip_special_tokens=False) if final_ids else ""
            )
            decoded_final = translator.decode_absolute(raw_text)
            if (
                len(decoded_final) > len(last_sent_decoded)
                and decoded_final.startswith(last_sent_decoded)
            ):
                rem = decoded_final[len(last_sent_decoded) :]
                if rem:
                    yield ("delta", rem, len(final_ids))
            completed = True
            yield ("final", raw_text, len(final_ids))
        finally:
            try:
                gen.fl.drop_encoder_states([req_id])
            except Exception:
                pass
            if not completed:
                try:
                    engine.abort_request(req_id)
                except Exception:
                    try:
                        engine.abort_request([req_id])
                    except Exception:
                        pass

    def infer_move(
        self,
        *,
        fen: str,
        history: list[str],
        game_id: int,
        max_tokens: int,
        fast_stop: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        board = chess.Board(fen)
        started = time.monotonic()
        raw_text = ""
        generated_tokens = 0
        with self._lock:
            if fast_stop:
                for kind, text_val, tok_count in self._stream_vllm_tokens(
                    fen=fen,
                    history=history,
                    turn=board.turn,
                    max_tokens=max_tokens,
                    fast_stop=True,
                ):
                    if kind == "final":
                        raw_text = text_val
                        generated_tokens = tok_count
            else:
                result = self._generator.generate(
                    fens=[fen],
                    histories=[history],
                    prompts=[self.prompt],
                    max_tokens=max_tokens,
                )
                raw_text, generated_tokens = _extract_generate_result(result)

        decoded_text = self._translator_cls(board.turn).decode_absolute(raw_text)
        best_move_uci, move_source, critical_line = _extract_chosen_move(
            self._choose_move, board.fen(), raw_text, int(game_id)
        )

        elapsed_ms = int((time.monotonic() - started) * 1000)
        return build_move_response(
            fen=fen,
            best_move_uci=best_move_uci,
            move_source=move_source,
            decoded_text=decoded_text,
            critical_line=critical_line,
            generated_tokens=generated_tokens,
            elapsed_ms=elapsed_ms,
        )

    def infer_move_stream(
        self,
        *,
        fen: str,
        history: list[str],
        game_id: int,
        max_tokens: int,
        fast_stop: bool = True,
    ) -> Iterator[dict[str, Any]]:
        board = chess.Board(fen)
        started = time.monotonic()
        raw_text = ""
        generated_tokens = 0
        with self._lock:
            for kind, text_val, tok_count in self._stream_vllm_tokens(
                fen=fen,
                history=history,
                turn=board.turn,
                max_tokens=max_tokens,
                fast_stop=fast_stop,
            ):
                if kind == "delta":
                    yield {"type": "delta", "text": text_val, "tokens": tok_count}
                elif kind == "final":
                    raw_text = text_val
                    generated_tokens = tok_count

        decoded_text = self._translator_cls(board.turn).decode_absolute(raw_text)
        best_move_uci, move_source, critical_line = _extract_chosen_move(
            self._choose_move, board.fen(), raw_text, int(game_id)
        )
        elapsed_ms = int((time.monotonic() - started) * 1000)
        status, payload = build_move_response(
            fen=fen,
            best_move_uci=best_move_uci,
            move_source=move_source,
            decoded_text=decoded_text,
            critical_line=critical_line,
            generated_tokens=generated_tokens,
            elapsed_ms=elapsed_ms,
        )
        yield {"type": "done", "status": status, "payload": payload}


def make_handler(
    runtime: Any,
    auth_token: str | None = None,
) -> type[BaseHTTPRequestHandler]:
    """Create a ThreadingHTTPServer handler bound to the given Queen runtime."""
    expected_token = (auth_token or "").strip()

    class QueenHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            sys.stderr.write(f"[queen_server] {format % args}\n")

        def do_GET(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0] in ("/healthz", "/health"):
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "model": getattr(runtime, "model_dir", DEFAULT_MODEL_DIR),
                        "device": getattr(runtime, "device", "unknown"),
                        "dtype": getattr(runtime, "dtype", "bfloat16"),
                    },
                )
                return
            self._send_json(404, {"error": "not_found"})

        def _parse_move_request(self) -> dict[str, Any] | None:
            if expected_token:
                provided = self.headers.get("X-Queen-Token", "")
                if not hmac.compare_digest(
                    provided.encode("utf-8"), expected_token.encode("utf-8")
                ):
                    self._send_json(401, {"error": "unauthorized"})
                    return None

            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "invalid_content_length"})
                return None

            raw_body = self.rfile.read(max(0, length))
            try:
                req = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": f"invalid_json: {exc}"})
                return None

            if not isinstance(req, dict) or not isinstance(req.get("fen"), str):
                self._send_json(400, {"error": "missing_fen"})
                return None

            history = req.get("history") or []
            if not isinstance(history, list) or not all(isinstance(x, str) for x in history):
                self._send_json(400, {"error": "invalid_history"})
                return None
            return req

        def do_POST(self) -> None:  # noqa: N802
            route = self.path.split("?", 1)[0]
            if route not in ("/move", "/move-stream"):
                self._send_json(404, {"error": "not_found"})
                return

            req = self._parse_move_request()
            if req is None:
                return

            fen = req["fen"]
            history = req.get("history") or []
            game_id = int(req.get("game_id") or 0)
            max_tokens = int(req.get("max_tokens") or 900)

            if route == "/move":
                fast_stop = bool(req.get("fast_stop", False))
                try:
                    status, payload = runtime.infer_move(
                        fen=fen,
                        history=history,
                        game_id=game_id,
                        max_tokens=max_tokens,
                        fast_stop=fast_stop,
                    )
                except TypeError:
                    try:
                        status, payload = runtime.infer_move(
                            fen=fen,
                            history=history,
                            game_id=game_id,
                            max_tokens=max_tokens,
                        )
                    except Exception as exc:
                        self._send_json(500, {"error": f"inference_error: {exc}"})
                        return
                except Exception as exc:
                    self._send_json(500, {"error": f"inference_error: {exc}"})
                    return

                self._send_json(status, payload)
                return

            fast_stop = bool(req.get("fast_stop", True))
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for event in runtime.infer_move_stream(
                    fen=fen,
                    history=history,
                    game_id=game_id,
                    max_tokens=max_tokens,
                    fast_stop=fast_stop,
                ):
                    line = (json.dumps(event, ensure_ascii=True) + "\n").encode("utf-8")
                    self.wfile.write(line)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as exc:
                err_event = {
                    "type": "done",
                    "status": 500,
                    "payload": {"error": f"inference_error: {exc}"},
                }
                try:
                    line = (json.dumps(err_event, ensure_ascii=True) + "\n").encode("utf-8")
                    self.wfile.write(line)
                    self.wfile.flush()
                except OSError:
                    pass

    return QueenHandler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Persistent GPU HTTP server for Queen.")
    parser.add_argument(
        "--model-dir",
        default=os.environ.get("QUEEN_MODEL_DIR", DEFAULT_MODEL_DIR),
        help="HuggingFace model ID or local model directory.",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("QUEEN_HOST", "0.0.0.0"),
        help="Bind address.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("QUEEN_PORT", "8787")),
        help="Listen port.",
    )
    parser.add_argument(
        "--prompt",
        default=os.environ.get("QUEEN_PROMPT", DEFAULT_PROMPT),
        help="Prompt string passed to ChessFlamingoGenerator.",
    )
    parser.add_argument(
        "--auth-token",
        default=os.environ.get("QUEEN_AUTH_TOKEN", ""),
        help="Optional shared secret required in X-Queen-Token for POST /move.",
    )
    args = parser.parse_args(argv)

    configure_vllm_env()
    runtime = QueenModelRuntime(model_dir=args.model_dir, prompt=args.prompt)
    auth_token = args.auth_token.strip() or None
    server = ThreadingHTTPServer(
        (args.host, args.port), make_handler(runtime, auth_token=auth_token)
    )
    sys.stderr.write(
        f"[queen_server] Listening on http://{args.host}:{args.port} "
        f"(model={args.model_dir}, device={runtime.device}, dtype={runtime.dtype})\n"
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
