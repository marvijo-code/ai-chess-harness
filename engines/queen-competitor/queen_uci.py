#!/usr/bin/env python3
"""Thin, zero-GPU UCI wrapper for the Queen GPU inference server.

Enforces the strict no-fallback-move boundary: on HTTP error, timeout, 422,
random_legal_fallback, or illegal move, emits `info string engine failure: ...`
and `bestmove 0000`.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import sys
from typing import Any, TextIO
import urllib.error
import urllib.request

import chess

ENGINE_NAME = "Queen (PAWN-8)"
ENGINE_AUTHOR = "Princeton NLP (arXiv:2610.03695)"
DEFAULT_SERVER_URL = "http://127.0.0.1:8787"
DEFAULT_TIMEOUT_SEC = 90.0
DEFAULT_MAX_TOKENS = 900


def _ascii_clean(text: str) -> str:
    cleaned = (
        text.replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\r", " ")
        .replace("\n", " ")
    )
    return cleaned.encode("ascii", errors="replace").decode("ascii").strip()


def parse_position_with_history(line: str) -> tuple[chess.Board, list[str]]:
    """Parse a UCI `position` command into (current_board, prior_fen_history).

    `prior_fen_history` contains the chronological FENs before each move,
    excluding the final/current board FEN, as expected by Queen's LC0 encoder.
    """
    tokens = line.split()
    idx = 1
    if idx < len(tokens) and tokens[idx] == "startpos":
        board = chess.Board()
        idx += 1
    elif idx < len(tokens) and tokens[idx] == "fen":
        idx += 1
        fen_tokens: list[str] = []
        while idx < len(tokens) and tokens[idx] != "moves":
            fen_tokens.append(tokens[idx])
            idx += 1
        board = chess.Board(" ".join(fen_tokens)) if fen_tokens else chess.Board()
    else:
        board = chess.Board()

    history_fens: list[str] = []
    if idx < len(tokens) and tokens[idx] == "moves":
        idx += 1
        while idx < len(tokens):
            uci = tokens[idx]
            try:
                move = chess.Move.from_uci(uci)
            except ValueError:
                idx += 1
                continue
            if move in board.legal_moves:
                history_fens.append(board.fen())
                board.push(move)
            idx += 1
    return board, history_fens


def format_thinking_text(payload: dict[str, Any], chosen_san: str) -> str:
    """Format decoded Queen output for ThinkingFile and THINKING_B64."""
    decoded = str(payload.get("decoded_text") or "").strip()
    eval_text = str(payload.get("evaluation_text") or "").strip()
    crit = payload.get("critical_line") or []
    if isinstance(crit, list):
        crit_text = " ".join(str(x).strip() for x in crit if str(x).strip())
    else:
        crit_text = str(crit).strip()

    lines: list[str] = []
    if decoded:
        lines.append(decoded)
    else:
        lines.append(f"BEST_MOVE: {chosen_san}")
    if crit_text and "CRITICAL_LINE:" not in decoded:
        lines.append(f"CRITICAL_LINE: {crit_text}")
    if eval_text and "EVALUATION:" not in decoded:
        lines.append(f"EVALUATION: {eval_text}")
    return "\n".join(lines).strip() + "\n"


def build_comment_summary(payload: dict[str, Any], chosen_san: str) -> str:
    """Build a short single-line ASCII summary for `info string COMMENT`."""
    eval_text = str(payload.get("evaluation_text") or "").strip()
    if not eval_text:
        decoded = str(payload.get("decoded_text") or "").strip()
        for raw_line in decoded.splitlines():
            stripped = raw_line.strip()
            if stripped and not stripped.startswith(("BEST_MOVE:", "CRITICAL_LINE:", "PROMISING_MOVES:")):
                eval_text = stripped
                break
    if not eval_text:
        eval_text = str(payload.get("move_source") or "structured")
    summary = _ascii_clean(eval_text)
    if len(summary) > 140:
        summary = summary[:137] + "..."
    return f"Queen {chosen_san} | {summary}"


def _write_thinking_file(path: Path | None, text: str) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError:
        pass


def request_queen_move(
    *,
    server_url: str,
    fen: str,
    history: list[str],
    game_id: int,
    max_tokens: int,
    timeout_sec: float,
) -> dict[str, Any]:
    """Call POST {server_url}/move and return validated JSON response."""
    endpoint = server_url.rstrip("/") + "/move"
    body = json.dumps(
        {
            "fen": fen,
            "history": history,
            "game_id": int(game_id),
            "max_tokens": int(max_tokens),
        },
        ensure_ascii=True,
    ).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            status = getattr(resp, "status", 200)
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code}: {err_body or exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"connection error: {exc.reason}") from exc
    except TimeoutError as exc:
        raise RuntimeError(f"request timed out after {timeout_sec}s") from exc

    if status != 200:
        raise RuntimeError(f"unexpected HTTP {status}: {raw}")

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid JSON from server: {exc}") from exc

    if not isinstance(data, dict):
        raise RuntimeError("server returned non-object JSON")
    if data.get("move_source") == "random_legal_fallback":
        raise RuntimeError("server returned random_legal_fallback (rejected)")
    return data


def _parse_setoption(line: str) -> tuple[str, str]:
    tokens = line.split()
    name_tokens: list[str] = []
    val_tokens: list[str] = []
    mode = ""
    for tok in tokens[1:]:
        low = tok.lower()
        if low == "name" and not name_tokens and mode == "":
            mode = "name"
            continue
        if low == "value" and mode == "name":
            mode = "value"
            continue
        if mode == "name":
            name_tokens.append(tok)
        elif mode == "value":
            val_tokens.append(tok)
    return " ".join(name_tokens).strip().lower(), " ".join(val_tokens).strip()


def run_uci_loop(
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> None:
    """Run the standard UCI event loop."""
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout

    def emit(msg: str, *, flush: bool = False) -> None:
        out_stream.write(msg + "\n")
        if flush:
            out_stream.flush()

    server_url = os.environ.get("QUEEN_SERVER_URL", DEFAULT_SERVER_URL).strip() or DEFAULT_SERVER_URL
    raw_think = os.environ.get("NEON_THINKING_FILE", "").strip()
    thinking_file: Path | None = Path(raw_think) if raw_think else None
    try:
        timeout_sec = float(os.environ.get("QUEEN_TIMEOUT_SEC", str(DEFAULT_TIMEOUT_SEC)))
    except ValueError:
        timeout_sec = DEFAULT_TIMEOUT_SEC
    try:
        max_tokens = int(os.environ.get("QUEEN_MAX_TOKENS", str(DEFAULT_MAX_TOKENS)))
    except ValueError:
        max_tokens = DEFAULT_MAX_TOKENS

    board = chess.Board()
    history_fens: list[str] = []
    game_id = 1

    for raw_line in in_stream:
        line = raw_line.strip()
        if not line:
            continue
        cmd = line.split()[0].lower()

        if cmd == "uci":
            emit(f"id name {ENGINE_NAME}")
            emit(f"id author {ENGINE_AUTHOR}")
            emit(f"option name ServerUrl type string default {DEFAULT_SERVER_URL}")
            emit("option name ThinkingFile type string default ")
            emit(
                f"option name RequestTimeoutSec type spin default {int(DEFAULT_TIMEOUT_SEC)} "
                "min 5 max 600"
            )
            emit(
                f"option name MaxTokens type spin default {DEFAULT_MAX_TOKENS} "
                "min 64 max 2048"
            )
            emit("uciok", flush=True)

        elif cmd == "isready":
            emit("readyok", flush=True)

        elif cmd == "ucinewgame":
            board = chess.Board()
            history_fens = []
            game_id += 1

        elif cmd == "setoption":
            key, val = _parse_setoption(line)
            if key == "serverurl" and val:
                server_url = val
            elif key == "thinkingfile":
                thinking_file = Path(val) if val else None
            elif key == "requesttimeoutsec":
                try:
                    timeout_sec = max(1.0, float(val))
                except ValueError:
                    pass
            elif key == "maxtokens":
                try:
                    max_tokens = max(64, min(2048, int(val)))
                except ValueError:
                    pass

        elif cmd == "position":
            board, history_fens = parse_position_with_history(line)

        elif cmd == "go":
            if not any(board.legal_moves):
                emit("info string no legal moves in position")
                emit("bestmove 0000", flush=True)
                continue

            try:
                payload = request_queen_move(
                    server_url=server_url,
                    fen=board.fen(),
                    history=history_fens,
                    game_id=game_id,
                    max_tokens=max_tokens,
                    timeout_sec=timeout_sec,
                )
                uci_move = str(payload.get("best_move_uci") or "").strip().lower()
                move = chess.Move.from_uci(uci_move)
                if move not in board.legal_moves:
                    raise RuntimeError(f"illegal move from server: {uci_move!r}")
            except Exception as exc:
                err_msg = f"engine failure: {_ascii_clean(str(exc))}"
                _write_thinking_file(thinking_file, f"ERROR: {err_msg}\n")
                emit(f"info string {err_msg}")
                emit("bestmove 0000", flush=True)
                continue

            chosen_san = board.san(move)
            thinking_text = format_thinking_text(payload, chosen_san)
            _write_thinking_file(thinking_file, thinking_text)

            b64_trace = base64.b64encode(thinking_text.encode("utf-8")).decode("ascii")
            elapsed_ms = int(payload.get("elapsed_ms") or 0)
            gen_tokens = int(payload.get("generated_tokens") or 0)
            if elapsed_ms > 0 or gen_tokens > 0:
                emit(f"info nodes {gen_tokens} time {elapsed_ms}")
            emit(f"info string THINKING_B64 {b64_trace}")
            emit(f"info string COMMENT {_ascii_clean(build_comment_summary(payload, chosen_san))}")
            emit(f"bestmove {uci_move}", flush=True)

        elif cmd == "stop":
            pass

        elif cmd == "quit":
            break


def main() -> int:
    run_uci_loop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
