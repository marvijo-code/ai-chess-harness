"""ai_natural_neon UCI wrapper: pure Reasoning LLM chess player.

Pure reasoning LLM UCI wrapper. Bridges standard UCI input/output
directly to `llm_reasoner.ReasoningLLMPlayer`, hot-reloading COACHING_PLAYBOOK.md
on every move, writing natural-language reasoning to ThinkingFile, emitting
`info string THINKING_B64 ...` and `info string COMMENT ...`, and failing loudly
with `bestmove 0000` (no fallback move) on ReasoningLLMError.
"""

from __future__ import annotations

import base64
import os
import sys
import uuid
from pathlib import Path
from typing import TextIO

import chess

ENGINE_DIR = Path(__file__).resolve().parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import llm_reasoner  # noqa: E402

ENGINE_NAME = "ai_natural_neon (Reasoning LLM)"
ENGINE_AUTHOR = "marvijo"
VALID_BACKENDS = tuple(llm_reasoner.DEFAULT_MODELS.keys())
VALID_EFFORTS = ("none", "low", "medium", "high")


def _ascii_clean(text: str) -> str:
    cleaned = (
        (text or "")
        .replace("\u2014", " - ")
        .replace("\u2013", "-")
        .replace("\r", " ")
        .replace("\n", " ")
    )
    return cleaned.encode("ascii", errors="replace").decode("ascii").strip()


def _parse_position_cmd(line: str) -> tuple[chess.Board, list[str]]:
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

    history_san: list[str] = []
    if idx < len(tokens) and tokens[idx] == "moves":
        idx += 1
        while idx < len(tokens):
            uci = tokens[idx]
            try:
                mv = chess.Move.from_uci(uci)
                if mv in board.legal_moves:
                    history_san.append(board.san(mv))
                    board.push(mv)
            except ValueError:
                pass
            idx += 1
    return board, history_san


def _compute_time_budget_s(line: str, board_turn: chess.Color, default_s: float = 45.0) -> float:
    tokens = line.split()
    go_args: dict[str, int] = {}
    i = 1
    while i < len(tokens):
        key = tokens[i]
        if (
            key in ("movetime", "wtime", "btime", "winc", "binc", "movestogo")
            and i + 1 < len(tokens)
        ):
            try:
                go_args[key] = int(tokens[i + 1])
            except ValueError:
                pass
            i += 2
        else:
            i += 1

    if "movetime" in go_args:
        return max(5.0, min(180.0, go_args["movetime"] / 1000.0))

    own_time_ms = go_args.get("wtime") if board_turn == chess.WHITE else go_args.get("btime")
    own_inc_ms = go_args.get("winc", 0) if board_turn == chess.WHITE else go_args.get("binc", 0)
    if own_time_ms is not None:
        movestogo = max(1, go_args.get("movestogo", 25))
        budget_ms = (own_time_ms / movestogo) + (own_inc_ms * 0.6)
        max_safe_ms = max(1000.0, own_time_ms * 0.5)
        return max(5.0, min(120.0, min(budget_ms, max_safe_ms) / 1000.0))

    return default_s


def _write_thinking_file(path: Path | None, text: str) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError:
        pass


def _parse_setoption(line: str) -> tuple[str, str] | None:
    tokens = line.split()
    try:
        name_idx = tokens.index("name")
    except ValueError:
        return None
    if "value" in tokens[name_idx + 1 :]:
        val_idx = tokens.index("value", name_idx + 1)
        opt_name = " ".join(tokens[name_idx + 1 : val_idx]).strip().lower()
        opt_val = " ".join(tokens[val_idx + 1 :]).strip()
    else:
        opt_name = " ".join(tokens[name_idx + 1 :]).strip().lower()
        opt_val = ""
    return opt_name, opt_val


def run_uci_loop(
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout

    def emit(msg: str, *, flush: bool = False) -> None:
        out_stream.write(msg + "\n")
        if flush:
            out_stream.flush()

    env_backend = os.environ.get("AI_NATURAL_NEON_BACKEND", llm_reasoner.DEFAULT_BACKEND).strip().lower()
    backend = env_backend if env_backend in VALID_BACKENDS else llm_reasoner.DEFAULT_BACKEND

    env_model = os.environ.get("AI_NATURAL_NEON_MODEL", "").strip()
    model = env_model or llm_reasoner.DEFAULT_MODELS[backend]

    env_effort = os.environ.get("AI_NATURAL_NEON_EFFORT", "low").strip().lower()
    effort = env_effort if env_effort in VALID_EFFORTS else "low"

    env_playbook = os.environ.get("AI_NATURAL_NEON_PLAYBOOK", "").strip()
    playbook_path = Path(env_playbook) if env_playbook else llm_reasoner.DEFAULT_PLAYBOOK_PATH

    env_memory = os.environ.get("AI_NATURAL_NEON_MEMORY_PATH", "").strip()
    memory_path: Path | None = Path(env_memory) if env_memory else llm_reasoner.DEFAULT_MEMORY_PATH

    env_thinking = os.environ.get("AI_NATURAL_NEON_THINKING_FILE", "").strip()
    thinking_file: Path | None = Path(env_thinking) if env_thinking else None

    env_games = os.environ.get("AI_NATURAL_NEON_GAMES_JSONL", "").strip()
    games_jsonl: Path | None = Path(env_games) if env_games else llm_reasoner.DEFAULT_DATASET_PATH

    game_id = f"uci-{uuid.uuid4().hex[:8]}"
    board = chess.Board()
    history_san: list[str] = []

    while True:
        raw_line = in_stream.readline()
        if not raw_line:
            break
        line = raw_line.strip()
        if not line:
            continue

        cmd = line.split()[0].lower()

        if cmd == "uci":
            emit(f"id name {ENGINE_NAME}")
            emit(f"id author {ENGINE_AUTHOR}")
            emit(
                f"option name Backend type combo default {backend} "
                + " ".join(f"var {b}" for b in VALID_BACKENDS)
            )
            emit(f"option name Model type string default {model}")
            emit(
                f"option name Effort type combo default {effort} "
                + " ".join(f"var {e}" for e in VALID_EFFORTS)
            )
            emit(f"option name PlaybookPath type string default {playbook_path}")
            emit(f"option name MemoryPath type string default {memory_path or ''}")
            emit(f"option name ThinkingFile type string default {thinking_file or ''}")
            emit(f"option name GamesJsonl type string default {games_jsonl or ''}")
            emit("uciok", flush=True)

        elif cmd == "isready":
            emit("readyok", flush=True)

        elif cmd == "ucinewgame":
            game_id = f"uci-{uuid.uuid4().hex[:8]}"
            board = chess.Board()
            history_san = []

        elif cmd == "setoption":
            parsed_opt = _parse_setoption(line)
            if parsed_opt is None:
                continue
            opt_name, opt_val = parsed_opt
            if opt_name == "backend":
                low = opt_val.lower()
                if low in VALID_BACKENDS:
                    backend = low
                    if not env_model and model in llm_reasoner.DEFAULT_MODELS.values():
                        model = llm_reasoner.DEFAULT_MODELS[backend]
            elif opt_name == "model":
                if opt_val:
                    model = opt_val
            elif opt_name == "effort":
                low = opt_val.lower()
                if low in VALID_EFFORTS:
                    effort = low
            elif opt_name == "playbookpath":
                if opt_val:
                    playbook_path = Path(opt_val)
            elif opt_name == "memorypath":
                memory_path = Path(opt_val) if opt_val else None
            elif opt_name == "thinkingfile":
                thinking_file = Path(opt_val) if opt_val else None
            elif opt_name == "gamesjsonl":
                games_jsonl = Path(opt_val) if opt_val else None

        elif cmd == "position":
            board, history_san = _parse_position_cmd(line)

        elif cmd == "go":
            if board.is_game_over() or not any(board.legal_moves):
                err_msg = "ERROR: no legal moves in position"
                _write_thinking_file(thinking_file, err_msg + "\n")
                emit(f"info string {err_msg}")
                emit("bestmove 0000", flush=True)
                continue

            time_budget_s = _compute_time_budget_s(line, board.turn)
            player = llm_reasoner.ReasoningLLMPlayer(
                backend=backend,
                model=model,
                playbook_path=playbook_path,
                memory_path=memory_path,
                dataset_path=games_jsonl,
                timeout_seconds=time_budget_s,
                effort=effort,
                game_id=game_id,
            )

            try:
                decision = player.choose_move(
                    board,
                    game_id=game_id,
                    history_san=history_san,
                    last_move_san=history_san[-1] if history_san else None,
                    record_dataset=games_jsonl is not None,
                )
            except llm_reasoner.ReasoningLLMError as exc:
                err_msg = f"ERROR: {exc}"
                _write_thinking_file(thinking_file, err_msg + "\n")
                emit(f"info string {_ascii_clean(err_msg)}")
                emit("bestmove 0000", flush=True)
                continue
            except Exception as exc:
                err_msg = f"ERROR: unexpected reasoning failure: {exc}"
                _write_thinking_file(thinking_file, err_msg + "\n")
                emit(f"info string {_ascii_clean(err_msg)}")
                emit("bestmove 0000", flush=True)
                continue

            _write_thinking_file(thinking_file, decision.reasoning)
            emit(
                f"info depth 1 nodes 1 time {decision.elapsed_ms} nps 1 pv {decision.uci}"
            )
            b64_trace = base64.b64encode(decision.reasoning.encode("utf-8")).decode("ascii")
            emit(f"info string THINKING_B64 {b64_trace}")
            emit(f"info string COMMENT {_ascii_clean(decision.comment)}")
            emit(f"bestmove {decision.uci}", flush=True)

        elif cmd == "stop":
            pass

        elif cmd == "quit":
            break

    return 0


if __name__ == "__main__":
    raise SystemExit(run_uci_loop())
