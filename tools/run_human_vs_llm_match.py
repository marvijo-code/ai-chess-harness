#!/usr/bin/env python3
"""Live interactive Human-vs-LLM Tournament Runner via aichess_relay ingest API.

Pairs Marvin (Human) playing on marvijo.com/ai-chess?play=<seat_token> against
ai_natural_neon (Reasoning LLM), streaming plain-English LLM reasoning per move,
hot-reloading COACHING_PLAYBOOK.md on every LLM turn, and never leaking
seat_token into state.json or logs.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.request

import chess
import chess.pgn

TOOLS_DIR = Path(__file__).resolve().parent
ROOT_DIR = TOOLS_DIR.parent
ENGINE_DIR = ROOT_DIR / "engines" / "ai-natural-neon"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from llm_reasoner import (  # noqa: E402
    DEFAULT_BACKEND,
    DEFAULT_MODELS,
    DEFAULT_PLAYBOOK_PATH,
    MoveDecision,
    ReasoningLLMError,
    ReasoningLLMPlayer,
    sanitize_no_dashes,
)

HUMAN_NAME = "Marvin (Human)"
LLM_NAME = "ai_natural_neon (Reasoning LLM)"
QUEEN_MODEL_NAME = "princeton-nlp/queen_pawn-8"
QUEEN_OPPONENT_NAME = "Queen (pawn-8)"
DEFAULT_QUEEN_URL = "http://127.0.0.1:8787"
DEFAULT_OUT_DIR = ROOT_DIR / "out" / "ai-natural-neon-orch" / "human-coaching"
DEFAULT_PUBLIC_URL = "https://marvijo.com/ai-chess"


def iso_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_time_control(spec: str) -> tuple[int, int]:
    """Parse 'BASE+INC' in seconds (e.g. '900+10') into (base_ms, inc_ms)."""
    raw = (spec or "900+10").strip()
    if "+" in raw:
        base_s_str, inc_s_str = raw.split("+", 1)
    else:
        base_s_str, inc_s_str = raw, "0"
    base_s = max(1, int(float(base_s_str)))
    inc_s = max(0, int(float(inc_s_str)))
    return base_s * 1000, inc_s * 1000


def load_ingest_token(token_file: Path | None) -> str:
    """Read relay ingest token from --token-file or AICHESS_INGEST_TOKEN without printing it."""
    if token_file is not None:
        token = Path(token_file).read_text(encoding="utf-8").strip()
        if not token:
            raise ValueError(f"Ingest token file is empty: {token_file}")
        return token
    env_val = os.environ.get("AICHESS_INGEST_TOKEN", "").strip()
    if env_val:
        return env_val
    raise ValueError("Missing ingest token: pass --token-file or set AICHESS_INGEST_TOKEN")


def load_optional_queen_token(token_file: Path | None) -> str | None:
    """Read optional Queen auth token from --queen-token-file or QUEEN_AUTH_TOKEN."""
    if token_file is not None:
        token = Path(token_file).read_text(encoding="utf-8").strip()
        if not token:
            raise ValueError(f"Queen token file is empty: {token_file}")
        return token
    env_val = os.environ.get("QUEEN_AUTH_TOKEN", "").strip()
    return env_val or None


class QueenTimeoutError(ReasoningLLMError):
    """Raised when a Queen HTTP move request exceeds its wall-clock deadline."""


def _set_response_socket_timeout(resp: Any, timeout_s: float) -> None:
    """Best-effort update of the underlying HTTPResponse socket timeout."""
    bounded = max(0.05, float(timeout_s))
    fp = getattr(resp, "fp", None)
    for obj in (getattr(fp, "raw", None), fp, getattr(resp, "raw", None), resp):
        sock = getattr(obj, "_sock", None)
        if sock is not None and hasattr(sock, "settimeout"):
            try:
                sock.settimeout(bounded)
                return
            except OSError:
                pass


class QueenHTTPPlayer:
    """HTTP player calling queen_server.py POST /move with strict no-fallback validation."""

    supports_fen_history = True

    def __init__(
        self,
        *,
        queen_url: str,
        queen_token: str | None = None,
        timeout_seconds: float = 45.0,
        max_tokens: int = 900,
        fast_stop: bool = True,
        fast_stop_after: str | None = None,
        dataset_path: Path | str | None = None,
    ) -> None:
        self.queen_url = queen_url.rstrip("/")
        self._token = (queen_token or "").strip() or None
        self.timeout_seconds = float(timeout_seconds)
        self.max_tokens = max(1, int(max_tokens))
        self.fast_stop = bool(fast_stop)
        self.fast_stop_after = (str(fast_stop_after).strip() or None) if fast_stop_after is not None else None
        self.dataset_path = Path(dataset_path) if dataset_path is not None else None
        self.backend = "queen"
        self.model = QUEEN_MODEL_NAME
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _append_dataset(self, record: dict[str, Any]) -> None:
        if self.dataset_path is None:
            return
        self.dataset_path.parent.mkdir(parents=True, exist_ok=True)
        with self.dataset_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _request_move_blocking(
        self,
        raw: bytes,
        headers: dict[str, str],
        *,
        deadline: float | None = None,
    ) -> dict[str, Any]:
        eff_deadline = (
            float(deadline)
            if deadline is not None
            else (time.monotonic() + max(0.05, self.timeout_seconds))
        )
        rem = eff_deadline - time.monotonic()
        if rem <= 0:
            raise QueenTimeoutError("Queen move deadline exceeded before request")
        req = urllib.request.Request(
            f"{self.queen_url}/move", data=raw, method="POST", headers=headers
        )
        try:
            with self._opener.open(req, timeout=max(0.05, rem)) as resp:
                rem = eff_deadline - time.monotonic()
                if rem <= 0:
                    raise QueenTimeoutError("Queen move deadline exceeded")
                _set_response_socket_timeout(resp, rem)
                raw_resp = resp.read().decode("utf-8")
                data = json.loads(raw_resp) if raw_resp else {}
        except QueenTimeoutError:
            raise
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:200]
            raise ReasoningLLMError(f"Queen HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)) or time.monotonic() >= eff_deadline:
                raise QueenTimeoutError(f"Queen request timed out: {exc}") from exc
            raise ReasoningLLMError(f"Queen request failed: {exc}") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise QueenTimeoutError(f"Queen request timed out: {exc}") from exc
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            if time.monotonic() >= eff_deadline:
                raise QueenTimeoutError(f"Queen request timed out: {exc}") from exc
            raise ReasoningLLMError(f"Queen request failed: {exc}") from exc
        if not isinstance(data, dict):
            raise ReasoningLLMError("Queen returned non-object JSON")
        return data

    def _request_move_stream(
        self,
        raw: bytes,
        headers: dict[str, str],
        on_thinking_delta: Callable[[str], None] | None,
        *,
        deadline: float | None = None,
    ) -> dict[str, Any]:
        eff_deadline = (
            float(deadline)
            if deadline is not None
            else (time.monotonic() + max(0.05, self.timeout_seconds))
        )
        rem = eff_deadline - time.monotonic()
        if rem <= 0:
            raise QueenTimeoutError("Queen stream deadline exceeded before request")
        req = urllib.request.Request(
            f"{self.queen_url}/move-stream", data=raw, method="POST", headers=headers
        )
        data: dict[str, Any] | None = None
        try:
            with self._opener.open(req, timeout=max(0.05, rem)) as resp:
                while True:
                    rem = eff_deadline - time.monotonic()
                    if rem <= 0:
                        raise QueenTimeoutError("Queen stream deadline exceeded")
                    _set_response_socket_timeout(resp, rem)
                    raw_line = resp.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        if time.monotonic() >= eff_deadline:
                            raise QueenTimeoutError("Queen stream deadline exceeded")
                        continue
                    event = json.loads(line)
                    if not isinstance(event, dict):
                        if time.monotonic() >= eff_deadline:
                            raise QueenTimeoutError("Queen stream deadline exceeded")
                        continue
                    ev_type = event.get("type")
                    if ev_type == "done":
                        status = int(event.get("status") or 200)
                        payload = event.get("payload")
                        if not isinstance(payload, dict):
                            raise ReasoningLLMError("Queen stream done payload is non-object")
                        if status >= 400:
                            detail = json.dumps(payload, ensure_ascii=False)[:200]
                            raise ReasoningLLMError(f"Queen HTTP {status}: {detail}")
                        data = payload
                        break
                    if time.monotonic() >= eff_deadline:
                        raise QueenTimeoutError("Queen stream deadline exceeded")
                    if ev_type == "delta":
                        delta_text = sanitize_no_dashes(str(event.get("text") or ""))
                        if delta_text and on_thinking_delta is not None:
                            on_thinking_delta(delta_text)
        except QueenTimeoutError:
            raise
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return self._request_move_blocking(raw, headers, deadline=eff_deadline)
            detail = exc.read().decode("utf-8", errors="replace")[:200]
            raise ReasoningLLMError(f"Queen HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)) or time.monotonic() >= eff_deadline:
                raise QueenTimeoutError(f"Queen stream timed out: {exc}") from exc
            raise ReasoningLLMError(f"Queen stream failed: {exc}") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise QueenTimeoutError(f"Queen stream timed out: {exc}") from exc
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            if time.monotonic() >= eff_deadline:
                raise QueenTimeoutError(f"Queen stream timed out: {exc}") from exc
            raise ReasoningLLMError(f"Queen stream failed: {exc}") from exc

        if data is None:
            raise ReasoningLLMError("Queen stream ended without done event")
        return data

    def choose_move(
        self,
        board: chess.Board,
        *,
        game_id: str | None = None,
        ply: int | None = None,
        history_san: list[str] | None = None,
        last_move_san: str | None = None,
        fen_history: list[str] | None = None,
        game_idx: int = 0,
        record_dataset: bool = True,
        on_thinking_delta: Callable[[str], None] | None = None,
        fast_stop: bool | None = None,
        fast_stop_after: str | None = None,
        deadline_monotonic: float | None = None,
    ) -> MoveDecision:
        del history_san, last_move_san
        if board.is_game_over() or not any(board.legal_moves):
            raise ReasoningLLMError("No legal moves available in current position")

        t0 = time.monotonic()
        effective_deadline = t0 + max(0.05, self.timeout_seconds)
        if deadline_monotonic is not None:
            effective_deadline = min(effective_deadline, float(deadline_monotonic))
        if t0 >= effective_deadline:
            raise QueenTimeoutError("Queen move deadline exceeded before request")
        use_fast_stop = self.fast_stop if fast_stop is None else bool(fast_stop)
        eff_fast_stop_after = (
            (str(fast_stop_after).strip() or None)
            if fast_stop_after is not None
            else self.fast_stop_after
        )
        payload = {
            "fen": board.fen(),
            "history": list(fen_history or []),
            "game_id": int(game_idx),
            "max_tokens": self.max_tokens,
            "fast_stop": use_fast_stop,
        }
        if eff_fast_stop_after is not None:
            payload["fast_stop_after"] = eff_fast_stop_after
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._token:
            headers["X-Queen-Token"] = self._token
        data = self._request_move_stream(
            raw,
            headers,
            on_thinking_delta,
            deadline=effective_deadline,
        )

        move_source = str(data.get("move_source") or "").strip()
        if move_source == "random_legal_fallback":
            raise ReasoningLLMError("Queen returned random_legal_fallback")

        best_uci = str(data.get("best_move_uci") or "").strip().lower()
        if not best_uci:
            raise ReasoningLLMError("Queen returned empty best_move_uci")

        try:
            chosen_move = chess.Move.from_uci(best_uci)
        except ValueError as exc:
            raise ReasoningLLMError(f"Queen returned invalid UCI {best_uci!r}: {exc}") from exc

        if chosen_move not in board.legal_moves:
            raise ReasoningLLMError(f"Queen returned illegal move {best_uci!r}")

        measured_ms = max(1, int((time.monotonic() - t0) * 1000))
        elapsed_ms = max(1, int(data.get("elapsed_ms") or measured_ms))
        decoded_text = sanitize_no_dashes(str(data.get("decoded_text") or ""))
        critical_line = data.get("critical_line")
        san = board.san(chosen_move)
        uci = chosen_move.uci()
        side = "white" if board.turn == chess.WHITE else "black"
        comment = sanitize_no_dashes(f"Queen played {san}")
        effective_gid = game_id or f"queen-g{game_idx}"
        effective_ply = ply if ply is not None else (len(board.move_stack) + 1)

        if record_dataset:
            self._append_dataset(
                {
                    "ts": iso_now(),
                    "game_id": effective_gid,
                    "ply": effective_ply,
                    "side": side,
                    "fen": board.fen(),
                    "backend": self.backend,
                    "model": self.model,
                    "reasoning": decoded_text,
                    "critical_line": critical_line,
                    "move_uci": uci,
                    "move_san": san,
                    "move_source": move_source or "structured",
                    "elapsed_ms": elapsed_ms,
                }
            )

        return MoveDecision(
            move=chosen_move,
            uci=uci,
            san=san,
            reasoning=decoded_text,
            comment=comment,
            playbook_hash="",
            attempts=1,
            elapsed_ms=elapsed_ms,
            backend=self.backend,
            model=self.model,
            prompt="",
            ascii_board="",
            facts="",
        )


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _pid_is_runner(pid: int) -> bool:
    if pid <= 0 or pid == os.getpid() or pid == os.getppid():
        return False
    try:
        if sys.platform == "win32":
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return proc.returncode == 0 and "run_human_vs_llm_match" in (proc.stdout or "")
        proc_cmd = Path(f"/proc/{pid}/cmdline")
        if proc_cmd.exists():
            cmd = proc_cmd.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace")
            return "run_human_vs_llm_match" in cmd
        proc = subprocess.run(
            ["ps", "-p", str(pid), "-o", "args="],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.returncode == 0 and "run_human_vs_llm_match" in (proc.stdout or "")
    except Exception:
        return False


def _claim_runner_pid(out_dir: Path) -> Path:
    pid_file = out_dir / "runner.pid"
    if pid_file.exists():
        try:
            old_pid = int(pid_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            old_pid = 0
        if _pid_is_runner(old_pid):
            try:
                if sys.platform == "win32":
                    subprocess.run(
                        ["taskkill", "/PID", str(old_pid), "/T", "/F"],
                        capture_output=True,
                        timeout=5,
                    )
                else:
                    os.kill(old_pid, signal.SIGTERM)
            except Exception:
                pass
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and _pid_is_runner(old_pid):
                time.sleep(0.1)
    atomic_write_text(pid_file, f"{os.getpid()}\n")
    return pid_file


class RelayClient:
    """HTTP client for aichess_relay ingest endpoints."""

    def __init__(self, base_url: str, token: str, timeout: float = 15.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._token = token
        self.timeout = float(timeout)
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post_json(self, path: str, payload: dict[str, Any], compress: bool = False) -> dict[str, Any]:
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "X-Ingest-Token": self._token,
        }
        body = raw
        if compress:
            body = gzip.compress(raw, compresslevel=1)
            headers["Content-Encoding"] = "gzip"
        req = urllib.request.Request(
            f"{self.base_url}{path}", data=body, method="POST", headers=headers
        )
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                data = resp.read()
                return json.loads(data.decode("utf-8")) if data else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:200]
            raise RuntimeError(f"Relay POST {path} failed HTTP {exc.code}: {detail}") from exc
        except OSError as exc:
            raise RuntimeError(f"Relay POST {path} connection failed: {exc}") from exc

    def get_json(self, path: str) -> dict[str, Any]:
        headers = {"X-Ingest-Token": self._token, "Accept-Encoding": "identity"}
        req = urllib.request.Request(f"{self.base_url}{path}", method="GET", headers=headers)
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                data = resp.read()
                return json.loads(data.decode("utf-8")) if data else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:200]
            raise RuntimeError(f"Relay GET {path} failed HTTP {exc.code}: {detail}") from exc
        except OSError as exc:
            raise RuntimeError(f"Relay GET {path} connection failed: {exc}") from exc


class SpectatorEvaluator:
    """Optional post-move spectator-only Stockfish eval bar helper.

    Never exposed to ReasoningLLMPlayer; only annotates played positions.
    """

    def __init__(self, sf_bin: str, depth: int = 10) -> None:
        self.sf_bin = sf_bin
        self.depth = max(1, int(depth))
        self.proc = subprocess.Popen(
            [sf_bin],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._send("uci")
        self._read_until("uciok")
        self._send("setoption name Threads value 1")
        self._send("isready")
        self._read_until("readyok")

    def _send(self, cmd: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _read_until(self, token: str, timeout: float = 10.0) -> list[str]:
        assert self.proc.stdout is not None
        lines: list[str] = []
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            ln = self.proc.stdout.readline()
            if not ln:
                break
            s = ln.rstrip("\r\n")
            lines.append(s)
            if s == token or s.startswith(token + " "):
                return lines
        return lines

    def evaluate_white_cp(self, fen: str) -> tuple[int | None, str]:
        board = chess.Board(fen)
        self._send(f"position fen {fen}")
        self._send(f"go depth {self.depth}")
        lines = self._read_until("bestmove", timeout=15.0)
        cp: int | None = None
        best_uci = ""
        for ln in lines:
            parts = ln.split()
            if ln.startswith("info ") and "score" in parts:
                idx = parts.index("score")
                if idx + 2 < len(parts):
                    kind, val = parts[idx + 1], parts[idx + 2]
                    try:
                        if kind == "cp":
                            cp = int(val)
                        elif kind == "mate":
                            m = int(val)
                            cp = 10000 if m > 0 else -10000
                    except ValueError:
                        pass
            elif ln.startswith("bestmove ") and len(parts) >= 2:
                best_uci = parts[1]
        if cp is not None and board.turn == chess.BLACK:
            cp = -cp
        best_san = ""
        if best_uci:
            try:
                mv = chess.Move.from_uci(best_uci)
                if mv in board.legal_moves:
                    best_san = board.san(mv)
            except ValueError:
                pass
        return cp, best_san

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                self._send("quit")
                self.proc.wait(timeout=2.0)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def _points_for(result: str) -> tuple[float, float]:
    if result == "1-0":
        return 1.0, 0.0
    if result == "0-1":
        return 0.0, 1.0
    if result == "1/2-1/2":
        return 0.5, 0.5
    return 0.0, 0.0


def build_standings(
    games: dict[str, dict[str, Any]], opponent_name: str = LLM_NAME
) -> list[dict[str, Any]]:
    table: dict[str, dict[str, Any]] = {}
    for name in (HUMAN_NAME, opponent_name):
        table[name] = {
            "name": name,
            "points": 0.0,
            "played": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "elo": 1500,
            "elo_delta": 0,
            "forfeits": 0,
            "flags": 0,
            "invalid_attempts": 0,
        }
    for game in games.values():
        if game.get("status") != "finished":
            continue
        w, b = game["white"], game["black"]
        wpts, bpts = _points_for(game.get("result", "*"))
        for side_name, pts in ((w, wpts), (b, bpts)):
            row = table[side_name]
            row["played"] += 1
            row["points"] += pts
            if pts == 1.0:
                row["wins"] += 1
            elif pts == 0.5:
                row["draws"] += 1
            else:
                row["losses"] += 1
    ordered = sorted(table.values(), key=lambda r: (-r["points"], -r["wins"], r["name"]))
    return [{**row, "rank": idx} for idx, row in enumerate(ordered, start=1)]


def _dead_draw_or_gameover(board: chess.Board) -> tuple[bool, str, str]:
    if board.is_checkmate():
        result = "0-1" if board.turn == chess.WHITE else "1-0"
        return True, result, "checkmate"
    if board.is_stalemate():
        return True, "1/2-1/2", "stalemate"
    if board.is_insufficient_material():
        return True, "1/2-1/2", "insufficient material"
    if board.can_claim_threefold_repetition() or board.is_fivefold_repetition():
        return True, "1/2-1/2", "threefold repetition"
    if board.can_claim_fifty_moves() or board.is_seventyfive_moves():
        return True, "1/2-1/2", "fifty-move rule"
    return False, "*", ""


def _game_to_pgn(game_dict: dict[str, Any], event: str) -> str:
    pgn_game = chess.pgn.Game()
    pgn_game.headers["Event"] = event
    pgn_game.headers["Site"] = "marvijo.com/ai-chess"
    pgn_game.headers["Date"] = datetime.now(timezone.utc).strftime("%Y.%m.%d")
    pgn_game.headers["Round"] = str(game_dict.get("round", 1))
    pgn_game.headers["White"] = game_dict["white"]
    pgn_game.headers["Black"] = game_dict["black"]
    pgn_game.headers["Result"] = game_dict.get("result", "*")
    if game_dict.get("termination"):
        pgn_game.headers["Termination"] = game_dict["termination"]
    node = pgn_game
    for m in game_dict.get("moves") or []:
        move = chess.Move.from_uci(m["uci"])
        node = node.add_variation(move)
        if m.get("comment"):
            node.comment = sanitize_no_dashes(m["comment"])
    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=True)
    return pgn_game.accept(exporter)


def _human_color_for_game(mode: str, game_idx: int) -> str:
    if mode == "white":
        return "white"
    if mode == "black":
        return "black"
    return "white" if (game_idx % 2 == 1) else "black"


def run_human_vs_llm_match(
    *,
    relay: RelayClient,
    player: ReasoningLLMPlayer | QueenHTTPPlayer,
    seat_token: str | None = None,
    games: int = 4,
    human_color: str = "alternate",
    time_control: str = "900+10",
    out_dir: Path = DEFAULT_OUT_DIR,
    play_url_file: Path | None = None,
    public_url: str = DEFAULT_PUBLIC_URL,
    poll_interval: float = 0.35,
    max_plies: int = 300,
    spectator_sf_bin: str | None = None,
    spectator_sf_depth: int = 10,
    archive_at_end: bool = True,
    slug: str | None = None,
    opponent_name: str = LLM_NAME,
    tournament_number: int = 1,
    wait_for_new_game: bool | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Run an interactive Human-vs-LLM match over the relay ingest endpoints."""
    base_ms, inc_ms = parse_time_control(time_control)
    explicit_seat_token = (seat_token or "").strip()
    token = explicit_seat_token
    claim_mode = "fixed" if explicit_seat_token else "auto"
    human_seat_mode = "token" if explicit_seat_token else "auto"
    wait_after_game = (games == 0) if wait_for_new_game is None else bool(wait_for_new_game)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pid_file = _claim_runner_pid(out_dir)
    seat_code_file: Path | None = None
    url_file = Path(play_url_file) if play_url_file is not None else (out_dir / "play-url.txt")
    clean_url = public_url.rstrip("/")
    if explicit_seat_token:
        seat_code_file = out_dir / "seat-code.txt"
        atomic_write_text(seat_code_file, token + "\n")
        atomic_write_text(url_file, f"{clean_url}\nSeat code: {token}\n")
        print(f"Match seat code: {token}")
    else:
        atomic_write_text(url_file, f"{clean_url}\n")
        print("Human seat: auto-claim on first move (no code needed)")
    print(f"Play URL: {clean_url}")

    match_slug = slug or f"aichess-human-coaching-{int(time.time())}"
    title = f"{HUMAN_NAME} vs {opponent_name}"

    state: dict[str, Any] = {
        "id": match_slug,
        "number": int(tournament_number),
        "title": title,
        "format": "match",
        "players": [
            {"name": HUMAN_NAME, "provider": "human", "model": "human"},
            {"name": opponent_name, "provider": player.backend, "model": player.model},
        ],
        "standings": [],
        "config": {
            "timeControlMs": base_ms,
            "incrementMs": inc_ms,
            "rounds": games,
            "humanCoaching": True,
        },
        "current_round": 1,
        "rounds": [],
        "games": {},
        "games_total": games,
        "finished": False,
        "winner": None,
        "created_at": iso_now(),
        "updated_at": iso_now(),
        "updated_epoch_ms": int(time.time() * 1000),
    }

    spectator: SpectatorEvaluator | None = None
    if spectator_sf_bin:
        spectator = SpectatorEvaluator(spectator_sf_bin, depth=spectator_sf_depth)

    pgn_chunks: list[str] = []
    last_control_seq = 0

    def push_state() -> None:
        state["standings"] = build_standings(state["games"], opponent_name=opponent_name)
        state["updated_at"] = iso_now()
        state["updated_epoch_ms"] = int(time.time() * 1000)
        relay.post_json("/ingest/state", state, compress=True)

    def poll_new_game() -> bool:
        nonlocal last_control_seq
        try:
            resp = relay.get_json(
                f"/ingest/human-control?tournament_id={state['id']}&after={last_control_seq}"
            )
        except Exception:
            return False
        if resp.get("pending") and resp.get("action") == "new_game":
            last_control_seq = int(resp.get("seq") or last_control_seq)
            return True
        return False

    try:
        game_idx = 0
        while games == 0 or game_idx < games:
            game_idx += 1
            gid = f"r{game_idx}g1"
            for prev_game in state["games"].values():
                if prev_game.get("status") == "live":
                    prev_game["status"] = "done"
                    prev_game["human_turn"] = False
                    prev_game["legal_moves"] = []
                    if prev_game.get("result") == "*" and not prev_game.get("termination"):
                        prev_game["termination"] = "aborted (new game)"
            human_side = _human_color_for_game(human_color, game_idx)
            human_is_white = human_side == "white"
            white_name = HUMAN_NAME if human_is_white else opponent_name
            black_name = opponent_name if human_is_white else HUMAN_NAME

            state["current_round"] = game_idx
            state["rounds"].append(
                {
                    "round": game_idx,
                    "status": "live",
                    "pairings": [{"game_id": gid, "white": white_name, "black": black_name}],
                }
            )
            game_dict: dict[str, Any] = {
                "id": gid,
                "board": 1,
                "round": game_idx,
                "white": white_name,
                "black": black_name,
                "status": "live",
                "result": "*",
                "termination": "",
                "fen": chess.STARTING_FEN,
                "moves": [],
                "clocks": {"white": base_ms, "black": base_ms},
                "start": iso_now(),
                "human_side": human_side,
                "human_seat_mode": human_seat_mode,
                "human_turn": False,
                "legal_moves": [],
            }
            state["games"][gid] = game_dict
            if spectator is not None:
                cp0, best0 = spectator.evaluate_white_cp(chess.STARTING_FEN)
                state.setdefault("eval_track", {})[gid] = {
                    "depth": spectator.depth,
                    "cp": [cp0],
                    "best": [best0],
                }

            board = chess.Board()
            history_san: list[str] = []
            fen_history: list[str] = []
            last_move_san: str | None = None
            clocks = {"white": base_ms, "black": base_ms}
            aborted_new_game = False

            for ply_idx in range(1, max_plies + 1):
                over, res, term = _dead_draw_or_gameover(board)
                if over:
                    game_dict["result"] = res
                    game_dict["termination"] = term
                    break

                side_str = "white" if board.turn == chess.WHITE else "black"
                is_human_turn = side_str == human_side
                current_ply_count = len(game_dict["moves"])

                if is_human_turn:
                    legal_ucis = sorted(m.uci() for m in board.legal_moves)
                    relay.post_json(
                        "/ingest/human-seat",
                        {
                            "game_id": gid,
                            "token": token,
                            "claim_mode": claim_mode,
                            "tournament_id": state["id"],
                            "ply": current_ply_count,
                            "legal_moves": legal_ucis,
                            "side": human_side,
                        },
                    )
                    game_dict["human_turn"] = True
                    game_dict["legal_moves"] = legal_ucis
                    push_state()

                    turn_start = clock_fn()
                    start_clock_ms = clocks[human_side]
                    last_clock_sync = turn_start
                    chosen_move: chess.Move | None = None
                    resigned = False
                    flagged = False

                    while True:
                        elapsed_ms = max(0, int((clock_fn() - turn_start) * 1000))
                        remaining_ms = max(0, start_clock_ms - elapsed_ms)
                        clocks[human_side] = remaining_ms
                        game_dict["clocks"] = dict(clocks)

                        if remaining_ms <= 0:
                            flagged = True
                            break

                        resp = relay.get_json(
                            f"/ingest/human-move?game={gid}&ply={current_ply_count}"
                        )
                        if resp.get("ready"):
                            action = str(resp.get("action") or "").strip().lower()
                            if action == "resign":
                                resigned = True
                                break
                            uci = str(resp.get("uci") or "").strip().lower()
                            try:
                                cand = chess.Move.from_uci(uci)
                            except ValueError:
                                cand = chess.Move.null()
                            if cand in board.legal_moves:
                                chosen_move = cand
                                break

                        if poll_new_game():
                            aborted_new_game = True
                            break

                        now_mono = clock_fn()
                        if now_mono - last_clock_sync >= 3.0:
                            last_clock_sync = now_mono
                            push_state()
                        sleep_fn(poll_interval)

                    game_dict["human_turn"] = False
                    game_dict["legal_moves"] = []

                    if aborted_new_game:
                        game_dict["status"] = "done"
                        game_dict["result"] = "*"
                        game_dict["termination"] = "aborted (new game)"
                        game_dict["end"] = iso_now()
                        state["rounds"][-1]["status"] = "done"
                        try:
                            relay.post_json(
                                "/ingest/human-seat", {"game_id": gid, "clear": True}
                            )
                        except Exception:
                            pass
                        push_state()
                        break

                    if resigned:
                        game_dict["result"] = "0-1" if human_side == "white" else "1-0"
                        game_dict["termination"] = "resignation"
                        push_state()
                        break

                    if flagged:
                        game_dict["result"] = "0-1" if human_side == "white" else "1-0"
                        game_dict["termination"] = "time forfeit"
                        push_state()
                        break

                    assert chosen_move is not None
                    elapsed_ms = max(1, int((clock_fn() - turn_start) * 1000))
                    clocks[human_side] = max(0, start_clock_ms - elapsed_ms + inc_ms)
                    game_dict["clocks"] = dict(clocks)
                    san = board.san(chosen_move)
                    fen_history.append(board.fen())
                    board.push(chosen_move)
                    history_san.append(san)
                    last_move_san = san
                    game_dict["moves"].append(
                        {
                            "ply": ply_idx,
                            "side": side_str,
                            "san": san,
                            "uci": chosen_move.uci(),
                            "tries": 1,
                            "elapsed_ms": elapsed_ms,
                            "comment": f"{HUMAN_NAME} played {san}",
                        }
                    )
                    game_dict["fen"] = board.fen()
                    push_state()
                    if spectator is not None:
                        cp, best_san = spectator.evaluate_white_cp(board.fen())
                        state["eval_track"][gid]["cp"].append(cp)
                        state["eval_track"][gid]["best"].append(best_san)
                        push_state()
                else:
                    turn_start = clock_fn()
                    start_clock_ms = clocks[side_str]
                    game_dict["human_turn"] = False
                    game_dict["legal_moves"] = []
                    game_dict["thinking"] = {
                        "side": side_str,
                        "since_epoch_ms": int(time.time() * 1000),
                    }
                    push_state()

                    thinking_header = ""
                    thinking_buf = ""
                    cancel_event = threading.Event()
                    ai_result: dict[str, Any] = {}

                    choose_kwargs: dict[str, Any] = {
                        "game_id": f"{match_slug}-{gid}",
                        "ply": ply_idx,
                        "history_san": history_san,
                        "last_move_san": last_move_san,
                    }
                    if getattr(player, "supports_fen_history", False):
                        choose_kwargs["fen_history"] = list(fen_history)
                        choose_kwargs["game_idx"] = game_idx
                    if isinstance(player, QueenHTTPPlayer):
                        choose_kwargs["deadline_monotonic"] = (
                            (turn_start if clock_fn is time.monotonic else time.monotonic())
                            + max(0.0, start_clock_ms / 1000.0)
                        )
                        thinking_header = f"Queen (pawn-8) analyzing ply {ply_idx}...\n"
                        thinking_buf = thinking_header
                        relay.post_json(
                            "/ingest/thinking",
                            {
                                "game": gid,
                                "ply": ply_idx,
                                "text": thinking_buf,
                                "done": False,
                            },
                        )

                        def _on_queen_delta(delta: str) -> None:
                            nonlocal thinking_buf
                            if cancel_event.is_set():
                                return
                            thinking_buf += delta
                            if cancel_event.is_set():
                                return
                            relay.post_json(
                                "/ingest/thinking",
                                {
                                    "game": gid,
                                    "ply": ply_idx,
                                    "text": thinking_buf,
                                    "done": False,
                                },
                            )

                        choose_kwargs["on_thinking_delta"] = _on_queen_delta

                    def _run_ai() -> None:
                        try:
                            res = player.choose_move(board, **choose_kwargs)
                            if not cancel_event.is_set():
                                ai_result["decision"] = res
                        except ReasoningLLMError as exc:
                            if not cancel_event.is_set():
                                ai_result["error"] = exc
                        except Exception as exc:
                            if not cancel_event.is_set():
                                ai_result["unexpected"] = exc

                    ai_thread = threading.Thread(target=_run_ai, daemon=True)
                    ai_thread.start()
                    ai_flagged = False
                    while ai_thread.is_alive():
                        elapsed_so_far_ms = max(0, int((clock_fn() - turn_start) * 1000))
                        remaining_ms = max(0, start_clock_ms - elapsed_so_far_ms)
                        if remaining_ms <= 0:
                            cancel_event.set()
                            ai_flagged = True
                            break
                        ai_thread.join(timeout=min(0.25, remaining_ms / 1000.0))
                        if poll_new_game():
                            cancel_event.set()
                            aborted_new_game = True
                            break

                    game_dict["thinking"] = None

                    if aborted_new_game:
                        game_dict["status"] = "done"
                        game_dict["result"] = "*"
                        game_dict["termination"] = "aborted (new game)"
                        game_dict["human_turn"] = False
                        game_dict["legal_moves"] = []
                        game_dict["end"] = iso_now()
                        state["rounds"][-1]["status"] = "done"
                        push_state()
                        break

                    wall_elapsed_ms = max(0, int((clock_fn() - turn_start) * 1000))
                    if ai_flagged or wall_elapsed_ms >= start_clock_ms:
                        clocks[side_str] = 0
                        game_dict["clocks"] = dict(clocks)
                        opp_color = not board.turn
                        if board.has_insufficient_material(opp_color):
                            game_dict["result"] = "1/2-1/2"
                            game_dict["termination"] = (
                                f"{opponent_name} ran out of time, but {HUMAN_NAME} cannot checkmate: "
                                "draw (insufficient material)"
                            )
                        else:
                            game_dict["result"] = "0-1" if side_str == "white" else "1-0"
                            game_dict["termination"] = f"{opponent_name} lost on time"
                        push_state()
                        break

                    if "error" in ai_result:
                        exc = ai_result["error"]
                        game_dict["result"] = "0-1" if side_str == "white" else "1-0"
                        game_dict["termination"] = f"reasoning llm error: {exc}"
                        push_state()
                        break
                    if "unexpected" in ai_result:
                        raise ai_result["unexpected"]
                    decision: MoveDecision = ai_result["decision"]

                    final_thinking = (
                        f"{thinking_header}{decision.reasoning}"
                        if thinking_header
                        else decision.reasoning
                    )
                    if not cancel_event.is_set():
                        relay.post_json(
                            "/ingest/thinking",
                            {
                                "game": gid,
                                "ply": ply_idx,
                                "text": final_thinking,
                                "done": True,
                            },
                        )
                    used_ms = max(1, wall_elapsed_ms) if clock_fn is time.monotonic else max(1, decision.elapsed_ms)
                    if used_ms >= start_clock_ms:
                        clocks[side_str] = 0
                        game_dict["clocks"] = dict(clocks)
                        opp_color = not board.turn
                        if board.has_insufficient_material(opp_color):
                            game_dict["result"] = "1/2-1/2"
                            game_dict["termination"] = (
                                f"{opponent_name} ran out of time, but {HUMAN_NAME} cannot checkmate: "
                                "draw (insufficient material)"
                            )
                        else:
                            game_dict["result"] = "0-1" if side_str == "white" else "1-0"
                            game_dict["termination"] = f"{opponent_name} lost on time"
                        push_state()
                        break
                    clocks[side_str] = max(0, start_clock_ms - used_ms + inc_ms)
                    game_dict["clocks"] = dict(clocks)
                    fen_history.append(board.fen())
                    board.push(decision.move)
                    history_san.append(decision.san)
                    last_move_san = decision.san
                    game_dict["moves"].append(
                        {
                            "ply": ply_idx,
                            "side": side_str,
                            "san": decision.san,
                            "uci": decision.uci,
                            "tries": decision.attempts,
                            "elapsed_ms": decision.elapsed_ms,
                            "comment": decision.comment,
                            "playbook_hash": decision.playbook_hash,
                        }
                    )
                    game_dict["fen"] = board.fen()
                    push_state()
                    if spectator is not None:
                        cp, best_san = spectator.evaluate_white_cp(board.fen())
                        state["eval_track"][gid]["cp"].append(cp)
                        state["eval_track"][gid]["best"].append(best_san)
                        push_state()
            else:
                game_dict["result"] = "1/2-1/2"
                game_dict["termination"] = "max plies reached"

            if aborted_new_game:
                pgn_chunks.append(_game_to_pgn(game_dict, title))
                continue

            if game_dict["result"] == "*":
                over, res, term = _dead_draw_or_gameover(board)
                game_dict["result"] = res if over else "1/2-1/2"
                game_dict["termination"] = term or "adjudicated draw"

            game_dict["status"] = "finished"
            game_dict["human_turn"] = False
            game_dict["legal_moves"] = []
            game_dict["end"] = iso_now()
            state["rounds"][-1]["status"] = "finished"
            push_state()
            pgn_chunks.append(_game_to_pgn(game_dict, title))

            if wait_after_game and (games == 0 or game_idx < games):
                last_heartbeat = clock_fn()
                while not poll_new_game():
                    now_mono = clock_fn()
                    if now_mono - last_heartbeat >= 15.0:
                        last_heartbeat = now_mono
                        push_state()
                    sleep_fn(0.5)

        state["finished"] = True
        standings = build_standings(state["games"], opponent_name=opponent_name)
        state["standings"] = standings
        if len(standings) >= 2 and standings[0]["points"] > standings[1]["points"]:
            state["winner"] = standings[0]["name"]
        push_state()

        if archive_at_end:
            summary = {
                "id": match_slug,
                "number": state["number"],
                "title": state["title"],
                "finished": True,
                "champion": state.get("winner"),
                "players": [p["name"] for p in state["players"]],
                "games": len(state["games"]),
                "rounds": len(state["rounds"]),
                "created_at": state["created_at"],
                "updated_at": state["updated_at"],
                "updated_epoch_ms": state["updated_epoch_ms"],
            }
            relay.post_json(
                "/ingest/archive", {"summary": summary, "state": state}, compress=True
            )

        pgn_path = out_dir / "match.pgn"
        atomic_write_text(pgn_path, "\n\n".join(pgn_chunks) + "\n")

        results = {
            "id": match_slug,
            "title": title,
            "games": games,
            "standings": standings,
            "winner": state.get("winner"),
            "pgn_path": str(pgn_path),
            "seat_code_file": str(seat_code_file) if seat_code_file else None,
            "play_url_file": str(url_file),
            "dataset_path": str(player.dataset_path) if player.dataset_path else None,
            "finished_at": iso_now(),
        }
        results_path = out_dir / "results.json"
        atomic_write_text(results_path, json.dumps(results, indent=2))
        return results
    finally:
        if spectator is not None:
            spectator.close()
        try:
            if pid_file.exists() and pid_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
                pid_file.unlink(missing_ok=True)
        except OSError:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relay-ingest", default="http://127.0.0.1:8781")
    parser.add_argument("--token-file", type=Path, default=None)
    parser.add_argument("--seat-token", default=None)
    parser.add_argument("--games", type=int, default=4, help="0 = unlimited games on demand via New Game.")
    parser.add_argument(
        "--wait-for-new-game",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Wait for New Game click after each finished game (defaults to True when --games 0).",
    )
    parser.add_argument(
        "--human-color",
        default="alternate",
        choices=("white", "black", "alternate"),
    )
    parser.add_argument("--time-control", default="900+10")
    parser.add_argument(
        "--backend", default=DEFAULT_BACKEND, choices=tuple(DEFAULT_MODELS) + ("queen",)
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--effort", default="low")
    parser.add_argument("--http-url", default=None)
    parser.add_argument("--queen-url", default=None)
    parser.add_argument("--queen-token-file", type=Path, default=None)
    parser.add_argument(
        "--queen-fast-stop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Queen fast_stop at PROMISING_MOVES: (~2x faster).",
    )
    parser.add_argument("--opponent-name", default=None)
    parser.add_argument("--tournament-number", type=int, default=11)
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--playbook", type=Path, default=DEFAULT_PLAYBOOK_PATH)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_OUT_DIR / "games.jsonl")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--play-url-file", type=Path, default=None)
    parser.add_argument("--public-url", default=DEFAULT_PUBLIC_URL)
    parser.add_argument("--poll-interval", type=float, default=0.35)
    parser.add_argument("--max-plies", type=int, default=300)
    parser.add_argument("--spectator-sf-bin", default=None)
    parser.add_argument("--spectator-sf-depth", type=int, default=10)
    parser.add_argument("--no-archive", action="store_true")
    args = parser.parse_args(argv)

    token = load_ingest_token(args.token_file)
    relay = RelayClient(args.relay_ingest, token)
    opponent_name = args.opponent_name or (
        QUEEN_OPPONENT_NAME if args.backend == "queen" else LLM_NAME
    )
    player: ReasoningLLMPlayer | QueenHTTPPlayer
    if args.backend == "queen":
        queen_url = (
            args.queen_url
            or args.http_url
            or os.environ.get("QUEEN_URL", "").strip()
            or DEFAULT_QUEEN_URL
        )
        queen_token = load_optional_queen_token(args.queen_token_file)
        player = QueenHTTPPlayer(
            queen_url=queen_url,
            queen_token=queen_token,
            timeout_seconds=args.timeout,
            fast_stop=args.queen_fast_stop,
            dataset_path=args.dataset,
        )
    else:
        player = ReasoningLLMPlayer(
            backend=args.backend,
            model=args.model,
            playbook_path=args.playbook,
            dataset_path=args.dataset,
            http_url=args.http_url,
            timeout_seconds=args.timeout,
            effort=args.effort,
        )
    url_file = args.play_url_file or (args.out_dir / "play-url.txt")
    summary = run_human_vs_llm_match(
        relay=relay,
        player=player,
        seat_token=args.seat_token,
        games=args.games,
        human_color=args.human_color,
        time_control=args.time_control,
        out_dir=args.out_dir,
        play_url_file=url_file,
        public_url=args.public_url,
        poll_interval=args.poll_interval,
        max_plies=args.max_plies,
        spectator_sf_bin=args.spectator_sf_bin,
        spectator_sf_depth=args.spectator_sf_depth,
        archive_at_end=not args.no_archive,
        opponent_name=opponent_name,
        tournament_number=args.tournament_number,
        wait_for_new_game=args.wait_for_new_game,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
