#!/usr/bin/env python3
"""Dedicated Queen (pawn-8) vs Stockfish 19 depth-climb runner.

Plays two-engine matches between Queen (princeton-nlp/queen_pawn-8) and
Stockfish 19 starting at --start-depth (default 4) up to --target-depth
(default 12) at 10+0 (--base-ms 600000, --inc-ms 0) with real wall-clock
tracking, FIDE insufficient-material dead-draw checks on flag, alternating
colors, Best-of-3 rung gates (clinch at score > rung_games / 2, retry current
depth on non-win), hot-reloaded Queen endpoint/token files, /move-stream
NDJSON thinking streaming, strict no-fallback move validation, per-ply SF19
eval bar updates, relay /ingest/state + /ingest/archive streaming, single-
instance PID locking, and resume-safe state.json persistence.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import http.client
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

import chess
import chess.pgn

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from run_ai_natural_neon_climb import (  # noqa: E402
    UciClient,
    _dead_draw_or_gameover,
    _pv_to_san,
    atomic_write_json,
    iso_now,
)
from run_human_vs_llm_match import (  # noqa: E402
    QUEEN_MODEL_NAME,
    QUEEN_OPPONENT_NAME,
    MoveDecision,
    QueenHTTPPlayer,
    QueenTimeoutError,
    ReasoningLLMError,
    sanitize_no_dashes,
)

ROOT = TOOLS_DIR.parent
MAIN_CHECKOUT_ROOT = Path(r"C:\dev\chess-harness-codex")

QUEEN_NAME = QUEEN_OPPONENT_NAME
SF_NAME = "Stockfish 19"

DEFAULT_OUT_DIR = Path("out/queen-sf19-climb")
DEFAULT_ENDPOINT_FILE = Path("out/queen-sf19-climb/colab/endpoint.json")
DEFAULT_QUEEN_TOKEN_FILE = Path("out/queen-sf19-climb/colab/token.txt")
DEFAULT_RELAY_URL = "http://127.0.0.1:18781"
DEFAULT_BASE_MS = 600_000
DEFAULT_INC_MS = 0
DEFAULT_START_DEPTH = 4
DEFAULT_TARGET_DEPTH = 12
DEFAULT_RUNG_GAMES = 3
DEFAULT_MAX_PLIES = 300
DEFAULT_DISCONNECT_RETRIES = 4
DEFAULT_DISCONNECT_RETRY_WAIT = 15.0

_HTTP_DISCONNECT_RE = re.compile(
    r"\b(?:http|status|error)\s*(?:code\s*)?(?:502|503|504)\b",
    re.IGNORECASE,
)
_DISCONNECT_TEXT_MARKERS = (
    "getaddrinfo",
    "connectionrefused",
    "connection refused",
    "connectionreset",
    "connection reset",
    "remotedisconnected",
    "remote end closed",
    "connectionerror",
    "timeouterror",
    "timed out",
    "trycloudflare",
    "ngrok",
    "name or service not known",
    "failed to establish",
    "bad gateway",
    "service unavailable",
    "gateway timeout",
    "temporary failure in name resolution",
    "queen stream ended without done event",
    "winerror 10054",
    "winerror 10060",
    "winerror 10061",
    "winerror 11001",
)

_TOKEN_FILE_ARG_RE = re.compile(r"--token-file\s+(?:\"([^\"]+)\"|'([^']+)'|(\S+))")
_ENV_TOKEN_RE = re.compile(
    r"(?:^|\s)(?:set\s+|export\s+)?(?:AICHESS_INGEST_TOKEN|INGEST_TOKEN)\s*=\s*(?:\"([^\"]+)\"|'([^']+)'|([^\s&|]+))",
    re.IGNORECASE,
)
_ENV_TOKEN_FILE_RE = re.compile(
    r"(?:^|\s)(?:set\s+|export\s+)?AICHESS_INGEST_TOKEN_FILE\s*=\s*(?:\"([^\"]+)\"|'([^']+)'|([^\s&|]+))",
    re.IGNORECASE,
)


def _resolve_repo_path(path: Path) -> Path:
    """Resolve relative paths against worktree ROOT, falling back to main checkout if present there."""
    if path.is_absolute():
        return path
    local = ROOT / path
    if local.exists():
        return local
    main_candidate = MAIN_CHECKOUT_ROOT / path
    if main_candidate.exists():
        return main_candidate
    return local


def resolve_sf_path(explicit: str | None) -> str:
    """Resolve Stockfish 19 binary from --sf-path or out/sf19/sf19-path.txt."""
    if explicit:
        return explicit
    for base in (ROOT, MAIN_CHECKOUT_ROOT):
        cfg = base / "out" / "sf19" / "sf19-path.txt"
        if cfg.is_file():
            raw = cfg.read_text(encoding="utf-8").strip()
            if raw and Path(raw).is_file():
                return raw
    return "stockfish"


def resolve_queen_url(explicit_url: str | None, endpoint_file: Path) -> str:
    """Resolve Queen HTTP URL from --queen-url, --endpoint-file JSON, or QUEEN_URL."""
    if explicit_url and explicit_url.strip():
        return explicit_url.strip().rstrip("/")
    resolved_ep = _resolve_repo_path(endpoint_file)
    if resolved_ep.is_file():
        try:
            data = json.loads(resolved_ep.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Failed to read Queen endpoint file {resolved_ep}: {exc}") from exc
        if isinstance(data, dict):
            for key in ("url", "queen_url", "endpoint"):
                val = str(data.get(key) or "").strip()
                if val:
                    return val.rstrip("/")
        raise RuntimeError(f"Queen endpoint file {resolved_ep} has no 'url' field")
    env_url = os.environ.get("QUEEN_URL", "").strip()
    if env_url:
        return env_url.rstrip("/")
    raise RuntimeError(
        f"Missing Queen endpoint: pass --queen-url or create {resolved_ep}"
    )


def resolve_queen_token(token_file: Path) -> str | None:
    """Read Queen auth token from file or QUEEN_AUTH_TOKEN without printing it."""
    resolved = _resolve_repo_path(token_file)
    if resolved.is_file():
        token = resolved.read_text(encoding="utf-8").strip()
        if token:
            return token
    env_token = os.environ.get("QUEEN_AUTH_TOKEN", "").strip()
    return env_token or None


def _read_token_file(path: Path) -> str:
    token = path.read_text(encoding="utf-8").strip()
    if not token:
        raise ValueError(f"Relay token file is empty: {path}")
    return token


def _extract_relay_token_from_cmd(cmd_path: Path) -> str | None:
    """Extract relay ingest token or --token-file path from tunnel.cmd/pusher.cmd safely."""
    if not cmd_path.is_file():
        return None
    text = cmd_path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        m = _TOKEN_FILE_ARG_RE.search(line)
        if m:
            raw_path = next((g for g in m.groups() if g), "")
            if raw_path:
                cand = Path(raw_path)
                if not cand.is_absolute():
                    cand = cmd_path.parent / cand
                if cand.is_file():
                    return _read_token_file(cand)
        m_env_file = _ENV_TOKEN_FILE_RE.search(line)
        if m_env_file:
            raw_path = next((g for g in m_env_file.groups() if g), "")
            if raw_path and Path(raw_path).is_file():
                return _read_token_file(Path(raw_path))
        m_env_tok = _ENV_TOKEN_RE.search(line)
        if m_env_tok:
            val = next((g for g in m_env_tok.groups() if g), "").strip()
            if val:
                return val
    return None


def resolve_relay_token(explicit_token_file: Path | None) -> str:
    """Resolve relay ingest token from explicit file, env, tunnel.cmd/pusher.cmd, or ~/.aichess-ingest-token."""
    if explicit_token_file is not None:
        resolved = _resolve_repo_path(explicit_token_file)
        if not resolved.is_file():
            raise ValueError(f"Relay token file not found: {resolved}")
        return _read_token_file(resolved)

    env_file = os.environ.get("AICHESS_INGEST_TOKEN_FILE", "").strip()
    if env_file and Path(env_file).is_file():
        return _read_token_file(Path(env_file))

    for base in (ROOT, MAIN_CHECKOUT_ROOT):
        for rel in ("out/aichess-push/tunnel.cmd", "out/aichess-push/pusher.cmd"):
            extracted = _extract_relay_token_from_cmd(base / rel)
            if extracted:
                return extracted

    home_token = Path.home() / ".aichess-ingest-token"
    if home_token.is_file():
        return _read_token_file(home_token)

    env_token = os.environ.get("AICHESS_INGEST_TOKEN", "").strip()
    if env_token:
        return env_token

    raise ValueError(
        "Missing relay ingest token: pass --relay-token-file, set AICHESS_INGEST_TOKEN(_FILE), "
        "or pass --no-relay"
    )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    path.write_text(text, encoding="utf-8", newline="\n")


def _pid_is_this_runner(pid: int) -> bool:
    if pid <= 0 or pid == os.getpid() or pid == os.getppid():
        return False
    marker = "run_queen_sf19_climb"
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
            return proc.returncode == 0 and marker in (proc.stdout or "")
        proc_cmd = Path(f"/proc/{pid}/cmdline")
        if proc_cmd.exists():
            cmd = proc_cmd.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace")
            return marker in cmd
        proc = subprocess.run(
            ["ps", "-p", str(pid), "-o", "args="],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.returncode == 0 and marker in (proc.stdout or "")
    except Exception:
        return False


def claim_runner_pid(out_dir: Path) -> Path:
    """Ensure only one run_queen_sf19_climb instance owns out_dir via runner.pid."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pid_file = out_dir / "runner.pid"
    if pid_file.exists():
        try:
            old_pid = int(pid_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            old_pid = 0
        if _pid_is_this_runner(old_pid):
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
            while time.monotonic() < deadline and _pid_is_this_runner(old_pid):
                time.sleep(0.1)
    _atomic_write_text(pid_file, f"{os.getpid()}\n")
    return pid_file


def append_climb_log(out_dir: Path, event: str, **fields: object) -> None:
    """Append a structured log line to out_dir/climb.log and flush."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "climb.log"
    parts = [f"[{iso_now()}]", event]
    for k, v in fields.items():
        val_str = sanitize_no_dashes(str(v).replace("\n", " ").strip())
        parts.append(f"{k}={val_str}")
    line = " ".join(parts) + "\n"
    with log_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(line)
        fh.flush()


class RelayClient:
    """HTTP relay client for marvijo.com/ai-chess state, thinking, and archive endpoints."""

    def __init__(self, base_url: str, token: str) -> None:
        self.base_url = base_url.rstrip("/")
        self._token = token.strip()
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._thinking_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._thinking_lock = threading.Lock()
        self._thinking_event = threading.Event()
        self._pending_thinking: tuple[str, str, int, str] | None = None
        self._closed = False
        self._thinking_thread: threading.Thread | None = None

    def _post(
        self,
        path: str,
        data: bytes,
        headers: dict[str, str],
        timeout: float,
        *,
        opener: urllib.request.OpenerDirector | None = None,
    ) -> tuple[int, str]:
        req_headers = {"X-Ingest-Token": self._token, **headers}
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers=req_headers,
            method="POST",
        )
        active_opener = opener or self._opener
        try:
            with active_opener.open(req, timeout=timeout) as resp:
                return resp.status, resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            return exc.code, body

    def _send_thinking(self, tid: str, game_id: str, ply: int, text: str) -> bool:
        try:
            payload = json.dumps(
                {
                    "tournament_id": tid,
                    "game": game_id,
                    "ply": ply,
                    "text": sanitize_no_dashes(text),
                    "from": 0,
                },
                ensure_ascii=False,
            ).encode("utf-8")
            code, _ = self._post(
                "/ingest/thinking",
                payload,
                {"Content-Type": "application/json"},
                timeout=2.5,
                opener=self._thinking_opener,
            )
            return 200 <= code < 300
        except Exception:
            return False

    def _thinking_worker(self) -> None:
        while True:
            self._thinking_event.wait(timeout=1.0)
            with self._thinking_lock:
                item = self._pending_thinking
                self._pending_thinking = None
                self._thinking_event.clear()
                closed = self._closed
            if item is not None:
                self._send_thinking(*item)
            elif closed:
                return

    def push_thinking(self, tid: str, game_id: str, ply: int, text: str) -> bool:
        if not text:
            return False
        with self._thinking_lock:
            if self._closed:
                return False
            self._pending_thinking = (tid, game_id, ply, text)
            if self._thinking_thread is None or not self._thinking_thread.is_alive():
                self._thinking_thread = threading.Thread(
                    target=self._thinking_worker,
                    name="relay-thinking-worker",
                    daemon=True,
                )
                self._thinking_thread.start()
            self._thinking_event.set()
        return True

    def close(self, timeout: float = 1.0) -> None:
        with self._thinking_lock:
            self._closed = True
            self._thinking_event.set()
            thread = self._thinking_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def push_state(self, state: dict[str, Any], retries: int = 2) -> bool:
        raw = json.dumps(state, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        packed = gzip.compress(raw, 6)
        for attempt in range(max(1, retries)):
            try:
                code, _ = self._post(
                    "/ingest/state",
                    packed,
                    {"Content-Type": "application/json", "Content-Encoding": "gzip"},
                    timeout=4.0,
                )
                if 200 <= code < 300:
                    return True
            except Exception:
                pass
            if attempt + 1 < retries:
                time.sleep(0.4)
        return False

    def push_archive(self, summary: dict[str, Any], state: dict[str, Any], retries: int = 3) -> bool:
        raw = json.dumps(
            {"summary": summary, "state": state},
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        packed = gzip.compress(raw, 6)
        for attempt in range(max(1, retries)):
            try:
                code, _ = self._post(
                    "/ingest/archive",
                    packed,
                    {"Content-Type": "application/json", "Content-Encoding": "gzip"},
                    timeout=8.0,
                )
                if 200 <= code < 300:
                    return True
            except Exception:
                pass
            if attempt + 1 < retries:
                time.sleep(0.8)
        return False


def evaluate_rung_gate(wins: int, draws: int, losses: int, rung_games: int = 3) -> str:
    """Evaluate Best-of-N rung gate: Queen advances iff score > rung_games / 2."""
    total = max(1, int(rung_games))
    target = total / 2.0
    score = wins + 0.5 * draws
    played = wins + draws + losses
    remaining = max(0, total - played)
    if score > target:
        return "PASSED"
    if score + remaining <= target:
        return "FAILED"
    if played >= total:
        return "FAILED"
    return "IN_PROGRESS"


def _points_for(result: str) -> tuple[float, float]:
    if result == "1-0":
        return 1.0, 0.0
    if result == "0-1":
        return 0.0, 1.0
    if result == "1/2-1/2":
        return 0.5, 0.5
    return 0.0, 0.0


def build_standings(
    games: dict[str, dict[str, Any]],
    *,
    counters: dict[str, dict[str, int]] | None = None,
) -> list[dict[str, Any]]:
    """Build two-engine standings strictly for Queen (pawn-8) and Stockfish 19."""
    table: dict[str, dict[str, Any]] = {}
    for name in (QUEEN_NAME, SF_NAME):
        extra = (counters or {}).get(name, {})
        table[name] = {
            "name": name,
            "points": 0.0,
            "played": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "elo": 1500,
            "elo_delta": 0,
            "forfeits": int(extra.get("forfeits", 0)),
            "flags": int(extra.get("flags", 0)),
            "invalid_attempts": int(extra.get("invalid_attempts", 0)),
        }
    for game in games.values():
        if game.get("status") != "finished":
            continue
        w, b = game["white"], game["black"]
        wpts, bpts = _points_for(game.get("result", "*"))
        for side_name, pts in ((w, wpts), (b, bpts)):
            if side_name not in table:
                continue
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


def _to_white_pov(
    cp: int | None,
    mate: int | None,
    side_to_move_is_white: bool,
) -> tuple[int | None, int | None]:
    if side_to_move_is_white:
        return cp, mate
    return (
        -cp if cp is not None else None,
        -mate if mate is not None else None,
    )


def _format_sf_comment(
    board: chess.Board,
    depth: int,
    info: dict[str, Any],
    san: str,
    best_uci: str,
    elapsed_ms: int,
) -> str:
    sf_depth = info.get("depth", depth)
    nodes = info.get("nodes", 0)
    nps = info.get("nps", 0)
    mate = info.get("mate")
    cp = info.get("cp")
    if mate is not None and mate != 0:
        eval_str = f"+M{abs(mate)}" if mate > 0 else f"-M{abs(mate)}"
    else:
        cp_val = int(cp) if cp is not None else 0
        eval_str = f"{cp_val / 100.0:+.2f} pawns ({cp_val:+d} cp)"
    pv_san = _pv_to_san(board, info.get("pv") or [best_uci])
    return sanitize_no_dashes(
        f"Engine: Stockfish 19 (sf_19, Threads=1, Hash=128, Depth {depth})\n"
        f"Search: depth={sf_depth} | nodes={nodes} | nps={nps} | {elapsed_ms} ms\n"
        f"Eval: {eval_str}\n"
        f"PV: {pv_san}\n"
        f"Decision: {san} ({best_uci})"
    )


def _format_pgn_clock(ms: int) -> str:
    total_sec = max(0, int(round(ms / 1000.0)))
    h, rem = divmod(total_sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}"


def _game_to_pgn(game_dict: dict[str, Any], event: str, base_ms: int, inc_ms: int) -> str:
    pgn_game = chess.pgn.Game()
    pgn_game.headers["Event"] = sanitize_no_dashes(event)
    pgn_game.headers["Site"] = "marvijo.com/ai-chess"
    pgn_game.headers["Date"] = datetime.now(timezone.utc).strftime("%Y.%m.%d")
    pgn_game.headers["Round"] = str(game_dict.get("round", 1))
    pgn_game.headers["White"] = game_dict["white"]
    pgn_game.headers["Black"] = game_dict["black"]
    pgn_game.headers["Result"] = game_dict.get("result", "*")
    pgn_game.headers["TimeControl"] = f"{base_ms // 1000}+{inc_ms // 1000}"
    if game_dict.get("termination"):
        pgn_game.headers["Termination"] = sanitize_no_dashes(str(game_dict["termination"]))
    if game_dict.get("stockfish_depth"):
        pgn_game.headers["StockfishDepth"] = str(game_dict["stockfish_depth"])
    node = pgn_game
    for m in game_dict.get("moves") or []:
        move = chess.Move.from_uci(m["uci"])
        node = node.add_variation(move)
        parts: list[str] = []
        if m.get("clock_ms") is not None:
            parts.append(f"[%clk {_format_pgn_clock(int(m['clock_ms']))}]")
        if m.get("comment"):
            parts.append(sanitize_no_dashes(str(m["comment"])))
        if parts:
            node.comment = " ".join(parts)
    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=True)
    return pgn_game.accept(exporter)


def _evaluate_position_sf(
    sf: UciClient,
    board: chess.Board,
    eval_depth: int,
) -> tuple[int | None, int | None, str, str, int]:
    """Run shallow SF19 evaluation on board; returns (white_cp, white_mate, best_san, pv_san, depth)."""
    if eval_depth <= 0 or board.is_game_over() or not any(board.legal_moves):
        if board.is_checkmate():
            winner_is_white = board.turn == chess.BLACK
            return (10000 if winner_is_white else -10000), (1 if winner_is_white else -1), "", "", 0
        if board.is_game_over():
            return 0, None, "", "", 0
        return None, None, "", "", 0
    best_uci, eval_cp, _ = sf.go(board.fen(), [], f"go depth {eval_depth}", timeout=8.0)
    info = dict(getattr(sf, "last_info", {}) or {})
    white_cp, white_mate = _to_white_pov(
        eval_cp,
        info.get("mate"),
        board.turn == chess.WHITE,
    )
    pv_list = info.get("pv") or ([best_uci] if best_uci and best_uci != "(none)" else [])
    pv_san = _pv_to_san(board, pv_list) if pv_list else ""
    best_san = ""
    if best_uci and best_uci != "(none)":
        try:
            mv = chess.Move.from_uci(best_uci)
            if mv in board.legal_moves:
                best_san = board.san(mv)
        except ValueError:
            pass
    return white_cp, white_mate, best_san, pv_san, int(info.get("depth") or eval_depth)


def _handle_flag(
    board: chess.Board,
    side_str: str,
    mover_name: str,
    opp_name: str,
    counters: dict[str, dict[str, int]],
) -> tuple[str, str]:
    """Apply FIDE insufficient-material dead-draw check on time flag."""
    counters[mover_name]["flags"] += 1
    opp_color = not board.turn
    if board.has_insufficient_material(opp_color):
        return (
            "1/2-1/2",
            f"{mover_name} ran out of time, but {opp_name} cannot checkmate: draw (insufficient material)",
        )
    result = "0-1" if side_str == "white" else "1-0"
    return result, f"{mover_name} lost on time"


def _is_backend_disconnect_error(exc: Exception) -> bool:
    """Return True when exc (or its cause/context chain) indicates a Colab/tunnel/network disconnect."""
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        cur = stack.pop()
        obj_id = id(cur)
        if obj_id in seen:
            continue
        seen.add(obj_id)

        if isinstance(cur, urllib.error.HTTPError):
            if int(getattr(cur, "code", 0) or 0) in (502, 503, 504):
                return True
        elif isinstance(
            cur,
            (
                urllib.error.URLError,
                socket.gaierror,
                ConnectionError,
                TimeoutError,
                http.client.RemoteDisconnected,
            ),
        ):
            return True

        reason_obj = getattr(cur, "reason", None)
        if isinstance(reason_obj, BaseException) and id(reason_obj) not in seen:
            stack.append(reason_obj)

        for linked in (getattr(cur, "__cause__", None), getattr(cur, "__context__", None)):
            if isinstance(linked, BaseException) and id(linked) not in seen:
                stack.append(linked)

        text = f"{type(cur).__name__}: {cur}".lower()
        if any(marker in text for marker in _DISCONNECT_TEXT_MARKERS):
            return True
        if _HTTP_DISCONNECT_RE.search(text):
            return True
    return False


def _probe_queen_health(
    url: str,
    timeout_s: float = 8.0,
    token: str | None = None,
) -> tuple[bool, str]:
    """Probe `<url>/health` on the Queen HTTP server without proxy interference."""
    base = str(url or "").strip().rstrip("/")
    if not base:
        return False, "empty Queen URL"
    headers = {"User-Agent": "chess-harness-codex/1.0"}
    if token:
        headers["X-Queen-Token"] = token
    req = urllib.request.Request(f"{base}/health", headers=headers, method="GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=max(1.0, float(timeout_s))) as resp:
            body = resp.read().decode("utf-8", errors="replace").strip()[:160]
            if 200 <= resp.status < 300:
                return True, sanitize_no_dashes(body or "ok")
            return False, sanitize_no_dashes(f"HTTP {resp.status}: {body}")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()[:160] if exc.fp else str(exc)
        return False, sanitize_no_dashes(f"HTTP {exc.code}: {detail}")
    except Exception as exc:
        return False, sanitize_no_dashes(f"{type(exc).__name__}: {exc}")


def _sleep_interruptible(seconds: float) -> None:
    """Sleep in short slices so Ctrl+C / SIGTERM exits promptly."""
    remaining = max(0.0, float(seconds))
    deadline = time.monotonic() + remaining
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            return
        time.sleep(min(0.25, left))


def _reset_sf_after_eval_error(sf: UciClient, sf_path: str) -> UciClient:
    """Stop or restart Stockfish after an eval-bar timeout so late bestmove lines never desync play."""
    try:
        sf.send("stop")
        sf._read_until("bestmove", timeout=2.0)
        return sf
    except Exception:
        try:
            sf.close()
        except Exception:
            pass
        return UciClient([sf_path], SF_NAME, is_sf=True)


def _refresh_queen_player(
    *,
    explicit_url: str | None,
    endpoint_file: Path,
    queen_token_file: Path,
    timeout_s: float,
    max_tokens: int,
    fast_stop: bool,
    dataset_path: Path,
    current_player: QueenHTTPPlayer | None,
) -> QueenHTTPPlayer:
    """Re-read endpoint.json and token.txt and update/create QueenHTTPPlayer if changed."""
    url = resolve_queen_url(explicit_url, endpoint_file)
    token = resolve_queen_token(queen_token_file)
    if (
        current_player is not None
        and current_player.queen_url == url
        and current_player._token == token
        and current_player.timeout_seconds == timeout_s
    ):
        return current_player
    return QueenHTTPPlayer(
        queen_url=url,
        queen_token=token,
        timeout_seconds=timeout_s,
        max_tokens=max_tokens,
        fast_stop=fast_stop,
        dataset_path=dataset_path,
    )


def _save_rung_state(
    state_path: Path,
    state: dict[str, Any],
    counters: dict[str, dict[str, int]],
) -> None:
    state["standings"] = build_standings(state["games"], counters=counters)
    state["updated_at"] = iso_now()
    state["updated_epoch_ms"] = int(time.time() * 1000)
    atomic_write_json(state_path, state)


def _build_archive_summary(
    state: dict[str, Any],
    *,
    depth: int,
    attempt: int,
    wins: int,
    draws: int,
    losses: int,
    gate: str,
) -> dict[str, Any]:
    summary = {
        "id": state["id"],
        "number": state["number"],
        "title": state["title"],
        "finished": bool(state.get("finished")),
        "abandoned": bool(state.get("abandoned")),
        "champion": state.get("champion"),
        "players": [p["name"] for p in state["players"]],
        "games": len(state["games"]),
        "rounds": len(state["rounds"]),
        "depth": depth,
        "attempt": attempt,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "gate": gate,
        "created_at": state["created_at"],
        "updated_at": state["updated_at"],
        "updated_epoch_ms": state["updated_epoch_ms"],
    }
    if state.get("stop_reason"):
        summary["stop_reason"] = state["stop_reason"]
    return summary


def run_rung(
    *,
    depth: int,
    attempt: int,
    match_number: int,
    args: argparse.Namespace,
    sf_path: str,
    relay: RelayClient | None,
    steps_history: list[dict[str, Any]],
    starting_total_games: int,
) -> dict[str, Any]:
    """Play one Best-of-N rung at `depth` between Queen (pawn-8) and Stockfish 19."""
    out_dir: Path = args.out_dir
    live_dir = out_dir / "live"
    matches_dir = out_dir / "matches"
    live_dir.mkdir(parents=True, exist_ok=True)
    matches_dir.mkdir(parents=True, exist_ok=True)

    ts = int(time.time())
    slug = f"aichess-queen-sf19-d{depth}-a{attempt}-{ts}"
    state_path = live_dir / f"{slug}-tournament.json"
    title = f"{QUEEN_NAME} vs {SF_NAME} - Depth {depth} (Bo{args.rung_games} Attempt {attempt})"
    wins_needed = (args.rung_games // 2) + 1

    counters: dict[str, dict[str, int]] = {
        QUEEN_NAME: {"forfeits": 0, "flags": 0, "invalid_attempts": 0},
        SF_NAME: {"forfeits": 0, "flags": 0, "invalid_attempts": 0},
    }

    state: dict[str, Any] = {
        "id": slug,
        "number": match_number,
        "title": title,
        "format": "match",
        "players": [
            {"name": QUEEN_NAME, "provider": "queen", "model": QUEEN_MODEL_NAME},
            {"name": SF_NAME, "provider": "uci", "model": "stockfish-19 (Threads=1, Hash=128)"},
        ],
        "standings": [],
        "ladder": {
            "player": SF_NAME,
            "start_depth": args.start_depth,
            "wins_to_step": wins_needed,
            "players": {
                QUEEN_NAME: {
                    "depth": depth,
                    "streak": 0,
                    "target": args.target_depth,
                    "steps": list(steps_history),
                }
            },
        },
        "config": {
            "timeControlMs": args.base_ms,
            "incrementMs": args.inc_ms,
            "maxAttempts": args.max_attempts_per_depth,
            "startElo": 1500,
            "eloK": 32,
            "rounds": args.rung_games,
        },
        "current_round": 1,
        "rounds": [],
        "games": {},
        "games_total": args.rung_games,
        "eval_track": {},
        "analysis": {},
        "analysis_engine": SF_NAME,
        "annotation_engine": SF_NAME,
        "commentary": False,
        "finished": False,
        "abandoned": False,
        "stop_reason": None,
        "backend_status": None,
        "winner": None,
        "champion": None,
        "live_url": f"https://marvijo.com/ai-chess?id={slug}",
        "created_at": iso_now(),
        "updated_at": iso_now(),
        "updated_epoch_ms": int(time.time() * 1000),
    }

    sf = UciClient([sf_path], SF_NAME, is_sf=True)
    queen_player: QueenHTTPPlayer | None = None
    wins = draws = losses = 0
    gate_status = "IN_PROGRESS"
    pgn_chunks: list[str] = []
    total_games = starting_total_games

    try:
        append_climb_log(
            out_dir,
            "rung_start",
            depth=depth,
            attempt=attempt,
            match_number=match_number,
            rung_games=args.rung_games,
            base_ms=args.base_ms,
            inc_ms=args.inc_ms,
            slug=slug,
        )

        queen_first_white = (attempt % 2 == 1)
        for game_idx in range(1, args.rung_games + 1):
            total_games += 1
            gid = f"r{game_idx}b1"
            queen_is_white = queen_first_white if (game_idx % 2 == 1) else (not queen_first_white)
            white_name = QUEEN_NAME if queen_is_white else SF_NAME
            black_name = SF_NAME if queen_is_white else QUEEN_NAME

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
                "clocks": {"white": args.base_ms, "black": args.base_ms},
                "thinking": None,
                "start": iso_now(),
                "stockfish_depth": depth,
            }
            state["games"][gid] = game_dict

            sf.new_game()
            eval_depth = max(0, int(args.eval_depth))
            try:
                cp0, mate0, best0, pv0, d0 = _evaluate_position_sf(
                    sf, chess.Board(), min(eval_depth, depth) if eval_depth else 0
                )
            except Exception as eval_exc:
                append_climb_log(
                    out_dir,
                    "sf_eval_warning",
                    depth=depth,
                    attempt=attempt,
                    game_id=gid,
                    ply=0,
                    error=f"{type(eval_exc).__name__}: {eval_exc}",
                )
                sf = _reset_sf_after_eval_error(sf, sf_path)
                cp0, mate0, best0, pv0, d0 = None, None, "", "", eval_depth
            state["eval_track"][gid] = {
                "depth": d0 or eval_depth,
                "cp": [cp0 if cp0 is not None else 20],
                "best": [best0 or "e4"],
            }
            if cp0 is not None or mate0 is not None:
                ann0: dict[str, Any] = {
                    "depth": d0,
                    "best": best0,
                    "pv": pv0,
                    "engine": SF_NAME,
                }
                if mate0 is not None:
                    ann0["mate"] = mate0
                elif cp0 is not None:
                    ann0["cp"] = cp0
                state["analysis"][gid] = ann0

            _save_rung_state(state_path, state, counters)
            if relay is not None:
                relay.push_state(state, retries=2)

            append_climb_log(
                out_dir,
                "game_start",
                depth=depth,
                attempt=attempt,
                game_id=gid,
                round=game_idx,
                white=white_name,
                black=black_name,
            )

            board = chess.Board()
            moves_uci: list[str] = []
            fen_history: list[str] = []
            clocks = {"white": args.base_ms, "black": args.base_ms}

            for ply in range(1, args.max_plies + 1):
                over, res, term = _dead_draw_or_gameover(board)
                if over:
                    game_dict["result"] = res
                    game_dict["termination"] = term
                    break

                side_str = "white" if board.turn == chess.WHITE else "black"
                is_queen_turn = (board.turn == chess.WHITE and queen_is_white) or (
                    board.turn == chess.BLACK and not queen_is_white
                )

                if clocks[side_str] <= 0:
                    clocks[side_str] = 0
                    game_dict["clocks"] = dict(clocks)
                    game_dict["thinking"] = None
                    mover_name = QUEEN_NAME if is_queen_turn else SF_NAME
                    opp_name = SF_NAME if is_queen_turn else QUEEN_NAME
                    game_dict["result"], game_dict["termination"] = _handle_flag(
                        board, side_str, mover_name, opp_name, counters
                    )
                    break

                if is_queen_turn:
                    disconnect_retries = max(
                        0, int(getattr(args, "disconnect_retries", DEFAULT_DISCONNECT_RETRIES))
                    )
                    disconnect_retry_wait = max(
                        0.0,
                        float(getattr(args, "disconnect_retry_wait", DEFAULT_DISCONNECT_RETRY_WAIT)),
                    )
                    thinking_header = f"{QUEEN_NAME} analyzing ply {ply}...\n"
                    thinking_buf = thinking_header
                    last_push_ts = 0.0
                    last_push_len = 0

                    def _on_delta(delta: str) -> None:
                        nonlocal thinking_buf, last_push_ts, last_push_len
                        thinking_buf += delta
                        if relay is None:
                            return
                        now_m = time.monotonic()
                        if (now_m - last_push_ts >= 0.35) or (len(thinking_buf) - last_push_len >= 160):
                            relay.push_thinking(slug, gid, ply, thinking_buf)
                            last_push_ts = now_m
                            last_push_len = len(thinking_buf)

                    def _push_thinking_header() -> None:
                        nonlocal thinking_buf, last_push_ts, last_push_len
                        thinking_buf = thinking_header
                        if relay is not None:
                            relay.push_thinking(slug, gid, ply, thinking_buf)
                            last_push_ts = time.monotonic()
                            last_push_len = len(thinking_buf)

                    decision: MoveDecision | None = None
                    last_err: Exception | None = None
                    disconnect_exc: Exception | None = None
                    used_tries = 1
                    max_attempts = max(1, int(args.queen_retries))
                    active_elapsed_ms = 0

                    try:
                        prev_url = queen_player.queen_url if queen_player is not None else None
                        effective_timeout = min(
                            float(args.queen_timeout),
                            max(0.05, clocks[side_str] / 1000.0),
                        )
                        queen_player = _refresh_queen_player(
                            explicit_url=args.queen_url,
                            endpoint_file=args.endpoint_file,
                            queen_token_file=args.queen_token_file,
                            timeout_s=effective_timeout,
                            max_tokens=args.queen_max_tokens,
                            fast_stop=args.queen_fast_stop,
                            dataset_path=out_dir / "games.jsonl",
                            current_player=queen_player,
                        )
                        if prev_url and queen_player.queen_url != prev_url:
                            append_climb_log(
                                out_dir,
                                "queen_endpoint_updated",
                                url=queen_player.queen_url,
                            )
                    except Exception as exc:
                        if _is_backend_disconnect_error(exc):
                            disconnect_exc = exc
                        else:
                            counters[QUEEN_NAME]["forfeits"] += 1
                            game_dict["thinking"] = None
                            game_dict["result"] = "0-1" if side_str == "white" else "1-0"
                            game_dict["termination"] = sanitize_no_dashes(
                                f"{QUEEN_NAME} endpoint error: {exc}"
                            )
                            break

                    flagged_during_think = False
                    if disconnect_exc is None and queen_player is not None:
                        turn_start = time.monotonic()
                        turn_since_epoch_ms = int(time.time() * 1000)
                        turn_deadline = turn_start + (clocks[side_str] / 1000.0)
                        game_dict["thinking"] = {
                            "side": side_str,
                            "since_epoch_ms": turn_since_epoch_ms,
                        }
                        _save_rung_state(state_path, state, counters)
                        if relay is not None:
                            relay.push_state(state, retries=1)

                        cancel_event = threading.Event()
                        _push_thinking_header()

                        def _on_delta_guarded(delta: str) -> None:
                            if cancel_event.is_set() or time.monotonic() >= turn_deadline:
                                return
                            _on_delta(delta)

                        for attempt_idx in range(1, max_attempts + 1):
                            used_tries = attempt_idx
                            remaining_s = turn_deadline - time.monotonic()
                            if remaining_s <= 0:
                                flagged_during_think = True
                                break
                            attempt_deadline = min(
                                turn_deadline,
                                time.monotonic() + float(args.queen_timeout),
                            )
                            queen_player.timeout_seconds = max(0.05, attempt_deadline - time.monotonic())
                            active_player = queen_player
                            board_snapshot = board.copy(stack=False)
                            fen_hist_snapshot = list(fen_history)
                            attempt_out: dict[str, Any] = {}
                            call_start = time.monotonic()

                            def _run_queen_attempt() -> None:
                                try:
                                    cand = active_player.choose_move(
                                        board_snapshot,
                                        game_id=f"{slug}-{gid}",
                                        ply=ply,
                                        fen_history=fen_hist_snapshot,
                                        game_idx=total_games,
                                        record_dataset=True,
                                        on_thinking_delta=_on_delta_guarded,
                                        deadline_monotonic=attempt_deadline,
                                    )
                                    if cand.move not in board_snapshot.legal_moves or cand.uci != cand.move.uci():
                                        raise ReasoningLLMError(f"Queen returned non-legal move {cand.uci!r}")
                                    attempt_out["decision"] = cand
                                except Exception as exc:
                                    attempt_out["error"] = exc

                            worker = threading.Thread(
                                target=_run_queen_attempt,
                                name=f"queen-move-p{ply}-a{attempt_idx}",
                                daemon=True,
                            )
                            worker.start()
                            while worker.is_alive():
                                rem_clock_s = turn_deadline - time.monotonic()
                                if rem_clock_s <= 0:
                                    cancel_event.set()
                                    flagged_during_think = True
                                    break
                                worker.join(timeout=min(0.15, rem_clock_s))

                            if flagged_during_think:
                                active_elapsed_ms = clocks[side_str]
                                break

                            if "decision" in attempt_out:
                                active_elapsed_ms += max(1, int((time.monotonic() - call_start) * 1000))
                                decision = attempt_out["decision"]
                                break

                            exc = attempt_out.get("error")
                            if isinstance(exc, QueenTimeoutError):
                                last_err = exc
                                if time.monotonic() >= turn_deadline:
                                    flagged_during_think = True
                                    active_elapsed_ms = clocks[side_str]
                                    break
                                if _is_backend_disconnect_error(exc):
                                    disconnect_exc = exc
                                    break
                                active_elapsed_ms += max(1, int((time.monotonic() - call_start) * 1000))
                                counters[QUEEN_NAME]["invalid_attempts"] += 1
                                if attempt_idx < max_attempts:
                                    try:
                                        queen_player = _refresh_queen_player(
                                            explicit_url=args.queen_url,
                                            endpoint_file=args.endpoint_file,
                                            queen_token_file=args.queen_token_file,
                                            timeout_s=max(0.05, turn_deadline - time.monotonic()),
                                            max_tokens=args.queen_max_tokens,
                                            fast_stop=args.queen_fast_stop,
                                            dataset_path=out_dir / "games.jsonl",
                                            current_player=queen_player,
                                        )
                                    except Exception as ref_exc:
                                        if _is_backend_disconnect_error(ref_exc):
                                            disconnect_exc = ref_exc
                                            break
                                        last_err = ref_exc
                                        break
                            elif isinstance(exc, ReasoningLLMError):
                                if _is_backend_disconnect_error(exc):
                                    disconnect_exc = exc
                                    break
                                active_elapsed_ms += max(1, int((time.monotonic() - call_start) * 1000))
                                last_err = exc
                                counters[QUEEN_NAME]["invalid_attempts"] += 1
                                if "random_legal_fallback" in str(exc) or time.monotonic() >= turn_deadline:
                                    break
                                if attempt_idx < max_attempts:
                                    try:
                                        queen_player = _refresh_queen_player(
                                            explicit_url=args.queen_url,
                                            endpoint_file=args.endpoint_file,
                                            queen_token_file=args.queen_token_file,
                                            timeout_s=max(0.05, turn_deadline - time.monotonic()),
                                            max_tokens=args.queen_max_tokens,
                                            fast_stop=args.queen_fast_stop,
                                            dataset_path=out_dir / "games.jsonl",
                                            current_player=queen_player,
                                        )
                                    except Exception as ref_exc:
                                        if _is_backend_disconnect_error(ref_exc):
                                            disconnect_exc = ref_exc
                                            break
                                        last_err = ref_exc
                                        break
                            else:
                                err_obj = exc if isinstance(exc, Exception) else RuntimeError("Queen attempt failed")
                                if _is_backend_disconnect_error(err_obj):
                                    disconnect_exc = err_obj
                                    break
                                active_elapsed_ms += max(1, int((time.monotonic() - call_start) * 1000))
                                last_err = err_obj
                                counters[QUEEN_NAME]["invalid_attempts"] += 1
                                break

                        cancel_event.set()

                    if decision is None and disconnect_exc is not None:
                        game_dict["thinking"] = None
                        reconnected = False
                        last_disconnect_err: Exception = disconnect_exc
                        for retry_idx in range(1, disconnect_retries + 1):
                            err_summary = sanitize_no_dashes(
                                f"{type(last_disconnect_err).__name__}: {last_disconnect_err}"
                            )[:220]
                            now_ms = int(time.time() * 1000)
                            state["backend_status"] = {
                                "state": "retrying",
                                "player": QUEEN_NAME,
                                "reason": err_summary,
                                "attempt": retry_idx,
                                "max_attempts": disconnect_retries,
                                "next_retry_epoch_ms": int((time.time() + disconnect_retry_wait) * 1000),
                                "updated_epoch_ms": now_ms,
                            }
                            _save_rung_state(state_path, state, counters)
                            if relay is not None:
                                relay.push_state(state, retries=2)
                            append_climb_log(
                                out_dir,
                                "queen_backend_retry",
                                depth=depth,
                                attempt=attempt,
                                game_id=gid,
                                ply=ply,
                                retry=retry_idx,
                                max_retries=disconnect_retries,
                                wait_s=disconnect_retry_wait,
                                reason=err_summary,
                            )
                            _sleep_interruptible(disconnect_retry_wait)

                            try:
                                prev_url = queen_player.queen_url if queen_player is not None else None
                                remaining_ms = max(1000, clocks[side_str] - active_elapsed_ms)
                                effective_timeout = min(
                                    float(args.queen_timeout),
                                    max(2.0, remaining_ms / 1000.0 + 1.5),
                                )
                                queen_player = _refresh_queen_player(
                                    explicit_url=args.queen_url,
                                    endpoint_file=args.endpoint_file,
                                    queen_token_file=args.queen_token_file,
                                    timeout_s=effective_timeout,
                                    max_tokens=args.queen_max_tokens,
                                    fast_stop=args.queen_fast_stop,
                                    dataset_path=out_dir / "games.jsonl",
                                    current_player=queen_player,
                                )
                                if prev_url and queen_player.queen_url != prev_url:
                                    append_climb_log(
                                        out_dir,
                                        "queen_endpoint_updated",
                                        url=queen_player.queen_url,
                                    )
                            except Exception as ref_exc:
                                last_disconnect_err = ref_exc
                                continue

                            healthy, health_msg = _probe_queen_health(
                                queen_player.queen_url,
                                timeout_s=8.0,
                                token=queen_player._token,
                            )
                            if not healthy:
                                last_disconnect_err = RuntimeError(
                                    f"Queen health check failed: {health_msg}"
                                )
                                continue

                            state["backend_status"] = None
                            game_dict["thinking"] = {
                                "side": side_str,
                                "since_epoch_ms": int(time.time() * 1000),
                            }
                            _save_rung_state(state_path, state, counters)
                            if relay is not None:
                                relay.push_state(state, retries=2)
                            append_climb_log(
                                out_dir,
                                "queen_backend_reconnected",
                                depth=depth,
                                attempt=attempt,
                                game_id=gid,
                                ply=ply,
                                retry=retry_idx,
                                url=queen_player.queen_url,
                            )
                            _push_thinking_header()
                            call_start = time.monotonic()
                            retry_rem_s = max(0.05, (clocks[side_str] - active_elapsed_ms) / 1000.0)
                            retry_deadline = call_start + min(float(args.queen_timeout), retry_rem_s)
                            try:
                                cand = queen_player.choose_move(
                                    board,
                                    game_id=f"{slug}-{gid}",
                                    ply=ply,
                                    fen_history=list(fen_history),
                                    game_idx=total_games,
                                    record_dataset=True,
                                    on_thinking_delta=_on_delta,
                                    deadline_monotonic=retry_deadline,
                                )
                                if cand.move not in board.legal_moves or cand.uci != cand.move.uci():
                                    raise ReasoningLLMError(f"Queen returned non-legal move {cand.uci!r}")
                                active_elapsed_ms += max(1, int((time.monotonic() - call_start) * 1000))
                                decision = cand
                                reconnected = True
                                break
                            except Exception as retry_exc:
                                if _is_backend_disconnect_error(retry_exc):
                                    game_dict["thinking"] = None
                                    last_disconnect_err = retry_exc
                                    continue
                                active_elapsed_ms += max(1, int((time.monotonic() - call_start) * 1000))
                                last_err = retry_exc
                                counters[QUEEN_NAME]["invalid_attempts"] += 1
                                reconnected = True
                                break

                        if not reconnected:
                            err_summary = sanitize_no_dashes(
                                f"{type(last_disconnect_err).__name__}: {last_disconnect_err}"
                            )[:220]
                            game_dict["thinking"] = None
                            game_dict["status"] = "aborted"
                            game_dict["result"] = "*"
                            game_dict["termination"] = sanitize_no_dashes(
                                f"Stopped - {QUEEN_NAME} Colab disconnected after {disconnect_retries} retries ({err_summary})"
                            )
                            game_dict["end"] = iso_now()
                            if state["rounds"]:
                                state["rounds"][-1]["status"] = "aborted"
                            state["finished"] = True
                            state["abandoned"] = True
                            state["stop_reason"] = sanitize_no_dashes(
                                f"{QUEEN_NAME} Colab disconnected after {disconnect_retries} retries: {err_summary}"
                            )
                            state["backend_status"] = {
                                "state": "stopped",
                                "player": QUEEN_NAME,
                                "reason": err_summary,
                                "attempt": disconnect_retries,
                                "max_attempts": disconnect_retries,
                                "updated_epoch_ms": int(time.time() * 1000),
                            }
                            _save_rung_state(state_path, state, counters)
                            stopped_summary = _build_archive_summary(
                                state,
                                depth=depth,
                                attempt=attempt,
                                wins=wins,
                                draws=draws,
                                losses=losses,
                                gate="STOPPED_DISCONNECTED",
                            )
                            if relay is not None:
                                relay.push_state(state, retries=2)
                                relay.push_archive(stopped_summary, state, retries=3)
                            match_pgn_path = matches_dir / f"{slug}.pgn"
                            if pgn_chunks:
                                _atomic_write_text(match_pgn_path, "\n\n".join(pgn_chunks) + "\n")
                            append_climb_log(
                                out_dir,
                                "tournament_stopped_backend_disconnected",
                                depth=depth,
                                attempt=attempt,
                                game_id=gid,
                                ply=ply,
                                retries=disconnect_retries,
                                reason=err_summary,
                                slug=slug,
                            )
                            return {
                                "slug": slug,
                                "depth": depth,
                                "attempt": attempt,
                                "wins": wins,
                                "draws": draws,
                                "losses": losses,
                                "score": wins + 0.5 * draws,
                                "gate": "STOPPED_DISCONNECTED",
                                "total_games": total_games,
                                "state_path": str(state_path),
                                "pgn_path": str(match_pgn_path),
                                "stop_reason": state["stop_reason"],
                            }

                    elapsed_ms = max(1, active_elapsed_ms)
                    if flagged_during_think or elapsed_ms >= clocks[side_str]:
                        clocks[side_str] = 0
                        game_dict["clocks"] = dict(clocks)
                        game_dict["thinking"] = None
                        game_dict["result"], game_dict["termination"] = _handle_flag(
                            board, side_str, QUEEN_NAME, SF_NAME, counters
                        )
                        break

                    if decision is None:
                        counters[QUEEN_NAME]["forfeits"] += 1
                        game_dict["thinking"] = None
                        game_dict["result"] = "0-1" if side_str == "white" else "1-0"
                        game_dict["termination"] = sanitize_no_dashes(
                            f"{QUEEN_NAME} forfeit: {last_err}"
                        )
                        break

                    clocks[side_str] = max(0, clocks[side_str] - elapsed_ms + args.inc_ms)
                    game_dict["clocks"] = dict(clocks)
                    game_dict["thinking"] = None

                    final_thinking = sanitize_no_dashes(
                        f"{thinking_header}{decision.reasoning or decision.comment}"
                    )
                    if relay is not None:
                        relay.push_thinking(slug, gid, ply, final_thinking)

                    fen_history.append(board.fen())
                    board.push(decision.move)
                    moves_uci.append(decision.uci)

                    post_depth = min(eval_depth, max(4, depth)) if eval_depth > 0 else 0
                    try:
                        white_cp, white_mate, best_san, pv_san, used_depth = _evaluate_position_sf(
                            sf, board, post_depth
                        )
                    except Exception as eval_exc:
                        append_climb_log(
                            out_dir,
                            "sf_eval_warning",
                            depth=depth,
                            attempt=attempt,
                            game_id=gid,
                            ply=ply,
                            error=f"{type(eval_exc).__name__}: {eval_exc}",
                        )
                        sf = _reset_sf_after_eval_error(sf, sf_path)
                        white_cp, white_mate, best_san, pv_san, used_depth = (
                            None,
                            None,
                            "",
                            "",
                            post_depth,
                        )
                    move_entry: dict[str, Any] = {
                        "ply": ply,
                        "side": side_str,
                        "san": decision.san,
                        "uci": decision.uci,
                        "tries": used_tries,
                        "elapsed_ms": elapsed_ms,
                        "clock_ms": clocks[side_str],
                        "comment": sanitize_no_dashes(decision.reasoning or decision.comment),
                        "eval_pov": "white",
                    }
                    if white_cp is not None:
                        move_entry["eval_cp"] = white_cp
                    if white_mate is not None and white_mate != 0:
                        move_entry["mate"] = white_mate
                    if pv_san:
                        move_entry["sf_pv"] = pv_san

                else:
                    turn_start = time.monotonic()
                    turn_since_epoch_ms = int(time.time() * 1000)
                    turn_deadline = turn_start + (clocks[side_str] / 1000.0)
                    game_dict["thinking"] = {
                        "side": side_str,
                        "since_epoch_ms": turn_since_epoch_ms,
                    }
                    _save_rung_state(state_path, state, counters)
                    if relay is not None:
                        relay.push_state(state, retries=1)

                    go_timeout_s = max(0.05, turn_deadline - time.monotonic())
                    try:
                        best_uci, eval_cp, info_comment = sf.go(
                            chess.STARTING_FEN,
                            moves_uci,
                            f"go depth {depth}",
                            timeout=go_timeout_s,
                        )
                    except Exception as exc:
                        elapsed_ms = max(1, int((time.monotonic() - turn_start) * 1000))
                        if isinstance(exc, TimeoutError) or time.monotonic() >= turn_deadline or elapsed_ms >= clocks[side_str]:
                            try:
                                sf.close(timeout=0.2)
                            except Exception:
                                pass
                            sf = UciClient([sf_path], SF_NAME, is_sf=True)
                            clocks[side_str] = 0
                            game_dict["clocks"] = dict(clocks)
                            game_dict["thinking"] = None
                            game_dict["result"], game_dict["termination"] = _handle_flag(
                                board, side_str, SF_NAME, QUEEN_NAME, counters
                            )
                        else:
                            counters[SF_NAME]["forfeits"] += 1
                            game_dict["thinking"] = None
                            game_dict["result"] = "0-1" if side_str == "white" else "1-0"
                            game_dict["termination"] = sanitize_no_dashes(
                                f"{SF_NAME} engine error: {exc}"
                            )
                        break

                    elapsed_ms = max(1, int((time.monotonic() - turn_start) * 1000))
                    if time.monotonic() >= turn_deadline or elapsed_ms >= clocks[side_str]:
                        clocks[side_str] = 0
                        game_dict["clocks"] = dict(clocks)
                        game_dict["thinking"] = None
                        game_dict["result"], game_dict["termination"] = _handle_flag(
                            board, side_str, SF_NAME, QUEEN_NAME, counters
                        )
                        break

                    try:
                        move = chess.Move.from_uci(best_uci)
                    except ValueError:
                        move = chess.Move.null()

                    if move not in board.legal_moves:
                        counters[SF_NAME]["forfeits"] += 1
                        counters[SF_NAME]["invalid_attempts"] += 1
                        game_dict["thinking"] = None
                        game_dict["result"] = "0-1" if side_str == "white" else "1-0"
                        game_dict["termination"] = sanitize_no_dashes(
                            f"{SF_NAME} illegal move {best_uci!r}"
                        )
                        break

                    clocks[side_str] = max(0, clocks[side_str] - elapsed_ms + args.inc_ms)
                    game_dict["clocks"] = dict(clocks)
                    game_dict["thinking"] = None

                    san = board.san(move)
                    sf_info = dict(getattr(sf, "last_info", {}) or {})
                    comment = (
                        _format_sf_comment(board, depth, sf_info, san, best_uci, elapsed_ms)
                        if (sf_info.get("depth") or sf_info.get("pv"))
                        else sanitize_no_dashes(info_comment or f"{SF_NAME} played {san}")
                    )
                    white_cp, white_mate = _to_white_pov(
                        eval_cp,
                        sf_info.get("mate"),
                        board.turn == chess.WHITE,
                    )
                    pv_san = _pv_to_san(board, sf_info.get("pv") or [best_uci])
                    best_san = san
                    used_depth = int(sf_info.get("depth") or depth)

                    fen_history.append(board.fen())
                    board.push(move)
                    moves_uci.append(best_uci)

                    if relay is not None:
                        relay.push_thinking(slug, gid, ply, comment)

                    move_entry = {
                        "ply": ply,
                        "side": side_str,
                        "san": san,
                        "uci": best_uci,
                        "tries": 1,
                        "elapsed_ms": elapsed_ms,
                        "clock_ms": clocks[side_str],
                        "comment": comment,
                        "eval_pov": "white",
                    }
                    if white_cp is not None:
                        move_entry["eval_cp"] = white_cp
                    if white_mate is not None and white_mate != 0:
                        move_entry["mate"] = white_mate
                    if pv_san:
                        move_entry["sf_pv"] = pv_san

                game_dict["moves"].append(move_entry)
                game_dict["fen"] = board.fen()

                track = state["eval_track"].setdefault(gid, {"depth": used_depth, "cp": [], "best": []})
                track["depth"] = used_depth or track.get("depth") or depth
                track["cp"].append(white_cp)
                track["best"].append(best_san)
                if white_cp is not None or white_mate is not None:
                    ann: dict[str, Any] = {
                        "depth": used_depth,
                        "best": best_san,
                        "pv": pv_san,
                        "engine": SF_NAME,
                    }
                    if white_mate is not None and white_mate != 0:
                        ann["mate"] = white_mate
                    elif white_cp is not None:
                        ann["cp"] = white_cp
                    state["analysis"][gid] = ann

                _save_rung_state(state_path, state, counters)
                if relay is not None:
                    relay.push_state(state, retries=1)
            else:
                game_dict["thinking"] = None
                game_dict["result"] = "1/2-1/2"
                game_dict["termination"] = "max plies reached"

            if game_dict["result"] == "*":
                over, res, term = _dead_draw_or_gameover(board)
                game_dict["result"] = res if over else "1/2-1/2"
                game_dict["termination"] = term or "adjudicated draw"

            game_dict["thinking"] = None
            game_dict["status"] = "finished"
            game_dict["end"] = iso_now()
            state["rounds"][-1]["status"] = "finished"

            res = game_dict["result"]
            if (res == "1-0" and queen_is_white) or (res == "0-1" and not queen_is_white):
                wins += 1
            elif res == "1/2-1/2":
                draws += 1
            else:
                losses += 1

            state["ladder"]["players"][QUEEN_NAME]["streak"] = wins
            _save_rung_state(state_path, state, counters)

            pgn_str = _game_to_pgn(game_dict, title, args.base_ms, args.inc_ms)
            pgn_chunks.append(pgn_str)
            with (out_dir / "games.pgn").open("a", encoding="utf-8", newline="\n") as pgn_fh:
                pgn_fh.write(pgn_str + "\n\n")

            gate_status = evaluate_rung_gate(wins, draws, losses, rung_games=args.rung_games)

            if relay is not None:
                relay.push_state(state, retries=2)
                relay.push_archive(
                    _build_archive_summary(
                        state,
                        depth=depth,
                        attempt=attempt,
                        wins=wins,
                        draws=draws,
                        losses=losses,
                        gate=gate_status,
                    ),
                    state,
                    retries=2,
                )

            append_climb_log(
                out_dir,
                "game_finish",
                depth=depth,
                attempt=attempt,
                game_id=gid,
                result=res,
                termination=game_dict["termination"],
                wins=wins,
                draws=draws,
                losses=losses,
                gate=gate_status,
            )

            if gate_status != "IN_PROGRESS":
                break

        state["finished"] = True
        if gate_status == "PASSED":
            state["winner"] = QUEEN_NAME
        elif gate_status == "FAILED":
            state["winner"] = SF_NAME
        state["champion"] = state["winner"]
        _save_rung_state(state_path, state, counters)

        if relay is not None:
            relay.push_state(state, retries=2)
            relay.push_archive(
                _build_archive_summary(
                    state,
                    depth=depth,
                    attempt=attempt,
                    wins=wins,
                    draws=draws,
                    losses=losses,
                    gate=gate_status,
                ),
                state,
                retries=3,
            )

        match_pgn_path = matches_dir / f"{slug}.pgn"
        _atomic_write_text(match_pgn_path, "\n\n".join(pgn_chunks) + "\n")

        append_climb_log(
            out_dir,
            "rung_finish",
            depth=depth,
            attempt=attempt,
            gate=gate_status,
            wins=wins,
            draws=draws,
            losses=losses,
            slug=slug,
        )

        return {
            "slug": slug,
            "depth": depth,
            "attempt": attempt,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "score": wins + 0.5 * draws,
            "gate": gate_status,
            "total_games": total_games,
            "state_path": str(state_path),
            "pgn_path": str(match_pgn_path),
        }
    except BaseException as exc:
        if not state.get("finished"):
            try:
                stop_reason = sanitize_no_dashes(
                    f"Runner stopped unexpectedly: {type(exc).__name__}: {exc}"
                )
                now_iso = iso_now()
                for g in state.get("games", {}).values():
                    if isinstance(g, dict) and g.get("status") in ("live", "running", "pending"):
                        g["thinking"] = None
                        g["status"] = "aborted"
                        if not g.get("result"):
                            g["result"] = "*"
                        if not g.get("termination"):
                            g["termination"] = stop_reason
                        if not g.get("end"):
                            g["end"] = now_iso
                for rnd in state.get("rounds", []):
                    if isinstance(rnd, dict) and rnd.get("status") in ("live", "running", "playing"):
                        rnd["status"] = "aborted"
                state["finished"] = True
                state["abandoned"] = True
                state["stop_reason"] = stop_reason
                if not isinstance(state.get("backend_status"), dict) or state["backend_status"].get("state") != "stopped":
                    state["backend_status"] = {
                        "state": "stopped",
                        "player": QUEEN_NAME,
                        "reason": stop_reason,
                        "updated_epoch_ms": int(time.time() * 1000),
                    }
                _save_rung_state(state_path, state, counters)
                if relay is not None:
                    relay.push_state(state, retries=2)
                append_climb_log(
                    out_dir,
                    "rung_aborted_unexpected",
                    depth=depth,
                    attempt=attempt,
                    slug=slug,
                    error=stop_reason,
                )
            except Exception:
                pass
        raise
    finally:
        sf.close()


def _load_or_init_climb_state(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    climb_state_path = args.out_dir / "state.json"
    if climb_state_path.is_file():
        data = json.loads(climb_state_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data["base_ms"] = args.base_ms
            data["inc_ms"] = args.inc_ms
            data.setdefault("attempt_by_depth", {})
            data.setdefault("steps", [])
            data.setdefault("history", [])
            data.setdefault("total_games", 0)
            return climb_state_path, data
    return climb_state_path, {
        "current_depth": args.start_depth,
        "target_depth": args.target_depth,
        "rung_games": args.rung_games,
        "base_ms": args.base_ms,
        "inc_ms": args.inc_ms,
        "match_number": args.tournament_number - 1,
        "attempt_by_depth": {},
        "total_games": 0,
        "steps": [],
        "history": [],
        "updated_at": iso_now(),
    }


def run_climb(args: argparse.Namespace) -> int:
    """Run the resume-safe depth ladder climb from --start-depth to --target-depth."""
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pid_file = claim_runner_pid(out_dir)

    relay: RelayClient | None = None
    prev_sigterm: Any = None
    sigterm_installed = False
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
        def _on_sigterm(_signum: int, _frame: Any) -> None:
            raise SystemExit("SIGTERM received")

        try:
            prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
            sigterm_installed = True
        except (ValueError, OSError):
            sigterm_installed = False
    try:
        sf_path = resolve_sf_path(args.sf_path)
        if not args.no_relay and (args.relay_url or "").strip():
            relay_token = resolve_relay_token(args.relay_token_file)
            relay = RelayClient(args.relay_url, relay_token)

        climb_state_path, climb_state = _load_or_init_climb_state(args)
        start_mono = time.monotonic()
        current_depth = max(
            args.start_depth,
            int(climb_state.get("current_depth", args.start_depth)),
        )

        while current_depth <= args.target_depth:
            if args.max_play_seconds and (time.monotonic() - start_mono) >= args.max_play_seconds:
                append_climb_log(out_dir, "wall_budget_reached", depth=current_depth)
                return 0

            attempt = int(climb_state["attempt_by_depth"].get(str(current_depth), 0)) + 1
            if args.max_attempts_per_depth > 0 and attempt > args.max_attempts_per_depth:
                append_climb_log(
                    out_dir,
                    "max_attempts_reached",
                    depth=current_depth,
                    max_attempts=args.max_attempts_per_depth,
                )
                return 2

            climb_state["attempt_by_depth"][str(current_depth)] = attempt
            climb_state["match_number"] = int(climb_state.get("match_number", 0)) + 1
            climb_state["current_depth"] = current_depth
            climb_state["updated_at"] = iso_now()
            atomic_write_json(climb_state_path, climb_state)

            summary = run_rung(
                depth=current_depth,
                attempt=attempt,
                match_number=climb_state["match_number"],
                args=args,
                sf_path=sf_path,
                relay=relay,
                steps_history=climb_state.get("steps", []),
                starting_total_games=int(climb_state.get("total_games", 0)),
            )

            climb_state["total_games"] = summary["total_games"]
            climb_state.setdefault("history", []).append(summary)

            if summary["gate"] == "STOPPED_DISCONNECTED":
                climb_state["updated_at"] = iso_now()
                atomic_write_json(climb_state_path, climb_state)
                if args.dry_run_rung:
                    print(json.dumps(summary, indent=2))
                return 4

            if summary["gate"] == "PASSED":
                climb_state.setdefault("steps", []).append(
                    {
                        "depth": current_depth,
                        "attempt": attempt,
                        "wins": summary["wins"],
                        "draws": summary["draws"],
                        "losses": summary["losses"],
                        "score": summary["score"],
                    }
                )
                current_depth += 1
                climb_state["current_depth"] = current_depth
                climb_state["updated_at"] = iso_now()
                atomic_write_json(climb_state_path, climb_state)
                append_climb_log(
                    out_dir,
                    "depth_advanced",
                    from_depth=current_depth - 1,
                    to_depth=current_depth,
                    attempt=attempt,
                )
                if args.dry_run_rung:
                    print(json.dumps(summary, indent=2))
                    return 0
            else:
                climb_state["updated_at"] = iso_now()
                atomic_write_json(climb_state_path, climb_state)
                if args.dry_run_rung:
                    print(json.dumps(summary, indent=2))
                    return 2

        append_climb_log(out_dir, "climb_completed", target_depth=args.target_depth)
        return 0
    finally:
        if sigterm_installed and hasattr(signal, "SIGTERM"):
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except (ValueError, OSError):
                pass
        if relay is not None:
            relay.close()
        try:
            if pid_file.exists() and pid_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
                pid_file.unlink(missing_ok=True)
        except OSError:
            pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-depth", type=int, default=DEFAULT_START_DEPTH)
    parser.add_argument("--target-depth", type=int, default=DEFAULT_TARGET_DEPTH)
    parser.add_argument("--rung-games", type=int, default=DEFAULT_RUNG_GAMES)
    parser.add_argument(
        "--max-attempts-per-depth",
        type=int,
        default=0,
        help="Max BoN attempts per depth (0 = retry indefinitely until Queen wins the rung).",
    )
    parser.add_argument("--base-ms", type=int, default=DEFAULT_BASE_MS)
    parser.add_argument("--inc-ms", type=int, default=DEFAULT_INC_MS)
    parser.add_argument("--max-plies", type=int, default=DEFAULT_MAX_PLIES)
    parser.add_argument("--queen-url", default=None, help="Explicit Queen HTTP server base URL.")
    parser.add_argument(
        "--endpoint-file",
        type=Path,
        default=DEFAULT_ENDPOINT_FILE,
        help="JSON file with Queen 'url' field (re-read between moves and games).",
    )
    parser.add_argument(
        "--queen-token-file",
        type=Path,
        default=DEFAULT_QUEEN_TOKEN_FILE,
        help="File containing X-Queen-Token secret (never printed).",
    )
    parser.add_argument("--queen-timeout", type=float, default=45.0)
    parser.add_argument("--queen-max-tokens", type=int, default=900)
    parser.add_argument(
        "--queen-fast-stop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Queen fast_stop on /move-stream (default True).",
    )
    parser.add_argument(
        "--queen-retries",
        type=int,
        default=2,
        help="Bounded attempts per Queen move on transient HTTP/stream errors.",
    )
    parser.add_argument(
        "--disconnect-retries",
        type=int,
        default=DEFAULT_DISCONNECT_RETRIES,
        help="Bounded reconnect attempts when Queen Colab backend disconnects (default 4).",
    )
    parser.add_argument(
        "--disconnect-retry-wait",
        type=float,
        default=DEFAULT_DISCONNECT_RETRY_WAIT,
        help="Seconds to wait between Queen backend reconnect attempts (default 15.0).",
    )
    parser.add_argument("--sf-path", default=None, help="Path to Stockfish 19 binary.")
    parser.add_argument(
        "--eval-depth",
        type=int,
        default=8,
        help="Shallow SF19 eval depth after Queen moves for left eval bar (0 disables).",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--relay-url", default=DEFAULT_RELAY_URL)
    parser.add_argument(
        "--relay-token-file",
        type=Path,
        default=None,
        help="Relay ingest token file (auto-detected from out/aichess-push/tunnel.cmd when omitted).",
    )
    parser.add_argument("--no-relay", action="store_true", help="Disable pushing to relay.")
    parser.add_argument("--tournament-number", type=int, default=100)
    parser.add_argument("--max-play-seconds", type=int, default=None)
    parser.add_argument("--dry-run-rung", action="store_true", help="Play one rung and exit.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.rung_games < 1:
        parser.error("--rung-games must be >= 1")
    if args.start_depth < 1 or args.target_depth < args.start_depth:
        parser.error("--target-depth must be >= --start-depth >= 1")
    if args.disconnect_retries < 0:
        parser.error("--disconnect-retries must be >= 0")
    if args.disconnect_retry_wait < 0:
        parser.error("--disconnect-retry-wait must be >= 0")
    return run_climb(args)


if __name__ == "__main__":
    raise SystemExit(main())
