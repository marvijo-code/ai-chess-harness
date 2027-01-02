#!/usr/bin/env python3
"""Stockfish 19 Depth 4 -> 9 Best-of-3 No-Loss Ladder Runner for ai_natural_neon.

Plays ai_natural_neon against Stockfish 19 at fixed depths from --start-depth
up to --target-depth using a strict Best-of-3 No-Loss gate, emits live
marvijo.com/ai-chess tournament state + ThinkingFile streams after every move,
archives match PGNs, and runs post-game reflection via ai_natural_neon_reflect.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import os
import queue
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import chess
import chess.pgn

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import ai_natural_neon_reflect as reflector  # noqa: E402

ROOT = TOOLS_DIR.parent
DEFAULT_ENGINE_CMD_WIN = ROOT / "engines" / "ai-natural-neon" / "ai-natural-neon.cmd"
DEFAULT_ENGINE_CMD_SH = ROOT / "engines" / "ai-natural-neon" / "ai-natural-neon.sh"
DEFAULT_LIVE_DIR = ROOT / "out" / "live"
DEFAULT_MATCHES_DIR = ROOT / "out" / "ai-natural-neon-matches"
DEFAULT_CLIMB_DIR = ROOT / "out" / "ai-natural-neon-climb"
DEFAULT_MEMORY_REPO = ROOT / "out" / "ai-natural-neon-memory"
PUBLIC_API_URL = "https://marvijo.com/api/aichess"
_LINUX_SF19_FALLBACK = Path("/home/marvijo/sf19/stockfish/stockfish-linux-x86-64-universal")
TELEGRAM_SCRIPT = Path(r"C:\dev\ai-tools\agent-skills\telegram-notify\scripts\send_telegram.py")

NEON_NAME = "ai_natural_neon"
SF_NAME = "Stockfish 19"

QUOTA_LIMIT_RE = re.compile(
    r"(?:FreeUsageLimitError|GoUsageLimitError|free usage limit reached|usage limit reached|rate[ -]?limit|quota exceeded|insufficient_quota|out of credits|http\s*429|\b429\b)",
    re.IGNORECASE,
)


def _is_quota_limit_text(text: str) -> bool:
    return bool(QUOTA_LIMIT_RE.search(text or ""))


def iso_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def compute_depth_movetime_ms(
    base_movetime_ms: int,
    depth: int,
    *,
    start_depth: int = 4,
    step_ms: int = 0,
    cap_ms: int = 10000,
) -> int:
    """Compute depth-scaled movetime in ms, capped sensibly for higher depths."""
    base = max(1, int(base_movetime_ms))
    if step_ms <= 0:
        return base
    delta_depths = max(0, int(depth) - int(start_depth))
    effective_cap = max(base, int(cap_ms))
    return min(effective_cap, base + delta_depths * int(step_ms))


def _append_climb_log(climb_dir: Path, event: str, **fields: object) -> None:
    """Append a structured milestone line to climb.log and flush immediately."""
    climb_dir.mkdir(parents=True, exist_ok=True)
    log_path = climb_dir / "climb.log"
    parts = [f"[{iso_now()}]", event]
    for k, v in fields.items():
        val_str = str(v).replace("\n", " ").strip()
        parts.append(f"{k}={val_str}")
    line = " ".join(parts) + "\n"
    with log_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(line)
        fh.flush()


def evaluate_bo3_match(wins: int, draws: int, losses: int) -> str:
    """Evaluate Best-of-3 No-Loss match status.

    - Any loss fails immediately ("FAILED").
    - Two wins with zero losses clinches immediately ("PASSED").
    - After 3 games, passes iff losses == 0 and wins > 0 ("PASSED"), else "FAILED".
    - Otherwise "IN_PROGRESS".
    """
    if losses > 0:
        return "FAILED"
    if wins >= 2:
        return "PASSED"
    if wins + draws + losses >= 3:
        return "PASSED" if wins > 0 else "FAILED"
    return "IN_PROGRESS"


def resolve_engine_cmd(explicit: str | None) -> list[str]:
    if explicit:
        return shlex.split(explicit, posix=(os.name != "nt"))
    if os.name == "nt" and DEFAULT_ENGINE_CMD_WIN.is_file():
        return [str(DEFAULT_ENGINE_CMD_WIN)]
    if DEFAULT_ENGINE_CMD_SH.is_file():
        if os.name != "nt" and not os.access(DEFAULT_ENGINE_CMD_SH, os.X_OK):
            return ["bash", str(DEFAULT_ENGINE_CMD_SH)]
        return [str(DEFAULT_ENGINE_CMD_SH)]
    return [str(DEFAULT_ENGINE_CMD_WIN if os.name == "nt" else DEFAULT_ENGINE_CMD_SH)]


def resolve_sf_path(explicit: str | None) -> str:
    if explicit:
        return explicit
    candidates = [
        ROOT / "out" / "sf19" / "sf19-path.txt",
        Path(r"C:\dev\chess-harness-codex\out\sf19\sf19-path.txt"),
    ]
    for cfg_path in candidates:
        if cfg_path.is_file():
            raw = cfg_path.read_text(encoding="utf-8").strip()
            if raw and Path(raw).is_file():
                return raw
    if _LINUX_SF19_FALLBACK.is_file():
        return str(_LINUX_SF19_FALLBACK)
    return "stockfish"


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    data = json.dumps(payload, indent=1)
    tmp.write_text(data, encoding="utf-8", newline="\n")
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    path.write_text(data, encoding="utf-8", newline="\n")


def write_pointer(live_dir: Path, state_path: Path, state: dict) -> Path:
    pointer = live_dir / "current.json"
    payload = {
        "state_path": str(Path(state_path).resolve()),
        "id": state["id"],
        "number": state.get("number"),
        "title": state.get("title"),
        "updated_epoch_ms": int(time.time() * 1000),
    }
    atomic_write_json(pointer, payload)
    return pointer


def send_telegram_milestone(message: str) -> None:
    if not TELEGRAM_SCRIPT.is_file():
        return
    try:
        subprocess.run(
            [sys.executable, str(TELEGRAM_SCRIPT), "--text", message],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        pass


class RelayClient:
    """Minimal HTTP relay client for streaming state, thinking traces, and archives."""

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        respect_active: bool = True,
        grace_seconds: float = 300.0,
        public_api_url: str = PUBLIC_API_URL,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token.strip()
        self.respect_active = bool(respect_active)
        self.grace_seconds = float(grace_seconds)
        self.public_api_url = public_api_url.rstrip("/")
        self._lock = threading.Lock()
        self._last_check_ts = 0.0
        self._blocked_by_other = False
        self._blocked_tid: str | None = None
        self._local_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _open(self, req: urllib.request.Request, timeout: float):
        host = (urllib.parse.urlparse(req.full_url).hostname or "").lower()
        if host in ("127.0.0.1", "localhost", "::1"):
            return self._local_opener.open(req, timeout=timeout)
        return urllib.request.urlopen(req, timeout=timeout)

    def _get_json(self, url: str, timeout: float = 6.0) -> dict | None:
        req = urllib.request.Request(
            url,
            method="GET",
            headers={"Accept": "application/json", "User-Agent": "neon-climb-runner/1.0"},
        )
        try:
            with self._open(req, timeout=timeout) as resp:
                raw = resp.read()
                if raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                data = json.loads(raw.decode("utf-8"))
                return data if isinstance(data, dict) else None
        except Exception:
            return None

    def probe_max_tournament_number(self) -> int:
        candidates: list[str] = [f"{self.base_url}/api/tournaments"]
        pub_url = f"{self.public_api_url}/api/tournaments"
        if pub_url not in candidates:
            candidates.append(pub_url)
        best = 0
        for url in candidates:
            data = self._get_json(url, timeout=6.0)
            rows = data.get("tournaments") if isinstance(data, dict) else None
            if not isinstance(rows, list):
                continue
            for row in rows:
                if isinstance(row, dict) and isinstance(row.get("number"), (int, float)):
                    best = max(best, int(row["number"]))
            return best
        return best

    def _is_remote_tournament_done(self, tid: str) -> bool:
        st = self._get_json(f"{self.public_api_url}/api/tournament", timeout=6.0)
        if not isinstance(st, dict):
            return False
        if st.get("id") and str(st.get("id")) != str(tid):
            return False
        return bool(st.get("finished")) or bool(st.get("abandoned"))

    def can_publish(self, own_slug: str, force_check: bool = False) -> bool:
        if not self.respect_active:
            return True
        with self._lock:
            now = time.monotonic()
            if not force_check and (now - self._last_check_ts) < 15.0:
                return not self._blocked_by_other
            self._last_check_ts = now
            data = self._get_json(f"{self.base_url}/healthz", timeout=6.0)
            if data is None:
                print("[relay] /healthz probe failed; skipping push for safety", flush=True)
                self._blocked_by_other = True
                return False

            tid = data.get("tournament_id")
            age = data.get("state_age_s")
            if tid and str(tid) != own_slug and age is not None and float(age) < self.grace_seconds:
                if bool(data.get("finished")) or bool(data.get("abandoned")) or self._is_remote_tournament_done(str(tid)):
                    print(
                        f"[relay] Previous tournament {tid} is finished/abandoned "
                        f"(updated {float(age):.0f}s ago); taking relay live.",
                        flush=True,
                    )
                    self._blocked_by_other = False
                    self._blocked_tid = None
                    return True
                if not self._blocked_by_other or self._blocked_tid != str(tid):
                    print(
                        f"[relay] Polite guard active: {tid} updated {float(age):.0f}s ago "
                        f"(< {int(self.grace_seconds)}s). Skipping relay push.",
                        flush=True,
                    )
                self._blocked_by_other = True
                self._blocked_tid = str(tid)
                return False

            if self._blocked_by_other:
                print("[relay] Active tournament finished/idle; taking relay live now.", flush=True)
            self._blocked_by_other = False
            self._blocked_tid = None
            return True

    def _post(self, path: str, data: bytes, headers: dict[str, str], timeout: float) -> tuple[int, str]:
        req_headers = {"X-Ingest-Token": self.token, **headers}
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers=req_headers,
            method="POST",
        )
        try:
            with self._open(req, timeout=timeout) as resp:
                return resp.status, resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            return exc.code, body

    def push_thinking(self, tid: str, game_id: str, ply: int, text: str) -> bool:
        if not text or not self.can_publish(tid):
            return False
        try:
            payload = json.dumps(
                {"tournament_id": tid, "game": game_id, "ply": ply, "text": text, "from": 0},
                ensure_ascii=False,
            ).encode("utf-8")
            code, _ = self._post(
                "/ingest/thinking",
                payload,
                {"Content-Type": "application/json"},
                timeout=3.0,
            )
            return 200 <= code < 300
        except Exception:
            return False

    def push_state(self, state: dict, retries: int = 1) -> bool:
        own_slug = str(state.get("id") or "")
        force = bool(state.get("finished"))
        if not self.can_publish(own_slug, force_check=force):
            return False
        raw = json.dumps(state, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        packed = gzip.compress(raw, 6)
        for attempt in range(max(1, retries)):
            try:
                code, _ = self._post(
                    "/ingest/state",
                    packed,
                    {"Content-Type": "application/json", "Content-Encoding": "gzip"},
                    timeout=5.0,
                )
                if 200 <= code < 300:
                    return True
            except Exception:
                pass
            if attempt + 1 < retries:
                time.sleep(0.5)
        return False

    def push_archive(self, summary: dict, state: dict, retries: int = 3) -> bool:
        # /ingest/archive does not touch the live slot, so always persist finished archives.
        raw = json.dumps({"summary": summary, "state": state}, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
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
                time.sleep(1.0)
        return False


def _pv_to_san(board: chess.Board, pv_uci: list[str], limit: int = 8) -> str:
    scratch = board.copy(stack=False)
    sans: list[str] = []
    for u in pv_uci[:limit]:
        try:
            mv = chess.Move.from_uci(u)
            if mv not in scratch.legal_moves:
                break
            sans.append(scratch.san(mv))
            scratch.push(mv)
        except ValueError:
            break
    return " ".join(sans) if sans else " ".join(pv_uci[:limit])


def _format_sf19_comment(
    board: chess.Board,
    depth: int,
    info: dict,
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
    return (
        f"Engine: Stockfish 19 (sf_19, Threads=1, Hash=128, Depth {depth})\n"
        f"Search: depth={sf_depth} | nodes={nodes} | nps={nps} | {elapsed_ms} ms\n"
        f"Eval: {eval_str}\n"
        f"PV: {pv_san}\n"
        f"Decision: {san} ({best_uci})"
    )


class UciClient:
    """Minimal synchronous UCI process wrapper with ThinkingFile & eval parsing."""

    def __init__(
        self,
        cmd: list[str],
        name: str,
        is_sf: bool = False,
        options: dict[str, str] | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.cmd = cmd
        self.name = name
        self.is_sf = is_sf
        self.options = dict(options or {})
        self.last_info: dict = {}
        proc_env = {**os.environ, **env} if env is not None else None
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=proc_env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self._reader_thread = threading.Thread(
            target=self._pump_stdout,
            name=f"uci-reader-{self.name}",
            daemon=True,
        )
        self._reader_thread.start()
        self._handshake()

    def _pump_stdout(self) -> None:
        if self.proc.stdout is None:
            self._stdout_queue.put(None)
            return
        try:
            for line in self.proc.stdout:
                self._stdout_queue.put(line)
        except Exception:
            pass
        finally:
            self._stdout_queue.put(None)

    def send(self, line: str) -> None:
        if self.proc.stdin is None or self.proc.poll() is not None:
            raise RuntimeError(f"UCI process {self.name} is not running")
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _read_until(self, token: str, timeout: float = 30.0) -> list[str]:
        lines: list[str] = []
        deadline = time.monotonic() + max(0.05, float(timeout))
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"{self.name} timed out waiting for {token}")
            try:
                raw = self._stdout_queue.get(timeout=min(remaining, 0.25))
            except queue.Empty:
                if self.proc.poll() is not None and self._stdout_queue.empty():
                    raise RuntimeError(f"{self.name} exited before {token}")
                continue
            if raw is None:
                raise RuntimeError(f"{self.name} closed stdout before {token}")
            line = raw.rstrip("\r\n")
            lines.append(line)
            if line == token or line.startswith(token + " "):
                return lines

    def _handshake(self) -> None:
        self.send("uci")
        self._read_until("uciok", timeout=20.0)
        if self.is_sf:
            self.send("setoption name Threads value 1")
            self.send("setoption name Hash value 128")
            self.send("setoption name UCI_ShowWDL value true")
        for opt_name, opt_val in self.options.items():
            if opt_val != "":
                self.send(f"setoption name {opt_name} value {opt_val}")
        self.send("isready")
        self._read_until("readyok", timeout=30.0)

    def new_game(self) -> None:
        self.send("ucinewgame")
        self.send("isready")
        self._read_until("readyok", timeout=20.0)

    def set_thinking_file(self, path: Path) -> None:
        if not self.is_sf:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.send(f"setoption name ThinkingFile value {path}")

    def go(self, fen: str, moves_uci: list[str], go_cmd: str, timeout: float = 60.0) -> tuple[str, int | None, str]:
        """Run position + go; returns (bestmove_uci, eval_cp, info_comment)."""
        if moves_uci:
            self.send(f"position fen {fen} moves {' '.join(moves_uci)}")
        else:
            self.send(f"position fen {fen}")
        self.send(go_cmd)
        lines = self._read_until("bestmove", timeout=timeout)
        bestmove = ""
        eval_cp: int | None = None
        notes: list[str] = []
        parsed_info: dict = {}
        thinking_b64 = ""
        for ln in lines:
            if ln.startswith("info string THINKING_B64 "):
                thinking_b64 = ln[len("info string THINKING_B64 "):].strip()
            elif ln.startswith("info string "):
                notes.append(ln[len("info string "):].strip())
            elif ln.startswith("info "):
                parts = ln.split()
                i = 1
                while i < len(parts):
                    tok = parts[i]
                    if tok in ("depth", "nodes", "nps", "time") and i + 1 < len(parts):
                        try:
                            parsed_info[tok] = int(parts[i + 1])
                        except ValueError:
                            pass
                        i += 2
                    elif tok == "score" and i + 2 < len(parts):
                        kind, val = parts[i + 1], parts[i + 2]
                        try:
                            if kind == "cp":
                                eval_cp = int(val)
                                parsed_info["cp"] = eval_cp
                                parsed_info.pop("mate", None)
                            elif kind == "mate":
                                mval = int(val)
                                eval_cp = 10000 if mval > 0 else -10000
                                parsed_info["mate"] = mval
                                parsed_info.pop("cp", None)
                        except ValueError:
                            pass
                        i += 3
                    elif tok == "wdl" and i + 3 < len(parts):
                        try:
                            parsed_info["wdl"] = (int(parts[i + 1]), int(parts[i + 2]), int(parts[i + 3]))
                        except ValueError:
                            pass
                        i += 4
                    elif tok == "pv" and i + 1 < len(parts):
                        parsed_info["pv"] = parts[i + 1:]
                        break
                    else:
                        i += 1
            elif ln.startswith("bestmove "):
                tokens = ln.split()
                if len(tokens) >= 2:
                    bestmove = tokens[1]

        if thinking_b64:
            try:
                parsed_info["thinking_text"] = base64.b64decode(thinking_b64).decode("utf-8", errors="replace")
            except Exception:
                pass
        self.last_info = parsed_info
        return bestmove, eval_cp, " | ".join(notes[-2:])

    def close(self, timeout: float = 3.0) -> None:
        try:
            if self.proc.poll() is None:
                self.send("quit")
                self.proc.wait(timeout=max(0.05, float(timeout)))
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def default_engine_factory(cmd: list[str], name: str, is_sf: bool = False) -> UciClient:
    return UciClient(cmd, name=name, is_sf=is_sf)


def _points_for(result: str) -> tuple[float, float]:
    if result == "1-0":
        return 1.0, 0.0
    if result == "0-1":
        return 0.0, 1.0
    if result == "1/2-1/2":
        return 0.5, 0.5
    return 0.0, 0.0


def _build_standings(games: dict[str, dict]) -> list[dict]:
    table: dict[str, dict] = {}
    for name in (NEON_NAME, SF_NAME):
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


def _read_thinking_tail(path: Path, limit: int = 400) -> str:
    if not path.is_file():
        return ""
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
    if len(text) <= limit:
        return text
    return text[-limit:].strip()


def _save_state(live_dir: Path, state_path: Path, state: dict) -> None:
    state["standings"] = _build_standings(state["games"])
    state["updated_at"] = iso_now()
    state["updated_epoch_ms"] = int(time.time() * 1000)
    atomic_write_json(state_path, state)
    write_pointer(live_dir, state_path, state)


def _game_to_pgn(game_dict: dict, event: str) -> str:
    pgn_game = chess.pgn.Game()
    pgn_game.headers["Event"] = event
    pgn_game.headers["Site"] = "Local Bo3 Ladder"
    pgn_game.headers["Date"] = datetime.now(timezone.utc).strftime("%Y.%m.%d")
    pgn_game.headers["Round"] = str(game_dict.get("round", 1))
    pgn_game.headers["White"] = game_dict["white"]
    pgn_game.headers["Black"] = game_dict["black"]
    pgn_game.headers["Result"] = game_dict.get("result", "*")
    if game_dict.get("termination"):
        pgn_game.headers["Termination"] = game_dict["termination"]
    if game_dict.get("stockfish_depth"):
        pgn_game.headers["StockfishDepth"] = str(game_dict["stockfish_depth"])
    node = pgn_game
    board = chess.Board()
    for m in game_dict.get("moves") or []:
        move = chess.Move.from_uci(m["uci"])
        node = node.add_variation(move)
        if m.get("comment"):
            node.comment = m["comment"]
        board.push(move)
    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=True)
    return pgn_game.accept(exporter)


def _dead_draw_or_gameover(board: chess.Board) -> tuple[bool, str, str]:
    """Check FIDE game-over conditions. Returns (over, result, termination)."""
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


def run_bo3_match(
    *,
    depth: int,
    attempt: int,
    match_number: int,
    target_depth: int,
    engine_cmd: list[str],
    sf_path: str,
    live_dir: Path = DEFAULT_LIVE_DIR,
    matches_dir: Path = DEFAULT_MATCHES_DIR,
    climb_dir: Path = DEFAULT_CLIMB_DIR,
    memory_repo: Path = DEFAULT_MEMORY_REPO,
    engine_dir: Path = reflector.DEFAULT_ENGINE_DIR,
    movetime_ms: int = 3000,
    clock_ms: int | None = None,
    inc_ms: int = 0,
    max_plies: int = 300,
    steps_history: list[dict] | None = None,
    engine_factory: Callable[..., UciClient] = default_engine_factory,
    run_reflect: bool = True,
    relay_client: RelayClient | None = None,
    neon_options: dict[str, str] | None = None,
    neon_env: dict[str, str] | None = None,
) -> dict:
    """Play a Best-of-3 no-loss match at `depth` against Stockfish 19."""
    ts = int(time.time())
    slug = f"aichess-neon-d{depth}-a{attempt}-{ts}"
    state_path = live_dir / f"{slug}-tournament.json"
    title = f"{NEON_NAME} vs {SF_NAME} - Depth {depth} (Bo3 Attempt {attempt})"

    neon_model_id = (
        (neon_env or {}).get("AI_NATURAL_NEON_MODEL", "").strip()
        or os.environ.get("AI_NATURAL_NEON_MODEL", "").strip()
        or "opencode/hy4-flash-free"
    )
    init_clock = int(clock_ms) if clock_ms is not None else 600000
    state: dict = {
        "id": slug,
        "number": match_number,
        "title": title,
        "format": "match",
        "players": [
            {
                "name": NEON_NAME,
                "provider": "neon",
                "model": f"ai_natural_neon (Reasoning LLM - {neon_model_id})",
            },
            {
                "name": SF_NAME,
                "provider": "uci",
                "model": "stockfish-19 (Threads=1, Hash=128)",
            },
        ],
        "standings": [],
        "ladder": {
            "player": SF_NAME,
            "start_depth": depth,
            "wins_to_step": 2,
            "players": {
                NEON_NAME: {
                    "depth": depth,
                    "streak": 0,
                    "target": target_depth,
                    "steps": list(steps_history or []),
                }
            },
        },
        "config": {
            "timeControlMs": init_clock,
            "incrementMs": inc_ms,
            "maxAttempts": 1,
            "startElo": 1500,
            "eloK": 32,
            "rounds": 3,
            "forever": {"memoryRepo": str(memory_repo.resolve())},
        },
        "current_round": 1,
        "rounds": [],
        "games": {},
        "games_total": 3,
        "finished": False,
        "abandoned": False,
        "winner": None,
        "champion": None,
        "runner_up": None,
        "analysis_engine": None,
        "annotation_engine": None,
        "commentary": False,
        "live_url": f"https://marvijo.com/ai-chess?id={slug}",
        "created_at": iso_now(),
        "updated_at": iso_now(),
        "updated_epoch_ms": int(time.time() * 1000),
    }

    if (neon_options or neon_env) and engine_factory is default_engine_factory:
        neon = UciClient(engine_cmd, NEON_NAME, is_sf=False, options=neon_options, env=neon_env)
    else:
        neon = engine_factory(engine_cmd, NEON_NAME, is_sf=False)
    sf = engine_factory([sf_path], SF_NAME, is_sf=True)

    wins = draws = losses = 0
    gate_status = "IN_PROGRESS"
    quota_limited = False
    quota_error = ""
    pgn_chunks: list[str] = []
    reflections: list[dict] = []

    def _build_archive_summary() -> dict:
        finished_games = sum(1 for g in state["games"].values() if g.get("status") == "finished")
        return {
            "id": slug,
            "number": state.get("number"),
            "title": title,
            "finished": bool(state.get("finished")),
            "champion": state.get("champion"),
            "runner_up": state.get("runner_up"),
            "players": [NEON_NAME, SF_NAME],
            "games": finished_games,
            "rounds": len(state["rounds"]),
            "created_at": state.get("created_at"),
            "updated_at": state.get("updated_at"),
            "updated_epoch_ms": state.get("updated_epoch_ms"),
            "depth": depth,
            "attempt": attempt,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "gate": gate_status,
        }

    try:
        _append_climb_log(
            climb_dir,
            "attempt_start",
            depth=depth,
            attempt=attempt,
            match_number=match_number,
            movetime_ms=movetime_ms,
            slug=slug,
        )
        neon_first_white = (attempt % 2 == 1)
        for game_idx in range(1, 4):
            gid = f"r{game_idx}b1"
            neon_is_white = neon_first_white if (game_idx % 2 == 1) else (not neon_first_white)
            white_name = NEON_NAME if neon_is_white else SF_NAME
            black_name = SF_NAME if neon_is_white else NEON_NAME

            state["current_round"] = game_idx
            state["rounds"].append(
                {
                    "round": game_idx,
                    "status": "live",
                    "pairings": [{"game_id": gid, "white": white_name, "black": black_name}],
                }
            )
            game_dict: dict = {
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
                "clocks": {"white": init_clock, "black": init_clock},
                "start": iso_now(),
                "stockfish_depth": depth,
            }
            state["games"][gid] = game_dict
            _save_state(live_dir, state_path, state)
            if relay_client is not None:
                relay_client.push_state(state, retries=2)
            _append_climb_log(
                climb_dir,
                "game_start",
                depth=depth,
                attempt=attempt,
                game_id=gid,
                round=game_idx,
                white=white_name,
                black=black_name,
            )

            neon.new_game()
            sf.new_game()

            board = chess.Board()
            moves_uci: list[str] = []
            clocks = {"white": init_clock, "black": init_clock}

            for ply in range(1, max_plies + 1):
                over, res, term = _dead_draw_or_gameover(board)
                if over:
                    game_dict["result"] = res
                    game_dict["termination"] = term
                    break

                side_str = "white" if board.turn == chess.WHITE else "black"
                is_neon_turn = (board.turn == chess.WHITE and neon_is_white) or (
                    board.turn == chess.BLACK and not neon_is_white
                )
                mover = neon if is_neon_turn else sf

                think_file = live_dir / f"{slug}-{gid}-ply{ply}.thinking.txt"
                if is_neon_turn:
                    neon.set_thinking_file(think_file)
                    if clock_ms is not None:
                        go_cmd = f"go wtime {clocks['white']} btime {clocks['black']} winc {inc_ms} binc {inc_ms}"
                    else:
                        go_cmd = f"go movetime {movetime_ms}"
                else:
                    go_cmd = f"go depth {depth}"

                t0 = time.monotonic()
                go_timeout_s = max(180.0, (movetime_ms / 1000.0) * 3.5 + 30.0) if is_neon_turn else 120.0
                try:
                    best_uci, eval_cp, info_comment = mover.go(
                        chess.STARTING_FEN, moves_uci, go_cmd, timeout=go_timeout_s
                    )
                    elapsed_ms = int((time.monotonic() - t0) * 1000)
                except Exception as exc:
                    elapsed_ms = int((time.monotonic() - t0) * 1000)
                    err_text = f"{exc}\n{_read_thinking_tail(think_file, limit=600)}" if is_neon_turn else str(exc)
                    if is_neon_turn and _is_quota_limit_text(err_text):
                        quota_limited = True
                        quota_error = _read_thinking_tail(think_file, limit=300) or str(exc)
                        game_dict["quota_limited"] = True
                        game_dict["termination"] = "provider usage limit reached"
                    else:
                        game_dict["termination"] = f"engine error ({exc})"
                    game_dict["result"] = "0-1" if side_str == "white" else "1-0"
                    break

                try:
                    move = chess.Move.from_uci(best_uci)
                except ValueError:
                    move = chess.Move.null()

                if move not in board.legal_moves:
                    if is_neon_turn:
                        think_tail = _read_thinking_tail(think_file, limit=600)
                        if _is_quota_limit_text(f"{think_tail}\n{info_comment}"):
                            quota_limited = True
                            quota_error = think_tail or info_comment
                            game_dict["quota_limited"] = True
                            game_dict["termination"] = "provider usage limit reached"
                        else:
                            game_dict["termination"] = f"illegal move {best_uci!r}"
                    else:
                        game_dict["termination"] = f"illegal move {best_uci!r}"
                    game_dict["result"] = "0-1" if side_str == "white" else "1-0"
                    break

                if clock_ms is not None:
                    clocks[side_str] = max(0, clocks[side_str] - elapsed_ms + inc_ms)
                    game_dict["clocks"] = dict(clocks)

                san = board.san(move)
                mover_info = dict(getattr(mover, "last_info", {}) or {})
                if is_neon_turn:
                    thought = _read_thinking_tail(think_file, limit=16000)
                    if not thought:
                        thought = mover_info.get("thinking_text") or ""
                    comment = thought or info_comment
                else:
                    if mover_info.get("depth") or mover_info.get("pv"):
                        comment = _format_sf19_comment(board, depth, mover_info, san, best_uci, elapsed_ms)
                    else:
                        comment = info_comment

                board.push(move)
                moves_uci.append(best_uci)

                # PR #90 viewer contract: comments starting with `Engine: ` carry side-to-move POV
                # eval_cp; legacy comments without `Engine: ` carry White-POV eval_cp.
                uses_side_pov = bool(re.match(r"^\s*Engine:\s", comment or "", re.MULTILINE))
                if eval_cp is not None and side_str == "black" and not uses_side_pov:
                    eval_cp = -eval_cp

                move_entry: dict = {
                    "ply": ply,
                    "side": side_str,
                    "san": san,
                    "uci": best_uci,
                    "tries": 1,
                    "elapsed_ms": elapsed_ms,
                    "comment": comment,
                    "eval_cp": eval_cp,
                    "eval_pov": "side" if uses_side_pov else "white",
                }
                if mover_info.get("mate") is not None:
                    mate_val = int(mover_info["mate"])
                    if side_str == "black" and not uses_side_pov:
                        mate_val = -mate_val
                    move_entry["mate"] = mate_val
                game_dict["moves"].append(move_entry)
                game_dict["fen"] = board.fen()
                _save_state(live_dir, state_path, state)
                if relay_client is not None:
                    relay_client.push_thinking(slug, gid, ply, comment)
                    relay_client.push_state(state, retries=1)
            else:
                game_dict["result"] = "1/2-1/2"
                game_dict["termination"] = "max plies reached"

            if game_dict["result"] == "*":
                over, res, term = _dead_draw_or_gameover(board)
                game_dict["result"] = res if over else "1/2-1/2"
                game_dict["termination"] = term or "adjudicated draw"

            game_dict["status"] = "finished"
            game_dict["end"] = iso_now()
            state["rounds"][-1]["status"] = "finished"

            res = game_dict["result"]
            if (res == "1-0" and neon_is_white) or (res == "0-1" and not neon_is_white):
                wins += 1
            elif res == "1/2-1/2":
                draws += 1
            else:
                losses += 1

            state["ladder"]["players"][NEON_NAME]["streak"] = wins
            _save_state(live_dir, state_path, state)
            _append_climb_log(
                climb_dir,
                "game_finish",
                depth=depth,
                attempt=attempt,
                game_id=gid,
                result=res,
                termination=game_dict["termination"],
                wins=wins,
                draws=draws,
                losses=losses,
            )

            pgn_str = _game_to_pgn(game_dict, title)
            pgn_chunks.append(pgn_str)

            if run_reflect:
                rep_path = climb_dir / f"{slug}-{gid}-reflect.json"
                rep = reflector.reflect_on_game(
                    pgn_str,
                    game_id=gid,
                    telemetry_moves=game_dict["moves"],
                    engine_side="white" if neon_is_white else "black",
                    termination=game_dict["termination"],
                    result=res,
                    depth=depth,
                    engine_dir=engine_dir,
                    memory_repo=memory_repo,
                    report_path=rep_path,
                )
                reflections.append(
                    {
                        "game_id": gid,
                        "weaknesses": len(rep.weaknesses),
                        "tools_created": rep.tools_created,
                        "tools_updated": rep.tools_updated,
                        "report_path": str(rep_path),
                    }
                )

            gate_status = evaluate_bo3_match(wins, draws, losses)
            if gate_status != "IN_PROGRESS":
                break

        state["finished"] = True
        if gate_status == "PASSED":
            state["winner"] = NEON_NAME
        elif gate_status == "FAILED":
            state["winner"] = SF_NAME
        state["champion"] = state["winner"]
        state["runner_up"] = (
            SF_NAME if state["winner"] == NEON_NAME else (NEON_NAME if state["winner"] == SF_NAME else None)
        )
        _save_state(live_dir, state_path, state)
        if relay_client is not None:
            relay_client.push_state(state, retries=2)
            relay_client.push_archive(_build_archive_summary(), state, retries=3)

        matches_dir.mkdir(parents=True, exist_ok=True)
        match_pgn_path = matches_dir / f"{slug}.pgn"
        match_pgn_path.write_text("\n\n".join(pgn_chunks) + "\n", encoding="utf-8")
        _append_climb_log(
            climb_dir,
            "attempt_finish",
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
            "gate": gate_status,
            "quota_limited": quota_limited,
            "quota_error": quota_error,
            "state_path": str(state_path),
            "pgn_path": str(match_pgn_path),
            "reflections": reflections,
        }
    except (KeyboardInterrupt, SystemExit) as exc:
        for game in state["games"].values():
            if game.get("status") != "finished":
                game["status"] = "stopped"
                if not game.get("termination"):
                    game["termination"] = "interrupted"
                game["end"] = iso_now()
        for rnd in state["rounds"]:
            if rnd.get("status") == "live":
                rnd["status"] = "stopped"
        state["finished"] = True
        state["abandoned"] = True
        _save_state(live_dir, state_path, state)
        if relay_client is not None:
            relay_client.push_state(state, retries=2)
            relay_client.push_archive(_build_archive_summary(), state, retries=3)
        _append_climb_log(
            climb_dir,
            "attempt_aborted",
            depth=depth,
            attempt=attempt,
            slug=slug,
            reason=type(exc).__name__,
        )
        raise
    finally:
        neon.close()
        sf.close()


def _build_relay_client(args: argparse.Namespace) -> RelayClient | None:
    if getattr(args, "no_relay", False):
        return None
    relay_url = (args.relay_url or os.environ.get("AICHESS_RELAY_URL", "")).strip()
    token_file = (args.ingest_token_file or os.environ.get("AICHESS_INGEST_TOKEN_FILE", "")).strip()
    if not relay_url:
        return None
    if not token_file:
        raise ValueError("--relay-url requires --ingest-token-file (or AICHESS_INGEST_TOKEN_FILE)")
    token = Path(token_file).read_text(encoding="utf-8").strip()
    return RelayClient(
        relay_url,
        token,
        respect_active=bool(getattr(args, "respect_active_tournament", True)),
        grace_seconds=float(getattr(args, "active_grace_seconds", 300.0)),
    )


def _build_neon_env(args: argparse.Namespace) -> dict[str, str]:
    env: dict[str, str] = {}
    if getattr(args, "backend", None):
        env["AI_NATURAL_NEON_BACKEND"] = str(args.backend).strip()
    if getattr(args, "model", None):
        env["AI_NATURAL_NEON_MODEL"] = str(args.model).strip()
    if getattr(args, "effort", None):
        env["AI_NATURAL_NEON_EFFORT"] = str(args.effort).strip()
    return env


def _build_neon_options(args: argparse.Namespace) -> dict[str, str]:
    opts: dict[str, str] = {}
    if getattr(args, "lc0_path", None):
        opts["Lc0Path"] = args.lc0_path
    if getattr(args, "lc0_weights", None):
        opts["WeightsFile"] = args.lc0_weights
    if getattr(args, "lc0_threads", None) is not None:
        opts["Lc0Threads"] = str(args.lc0_threads)
    if getattr(args, "kotov_candidates", None) is not None:
        opts["KotovCandidates"] = str(args.kotov_candidates)
    if getattr(args, "kotov_depth", None) is not None:
        opts["KotovDepth"] = str(args.kotov_depth)
    if getattr(args, "kotov_max_nodes", None) is not None:
        opts["KotovMaxNodes"] = str(args.kotov_max_nodes)
    return opts


def _next_attempt_for_depth(climb_state: dict, depth: int) -> int:
    key = str(depth)
    stored_map = climb_state.get("attempts_by_depth")
    stored = int(stored_map.get(key, 0)) if isinstance(stored_map, dict) else 0
    hist_max = 0
    for item in climb_state.get("history") or []:
        if isinstance(item, dict) and int(item.get("depth", -1)) == depth:
            hist_max = max(hist_max, int(item.get("attempt", 0)))
    return max(stored, hist_max) + 1


def run_climb(args: argparse.Namespace) -> int:
    engine_cmd = resolve_engine_cmd(args.engine_cmd)
    sf_path = resolve_sf_path(args.sf_path)
    relay_client = _build_relay_client(args)
    neon_options = _build_neon_options(args)
    neon_env = _build_neon_env(args)
    climb_dir: Path = args.climb_dir
    climb_state_path = climb_dir / "climb-state.json"

    if climb_state_path.is_file():
        climb_state = json.loads(climb_state_path.read_text(encoding="utf-8"))
    else:
        climb_state = {
            "current_depth": args.start_depth,
            "match_number": args.tournament_number - 1,
            "attempts_by_depth": {},
            "steps": [],
            "history": [],
        }
    if not isinstance(climb_state.get("attempts_by_depth"), dict):
        climb_state["attempts_by_depth"] = {}

    start_mono = time.monotonic()
    matches_played = 0
    max_matches = max(0, int(getattr(args, "max_matches", 0) or 0))
    current_depth = max(args.start_depth, int(climb_state.get("current_depth", args.start_depth)))
    while current_depth <= args.target_depth:
        if args.max_play_seconds and (time.monotonic() - start_mono) >= args.max_play_seconds:
            _append_climb_log(climb_dir, "wall_budget_reached", depth=current_depth)
            break
        passed_depth = False
        effective_movetime_ms = compute_depth_movetime_ms(
            args.movetime_ms,
            current_depth,
            start_depth=args.start_depth,
            step_ms=args.depth_movetime_step_ms,
        )
        _append_climb_log(
            climb_dir,
            "depth_start",
            depth=current_depth,
            movetime_ms=effective_movetime_ms,
            max_attempts=args.max_attempts_per_depth,
        )
        attempt = _next_attempt_for_depth(climb_state, current_depth)
        attempts_this_run = 0
        while attempts_this_run < args.max_attempts_per_depth:
            if args.max_play_seconds and (time.monotonic() - start_mono) >= args.max_play_seconds:
                _append_climb_log(climb_dir, "wall_budget_reached", depth=current_depth, attempt=attempt)
                return 0
            remote_max = relay_client.probe_max_tournament_number() if relay_client is not None else 0
            climb_state["match_number"] = max(int(climb_state.get("match_number", 0)), remote_max) + 1
            climb_state["attempts_by_depth"][str(current_depth)] = attempt
            atomic_write_json(climb_state_path, climb_state)
            summary = run_bo3_match(
                depth=current_depth,
                attempt=attempt,
                match_number=climb_state["match_number"],
                target_depth=args.target_depth,
                engine_cmd=engine_cmd,
                sf_path=sf_path,
                live_dir=args.live_dir,
                matches_dir=args.matches_dir,
                climb_dir=climb_dir,
                memory_repo=args.memory_repo,
                movetime_ms=effective_movetime_ms,
                clock_ms=args.clock_ms,
                inc_ms=args.inc_ms,
                max_plies=args.max_plies,
                steps_history=climb_state.get("steps"),
                relay_client=relay_client,
                neon_options=neon_options,
                neon_env=neon_env,
            )
            matches_played += 1
            attempts_this_run += 1
            climb_state.setdefault("history", []).append(summary)
            atomic_write_json(climb_state_path, climb_state)

            if summary["gate"] == "PASSED":
                climb_state.setdefault("steps", []).append(
                    {"depth": current_depth, "attempt": attempt, "wins": summary["wins"], "draws": summary["draws"]}
                )
                climb_state["current_depth"] = current_depth + 1
                atomic_write_json(climb_state_path, climb_state)
                _append_climb_log(
                    climb_dir,
                    "depth_finish",
                    depth=current_depth,
                    status="PASSED",
                    attempt=attempt,
                )
                if args.telegram:
                    send_telegram_milestone(
                        f"ai_natural_neon PASSED Stockfish 19 Depth {current_depth} Bo3 "
                        f"({summary['wins']}W-{summary['draws']}D-{summary['losses']}L)"
                    )
                passed_depth = True
                if max_matches > 0 and matches_played >= max_matches:
                    return 0
                break

            if summary.get("quota_limited"):
                if args.quota_cooldown_seconds <= 0:
                    _append_climb_log(
                        climb_dir,
                        "quota_limit_abort",
                        depth=current_depth,
                        attempt=attempt,
                        error=summary.get("quota_error", ""),
                    )
                    if args.telegram:
                        send_telegram_milestone(
                            f"ai_natural_neon PAUSED at Depth {current_depth} attempt {attempt}: "
                            f"provider usage limit reached (stopped to avoid forfeit spam)"
                        )
                    return 3
                if max_matches > 0 and matches_played >= max_matches:
                    return 0
                sleep_seconds = float(args.quota_cooldown_seconds)
                if args.max_play_seconds:
                    remaining_budget = args.max_play_seconds - (time.monotonic() - start_mono)
                    if remaining_budget <= 0:
                        _append_climb_log(climb_dir, "wall_budget_reached", depth=current_depth, attempt=attempt)
                        return 0
                    sleep_seconds = min(sleep_seconds, remaining_budget)
                _append_climb_log(
                    climb_dir,
                    "quota_cooldown",
                    depth=current_depth,
                    attempt=attempt,
                    sleep_seconds=int(round(sleep_seconds)),
                )
                time.sleep(max(0.0, sleep_seconds))
                if args.max_play_seconds and (time.monotonic() - start_mono) >= args.max_play_seconds:
                    _append_climb_log(climb_dir, "wall_budget_reached", depth=current_depth, attempt=attempt)
                    return 0
                attempt += 1
                continue

            if max_matches > 0 and matches_played >= max_matches:
                return 0

            if args.stop_on_depth_fail:
                _append_climb_log(
                    climb_dir,
                    "depth_finish",
                    depth=current_depth,
                    status="FAILED",
                    attempt=attempt,
                )
                if args.telegram:
                    send_telegram_milestone(
                        f"ai_natural_neon FAILED Stockfish 19 Depth {current_depth} Bo3 attempt {attempt} "
                        f"({summary['wins']}W-{summary['draws']}D-{summary['losses']}L); paused for inspection"
                    )
                return 2

            attempt += 1

        if not passed_depth:
            _append_climb_log(
                climb_dir,
                "depth_finish",
                depth=current_depth,
                status="FAILED",
                attempt=attempt - 1,
            )
            return 2
        current_depth += 1

    if args.telegram:
        send_telegram_milestone(f"ai_natural_neon COMPLETED Stockfish 19 ladder up to Depth {args.target_depth}!")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-depth", type=int, default=4)
    parser.add_argument("--target-depth", type=int, default=9)
    parser.add_argument("--max-attempts-per-depth", type=int, default=3)
    parser.add_argument("--stop-on-depth-fail", action="store_true")
    parser.add_argument("--engine-cmd", default=None)
    parser.add_argument("--sf-path", default=None)
    parser.add_argument("--live-dir", type=Path, default=DEFAULT_LIVE_DIR)
    parser.add_argument("--matches-dir", type=Path, default=DEFAULT_MATCHES_DIR)
    parser.add_argument("--climb-dir", type=Path, default=DEFAULT_CLIMB_DIR)
    parser.add_argument("--memory-repo", type=Path, default=DEFAULT_MEMORY_REPO)
    parser.add_argument("--movetime-ms", type=int, default=3000)
    parser.add_argument(
        "--depth-movetime-step-ms",
        type=int,
        default=0,
        help="Optional per-depth movetime increment above --start-depth (default 0)",
    )
    parser.add_argument("--clock-ms", type=int, default=None)
    parser.add_argument("--inc-ms", type=int, default=0)
    parser.add_argument("--max-plies", type=int, default=300)
    parser.add_argument("--relay-url", default=None, help="Optional relay ingest URL (e.g. http://127.0.0.1:18782)")
    parser.add_argument("--no-relay", action="store_true", help="Disable live relay pushes even if AICHESS_RELAY_URL is set")
    parser.add_argument("--ingest-token-file", default=None, help="Path to relay ingest token file")
    parser.add_argument(
        "--respect-active-tournament",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Check /healthz and avoid overwriting another live tournament updated within grace window",
    )
    parser.add_argument("--active-grace-seconds", type=float, default=300.0)
    parser.add_argument("--tournament-number", type=int, default=7, help="Starting tournament number for relay state")
    parser.add_argument("--max-matches", type=int, default=0, help="Maximum Bo3 matches to play (0 = unlimited)")
    parser.add_argument("--max-play-seconds", type=int, default=None, help="Optional wall-clock budget in seconds")
    parser.add_argument("--quota-cooldown-seconds", type=int, default=0, help="Seconds to sleep and retry on provider quota limits (0 = abort)")
    parser.add_argument("--backend", default=None, help="Optional AI_NATURAL_NEON_BACKEND override")
    parser.add_argument("--model", default=None, help="Optional AI_NATURAL_NEON_MODEL override")
    parser.add_argument("--effort", default=None, help="Optional AI_NATURAL_NEON_EFFORT override")
    parser.add_argument("--lc0-path", default=None, help="Optional Lc0 binary path passed to ai_natural_neon")
    parser.add_argument("--lc0-weights", default=None, help="Optional LD2.pb.gz weights path passed to ai_natural_neon")
    parser.add_argument("--lc0-threads", type=int, default=None, help="Optional Lc0 threads option")
    parser.add_argument("--kotov-candidates", type=int, default=None, help="Optional Kotov root candidate count K")
    parser.add_argument("--kotov-depth", type=int, default=None, help="Optional Kotov Tree of Analysis depth")
    parser.add_argument("--kotov-max-nodes", type=int, default=None, help="Optional Kotov selective node budget")
    parser.add_argument("--telegram", action="store_true")
    parser.add_argument("--dry-run-match", action="store_true", help="Run a single Bo3 match at --start-depth and exit")
    args = parser.parse_args(argv)

    prev_sigterm = None
    if hasattr(signal, "SIGTERM"):
        def _handle_sigterm(signum: int, _frame: object) -> None:
            raise SystemExit(128 + signum)

        try:
            prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
        except Exception:
            prev_sigterm = None

    try:
        if args.dry_run_match:
            engine_cmd = resolve_engine_cmd(args.engine_cmd)
            sf_path = resolve_sf_path(args.sf_path)
            relay_client = _build_relay_client(args)
            neon_options = _build_neon_options(args)
            neon_env = _build_neon_env(args)
            summary = run_bo3_match(
                depth=args.start_depth,
                attempt=1,
                match_number=args.tournament_number,
                target_depth=args.target_depth,
                engine_cmd=engine_cmd,
                sf_path=sf_path,
                live_dir=args.live_dir,
                matches_dir=args.matches_dir,
                climb_dir=args.climb_dir,
                memory_repo=args.memory_repo,
                movetime_ms=args.movetime_ms,
                clock_ms=args.clock_ms,
                inc_ms=args.inc_ms,
                max_plies=args.max_plies,
                relay_client=relay_client,
                neon_options=neon_options,
                neon_env=neon_env,
            )
            print(json.dumps(summary, indent=2))
            return 0 if summary["gate"] == "PASSED" else 2

        return run_climb(args)
    finally:
        if prev_sigterm is not None and hasattr(signal, "SIGTERM"):
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
