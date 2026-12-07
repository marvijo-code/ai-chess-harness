"""Persistent 1-node Lc0 neural intuition oracle for ai_natural_neon.

Runs lc0 strictly with `go nodes 1` and `VerboseMoveStats=true` to extract
raw policy priors and root value (centipawns / WDL) without any MCTS search.
Includes a bounded position-level LRU cache and a clean NeuralOracle protocol
so tests can inject MockNeuralOracle without requiring lc0 installed locally.
"""

from __future__ import annotations

import concurrent.futures
import math
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol, Sequence

import chess

ENGINE_DIR = Path(__file__).resolve().parent

DEFAULT_LC0_CANDIDATES = (
    Path.home() / "trackb" / "lc0" / "build" / "release" / "lc0",
    Path("/usr/local/bin/lc0"),
    Path("/opt/chess/lc0"),
    Path("/usr/bin/lc0"),
)
DEFAULT_WEIGHTS_CANDIDATES = (
    Path.home() / "trackb" / "LD2.pb.gz",
    ENGINE_DIR / "LD2.pb.gz",
    Path("/opt/chess/weights/LD2.pb.gz"),
    Path("/opt/chess/LD2.pb.gz"),
    Path("/opt/lc0/LD2.pb.gz"),
)

_MOVE_STAT_RE = re.compile(
    r"^\s*(?:info\s+string\s+)?([a-h][1-8][a-h][1-8][qrbn]?)\s+.*?\(P:\s*([0-9.]+)%\)"
)
_V_RE = re.compile(r"\(V:\s*([+-]?[0-9.]+)\)")
_WL_RE = re.compile(r"\(WL:\s*([+-]?[0-9.]+)\)")
_D_RE = re.compile(r"\(D:\s*([0-9.]+)\)")


class NeuralOracleError(RuntimeError):
    """Raised when the neural intuition oracle is unavailable or fails."""


@dataclass(frozen=True)
class OracleEval:
    """Result of a strict 1-node neural network evaluation."""

    policy: dict[str, float]
    value_cp: int
    wdl: tuple[float, float, float] | None = None
    mate: int | None = None
    best_policy_move: str | None = None
    nodes: int = 1


class NeuralOracle(Protocol):
    """Protocol for a 1-node neural intuition oracle."""

    cache_hits: int
    cache_misses: int

    def evaluate(self, board: chess.Board) -> OracleEval:
        """Return 1-node neural policy priors and side-to-move value."""
        ...

    def new_game(self) -> None:
        """Reset per-game transient state if needed (cache may remain warm)."""
        ...

    def close(self) -> None:
        """Shut down any underlying oracle resources."""
        ...


def position_cache_key(board: chess.Board) -> str:
    """Return a canonical position key (4-field EPD + near-50-move bucket)."""
    fields = board.fen().split()
    epd = " ".join(fields[:4])
    if board.halfmove_clock >= 90:
        return f"{epd} hm={board.halfmove_clock}"
    return epd


def wl_to_cp(wl: float) -> int:
    """Convert win-loss expectation in [-1, 1] to side-to-move centipawns (Lc0 scale)."""
    clamped = max(-0.9995, min(0.9995, float(wl)))
    cp = 111.714640912 * math.tan(1.5620688421 * clamped)
    return max(-10000, min(10000, int(round(cp))))


def _terminal_eval(board: chess.Board) -> OracleEval | None:
    if board.is_checkmate():
        return OracleEval(policy={}, value_cp=-10000, wdl=(0.0, 0.0, 1.0), mate=0, nodes=0)
    if board.is_stalemate() or board.is_insufficient_material():
        return OracleEval(policy={}, value_cp=0, wdl=(0.0, 1.0, 0.0), mate=None, nodes=0)
    return None


def parse_lc0_output(lines: list[str], board: chess.Board) -> OracleEval:
    """Parse lc0 `go nodes 1` + `VerboseMoveStats` output into OracleEval.

    All scores are returned from the side-to-move POV of `board`.
    """
    legal_ucis = {mv.uci() for mv in board.legal_moves}
    policy: dict[str, float] = {}
    info_cp: int | None = None
    info_mate: int | None = None
    wdl: tuple[float, float, float] | None = None
    pv_move: str | None = None
    bestmove_uci: str | None = None
    stat_v: float | None = None
    stat_wl: float | None = None
    stat_d: float | None = None
    nodes = 1

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("bestmove "):
            parts = line.split()
            if len(parts) >= 2 and parts[1] != "(none)":
                bestmove_uci = parts[1]
            continue

        m_stat = _MOVE_STAT_RE.match(line)
        if m_stat:
            uci = m_stat.group(1)
            if uci in legal_ucis:
                prior = max(0.0, float(m_stat.group(2)) / 100.0)
                policy[uci] = prior
                if stat_v is None:
                    mv_match = _V_RE.search(line)
                    if mv_match:
                        try:
                            stat_v = float(mv_match.group(1))
                        except ValueError:
                            pass
                if stat_wl is None:
                    wl_match = _WL_RE.search(line)
                    if wl_match:
                        try:
                            stat_wl = float(wl_match.group(1))
                        except ValueError:
                            pass
                if stat_d is None:
                    d_match = _D_RE.search(line)
                    if d_match:
                        try:
                            stat_d = float(d_match.group(1))
                        except ValueError:
                            pass
            continue

        if line.startswith("info string "):
            mv_match = _V_RE.search(line)
            if mv_match and stat_v is None:
                try:
                    stat_v = float(mv_match.group(1))
                except ValueError:
                    pass
            wl_match = _WL_RE.search(line)
            if wl_match and stat_wl is None:
                try:
                    stat_wl = float(wl_match.group(1))
                except ValueError:
                    pass
            d_match = _D_RE.search(line)
            if d_match and stat_d is None:
                try:
                    stat_d = float(d_match.group(1))
                except ValueError:
                    pass
            continue

        if line.startswith("info "):
            tokens = line.split()
            i = 1
            while i < len(tokens):
                tok = tokens[i]
                if tok == "nodes" and i + 1 < len(tokens):
                    try:
                        nodes = int(tokens[i + 1])
                    except ValueError:
                        pass
                    i += 2
                elif tok == "score" and i + 2 < len(tokens):
                    kind, val = tokens[i + 1], tokens[i + 2]
                    try:
                        if kind == "cp":
                            info_cp = int(val)
                            info_mate = None
                        elif kind == "mate":
                            info_mate = int(val)
                            info_cp = None
                    except ValueError:
                        pass
                    i += 3
                elif tok == "wdl" and i + 3 < len(tokens):
                    try:
                        w = int(tokens[i + 1]) / 1000.0
                        d = int(tokens[i + 2]) / 1000.0
                        l = int(tokens[i + 3]) / 1000.0
                        wdl = (w, d, l)
                    except ValueError:
                        pass
                    i += 4
                elif tok == "pv" and i + 1 < len(tokens):
                    if tokens[i + 1] in legal_ucis:
                        pv_move = tokens[i + 1]
                    break
                else:
                    i += 1

    if not policy and len(legal_ucis) == 1:
        only_move = next(iter(legal_ucis))
        policy[only_move] = 1.0

    if not policy and legal_ucis:
        raise NeuralOracleError("lc0 go nodes 1 returned no legal move policy priors")

    if wdl is None and stat_wl is not None and stat_d is not None:
        d_clamped = max(0.0, min(1.0, stat_d))
        w = max(0.0, min(1.0, (1.0 - d_clamped + stat_wl) * 0.5))
        l = max(0.0, min(1.0, 1.0 - d_clamped - w))
        wdl = (w, d_clamped, l)

    if info_mate is not None:
        value_cp = 10000 if info_mate > 0 else -10000
    elif info_cp is not None:
        value_cp = info_cp
    elif wdl is not None:
        value_cp = wl_to_cp(wdl[0] - wdl[2])
    elif stat_v is not None:
        value_cp = wl_to_cp(stat_v)
    elif stat_wl is not None:
        value_cp = wl_to_cp(stat_wl)
    else:
        raise NeuralOracleError("lc0 go nodes 1 returned no value or WDL score")

    best_policy_move = None
    if policy:
        best_policy_move = max(policy.items(), key=lambda item: (item[1], item[0]))[0]
    elif pv_move in legal_ucis:
        best_policy_move = pv_move
    elif bestmove_uci in legal_ucis:
        best_policy_move = bestmove_uci

    return OracleEval(
        policy=policy,
        value_cp=value_cp,
        wdl=wdl,
        mate=info_mate,
        best_policy_move=best_policy_move,
        nodes=nodes,
    )


def resolve_lc0_path(explicit: str | Path | None = None) -> Path:
    """Resolve lc0 binary path from explicit arg, env, or known local paths."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(str(explicit)))
    for env_name in ("NEON_LC0_PATH", "LC0_BIN"):
        env_val = os.environ.get(env_name, "").strip()
        if env_val:
            candidates.append(Path(env_val))
    which_lc0 = shutil.which("lc0")
    if which_lc0:
        candidates.append(Path(which_lc0))
    candidates.extend(DEFAULT_LC0_CANDIDATES)

    for cand in candidates:
        if cand.is_file():
            return cand
    raise NeuralOracleError(
        "lc0 binary not found; set NEON_LC0_PATH or UCI option Lc0Path"
    )


def resolve_weights_path(explicit: str | Path | None = None) -> Path:
    """Resolve neural weights path (LD2.pb.gz) from arg, env, or known local paths."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(str(explicit)))
    for env_name in ("NEON_LC0_WEIGHTS", "LC0_LD2_WEIGHTS"):
        env_val = os.environ.get(env_name, "").strip()
        if env_val:
            candidates.append(Path(env_val))
    candidates.extend(DEFAULT_WEIGHTS_CANDIDATES)

    for cand in candidates:
        if cand.is_file():
            return cand
    raise NeuralOracleError(
        "lc0 weights file (LD2.pb.gz) not found; set NEON_LC0_WEIGHTS or UCI option WeightsFile"
    )


class Lc0NeuralOracle:
    """Persistent lc0 subprocess pool running strict `go nodes 1` intuition queries."""

    def __init__(
        self,
        lc0_path: str | Path | None = None,
        weights_path: str | Path | None = None,
        *,
        threads: int | None = None,
        workers: int | None = None,
        max_cache_size: int = 16384,
        command_timeout_s: float = 15.0,
    ) -> None:
        self.lc0_path_arg = str(lc0_path) if lc0_path else None
        self.weights_path_arg = str(weights_path) if weights_path else None
        env_threads = os.environ.get("NEON_LC0_THREADS", "").strip()
        if threads is not None:
            self.threads = max(1, min(16, int(threads)))
        elif env_threads.isdigit():
            self.threads = max(1, min(16, int(env_threads)))
        else:
            self.threads = 1

        env_workers = os.environ.get("NEON_LC0_WORKERS", "").strip()
        if workers is not None:
            self.workers = max(1, min(4, int(workers)))
        elif env_workers.isdigit():
            self.workers = max(1, min(4, int(env_workers)))
        else:
            self.workers = 1

        self.max_cache_size = max(64, int(max_cache_size))
        self.command_timeout_s = float(command_timeout_s)

        self.proc: subprocess.Popen[str] | None = None
        self._extra_procs: list[subprocess.Popen[str]] = []
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, OracleEval] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0
        self.resolved_lc0_path: Path | None = None
        self.resolved_weights_path: Path | None = None

    def _spawn_worker_unlocked(self, lc0_bin: Path, weights_file: Path) -> subprocess.Popen[str]:
        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "1"
        try:
            proc = subprocess.Popen(
                [str(lc0_bin)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception as exc:
            raise NeuralOracleError(f"failed to launch lc0 ({lc0_bin}): {exc}") from exc

        try:
            self._send_to_proc(proc, "uci")
            self._read_until_from_proc(proc, "uciok", timeout_s=self.command_timeout_s)
            self._send_to_proc(proc, f"setoption name WeightsFile value {weights_file}")
            self._send_to_proc(proc, f"setoption name Threads value {self.threads}")
            self._send_to_proc(proc, "setoption name MinibatchSize value 1")
            self._send_to_proc(proc, "setoption name NNCacheSize value 200000")
            self._send_to_proc(proc, "setoption name SmartPruningFactor value 0")
            self._send_to_proc(proc, "setoption name VerboseMoveStats value true")
            self._send_to_proc(proc, "setoption name UCI_ShowWDL value true")
            self._send_to_proc(proc, "isready")
            self._read_until_from_proc(proc, "readyok", timeout_s=max(30.0, self.command_timeout_s))
            return proc
        except Exception as exc:
            self._close_proc(proc)
            if isinstance(exc, NeuralOracleError):
                raise
            raise NeuralOracleError(f"lc0 handshake failed: {exc}") from exc

    def start(self) -> None:
        """Start or verify the persistent lc0 subprocess (and optional worker pool)."""
        with self._lock:
            lc0_bin = resolve_lc0_path(self.lc0_path_arg)
            weights_file = resolve_weights_path(self.weights_path_arg)
            self.resolved_lc0_path = lc0_bin
            self.resolved_weights_path = weights_file

            if self.proc is None or self.proc.poll() is not None:
                self.proc = self._spawn_worker_unlocked(lc0_bin, weights_file)

            self._extra_procs = [p for p in self._extra_procs if p.poll() is None]
            needed_extra = max(0, self.workers - 1 - len(self._extra_procs))
            for _ in range(needed_extra):
                self._extra_procs.append(self._spawn_worker_unlocked(lc0_bin, weights_file))

    @staticmethod
    def _send_to_proc(proc: subprocess.Popen[str] | None, line: str) -> None:
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise NeuralOracleError("lc0 process is not running")
        proc.stdin.write(line + "\n")
        proc.stdin.flush()

    @staticmethod
    def _read_until_from_proc(
        proc: subprocess.Popen[str] | None,
        prefix: str,
        timeout_s: float,
    ) -> list[str]:
        if proc is None or proc.stdout is None:
            raise NeuralOracleError("lc0 stdout unavailable")
        lines: list[str] = []
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            raw = proc.stdout.readline()
            if not raw:
                tail = " | ".join(lines[-4:])
                raise NeuralOracleError(f"lc0 exited unexpectedly waiting for {prefix}: {tail}")
            stripped = raw.rstrip("\r\n")
            lines.append(stripped)
            if stripped == prefix or stripped.startswith(prefix + " "):
                return lines
        raise NeuralOracleError(f"lc0 timed out waiting for {prefix} after {timeout_s:.1f}s")

    def _send_unlocked(self, line: str) -> None:
        self._send_to_proc(self.proc, line)

    def _read_until_unlocked(self, prefix: str, timeout_s: float) -> list[str]:
        return self._read_until_from_proc(self.proc, prefix, timeout_s)

    def _eval_on_proc(self, proc: subprocess.Popen[str], board: chess.Board) -> OracleEval:
        self._send_to_proc(proc, f"position fen {board.fen()}")
        self._send_to_proc(proc, "go nodes 1")
        lines = self._read_until_from_proc(proc, "bestmove", timeout_s=self.command_timeout_s)
        return parse_lc0_output(lines, board)

    def peek_cached(self, board: chess.Board) -> OracleEval | None:
        """Return cached evaluation or terminal eval without calling lc0 or changing counters."""
        term = _terminal_eval(board)
        if term is not None:
            return term
        key = position_cache_key(board)
        with self._lock:
            return self._cache.get(key)

    def evaluate(self, board: chess.Board) -> OracleEval:
        """Query 1 neural node (`go nodes 1`) for policy priors and value."""
        term = _terminal_eval(board)
        if term is not None:
            return term

        key = position_cache_key(board)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                self.cache_hits += 1
                return cached

        self.start()

        with self._lock:
            # Re-check cache after start/lock reacquisition.
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                self.cache_hits += 1
                return cached

            self.cache_misses += 1
            assert self.proc is not None
            try:
                result = self._eval_on_proc(self.proc, board)
            except Exception as exc:
                self._close_unlocked()
                if isinstance(exc, NeuralOracleError):
                    raise
                raise NeuralOracleError(f"lc0 evaluation failed: {exc}") from exc

            self._cache[key] = result
            if len(self._cache) > self.max_cache_size:
                self._cache.popitem(last=False)
            return result

    def evaluate_batch(self, boards: Sequence[chess.Board]) -> list[OracleEval]:
        """Evaluate a sequence of boards, optionally across the persistent lc0 worker pool."""
        board_list = list(boards)
        if not board_list:
            return []
        if self.workers <= 1 or len(board_list) <= 1:
            return [self.evaluate(b) for b in board_list]

        results: list[OracleEval | None] = [None] * len(board_list)
        uncached_by_key: dict[str, chess.Board] = {}
        key_indices: dict[str, list[int]] = {}

        with self._lock:
            for idx, b in enumerate(board_list):
                term = _terminal_eval(b)
                if term is not None:
                    results[idx] = term
                    continue
                key = position_cache_key(b)
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
                    self.cache_hits += 1
                    results[idx] = cached
                else:
                    if key not in uncached_by_key:
                        uncached_by_key[key] = b.copy(stack=False)
                    key_indices.setdefault(key, []).append(idx)

        if not uncached_by_key:
            return [r for r in results if r is not None]

        self.start()
        with self._lock:
            pool: list[subprocess.Popen[str]] = []
            if self.proc is not None and self.proc.poll() is None:
                pool.append(self.proc)
            pool.extend(p for p in self._extra_procs if p.poll() is None)
            if not pool:
                raise NeuralOracleError("lc0 worker pool unavailable")

            # Re-check cache for any key populated while starting.
            pending: list[tuple[str, chess.Board]] = []
            for key, b in uncached_by_key.items():
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
                    self.cache_hits += 1
                    for idx in key_indices[key]:
                        results[idx] = cached
                else:
                    pending.append((key, b))

            if pending:
                self.cache_misses += len(pending)
                worker_q: queue.Queue[subprocess.Popen[str]] = queue.Queue()
                for p in pool:
                    worker_q.put(p)

                def _run_one(item: tuple[str, chess.Board]) -> tuple[str, OracleEval]:
                    k, brd = item
                    proc = worker_q.get()
                    try:
                        return k, self._eval_on_proc(proc, brd)
                    finally:
                        worker_q.put(proc)

                try:
                    with concurrent.futures.ThreadPoolExecutor(
                        max_workers=min(len(pool), len(pending)),
                        thread_name_prefix="lc0-pool",
                    ) as ex:
                        evaluated = list(ex.map(_run_one, pending))
                except Exception as exc:
                    self._close_unlocked()
                    if isinstance(exc, NeuralOracleError):
                        raise
                    raise NeuralOracleError(f"lc0 batch evaluation failed: {exc}") from exc

                for key, ev in evaluated:
                    self._cache[key] = ev
                    if len(self._cache) > self.max_cache_size:
                        self._cache.popitem(last=False)
                    for idx in key_indices[key]:
                        results[idx] = ev

        return [r for r in results if r is not None]

    def new_game(self) -> None:
        with self._lock:
            procs = []
            if self.proc is not None and self.proc.poll() is None:
                procs.append(self.proc)
            procs.extend(p for p in self._extra_procs if p.poll() is None)
            for p in procs:
                try:
                    self._send_to_proc(p, "ucinewgame")
                    self._send_to_proc(p, "isready")
                    self._read_until_from_proc(p, "readyok", timeout_s=self.command_timeout_s)
                except Exception as exc:
                    self._close_unlocked()
                    raise NeuralOracleError(f"lc0 ucinewgame failed: {exc}") from exc

    @staticmethod
    def _close_proc(proc: subprocess.Popen[str] | None) -> None:
        if proc is not None:
            try:
                if proc.poll() is None and proc.stdin is not None:
                    proc.stdin.write("quit\n")
                    proc.stdin.flush()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _close_unlocked(self) -> None:
        self._close_proc(self.proc)
        self.proc = None
        for p in self._extra_procs:
            self._close_proc(p)
        self._extra_procs = []

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()


_PIECE_CP = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}


def _material_eval_cp(board: chess.Board) -> int:
    score = 0
    for sq, piece in board.piece_map().items():
        val = _PIECE_CP[piece.piece_type]
        score += val if piece.color == board.turn else -val
    return score


class MockNeuralOracle:
    """Deterministic in-memory neural oracle for unit tests (never used in live play)."""

    def __init__(
        self,
        table: dict[str, OracleEval] | None = None,
        *,
        eval_fn: Callable[[chess.Board], OracleEval] | None = None,
        max_cache_size: int = 4096,
        workers: int = 1,
    ) -> None:
        self._table: dict[str, OracleEval] = {}
        if table:
            for k, v in table.items():
                epd = " ".join(k.split()[:4])
                self._table[k] = v
                self._table.setdefault(epd, v)
        self._eval_fn = eval_fn
        self._cache: OrderedDict[str, OracleEval] = OrderedDict()
        self.max_cache_size = max(64, int(max_cache_size))
        self.workers = max(1, min(4, int(workers)))
        self.cache_hits = 0
        self.cache_misses = 0
        self.calls = 0

    def peek_cached(self, board: chess.Board) -> OracleEval | None:
        term = _terminal_eval(board)
        if term is not None:
            return term
        return self._cache.get(position_cache_key(board))

    def evaluate(self, board: chess.Board) -> OracleEval:
        term = _terminal_eval(board)
        if term is not None:
            return term

        full_fen = board.fen()
        key = position_cache_key(board)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            self.cache_hits += 1
            return cached

        self.cache_misses += 1
        self.calls += 1

        if full_fen in self._table:
            res = self._table[full_fen]
        elif key in self._table:
            res = self._table[key]
        elif self._eval_fn is not None:
            res = self._eval_fn(board)
        else:
            legal = sorted(board.legal_moves, key=lambda m: (not board.is_capture(m), not board.gives_check(m), m.uci()))
            n = len(legal)
            weights = [1.0 / (idx + 1) for idx in range(n)]
            total = sum(weights) or 1.0
            policy = {mv.uci(): w / total for mv, w in zip(legal, weights)}
            val = _material_eval_cp(board)
            best_mv = legal[0].uci() if legal else None
            res = OracleEval(policy=policy, value_cp=val, best_policy_move=best_mv, nodes=1)

        self._cache[key] = res
        if len(self._cache) > self.max_cache_size:
            self._cache.popitem(last=False)
        return res

    def evaluate_batch(self, boards: Sequence[chess.Board]) -> list[OracleEval]:
        return [self.evaluate(b) for b in boards]

    def new_game(self) -> None:
        pass

    def close(self) -> None:
        pass
