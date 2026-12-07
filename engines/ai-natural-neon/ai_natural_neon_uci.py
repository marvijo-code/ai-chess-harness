"""ai_natural_neon UCI wrapper: Kotov Neural Intuition + Tree of Analysis.

Default mode (`kotov`) pairs a persistent 1-node Lc0 neural intuition oracle
(`neural_oracle.py`) with Alexander Kotov's selective Tree of Analysis
(`kotov_engine.py`), runs shared and engine-local player_tools checks in
parallel, emits `info string THINKING_B64 <base64>` plus `ThinkingFile` traces,
and fails loudly with `bestmove 0000` (no silent fallback) if the neural oracle
is unavailable. Legacy Rust core mode is opt-in only via `NEON_ENGINE_MODE=legacy`.
"""

from __future__ import annotations

import base64
import concurrent.futures
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TextIO

import chess

ENGINE_DIR = Path(__file__).resolve().parent
ROOT_DIR = ENGINE_DIR.parents[1]
TOOLS_MODULE_DIR = ROOT_DIR / "tools"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))
if str(TOOLS_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_MODULE_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import kotov_engine  # noqa: E402
import neural_oracle  # noqa: E402
import player_tools  # noqa: E402

ENGINE_NAME = "ai_natural_neon"
KOTOV_ENGINE_NAME = "ai_natural_neon (Kotov Neural)"
ENGINE_AUTHOR = "Marvijo + Gemini 4 Neon"
CORE_DIR = ENGINE_DIR / "core"
BIN_NAME = "ai_natural_neon_core.exe" if os.name == "nt" else "ai_natural_neon_core"
CORE_BIN = CORE_DIR / "target" / "release" / BIN_NAME


def _parse_bool(val: str, default: bool = False) -> bool:
    low = val.strip().lower()
    if low in ("true", "1", "yes", "on"):
        return True
    if low in ("false", "0", "no", "off"):
        return False
    return default


def _pv_to_san(board: chess.Board, uci_list: list[str], limit: int = 6) -> str:
    scratch = board.copy(stack=False)
    sans: list[str] = []
    for uci in uci_list[:limit]:
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            break
        if move not in scratch.legal_moves:
            break
        sans.append(scratch.san(move))
        scratch.push(move)
    return " ".join(sans) if sans else " ".join(uci_list[:limit])


def _move_to_san(board: chess.Board, uci: str) -> str:
    try:
        mv = chess.Move.from_uci(uci)
        if mv in board.legal_moves:
            return board.san(mv)
    except ValueError:
        pass
    return uci


def _parse_position_cmd(line: str) -> tuple[chess.Board, list[str], str]:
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

    history: list[str] = []
    if idx < len(tokens) and tokens[idx] == "moves":
        idx += 1
        while idx < len(tokens):
            uci = tokens[idx]
            try:
                mv = chess.Move.from_uci(uci)
                if mv in board.legal_moves:
                    board.push(mv)
                    history.append(uci)
            except ValueError:
                pass
            idx += 1
    return board, history, line


def _resolve_max_move_ms(override: int | None = None) -> int:
    if override is not None:
        return max(300, min(120000, int(override)))
    raw = os.environ.get("NEON_KOTOV_MAX_MOVE_MS", "").strip()
    if raw:
        try:
            return max(300, min(120000, int(raw)))
        except ValueError:
            pass
    return 6500


def _parse_go_cmd(
    line: str,
    default_movetime_ms: int,
    *,
    board_turn: chess.Color = chess.WHITE,
    max_move_ms_override: int | None = None,
) -> tuple[dict, str, int]:
    tokens = line.split()
    go_args: dict[str, int] = {}
    i = 1
    has_limit = False
    while i < len(tokens):
        key = tokens[i]
        if key in ("movetime", "wtime", "btime", "winc", "binc", "depth", "nodes", "movestogo") and i + 1 < len(tokens):
            try:
                go_args[key] = int(tokens[i + 1])
                has_limit = True
            except ValueError:
                pass
            i += 2
        elif key == "infinite":
            go_args["infinite"] = 1
            has_limit = True
            i += 1
        else:
            i += 1
    core_go = line if has_limit else f"go movetime {default_movetime_ms}"
    max_move_cap = _resolve_max_move_ms(max_move_ms_override)

    if "movetime" in go_args:
        budget_ms = max(50, go_args["movetime"])
    elif "infinite" in go_args:
        budget_ms = max(30000, max_move_cap)
    elif "wtime" in go_args or "btime" in go_args:
        own_rem = go_args.get("wtime" if board_turn == chess.WHITE else "btime")
        own_inc = go_args.get("winc" if board_turn == chess.WHITE else "binc", 0)
        if own_rem is None:
            budget_ms = default_movetime_ms
        else:
            own_rem = max(0, own_rem)
            own_inc = max(0, own_inc)
            movestogo = go_args.get("movestogo", 0)
            divisor = min(28, max(2, movestogo + 2)) if movestogo > 0 else 28
            raw_budget = int(own_rem / divisor + 0.7 * own_inc)
            if own_rem >= 15000:
                budget_ms = max(300, min(max_move_cap, raw_budget))
            else:
                # Smoothly scale down under 15s remaining so Kotov never flags.
                safe_cap = max(60, int(own_rem * 0.20))
                if own_rem <= 1500:
                    safe_cap = max(50, own_rem // 6)
                floor_ms = min(120, max(50, own_rem // 8))
                budget_ms = max(floor_ms, min(safe_cap, max_move_cap, raw_budget))
    else:
        budget_ms = default_movetime_ms
    return go_args, core_go, budget_ms


class CoreProcess:
    """Persistent Rust core subprocess so TT stays warm across moves."""

    def __init__(self, hash_mb: int = 64) -> None:
        self.hash_mb = hash_mb
        self.proc: subprocess.Popen[str] | None = None
        self._send_lock = threading.Lock()

    def ensure_built(self) -> tuple[bool, str]:
        if CORE_BIN.is_file():
            return True, ""
        manifest = CORE_DIR / "Cargo.toml"
        if not manifest.is_file():
            return False, f"Rust Cargo.toml not found at {manifest}"
        try:
            res = subprocess.run(
                ["cargo", "build", "--release", "--manifest-path", str(manifest)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=180,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception as exc:
            return False, f"cargo build failed: {exc}"
        if res.returncode != 0 or not CORE_BIN.is_file():
            err = (res.stderr or res.stdout or "").strip().splitlines()
            tail = err[-1] if err else f"exit {res.returncode}"
            return False, f"cargo build failed: {tail}"
        return True, ""

    def start(self) -> tuple[bool, str]:
        if self.proc is not None and self.proc.poll() is None:
            return True, ""
        ok, err = self.ensure_built()
        if not ok:
            return False, err
        try:
            self.proc = subprocess.Popen(
                [str(CORE_BIN)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception as exc:
            self.proc = None
            return False, f"failed to launch {CORE_BIN.name}: {exc}"

        self._send("uci")
        if not self._wait_token("uciok", timeout_s=10.0):
            self.close()
            return False, "core did not answer uciok"
        self._send(f"setoption name Hash value {self.hash_mb}")
        self._send("isready")
        if not self._wait_token("readyok", timeout_s=10.0):
            self.close()
            return False, "core did not answer readyok"
        return True, ""

    def _send(self, line: str) -> None:
        with self._send_lock:
            if self.proc is None or self.proc.stdin is None:
                raise RuntimeError("core stdin unavailable")
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()

    def send_stop(self) -> None:
        with self._send_lock:
            if self.proc is not None and self.proc.poll() is None and self.proc.stdin is not None:
                try:
                    self.proc.stdin.write("stop\n")
                    self.proc.stdin.flush()
                except OSError:
                    pass

    def _wait_token(self, token: str, timeout_s: float) -> bool:
        if self.proc is None or self.proc.stdout is None:
            return False
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                return False
            if line.strip() == token:
                return True
        return False

    def set_hash(self, hash_mb: int) -> None:
        self.hash_mb = hash_mb
        if self.proc is not None and self.proc.poll() is None:
            self._send(f"setoption name Hash value {hash_mb}")
            self._send("isready")
            self._wait_token("readyok", timeout_s=10.0)

    def new_game(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self._send("ucinewgame")
            self._send("isready")
            self._wait_token("readyok", timeout_s=10.0)

    def run_search(
        self,
        pos_cmd: str,
        go_cmd: str,
        avoid_moves: list[str],
        strict_avoid: bool,
    ) -> tuple[str, list[str], dict]:
        ok, err = self.start()
        if not ok:
            raise RuntimeError(err)
        avoid_val = ",".join(avoid_moves)
        self._send(f"setoption name AvoidMoves value {avoid_val}")
        self._send(f"setoption name StrictAvoid value {'true' if strict_avoid else 'false'}")
        self._send(pos_cmd)
        self._send(go_cmd)

        info_lines: list[str] = []
        human_think: dict = {}
        bestmove = "0000"
        if self.proc is None or self.proc.stdout is None:
            raise RuntimeError("core stdout unavailable")
        while True:
            raw = self.proc.stdout.readline()
            if not raw:
                raise RuntimeError("core process exited during search")
            line = raw.strip()
            if line.startswith("info string HUMAN_THINK "):
                payload_str = line[len("info string HUMAN_THINK "):].strip()
                try:
                    human_think = json.loads(payload_str)
                except json.JSONDecodeError:
                    human_think = {}
            elif line.startswith("info "):
                info_lines.append(line)
            elif line.startswith("bestmove "):
                parts = line.split()
                if len(parts) >= 2:
                    bestmove = parts[1]
                break
        return bestmove, info_lines, human_think

    def close(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.poll() is None and self.proc.stdin is not None:
                    self._send("quit")
                self.proc.wait(timeout=2.0)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None


def _format_score(score_cp: int, mate: int | None) -> str:
    if mate is not None:
        return f"mate in {abs(mate)}" if mate > 0 else f"mated in {abs(mate)}"
    return f"{score_cp / 100.0:+.2f}"


def _format_human_trace(
    board: chess.Board,
    human_think: dict,
    tools_block: player_tools.ToolsBlock,
    flagged: dict[str, str],
    gate_event: dict | None,
    chosen_uci: str,
    memory_note: str,
) -> str:
    lines: list[str] = []
    phase = human_think.get("phase", "Unknown")
    mat_cp = human_think.get("material_cp", 0)
    eval_cp = human_think.get("eval_cp", 0)
    search_cp = human_think.get("search_score_cp", eval_cp)
    mate = human_think.get("mate")
    depth = human_think.get("depth", 0)
    nodes = human_think.get("nodes", 0)
    plan = human_think.get("plan", "Play sound central chess")
    ks_us = human_think.get("king_safety_us", "Unknown")
    ks_them = human_think.get("king_safety_them", "Unknown")
    threat = human_think.get("opponent_threat", "No acute tactical threat")

    lines.append(f"=== {ENGINE_NAME} Human Thinking Trace ===")
    lines.append("")
    lines.append("1. Position Assessment & Strategic Plan")
    lines.append(f"   Phase: {phase} | Material balance: {mat_cp / 100.0:+.2f} | Static eval: {eval_cp / 100.0:+.2f}")
    lines.append(f"   Search eval (depth {depth}, {nodes} nodes): {_format_score(search_cp, mate)}")
    lines.append(f"   King safety: Us = {ks_us} | Opponent = {ks_them}")
    lines.append(f"   Strategic plan: {plan}")
    if memory_note:
        lines.append(f"   Core principles: {memory_note}")
    lines.append("")

    lines.append("2. Opponent Threat Scan")
    lines.append(f"   {threat}")
    lines.append("")

    lines.append("3. Verification Tools Run")
    if tools_block.any_ran:
        for res in tools_block.results:
            if res.ok:
                first_line = res.output.splitlines()[0] if res.output else "ok"
                lines.append(f"   [{res.name}] ({res.elapsed_ms}ms) {first_line}")
            else:
                lines.append(f"   [{res.name}] FAILED ({res.elapsed_ms}ms): {res.error}")
    else:
        lines.append("   No verification tools ran.")
    if flagged:
        lines.append(f"   AVOID flags ({len(flagged)}):")
        for uci, reason in list(flagged.items())[:8]:
            san = _move_to_san(board, uci)
            lines.append(f"     - {san} ({uci}): {reason}")
    else:
        lines.append("   AVOID flags: none.")
    if gate_event and gate_event.get("fired"):
        ref_san = _move_to_san(board, gate_event["refused"])
        ad_san = _move_to_san(board, gate_event["adopted"])
        status = "adopted safe alternative" if gate_event["accepted"] else "kept tactical choice"
        lines.append(
            f"   Tool gate: triggered on {ref_san} ({gate_event['reason']}) -> {status}: {ad_san}"
        )
    lines.append("")

    lines.append("4. Candidate Moves & Variation Calculation")
    candidates = human_think.get("candidates") or []
    if candidates:
        for idx, cand in enumerate(candidates, start=1):
            c_uci = cand.get("uci", "")
            c_san = _move_to_san(board, c_uci)
            bucket = cand.get("bucket", "Candidate")
            c_score = _format_score(cand.get("score_cp", 0), cand.get("mate"))
            pv_san = _pv_to_san(board, cand.get("pv") or [c_uci])
            verdict = cand.get("verdict", "")
            lines.append(f"   {idx}. {c_san} ({c_uci}) [{bucket}] eval {c_score} | PV: {pv_san} - {verdict}")
    else:
        lines.append(f"   1. {_move_to_san(board, chosen_uci)} ({chosen_uci})")
    lines.append("")

    chosen_san = _move_to_san(board, chosen_uci)
    comment = human_think.get("comment") or f"Playing {chosen_san} ({chosen_uci}) - {plan}"
    lines.append("5. Final Move & Human Comment")
    lines.append(f"   Decision: {chosen_san} ({chosen_uci})")
    lines.append(f"   Comment: {comment}")
    return "\n".join(lines) + "\n"


def _read_memory_summary(path: Path) -> str:
    if not path.is_file():
        return ""
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if stripped.startswith("- "):
                return stripped[2:].strip()
    except OSError:
        pass
    return ""


def _submit_tools(
    executor: concurrent.futures.ThreadPoolExecutor,
    tools_dir: Path | None,
    board: chess.Board,
    history: list[str],
    go_args: dict | None = None,
    *,
    timeout: float = player_tools.RUN_TIMEOUT_SECONDS,
    python: str | None = None,
    include_shared: bool = True,
) -> tuple[list[tuple[str, concurrent.futures.Future[player_tools.ToolResult]]], list[str]]:
    found, skipped = player_tools.discover_with_skipped(tools_dir, include_shared=include_shared)
    if not found:
        return [], skipped
    payload = player_tools.position_payload(board, history, go_args)
    futures: list[tuple[str, concurrent.futures.Future[player_tools.ToolResult]]] = []
    for name, path in found.items():
        fut = executor.submit(player_tools.run_tool, path, payload, timeout=timeout, python=python)
        futures.append((name, fut))
    return futures, skipped


def _collect_tools(
    futures: list[tuple[str, concurrent.futures.Future[player_tools.ToolResult]]],
    skipped: list[str],
    *,
    deadline: float | None = None,
) -> player_tools.ToolsBlock:
    if not futures:
        return player_tools.ToolsBlock(skipped=skipped)
    results: list[player_tools.ToolResult] = []
    available = [name for name, _ in futures]
    for name, fut in futures:
        wait_s = None
        if deadline is not None:
            wait_s = max(0.0, deadline - time.monotonic())
        try:
            res = fut.result(timeout=wait_s)
        except concurrent.futures.TimeoutError:
            fut.cancel()
            res = player_tools.ToolResult(name, False, error="tool wall-time cap reached")
        except Exception as exc:
            res = player_tools.ToolResult(name, False, error=str(exc))
        results.append(res)
    return player_tools.ToolsBlock(results=results, available=available, skipped=skipped)


def run_tools_parallel(
    tools_dir: Path | None,
    board: chess.Board,
    history: list[str],
    go_args: dict | None = None,
    *,
    timeout: float = player_tools.RUN_TIMEOUT_SECONDS,
    python: str | None = None,
    include_shared: bool = True,
    max_workers: int = 4,
    total_timeout_s: float | None = None,
    executor: concurrent.futures.ThreadPoolExecutor | None = None,
) -> player_tools.ToolsBlock:
    """Run all enabled player_tools concurrently via ThreadPoolExecutor(max_workers=4)."""
    deadline = (time.monotonic() + total_timeout_s) if total_timeout_s is not None else None
    if executor is not None:
        futures, skipped = _submit_tools(
            executor,
            tools_dir,
            board,
            history,
            go_args,
            timeout=timeout,
            python=python,
            include_shared=include_shared,
        )
        return _collect_tools(futures, skipped, deadline=deadline)

    workers = max(1, max_workers)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="neon-tools") as local_ex:
        futures, skipped = _submit_tools(
            local_ex,
            tools_dir,
            board,
            history,
            go_args,
            timeout=timeout,
            python=python,
            include_shared=include_shared,
        )
        return _collect_tools(futures, skipped, deadline=deadline)


def _ascii_clean(text: str) -> str:
    cleaned = text.replace("\u2014", "-").replace("\u2013", "-").replace("\r", " ").replace("\n", " ")
    return cleaned.encode("ascii", errors="replace").decode("ascii").strip()


def _summarize_tool_notes(tools_block: player_tools.ToolsBlock) -> list[str]:
    notes: list[str] = []
    if not tools_block.any_ran:
        return notes
    for res in tools_block.results:
        if res.ok:
            first_line = res.output.splitlines()[0] if res.output else "ok"
            notes.append(f"[{res.name}] {first_line[:110]}")
        else:
            notes.append(f"[{res.name}] ERR: {(res.error or 'failed')[:80]}")
    return notes


def _resolve_thinking_file(explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit
    env_tf = os.environ.get("AI_NATURAL_NEON_THINKING_FILE", "").strip()
    return Path(env_tf) if env_tf else None


def _write_thinking_file(path: Path | None, text: str) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError:
        pass


def run_uci_loop(
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    *,
    injected_oracle: neural_oracle.NeuralOracle | None = None,
) -> None:
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout

    def emit(msg: str, *, flush: bool = False) -> None:
        out_stream.write(msg + "\n")
        if flush:
            out_stream.flush()

    env_mode = os.environ.get("NEON_ENGINE_MODE", "kotov").strip().lower()
    engine_mode = "legacy" if env_mode == "legacy" else "kotov"

    hash_mb = 64
    move_time_ms = 3000
    tools_dir: Path | None = ENGINE_DIR / "tools"
    memory_file: Path = ENGINE_DIR / "MEMORY.md"
    thinking_file: Path | None = _resolve_thinking_file(None)
    include_shared = True

    lc0_path = os.environ.get("NEON_LC0_PATH", "").strip()
    weights_path = os.environ.get("NEON_LC0_WEIGHTS", "").strip()
    lc0_threads = 1
    env_threads = os.environ.get("NEON_LC0_THREADS", "").strip()
    if env_threads.isdigit():
        lc0_threads = max(1, min(16, int(env_threads)))

    lc0_workers = 1
    env_workers = os.environ.get("NEON_LC0_WORKERS", "").strip()
    if env_workers.isdigit():
        lc0_workers = max(1, min(4, int(env_workers)))

    base_cfg = kotov_engine.KotovConfig.from_env()
    kotov_candidates = base_cfg.candidates_k
    kotov_depth = base_cfg.max_depth
    kotov_max_nodes = base_cfg.max_nodes

    core: CoreProcess | None = CoreProcess(hash_mb=hash_mb) if engine_mode == "legacy" else None
    oracle: neural_oracle.NeuralOracle | None = injected_oracle
    oracle_dirty = False

    def _get_or_create_oracle() -> neural_oracle.NeuralOracle:
        nonlocal oracle, oracle_dirty
        if injected_oracle is not None:
            return injected_oracle
        if oracle is None or oracle_dirty:
            if oracle is not None:
                oracle.close()
            oracle = neural_oracle.Lc0NeuralOracle(
                lc0_path or None,
                weights_path or None,
                threads=lc0_threads,
                workers=lc0_workers,
            )
            oracle_dirty = False
        return oracle

    tools_executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=4, thread_name_prefix="neon-tools"
    )
    pos_cmd = "position startpos"
    board = chess.Board()
    history: list[str] = []

    cmd_queue: queue.Queue[str | None] = queue.Queue()
    searching = threading.Event()
    stop_event = threading.Event()

    def _stdin_reader() -> None:
        try:
            for raw_line in in_stream:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                if stripped.split()[0] == "stop" and searching.is_set():
                    stop_event.set()
                    if core is not None:
                        core.send_stop()
                    continue
                cmd_queue.put(stripped)
        except Exception:
            pass
        finally:
            cmd_queue.put(None)

    reader_thread = threading.Thread(target=_stdin_reader, name="neon-stdin", daemon=True)
    reader_thread.start()

    try:
        while True:
            line = cmd_queue.get()
            if line is None:
                break
            cmd = line.split()[0]

            if cmd == "uci":
                emit(f"id name {KOTOV_ENGINE_NAME if engine_mode == 'kotov' else ENGINE_NAME}")
                emit(f"id author {ENGINE_AUTHOR}")
                emit(f"option name EngineMode type combo default {engine_mode} var kotov var legacy")
                emit("option name Lc0Path type string default ")
                emit("option name WeightsFile type string default ")
                emit(f"option name Lc0Threads type spin default {lc0_threads} min 1 max 16")
                emit(f"option name Lc0Workers type spin default {lc0_workers} min 1 max 4")
                emit(f"option name KotovCandidates type spin default {kotov_candidates} min 2 max 6")
                emit(f"option name KotovDepth type spin default {kotov_depth} min 1 max 8")
                emit(f"option name KotovMaxNodes type spin default {kotov_max_nodes} min 16 max 1000")
                emit("option name Hash type spin default 64 min 1 max 2048")
                emit("option name MoveTimeMs type spin default 3000 min 50 max 120000")
                emit(f"option name ToolsDir type string default {ENGINE_DIR / 'tools'}")
                emit(f"option name MemoryFile type string default {ENGINE_DIR / 'MEMORY.md'}")
                emit("option name ThinkingFile type string default ")
                emit("option name IncludeSharedTools type check default true")
                emit("uciok", flush=True)

            elif cmd == "isready":
                if engine_mode == "kotov":
                    try:
                        active_oracle = _get_or_create_oracle()
                        if isinstance(active_oracle, neural_oracle.Lc0NeuralOracle):
                            active_oracle.start()
                    except Exception as exc:
                        emit(f"info string ERROR: neural oracle unavailable: {exc}")
                else:
                    if core is None:
                        core = CoreProcess(hash_mb=hash_mb)
                    ok, err = core.start()
                    if not ok:
                        emit(f"info string engine failure: {err}")
                emit("readyok", flush=True)

            elif cmd == "ucinewgame":
                board = chess.Board()
                history = []
                pos_cmd = "position startpos"
                if engine_mode == "kotov":
                    if oracle is not None:
                        try:
                            oracle.new_game()
                        except Exception as exc:
                            emit(f"info string ERROR: neural oracle ucinewgame failed: {exc}", flush=True)
                elif core is not None:
                    core.new_game()

            elif cmd == "setoption":
                low = line.lower()
                name_idx = low.find("name ")
                if name_idx != -1:
                    rest = line[name_idx + 5:]
                    rest_low = rest.lower()
                    val_idx = rest_low.find(" value ")
                    if val_idx != -1:
                        opt_name = rest[:val_idx].strip()
                        opt_val = rest[val_idx + 7:].strip()
                    elif rest_low.endswith(" value"):
                        opt_name = rest[:-6].strip()
                        opt_val = ""
                    else:
                        opt_name = rest.strip()
                        opt_val = ""

                    key = opt_name.lower()
                    if key == "enginemode":
                        val_low = opt_val.strip().lower()
                        if val_low in ("kotov", "legacy"):
                            engine_mode = val_low
                    elif key == "lc0path":
                        lc0_path = opt_val
                        oracle_dirty = True
                    elif key == "weightsfile":
                        weights_path = opt_val
                        oracle_dirty = True
                    elif key == "lc0threads":
                        try:
                            lc0_threads = max(1, min(16, int(opt_val)))
                            oracle_dirty = True
                        except ValueError:
                            pass
                    elif key == "lc0workers":
                        try:
                            lc0_workers = max(1, min(4, int(opt_val)))
                            oracle_dirty = True
                        except ValueError:
                            pass
                    elif key == "kotovcandidates":
                        try:
                            kotov_candidates = max(2, min(6, int(opt_val)))
                        except ValueError:
                            pass
                    elif key == "kotovdepth":
                        try:
                            kotov_depth = max(1, min(8, int(opt_val)))
                        except ValueError:
                            pass
                    elif key == "kotovmaxnodes":
                        try:
                            kotov_max_nodes = max(16, min(1000, int(opt_val)))
                        except ValueError:
                            pass
                    elif key == "hash":
                        try:
                            hash_mb = max(1, min(2048, int(opt_val)))
                            if core is not None:
                                core.set_hash(hash_mb)
                        except ValueError:
                            pass
                    elif key == "movetimems":
                        try:
                            move_time_ms = max(50, min(120000, int(opt_val)))
                        except ValueError:
                            pass
                    elif key == "toolsdir":
                        tools_dir = Path(opt_val) if opt_val else None
                    elif key == "memoryfile":
                        if opt_val:
                            memory_file = Path(opt_val)
                    elif key == "thinkingfile":
                        thinking_file = Path(opt_val) if opt_val else None
                    elif key == "includesharedtools":
                        include_shared = _parse_bool(opt_val, True)

            elif cmd == "position":
                board, history, pos_cmd = _parse_position_cmd(line)

            elif cmd == "go":
                legal_moves = list(board.legal_moves)
                if not legal_moves:
                    emit("info string no legal moves in position")
                    emit("bestmove 0000", flush=True)
                    continue

                go_args, core_go, budget_ms = _parse_go_cmd(
                    line, move_time_ms, board_turn=board.turn
                )
                per_tool_timeout = min(
                    player_tools.RUN_TIMEOUT_SECONDS,
                    max(1.2, min(2.5, budget_ms / 1000.0 * 0.5 + 0.4)),
                )
                tool_wall_cap = min(
                    player_tools.RUN_TIMEOUT_SECONDS,
                    max(0.8, min(2.5, budget_ms / 1000.0 * 0.45 + 0.3)),
                )
                tool_deadline = time.monotonic() + tool_wall_cap

                try:
                    tool_futures, tool_skipped = _submit_tools(
                        tools_executor,
                        tools_dir,
                        board,
                        history,
                        go_args,
                        timeout=per_tool_timeout,
                        include_shared=include_shared,
                    )
                except Exception:
                    tool_futures, tool_skipped = [], []

                if engine_mode == "kotov":
                    stop_event.clear()
                    searching.set()
                    active_thinking = _resolve_thinking_file(thinking_file)
                    try:
                        active_oracle = _get_or_create_oracle()
                        if isinstance(active_oracle, neural_oracle.Lc0NeuralOracle):
                            active_oracle.start()
                    except Exception as exc:
                        searching.clear()
                        for _, fut in tool_futures:
                            fut.cancel()
                        err_msg = f"ERROR: neural oracle unavailable (no fallback): {exc}"
                        _write_thinking_file(active_thinking, err_msg + "\n")
                        emit(f"info string {_ascii_clean(err_msg)}")
                        emit("bestmove 0000", flush=True)
                        continue

                    try:
                        tools_block = _collect_tools(
                            tool_futures, tool_skipped, deadline=tool_deadline
                        )
                        flagged = player_tools.flagged_moves(tools_block.results, board)
                        tool_notes = _summarize_tool_notes(tools_block)
                    except Exception:
                        tools_block = player_tools.ToolsBlock()
                        flagged = {}
                        tool_notes = []

                    try:
                        cfg = kotov_engine.KotovConfig(
                            candidates_k=kotov_candidates,
                            max_depth=kotov_depth,
                            max_nodes=kotov_max_nodes,
                        )
                        res = kotov_engine.choose_move(
                            board,
                            active_oracle,
                            config=cfg,
                            budget_ms=budget_ms,
                            flagged_moves=flagged,
                            tool_notes=tool_notes,
                            stop_event=stop_event,
                        )
                    except Exception as exc:
                        err_msg = f"ERROR: kotov neural engine failed (no fallback): {exc}"
                        _write_thinking_file(active_thinking, err_msg + "\n")
                        emit(f"info string {_ascii_clean(err_msg)}")
                        emit("bestmove 0000", flush=True)
                        continue
                    finally:
                        searching.clear()

                    _write_thinking_file(active_thinking, res.trace)
                    pv_str = " ".join(res.pv_uci) if res.pv_uci else res.chosen_uci
                    nps = int(res.nodes * 1000 / max(1, res.elapsed_ms))
                    if res.mate is not None:
                        score_tok = f"mate {res.mate}"
                    else:
                        score_tok = f"cp {res.eval_cp}"
                    emit(
                        f"info depth {res.depth} nodes {res.nodes} time {res.elapsed_ms} "
                        f"nps {nps} score {score_tok} pv {pv_str}"
                    )
                    b64_trace = base64.b64encode(res.trace.encode("utf-8")).decode("ascii")
                    emit(f"info string THINKING_B64 {b64_trace}")
                    emit(f"info string COMMENT {_ascii_clean(res.comment)}")
                    emit(f"bestmove {res.chosen_uci}", flush=True)
                    continue

                # Legacy Rust cognitive core mode (explicitly opted-in only).
                if core is None:
                    core = CoreProcess(hash_mb=hash_mb)
                searching.set()
                try:
                    chosen_uci, info_lines, human_think = core.run_search(
                        pos_cmd, core_go, [], strict_avoid=False
                    )
                except Exception as exc:
                    searching.clear()
                    for _, fut in tool_futures:
                        fut.cancel()
                    emit(f"info string engine failure: {exc}")
                    emit("bestmove 0000", flush=True)
                    continue
                finally:
                    searching.clear()

                try:
                    tools_block = _collect_tools(
                        tool_futures, tool_skipped, deadline=tool_deadline
                    )
                    flagged = player_tools.flagged_moves(tools_block.results, board)
                except Exception:
                    tools_block = player_tools.ToolsBlock()
                    flagged = {}

                avoid_list = sorted(flagged.keys())

                gate_event: dict | None = None
                mate_val = human_think.get("mate")
                score_cp = int(human_think.get("search_score_cp", 0) or 0)
                is_decisive_win = (mate_val is not None and int(mate_val) > 0) or score_cp >= 350

                if chosen_uci in flagged and not is_decisive_win:
                    gate_ms = max(150, min(1500, int(budget_ms * 0.35)))
                    try:
                        alt_uci, alt_info, alt_think = core.run_search(
                            pos_cmd, f"go movetime {gate_ms}", avoid_list, strict_avoid=True
                        )
                        alt_mate = alt_think.get("mate")
                        alt_safe = alt_uci not in flagged and not (
                            alt_mate is not None and int(alt_mate) < 0 and (mate_val is None or int(mate_val) >= 0)
                        )
                        try:
                            alt_legal = chess.Move.from_uci(alt_uci) in board.legal_moves
                        except ValueError:
                            alt_legal = False

                        gate_event = {
                            "fired": True,
                            "refused": chosen_uci,
                            "reason": flagged[chosen_uci],
                            "adopted": alt_uci,
                            "accepted": bool(alt_legal and alt_safe),
                        }
                        if gate_event["accepted"]:
                            chosen_uci = alt_uci
                            info_lines = alt_info
                            human_think = alt_think
                    except Exception:
                        pass

                chosen_san = _move_to_san(board, chosen_uci)
                plan = human_think.get("plan", "Play principled chess")
                comment = human_think.get("comment") or f"Playing {chosen_san} ({chosen_uci}) - {plan}"
                if gate_event and gate_event.get("accepted"):
                    ref_san = _move_to_san(board, gate_event["refused"])
                    comment = (
                        f"Avoided {ref_san} ({gate_event['reason']}); "
                        f"playing {chosen_san} - {plan}"
                    )

                active_thinking = _resolve_thinking_file(thinking_file)
                if active_thinking is not None:
                    mem_note = _read_memory_summary(memory_file)
                    trace = _format_human_trace(
                        board,
                        human_think,
                        tools_block,
                        flagged,
                        gate_event,
                        chosen_uci,
                        mem_note,
                    )
                    _write_thinking_file(active_thinking, trace)

                for info_line in info_lines:
                    emit(info_line)
                emit(f"info string COMMENT {_ascii_clean(comment)}")
                emit(f"bestmove {chosen_uci}", flush=True)

            elif cmd == "stop":
                stop_event.set()
                if core is not None:
                    core.send_stop()

            elif cmd == "quit":
                break
    finally:
        if core is not None:
            core.close()
        if oracle is not None and oracle is not injected_oracle:
            oracle.close()
        tools_executor.shutdown(wait=True, cancel_futures=True)


def main() -> None:
    run_uci_loop()


if __name__ == "__main__":
    main()
