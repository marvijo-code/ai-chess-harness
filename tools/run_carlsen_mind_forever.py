"""Continuous self-improving tournament runner for uci_carlsen_mind.

Runs continuous round-robin tournaments pitting uci_carlsen_mind (<VERSION>)
against uci_natural_theory, Playbook-chess, and Stockfish 19 (D1/D2), runs
PyTorch self-improvement after every game for BOTH uci_carlsen_mind and
uci_natural_theory, bumps uci_carlsen_mind VERSION whenever wisdom improves
(with optional --auto-push-version), and streams live state + archives to
marvijo.com/ai-chess via --relay-ingest + --token-file with a
--respect-active-tournament politeness guard on /healthz.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import importlib.util
import itertools
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_FALLBACK = Path(r"C:\dev\chess-harness-codex")
CARLSEN_DIR = ROOT / "engines" / "uci-carlsen-mind"
THEORY_DIR = ROOT / "engines" / "uci-natural-theory"
DEFAULT_OUT_DIR = ROOT / "out" / "uci-carlsen-mind-tournament"
SF_ANALYSIS_NAME = "Stockfish 19"


def _iso_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _clean_no_dashes(text: str) -> str:
    return (text or "").replace("\u2014", " - ").replace("\u2013", "-")


def _sanitize_slug(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9-]+", "-", raw or "").strip("-")
    return (cleaned or "carlsen-mind-live")[:80]


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0 or pid == os.getpid():
        return False
    if os.name == "nt":
        try:
            import ctypes

            process_query_limited = 0x1000
            still_active = 259
            handle = ctypes.windll.kernel32.OpenProcess(process_query_limited, False, int(pid))
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == still_active
                return True
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _claim_pid_file(pid_file: Path) -> bool:
    """Return True if this process claimed pid_file, False if another live instance owns it."""
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    if pid_file.exists():
        try:
            existing_pid = int(pid_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            existing_pid = 0
        if existing_pid > 0 and _is_pid_alive(existing_pid):
            print(
                f"[pid] Live runner already active (pid={existing_pid}, pid_file={pid_file}). "
                "Refusing to double-launch; exiting cleanly.",
                flush=True,
            )
            return False
    _atomic_write_text(pid_file, f"{os.getpid()}\n")
    return True


def _release_pid_file(pid_file: Path) -> None:
    try:
        if pid_file.exists():
            raw = pid_file.read_text(encoding="utf-8").strip()
            if raw == str(os.getpid()):
                pid_file.unlink(missing_ok=True)
    except OSError:
        pass


def _load_isolated_module(mod_name: str, file_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {mod_name} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    parent_str = str(file_path.parent)
    if parent_str not in sys.path:
        sys.path.insert(0, parent_str)
    spec.loader.exec_module(mod)
    return mod


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    path.write_text(text, encoding="utf-8")
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        pass


def resolve_engine_path(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute() and p.exists():
        return p
    cand1 = ROOT / raw_path
    if cand1.exists():
        return cand1
    cand2 = MAIN_REPO_FALLBACK / raw_path
    if cand2.exists():
        return cand2
    if "stockfish" in raw_path.lower():
        sf_ptr = MAIN_REPO_FALLBACK / "out" / "sf19" / "sf19-path.txt"
        if sf_ptr.exists():
            target = Path(sf_ptr.read_text(encoding="utf-8").strip())
            if target.exists():
                return target
    raise FileNotFoundError(f"Engine binary not found: {raw_path}")


def read_carlsen_version() -> str:
    vp = CARLSEN_DIR / "VERSION"
    if vp.exists():
        raw = vp.read_text(encoding="utf-8").strip()
        if raw:
            return raw
    return "v0.1"


def _default_sf_bin() -> str:
    return (
        "out/sf19/stockfish/stockfish-windows-x86-64-universal.exe"
        if os.name == "nt"
        else "/home/marvijo/sf19/stockfish/stockfish-linux-x86-64-universal"
    )


def default_players(
    carlsen_ver: str,
    sf_depth: int = 1,
    include_sf_d2: bool = False,
    include_playbook: bool = True,
) -> list[dict[str, Any]]:
    is_win = os.name == "nt"
    carlsen_bin = "engines/uci-carlsen-mind/uci-carlsen-mind.cmd" if is_win else "engines/uci-carlsen-mind/uci-carlsen-mind.sh"
    theory_bin = "engines/uci-natural-theory/uci-natural-theory.cmd" if is_win else "engines/uci-natural-theory/uci-natural-theory.sh"
    playbook_bin = "engines/playbook-chess/playbook-chess.cmd" if is_win else "engines/playbook-chess/playbook_chess_uci.py"
    sf_bin = _default_sf_bin()
    players: list[dict[str, Any]] = [
        {
            "key": "carlsen",
            "name": f"uci_carlsen_mind {carlsen_ver}",
            "provider": "uci",
            "model": f"uci_carlsen_mind-{carlsen_ver}",
            "path": carlsen_bin,
            "options": {"Hash": "64", "AutoTrain": "false", "DrawContempt": "24"},
        },
        {
            "key": "theory",
            "name": "uci_natural_theory",
            "provider": "uci",
            "model": "uci_natural_theory",
            "path": theory_bin,
            "options": {"Hash": "64", "AutoTrain": "false", "DrawContempt": "20"},
        },
    ]
    if include_playbook:
        players.append({
            "key": "playbook",
            "name": "Playbook-chess",
            "provider": "uci",
            "model": "playbook-chess",
            "path": playbook_bin,
            "options": {"Hash": "64"},
        })
    players.append({
        "key": f"sf_d{sf_depth}",
        "name": f"Stockfish 19 (D{sf_depth})",
        "provider": "uci",
        "model": f"stockfish-19-d{sf_depth}",
        "depth": sf_depth,
        "path": sf_bin,
        "options": {"Threads": "1", "Hash": "64"},
    })
    if include_sf_d2 and sf_depth != 2:
        players.append({
            "key": "sf_d2",
            "name": "Stockfish 19 (D2)",
            "provider": "uci",
            "model": "stockfish-19-d2",
            "depth": 2,
            "path": sf_bin,
            "options": {"Threads": "1", "Hash": "64"},
        })
    return players


class UciClient:
    def __init__(self, spec: dict[str, Any], thinking_file: Path | None = None) -> None:
        self.spec = spec
        self.key = str(spec.get("key") or spec["name"])
        self.name = str(spec["name"])
        self.path = resolve_engine_path(str(spec["path"]))
        self.depth = spec.get("depth")
        self.thinking_file = thinking_file
        self.options = dict(spec.get("options") or {})
        if thinking_file is not None and (
            "carlsen" in self.name.lower() or "theory" in self.name.lower()
        ):
            self.options["ThinkingFile"] = str(thinking_file)

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        argv = [sys.executable, str(self.path)] if self.path.suffix == ".py" else [str(self.path)]
        self.proc = subprocess.Popen(
            argv,
            cwd=str(self.path.parent),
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
        self.send("uci")
        self.read_until("uciok", 30.0)
        for k, v in self.options.items():
            self.send(f"setoption name {k} value {v}")
        self.send("isready")
        self.read_until("readyok", 30.0)

    def send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def read_until(self, prefix: str, timeout: float = 30.0) -> list[str]:
        assert self.proc.stdout is not None
        deadline = time.monotonic() + timeout
        lines: list[str] = []
        while time.monotonic() < deadline:
            line = self.proc.stdout.readline()
            if line == "":
                raise RuntimeError(f"{self.name} exited unexpectedly; saw {lines[-5:]!r}")
            line = line.rstrip("\r\n")
            lines.append(line)
            if line.startswith(prefix):
                return lines
        raise TimeoutError(f"{self.name} timed out waiting for {prefix!r}")

    def new_game(self) -> None:
        self.send("ucinewgame")
        self.send("isready")
        self.read_until("readyok", 30.0)

    def record_result(self, outcome_token: str) -> None:
        self.send(f"recordresult {outcome_token}")
        self.send("isready")
        self.read_until("readyok", 30.0)

    def go(
        self,
        board: chess.Board,
        movetime_ms: int,
        wtime_ms: int | None = None,
        btime_ms: int | None = None,
    ) -> tuple[chess.Move | None, list[str], int]:
        self.send(f"position fen {board.fen()}")
        if self.depth:
            self.send(f"go depth {int(self.depth)}")
        elif wtime_ms is not None and btime_ms is not None and "carlsen" in self.name.lower():
            # Pass real clocks alongside movetime so Bracket B clock_pressure_complexity activates!
            self.send(f"go movetime {int(movetime_ms)} wtime {int(wtime_ms)} btime {int(btime_ms)}")
        else:
            self.send(f"go movetime {int(movetime_ms)}")
        t0 = time.perf_counter()
        lines = self.read_until("bestmove ", max(30.0, movetime_ms / 1000.0 + 15.0))
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        best_line = lines[-1]
        parts = best_line.split()
        uci_str = parts[1] if len(parts) >= 2 else "0000"
        if uci_str == "0000":
            return None, lines, elapsed_ms
        mv = chess.Move.from_uci(uci_str)
        if mv not in board.legal_moves:
            raise RuntimeError(f"{self.name} returned illegal move {uci_str} on {board.fen()}")
        return mv, lines, elapsed_ms

    def go_eval(self, board: chess.Board, depth: int, timeout: float = 4.0) -> tuple[str, list[str]]:
        self.send(f"position fen {board.fen()}")
        self.send(f"go depth {int(depth)}")
        lines = self.read_until("bestmove ", timeout=timeout)
        best_line = lines[-1]
        parts = best_line.split()
        best_uci = parts[1] if len(parts) >= 2 else "(none)"
        return best_uci, lines

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.send("quit")
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()


class RelayStreamer:
    """Polite relay streamer for marvijo.com/ai-chess with /healthz active-tournament guard."""

    def __init__(
        self,
        ingest_url: str,
        token: str | None,
        respect_active: bool = True,
        take_live: bool = False,
        grace_seconds: float = 300.0,
    ) -> None:
        self.ingest_url = ingest_url.rstrip("/") if ingest_url else ""
        self.token = token
        self.respect_active = bool(respect_active) and not bool(take_live)
        self.grace_seconds = float(grace_seconds)
        self.last_check_ts = 0.0
        self.blocked_by_other = False
        self.blocked_tournament_id: str | None = None
        self._local_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @property
    def enabled(self) -> bool:
        return bool(self.ingest_url)

    def _open(self, req: urllib.request.Request, timeout: float):
        url = req.full_url
        if "127.0.0.1" in url or "localhost" in url:
            return self._local_opener.open(req, timeout=timeout)
        return urllib.request.urlopen(req, timeout=timeout)

    def _headers(self, content_type: str = "application/json", gzipped: bool = False) -> dict[str, str]:
        h = {"Content-Type": content_type}
        if gzipped:
            h["Content-Encoding"] = "gzip"
        if self.token:
            h["X-Ingest-Token"] = self.token
        return h

    def _is_remote_tournament_done(self, tid: str) -> bool:
        candidates: list[str] = [self.ingest_url + "/api/tournament"]
        try:
            parsed = urllib.parse.urlparse(self.ingest_url)
            if parsed.port == 8781 and parsed.hostname:
                candidates.append(f"{parsed.scheme}://{parsed.hostname}:8780/api/tournament")
        except Exception:
            pass
        candidates.append("https://marvijo.com/ai-chess/api/tournament")

        for url in candidates:
            try:
                req = urllib.request.Request(
                    url,
                    method="GET",
                    headers={"Accept": "application/json", "User-Agent": "carlsen-mind-runner/1.0"},
                )
                with self._open(req, timeout=4) as resp:
                    raw = resp.read()
                    if raw[:2] == b"\x1f\x8b":
                        raw = gzip.decompress(raw)
                    st = json.loads(raw.decode("utf-8"))
                if not isinstance(st, dict):
                    continue
                if st.get("id") and str(st.get("id")) != str(tid):
                    continue
                return bool(st.get("finished")) or bool(st.get("abandoned"))
            except Exception:
                continue
        return False

    def can_publish(self, own_slug: str, force_check: bool = False) -> bool:
        if not self.enabled:
            return False
        if not self.respect_active:
            return True
        now = time.monotonic()
        if not force_check and (now - self.last_check_ts) < 15.0:
            return not self.blocked_by_other
        self.last_check_ts = now
        try:
            req = urllib.request.Request(self.ingest_url + "/healthz", method="GET")
            with self._open(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            print(f"[relay] /healthz probe failed ({exc}); skipping push for safety", flush=True)
            self.blocked_by_other = True
            return False

        tid = data.get("tournament_id")
        age = data.get("state_age_s")
        if tid and tid != own_slug and age is not None and float(age) < self.grace_seconds:
            if bool(data.get("finished")) or bool(data.get("abandoned")) or self._is_remote_tournament_done(str(tid)):
                print(
                    f"[relay] Previous tournament {tid} is finished/abandoned "
                    f"(updated {float(age):.0f}s ago); taking relay live immediately.",
                    flush=True,
                )
                self.blocked_by_other = False
                self.blocked_tournament_id = None
                return True
            if not self.blocked_by_other or self.blocked_tournament_id != tid:
                print(
                    f"[relay] Polite guard active: {tid} updated {float(age):.0f}s ago "
                    f"(< {int(self.grace_seconds)}s). Skipping relay push (pass --take-live to override).",
                    flush=True,
                )
            self.blocked_by_other = True
            self.blocked_tournament_id = str(tid)
            return False

        if self.blocked_by_other:
            print("[relay] Active tournament finished/idle; taking relay live now!", flush=True)
        self.blocked_by_other = False
        self.blocked_tournament_id = None
        return True

    def push_state(self, state: dict[str, Any]) -> bool:
        own_slug = str(state.get("id") or "")
        if not self.can_publish(own_slug):
            return False
        body = gzip.compress(json.dumps(state).encode("utf-8"))
        req = urllib.request.Request(
            self.ingest_url + "/ingest/state",
            data=body,
            headers=self._headers("application/json", gzipped=True),
            method="POST",
        )
        try:
            with self._open(req, timeout=10):
                return True
        except Exception as exc:
            print(f"[relay] state push failed: {exc}", flush=True)
            return False

    def push_thinking(self, own_slug: str, game_id: str, ply: int, text: str) -> None:
        if not text or ply < 1 or ply > 1000 or not self.can_publish(own_slug):
            return
        payload = {
            "tournament_id": own_slug,
            "game": game_id,
            "ply": int(ply),
            "text": text,
            "from": 0,
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.ingest_url + "/ingest/thinking",
            data=body,
            headers=self._headers("application/json", gzipped=False),
            method="POST",
        )
        try:
            with self._open(req, timeout=5):
                pass
        except Exception:
            pass

    def push_archive(self, state: dict[str, Any], summary: dict[str, Any]) -> bool:
        own_slug = str(state.get("id") or "")
        if not self.can_publish(own_slug, force_check=True):
            return False
        body = gzip.compress(json.dumps({"summary": summary, "state": state}).encode("utf-8"))
        req = urllib.request.Request(
            self.ingest_url + "/ingest/archive",
            data=body,
            headers=self._headers("application/json", gzipped=True),
            method="POST",
        )
        try:
            with self._open(req, timeout=15):
                return True
        except Exception as exc:
            print(f"[relay] archive push failed: {exc}", flush=True)
            return False


def _extract_comment(lines: list[str]) -> str:
    for line in reversed(lines):
        if line.startswith("info string COMMENT "):
            return _clean_no_dashes(line[len("info string COMMENT "):].strip())
        if line.startswith("info string carlsen "):
            return _clean_no_dashes(line[len("info string "):].strip())
        if line.startswith("info string theory "):
            return _clean_no_dashes(line[len("info string "):].strip())
        if line.startswith("info string Depth "):
            return _clean_no_dashes(line[len("info string "):].strip())
    return ""


def _extract_thinking_b64(lines: list[str]) -> str:
    for line in reversed(lines):
        if line.startswith("info string THINKING_B64 "):
            raw_b64 = line[len("info string THINKING_B64 "):].strip()
            try:
                decoded = base64.b64decode(raw_b64).decode("utf-8", errors="replace").strip()
                if decoded:
                    return _clean_no_dashes(decoded)
            except Exception:
                pass
    return ""


def _parse_uci_info(lines: list[str]) -> dict[str, Any]:
    info: dict[str, Any] = {}
    for line in lines:
        if not line.startswith("info ") or line.startswith("info string "):
            continue
        tokens = line.split()
        if "score" not in tokens:
            continue
        is_bound = "lowerbound" in tokens or "upperbound" in tokens
        parsed: dict[str, Any] = {}
        i = 1
        while i < len(tokens):
            tok = tokens[i]
            if tok == "depth" and i + 1 < len(tokens):
                try:
                    parsed["depth"] = int(tokens[i + 1])
                except ValueError:
                    pass
                i += 2
            elif tok == "nodes" and i + 1 < len(tokens):
                try:
                    parsed["nodes"] = int(tokens[i + 1])
                except ValueError:
                    pass
                i += 2
            elif tok == "nps" and i + 1 < len(tokens):
                try:
                    parsed["nps"] = int(tokens[i + 1])
                except ValueError:
                    pass
                i += 2
            elif tok == "score" and i + 2 < len(tokens):
                kind = tokens[i + 1]
                try:
                    val = int(tokens[i + 2])
                except ValueError:
                    val = None
                if kind == "cp" and val is not None:
                    parsed["cp"] = val
                    parsed["mate"] = None
                elif kind == "mate" and val is not None:
                    parsed["mate"] = val
                    parsed["cp"] = None
                i += 3
            elif tok == "pv":
                parsed["pv"] = tokens[i + 1 :]
                break
            else:
                i += 1
        if parsed and (not is_bound or not info):
            info.update(parsed)
    return info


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


def _pv_to_san(board: chess.Board, pv_uci: list[str], max_moves: int = 8) -> str:
    sim = board.copy(stack=False)
    out: list[str] = []
    for u in pv_uci[:max_moves]:
        try:
            mv = chess.Move.from_uci(u)
        except ValueError:
            break
        if mv not in sim.legal_moves:
            break
        out.append(sim.san(mv))
        sim.push(mv)
    return " ".join(out)


def _format_uci_thinking(
    engine_name: str,
    board_before: chess.Board,
    mv: chess.Move,
    san: str,
    raw_lines: list[str],
    elapsed_ms: int,
) -> str:
    info = _parse_uci_info(raw_lines)
    if not info:
        return _clean_no_dashes(f"Engine: {engine_name}\nDecision: {san} ({mv.uci()}) in {elapsed_ms} ms")
    depth = info.get("depth", 0)
    nodes = info.get("nodes", 0)
    nps = info.get("nps", 0)
    mate = info.get("mate")
    cp = info.get("cp")
    if mate is not None and mate != 0:
        eval_str = f"+M{abs(mate)}" if mate > 0 else f"-M{abs(mate)}"
    else:
        cp_val = int(cp) if cp is not None else 0
        eval_str = f"{cp_val / 100.0:+.2f} pawns ({cp_val:+d} cp)"
    pv_san = _pv_to_san(board_before, info.get("pv") or [mv.uci()])
    return _clean_no_dashes(
        f"Engine: {engine_name}\n"
        f"Search: depth={depth} | nodes={nodes} | nps={nps} | {elapsed_ms} ms\n"
        f"Eval: {eval_str}\n"
        f"PV: {pv_san}\n"
        f"Decision: {san} ({mv.uci()})"
    )


def _build_move_thinking(
    stm_cli: UciClient,
    board_before: chess.Board,
    mv: chess.Move,
    san: str,
    raw_lines: list[str],
    elapsed_ms: int,
    comment: str,
) -> str:
    if stm_cli.thinking_file and stm_cli.thinking_file.exists():
        try:
            tf_text = stm_cli.thinking_file.read_text(encoding="utf-8", errors="replace").strip()
            if tf_text:
                return _clean_no_dashes(tf_text)
        except OSError:
            pass
    b64_text = _extract_thinking_b64(raw_lines)
    if b64_text:
        return b64_text
    if comment:
        return _clean_no_dashes(comment)
    return _format_uci_thinking(stm_cli.name, board_before, mv, san, raw_lines, elapsed_ms)


def _evaluate_position_sf(
    eval_cli: UciClient | None,
    board: chess.Board,
    eval_depth: int,
    timeout: float = 4.0,
) -> tuple[int | None, int | None, str, str, int]:
    """Compute white-POV (eval_cp, mate, best_san, pv_san, depth) safely."""
    if eval_depth <= 0:
        return None, None, "", "", 0
    if board.is_checkmate():
        winner_is_white = board.turn == chess.BLACK
        return (10000 if winner_is_white else -10000), (1 if winner_is_white else -1), "", "", 0
    if board.is_game_over() or not any(board.legal_moves):
        return 0, None, "", "", 0
    if eval_cli is None:
        return None, None, "", "", 0
    try:
        best_uci, lines = eval_cli.go_eval(board, eval_depth, timeout=timeout)
        info = _parse_uci_info(lines)
        white_cp, white_mate = _to_white_pov(
            info.get("cp"),
            info.get("mate"),
            board.turn == chess.WHITE,
        )
        if white_mate is not None and white_mate != 0 and white_cp is None:
            white_cp = 10000 if white_mate > 0 else -10000
        pv_list = info.get("pv") or ([best_uci] if best_uci and best_uci != "(none)" else [])
        pv_san = _pv_to_san(board, pv_list) if pv_list else ""
        best_san = ""
        first_uci = best_uci if best_uci and best_uci != "(none)" else (pv_list[0] if pv_list else "")
        if first_uci:
            try:
                best_mv = chess.Move.from_uci(first_uci)
                if best_mv in board.legal_moves:
                    best_san = board.san(best_mv)
            except ValueError:
                pass
        used_depth = int(info.get("depth") or eval_depth)
        return white_cp, white_mate, best_san, pv_san, used_depth
    except Exception:
        return None, None, "", "", 0


def _build_training_status(
    carlsen_ver: str,
    carlsen_prog: list[dict[str, Any]],
    theory_prog: list[dict[str, Any]],
) -> tuple[dict[str, Any], str]:
    status: dict[str, Any] = {
        "carlsen_version": carlsen_ver,
        "carlsen": None,
        "natural_theory": None,
    }
    note_parts: list[str] = []
    c_trained = [e for e in carlsen_prog if e.get("trained")]
    if c_trained:
        last_c = c_trained[-1]
        status["carlsen"] = {
            "games_trained": len(c_trained),
            "loss_before": last_c.get("loss_before"),
            "loss_after": last_c.get("loss_after"),
            "loss_delta": last_c.get("loss_delta"),
            "match": last_c.get("match"),
        }
        note_parts.append(
            f"Carlsen Mind {carlsen_ver} PyTorch: {last_c.get('loss_before')} -> {last_c.get('loss_after')} "
            f"({len(c_trained)} updates)"
        )
    t_trained = [e for e in theory_prog if e.get("trained")]
    if t_trained:
        last_t = t_trained[-1]
        status["natural_theory"] = {
            "games_trained": len(t_trained),
            "loss_before": last_t.get("loss_before"),
            "loss_after": last_t.get("loss_after"),
            "loss_delta": last_t.get("loss_delta"),
            "match": last_t.get("match"),
        }
        note_parts.append(
            f"Natural Theory PyTorch: {last_t.get('loss_before')} -> {last_t.get('loss_after')} "
            f"({len(t_trained)} updates)"
        )
    notes = " | ".join(note_parts) if note_parts else (
        f"Live PyTorch training active for Carlsen Mind ({carlsen_ver}) & Natural Theory"
    )
    status["summary"] = notes
    return status, notes


def _material_adjudicate(board: chess.Board) -> tuple[str, str]:
    values = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    w_mat = sum(v * chess.popcount(board.pieces_mask(pt, chess.WHITE)) for pt, v in values.items())
    b_mat = sum(v * chess.popcount(board.pieces_mask(pt, chess.BLACK)) for pt, v in values.items())
    diff = w_mat - b_mat
    if diff >= 3:
        return "1-0", f"max plies material adjudication (+{diff} pawns)"
    if diff <= -3:
        return "0-1", f"max plies material adjudication ({diff} pawns)"
    return "1/2-1/2", "max plies draw"


def _elo_update(r_w: float, r_b: float, s_w: float, k: float = 32.0) -> tuple[float, float]:
    exp_w = 1.0 / (1.0 + 10.0 ** ((r_b - r_w) / 400.0))
    delta = k * (s_w - exp_w)
    return r_w + delta, r_b - delta


def run_single_tournament(
    cycle_idx: int,
    out_dir: Path,
    games_per_pair: int,
    movetime_ms: int,
    max_plies: int,
    sf_depth: int,
    include_sf_d2: bool,
    relay: RelayStreamer,
    carlsen_trainer: Any,
    theory_trainer: Any,
    version_bumper: Any,
    auto_push_version: bool,
    config_path: Path | None = None,
    eval_depth: int = 6,
    no_playbook: bool = False,
) -> dict[str, Any]:
    carlsen_ver = read_carlsen_version()
    if config_path is not None and config_path.exists():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        players_spec = list(cfg["players"])
        if no_playbook:
            players_spec = [p for p in players_spec if "playbook" not in str(p.get("name", "")).lower()]
        title = str(cfg.get("title", f"Carlsen Mind {carlsen_ver} Self-Improving Arena"))
        base_time_ms = max(60000, int(cfg.get("timeControlMs", cfg.get("baseTimeMs", max(60000, movetime_ms * 60)))))
        inc_ms = max(1000, int(cfg.get("incrementMs", movetime_ms)))
        max_attempts = int(cfg.get("maxAttempts", 1))
        fmt = str(cfg.get("format", "round-robin"))
        start_elo = float(cfg.get("startElo", 1500))
        elo_k = float(cfg.get("eloK", 32))
    else:
        players_spec = default_players(
            carlsen_ver,
            sf_depth=sf_depth,
            include_sf_d2=include_sf_d2,
            include_playbook=not no_playbook,
        )
        if no_playbook:
            title = f"Carlsen Mind ({carlsen_ver}) & Natural Theory Live Training vs Stockfish 19"
        else:
            title = f"Carlsen Mind ({carlsen_ver}) vs Natural Theory vs Playbook vs SF19"
        base_time_ms = max(60000, movetime_ms * 60)
        inc_ms = max(1000, movetime_ms)
        max_attempts = 1
        fmt = "round-robin"
        start_elo = 1500.0
        elo_k = 32.0

    out_dir.mkdir(parents=True, exist_ok=True)
    thinking_carlsen = out_dir / "carlsen_thinking.txt"
    thinking_theory = out_dir / "theory_thinking.txt"
    state_path = out_dir / "state.json"
    pgn_path = out_dir / "games.pgn"
    summary_path = out_dir / "summary.json"

    slug = _sanitize_slug(f"carlsen-mind-{carlsen_ver}-c{cycle_idx}-{time.strftime('%Y%m%d-%H%M%S')}")
    live_url = f"https://marvijo.com/ai-chess?id={slug}"
    created_at = _iso_now()
    clients: dict[str, UciClient] = {}
    eval_cli: UciClient | None = None
    carlsen_player_name: str | None = None
    theory_player_name: str | None = None

    sf_raw_path = _default_sf_bin()
    for p in players_spec:
        if "stockfish" in str(p.get("name", "")).lower() or "stockfish" in str(p.get("path", "")).lower():
            sf_raw_path = str(p["path"])
            break

    eval_depth = max(0, int(eval_depth))
    schedule: list[tuple[str, str]] = []
    pairs = list(itertools.combinations([str(p["name"]) for p in players_spec], 2))
    for g_idx in range(games_per_pair):
        for a, b in pairs:
            schedule.append((a, b) if (g_idx % 2 == 0) else (b, a))

    elos: dict[str, float] = {str(p["name"]): start_elo for p in players_spec}
    stats: dict[str, dict[str, Any]] = {
        str(p["name"]): {
            "name": str(p["name"]),
            "points": 0.0,
            "played": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "invalid_attempts": 0,
            "forfeits": 0,
            "flags": 0,
        }
        for p in players_spec
    }

    state_games: dict[str, dict[str, Any]] = {}
    rounds: list[dict[str, Any]] = []
    eval_track: dict[str, dict[str, Any]] = {}
    analysis: dict[str, dict[str, Any]] = {}
    pgn_chunks: list[str] = []
    carlsen_training_prog: list[dict[str, Any]] = []
    theory_training_prog: list[dict[str, Any]] = []
    current_round_num = 1

    def build_and_save_state(
        current_round: int,
        finished_all: bool,
        *,
        abandoned: bool = False,
        stop_reason: str = "",
    ) -> dict[str, Any]:
        standings = []
        ranked = sorted(
            stats.values(),
            key=lambda r: (-r["points"], -r["wins"], -elos[r["name"]], r["name"]),
        )
        for rank, row in enumerate(ranked, start=1):
            e_now = elos[row["name"]]
            standings.append({
                **row,
                "rank": rank,
                "elo": round(e_now, 1),
                "elo_delta": round(e_now - start_elo, 1),
            })
        winner = standings[0]["name"] if finished_all and not abandoned and standings else None
        training_status, notes = _build_training_status(
            carlsen_ver, carlsen_training_prog, theory_training_prog
        )
        payload: dict[str, Any] = {
            "id": slug,
            "title": title,
            "live_url": live_url,
            "games": state_games,
            "standings": standings,
            "players": [
                {"name": p["name"], "provider": p.get("provider", "uci"), "model": p.get("model", p["name"])}
                for p in players_spec
            ],
            "config": {
                "format": fmt,
                "timeControlMs": base_time_ms,
                "incrementMs": inc_ms,
                "movetimeMs": movetime_ms,
                "maxAttempts": max_attempts,
                "startElo": int(start_elo),
                "eloK": int(elo_k),
                "rounds": len(schedule),
            },
            "current_round": current_round,
            "rounds": rounds,
            "games_total": len(schedule),
            "eval_track": eval_track,
            "analysis": analysis,
            "analysis_engine": SF_ANALYSIS_NAME if eval_depth > 0 and eval_cli is not None else None,
            "finished": finished_all,
            "abandoned": abandoned,
            "winner": winner,
            "champion": winner,
            "carlsen_version": carlsen_ver,
            "training_status": training_status,
            "notes": notes,
            "carlsen_training_progression": carlsen_training_prog,
            "theory_training_progression": theory_training_prog,
            "created_at": created_at,
            "updated_at": _iso_now(),
            "updated_epoch_ms": int(time.time() * 1000),
        }
        if stop_reason:
            payload["stop_reason"] = _clean_no_dashes(stop_reason)
        _atomic_write_text(state_path, json.dumps(payload, indent=2) + "\n")
        if relay.enabled:
            relay.push_state(payload)
        return payload

    try:
        if eval_depth > 0:
            try:
                eval_cli = UciClient(
                    {
                        "key": "eval_sf19",
                        "name": SF_ANALYSIS_NAME,
                        "provider": "uci",
                        "model": "stockfish-19-eval",
                        "path": sf_raw_path,
                        "options": {"Threads": "1", "Hash": "32"},
                    }
                )
            except Exception as exc:
                print(f"[eval] SF19 eval client unavailable ({exc}); live eval bar disabled", flush=True)
                eval_cli = None
                eval_depth = 0

        for p in players_spec:
            pname = str(p["name"])
            tfile = None
            if "carlsen" in pname.lower():
                tfile = thinking_carlsen
                carlsen_player_name = pname
            elif "theory" in pname.lower():
                tfile = thinking_theory
                theory_player_name = pname
            clients[pname] = UciClient(p, thinking_file=tfile)

        for game_num, (white_name, black_name) in enumerate(schedule, start=1):
            current_round_num = game_num
            gid = f"r{game_num}b1"
            w_cli = clients[white_name]
            b_cli = clients[black_name]
            w_cli.new_game()
            b_cli.new_game()
            if eval_cli is not None:
                try:
                    eval_cli.new_game()
                except Exception:
                    pass

            board = chess.Board()
            moves_log: list[dict[str, Any]] = []
            pgn_game = chess.pgn.Game()
            pgn_game.headers["Event"] = title
            pgn_game.headers["Site"] = "marvijo.com/ai-chess"
            pgn_game.headers["Date"] = time.strftime("%Y.%m.%d")
            pgn_game.headers["Round"] = str(game_num)
            pgn_game.headers["White"] = white_name
            pgn_game.headers["Black"] = black_name
            pgn_node = pgn_game

            clocks = {"white": base_time_ms, "black": base_time_ms}
            state_games[gid] = {
                "id": gid,
                "board": 1,
                "round": game_num,
                "white": white_name,
                "black": black_name,
                "status": "live",
                "result": "*",
                "termination": "",
                "fen": board.fen(),
                "moves": moves_log,
                "clocks": dict(clocks),
                "thinking": None,
            }
            rounds.append({
                "round": game_num,
                "status": "live",
                "pairings": [{"game_id": gid, "white": white_name, "black": black_name}],
            })

            if eval_depth > 0 and eval_cli is not None:
                cp0, mate0, best0, pv0, d0 = _evaluate_position_sf(eval_cli, board, eval_depth, timeout=4.0)
                eval_track[gid] = {
                    "depth": d0 or eval_depth,
                    "cp": [cp0 if cp0 is not None else 20],
                    "best": [best0 or "e4"],
                }
                if cp0 is not None or mate0 is not None:
                    ann0: dict[str, Any] = {
                        "depth": d0 or eval_depth,
                        "best": best0,
                        "pv": pv0,
                        "engine": SF_ANALYSIS_NAME,
                    }
                    if mate0 is not None and mate0 != 0:
                        ann0["mate"] = mate0
                    elif cp0 is not None:
                        ann0["cp"] = cp0
                    analysis[gid] = ann0

            build_and_save_state(game_num, False)

            result = "*"
            termination = ""
            while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
                stm_cli = w_cli if board.turn == chess.WHITE else b_cli
                side_str = "white" if board.turn == chess.WHITE else "black"

                state_games[gid]["thinking"] = {
                    "side": side_str,
                    "since_epoch_ms": int(time.time() * 1000),
                }
                build_and_save_state(game_num, False)

                mv, raw_lines, elapsed_ms = stm_cli.go(
                    board, movetime_ms, wtime_ms=clocks["white"], btime_ms=clocks["black"]
                )
                state_games[gid]["thinking"] = None
                clocks[side_str] = max(500, clocks[side_str] - elapsed_ms + inc_ms)
                if mv is None:
                    result = "0-1" if board.turn == chess.WHITE else "1-0"
                    termination = f"{stm_cli.name} forfeit (0000)"
                    stats[stm_cli.name]["forfeits"] += 1
                    break

                board_before = board.copy(stack=False)
                san = board.san(mv)
                comment = _extract_comment(raw_lines)
                if not comment and "stockfish" in stm_cli.name.lower():
                    comment = _format_uci_thinking(stm_cli.name, board_before, mv, san, raw_lines, elapsed_ms)
                thinking_text = _build_move_thinking(
                    stm_cli, board_before, mv, san, raw_lines, elapsed_ms, comment
                )

                board.push(mv)
                ply_now = board.ply()
                pgn_node = pgn_node.add_variation(mv, comment=comment)

                white_cp: int | None = None
                white_mate: int | None = None
                best_san = ""
                pv_san = ""
                used_depth = eval_depth
                if eval_depth > 0 and eval_cli is not None:
                    white_cp, white_mate, best_san, pv_san, used_depth = _evaluate_position_sf(
                        eval_cli, board, eval_depth, timeout=4.0
                    )
                    track = eval_track.setdefault(gid, {"depth": used_depth or eval_depth, "cp": [], "best": []})
                    track["depth"] = used_depth or track.get("depth") or eval_depth
                    track["cp"].append(white_cp)
                    track["best"].append(best_san)
                    if white_cp is not None or white_mate is not None:
                        ann: dict[str, Any] = {
                            "depth": used_depth or eval_depth,
                            "best": best_san,
                            "pv": pv_san,
                            "engine": SF_ANALYSIS_NAME,
                        }
                        if white_mate is not None and white_mate != 0:
                            ann["mate"] = white_mate
                        elif white_cp is not None:
                            ann["cp"] = white_cp
                        analysis[gid] = ann

                move_entry: dict[str, Any] = {
                    "ply": ply_now,
                    "side": side_str,
                    "san": san,
                    "uci": mv.uci(),
                    "tries": 1,
                    "elapsed_ms": elapsed_ms,
                    "clock_ms": clocks[side_str],
                    "comment": comment,
                }
                if white_cp is not None or (white_mate is not None and white_mate != 0):
                    move_entry["eval_pov"] = "white"
                    if white_cp is not None:
                        move_entry["eval_cp"] = white_cp
                    if white_mate is not None and white_mate != 0:
                        move_entry["mate"] = white_mate
                    if pv_san:
                        move_entry["sf_pv"] = pv_san
                moves_log.append(move_entry)

                state_games[gid]["fen"] = board.fen()
                state_games[gid]["clocks"] = dict(clocks)
                if relay.enabled and thinking_text:
                    relay.push_thinking(slug, gid, ply_now, thinking_text)
                build_and_save_state(game_num, False)

            if result == "*":
                outcome = board.outcome(claim_draw=True)
                if outcome is not None:
                    result = outcome.result()
                    termination = outcome.termination.name.lower().replace("_", " ")
                else:
                    result, termination = _material_adjudicate(board)

            pgn_game.headers["Result"] = result
            pgn_game.headers["Termination"] = termination
            pgn_chunks.append(str(pgn_game) + "\n")
            _atomic_write_text(pgn_path, "\n".join(pgn_chunks))

            state_games[gid]["thinking"] = None
            state_games[gid]["status"] = "finished"
            state_games[gid]["result"] = result
            state_games[gid]["termination"] = termination
            state_games[gid]["fen"] = board.fen()
            rounds[-1]["status"] = "finished"

            w_pts = 1.0 if result == "1-0" else (0.0 if result == "0-1" else 0.5)
            b_pts = 1.0 - w_pts
            for name, pts in ((white_name, w_pts), (black_name, b_pts)):
                stats[name]["played"] += 1
                stats[name]["points"] += pts
                if pts == 1.0:
                    stats[name]["wins"] += 1
                elif pts == 0.5:
                    stats[name]["draws"] += 1
                else:
                    stats[name]["losses"] += 1
            elos[white_name], elos[black_name] = _elo_update(
                elos[white_name], elos[black_name], w_pts, k=elo_k
            )

            outcome_tok = "white" if result == "1-0" else ("black" if result == "0-1" else "draw")
            log_notes: list[str] = []

            # Self-improve uci_carlsen_mind after every game it played
            if carlsen_player_name and carlsen_player_name in (white_name, black_name):
                clients[carlsen_player_name].record_result(outcome_tok)
                tr_c = carlsen_trainer.train_weights(
                    weights_path=CARLSEN_DIR / "weights.json",
                    pt_path=CARLSEN_DIR / "weights.pt",
                    replay_path=CARLSEN_DIR / "replay_buffer.jsonl",
                    log_path=CARLSEN_DIR / "training_log.jsonl",
                    stats_path=CARLSEN_DIR / "principles_stats.json",
                    epochs=20,
                )
                carlsen_training_prog.append({
                    "game_num": game_num,
                    "match": f"{white_name} vs {black_name}",
                    "result": result,
                    **tr_c,
                })
                if tr_c.get("trained"):
                    log_notes.append(f"carlsen loss {tr_c['loss_before']}->{tr_c['loss_after']}")

            # Self-improve uci_natural_theory after every game it played
            if theory_player_name and theory_player_name in (white_name, black_name):
                clients[theory_player_name].record_result(outcome_tok)
                tr_t = theory_trainer.train_weights(
                    weights_path=THEORY_DIR / "weights.json",
                    pt_path=THEORY_DIR / "weights.pt",
                    replay_path=THEORY_DIR / "replay_buffer.jsonl",
                    log_path=THEORY_DIR / "training_log.jsonl",
                    epochs=20,
                )
                theory_training_prog.append({
                    "game_num": game_num,
                    "match": f"{white_name} vs {black_name}",
                    "result": result,
                    **tr_t,
                })
                if tr_t.get("trained"):
                    log_notes.append(f"theory loss {tr_t['loss_before']}->{tr_t['loss_after']}")

            note_str = (" | " + "; ".join(log_notes)) if log_notes else ""
            print(
                f"[cycle {cycle_idx} game {game_num}/{len(schedule)}] {white_name} vs {black_name}: "
                f"{result} ({board.ply()} plies, {termination}){note_str}",
                flush=True,
            )

            build_and_save_state(game_num, game_num == len(schedule))

        final_state = build_and_save_state(len(schedule), True)

        # Evaluate whether Carlsen Mind wisdom improved and bump VERSION (never crash live runner)
        bump_res: dict[str, Any] | None = None
        if carlsen_training_prog:
            trained_entries = [e for e in carlsen_training_prog if e.get("trained")]
            if trained_entries:
                cum_delta = round(sum(float(e.get("loss_delta", 0.0)) for e in trained_entries), 6)
                last_before = trained_entries[-1].get("loss_before")
                last_after = trained_entries[-1].get("loss_after")
                c_stat = stats.get(carlsen_player_name or "", {})
                c_pts = c_stat.get("points", 0.0)
                c_played = c_stat.get("played", 0)
                improved = (
                    cum_delta < -1e-4
                    or (last_before is not None and last_after is not None and float(last_after) < float(last_before))
                    or (c_played > 0 and c_pts >= c_played * 0.5)
                )
                if improved:
                    reason = (
                        f"Cycle {cycle_idx} calibration: {c_pts:.1f}/{c_played} pts, "
                        f"cumulative PyTorch loss delta {cum_delta:+.6f} (last {last_before} -> {last_after})"
                    )
                    try:
                        bump_res = version_bumper.bump_version(
                            bump="minor",
                            reason=reason,
                            push=auto_push_version,
                            engine_dir=CARLSEN_DIR,
                        )
                        print(
                            f"[version] Bumped uci_carlsen_mind {bump_res['old_version']} -> {bump_res['new_version']}: {reason}",
                            flush=True,
                        )
                        git_info = bump_res.get("git") if isinstance(bump_res, dict) else None
                        if auto_push_version and isinstance(git_info, dict) and not git_info.get("pushed"):
                            warn_err = git_info.get("error") or git_info.get("reason") or "push skipped"
                            print(f"[version] bump/push warning: {warn_err}", flush=True)
                    except Exception as exc:
                        print(f"[version] bump/push warning: {type(exc).__name__}: {exc}", flush=True)

        summary = {
            "id": slug,
            "cycle": cycle_idx,
            "slug": slug,
            "title": title,
            "live_url": live_url,
            "finished": True,
            "champion": final_state.get("winner"),
            "players": [p["name"] for p in players_spec],
            "games": len(state_games),
            "rounds": len(rounds),
            "carlsen_version_before": carlsen_ver,
            "carlsen_version_after": bump_res["new_version"] if bump_res else carlsen_ver,
            "version_bump": bump_res,
            "games_played": len(schedule),
            "movetime_ms": movetime_ms,
            "standings": final_state["standings"],
            "training_status": final_state.get("training_status"),
            "carlsen_training_progression": carlsen_training_prog,
            "theory_training_progression": theory_training_prog,
            "state_path": str(state_path),
            "pgn_path": str(pgn_path),
            "created_at": created_at,
            "updated_at": _iso_now(),
            "updated_epoch_ms": int(time.time() * 1000),
        }
        _atomic_write_text(summary_path, json.dumps(summary, indent=2) + "\n")
        if relay.enabled:
            relay.push_archive(final_state, summary)
        return summary
    except BaseException as exc:
        stop_reason = _clean_no_dashes(f"Runner stopped: {type(exc).__name__}: {exc}").strip()
        try:
            for g in state_games.values():
                if g.get("status") == "live":
                    g["status"] = "aborted"
                    g["thinking"] = None
                    if not g.get("termination"):
                        g["termination"] = stop_reason
            for r in rounds:
                if r.get("status") == "live":
                    r["status"] = "aborted"
            build_and_save_state(current_round_num, True, abandoned=True, stop_reason=stop_reason)
            print(f"[runner] Saved and pushed stopped tournament state: {stop_reason}", flush=True)
        except Exception as save_exc:
            print(f"[runner] Failed to push stopped state ({save_exc})", flush=True)
        raise
    finally:
        for cli in clients.values():
            cli.close()
        if eval_cli is not None:
            eval_cli.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Optional tournament JSON config")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-tournaments", type=int, default=0, help="0 = run forever")
    parser.add_argument("--games-per-pair", type=int, default=2)
    parser.add_argument("--movetime-ms", type=int, default=250)
    parser.add_argument("--max-plies", type=int, default=220)
    parser.add_argument("--sf-depth", type=int, default=1)
    parser.add_argument("--include-sf-d2", action="store_true")
    parser.add_argument(
        "--eval-depth",
        type=int,
        default=6,
        help="Stockfish 19 live evaluation bar depth (0 to disable)",
    )
    parser.add_argument(
        "--no-playbook",
        action="store_true",
        help="Omit Playbook-chess to focus live training on Carlsen Mind & Natural Theory vs Stockfish 19",
    )
    parser.add_argument(
        "--pid-file",
        type=Path,
        default=None,
        help="Single-instance PID file (default: <out-dir>/live-runner.pid)",
    )
    parser.add_argument("--pause-seconds", type=int, default=15)
    parser.add_argument("--relay-ingest", type=str, default="")
    parser.add_argument("--token-file", type=Path, default=None)
    parser.add_argument("--no-relay", action="store_true")
    parser.add_argument(
        "--respect-active-tournament",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Check /healthz and avoid overwriting another live tournament updated within grace window",
    )
    parser.add_argument("--active-grace-seconds", type=float, default=300.0)
    parser.add_argument("--take-live", action="store_true", help="Override --respect-active-tournament")
    parser.add_argument("--auto-push-version", action="store_true", help="Git commit+push version bumps")
    args = parser.parse_args(argv)

    pid_file = args.pid_file if args.pid_file is not None else (args.out_dir / "live-runner.pid")
    if not _claim_pid_file(pid_file):
        return 0

    prev_sigterm = None
    if hasattr(signal, "SIGTERM"):
        def _handle_sigterm(signum: int, _frame: Any) -> None:
            raise SystemExit(f"SIGTERM ({signum}) received")

        try:
            prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
        except Exception:
            prev_sigterm = None

    try:
        token = None
        if args.token_file and args.token_file.exists():
            token = args.token_file.read_text(encoding="utf-8").strip()

        relay_url = "" if args.no_relay else args.relay_ingest
        relay = RelayStreamer(
            ingest_url=relay_url,
            token=token,
            respect_active=args.respect_active_tournament,
            take_live=args.take_live,
            grace_seconds=args.active_grace_seconds,
        )

        carlsen_trainer = _load_isolated_module("carlsen_torch_trainer", CARLSEN_DIR / "torch_trainer.py")
        theory_trainer = _load_isolated_module("theory_torch_trainer", THEORY_DIR / "torch_trainer.py")
        version_bumper = _load_isolated_module("carlsen_bump_version", CARLSEN_DIR / "bump_version.py")

        cycle = 0
        last_summary: dict[str, Any] = {}
        while args.max_tournaments <= 0 or cycle < args.max_tournaments:
            cycle += 1
            last_summary = run_single_tournament(
                cycle_idx=cycle,
                out_dir=args.out_dir,
                games_per_pair=args.games_per_pair,
                movetime_ms=args.movetime_ms,
                max_plies=args.max_plies,
                sf_depth=args.sf_depth,
                include_sf_d2=args.include_sf_d2,
                relay=relay,
                carlsen_trainer=carlsen_trainer,
                theory_trainer=theory_trainer,
                version_bumper=version_bumper,
                auto_push_version=args.auto_push_version,
                config_path=args.config,
                eval_depth=args.eval_depth,
                no_playbook=args.no_playbook,
            )
            if args.max_tournaments <= 0 or cycle < args.max_tournaments:
                time.sleep(max(1, args.pause_seconds))

        print(json.dumps(last_summary, indent=2))
        return 0
    finally:
        if prev_sigterm is not None and hasattr(signal, "SIGTERM"):
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except Exception:
                pass
        _release_pid_file(pid_file)


if __name__ == "__main__":
    raise SystemExit(main())
