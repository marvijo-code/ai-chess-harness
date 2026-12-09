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
import gzip
import importlib.util
import itertools
import json
import os
import subprocess
import sys
import time
import urllib.error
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


def default_players(carlsen_ver: str, sf_depth: int = 1, include_sf_d2: bool = False) -> list[dict[str, Any]]:
    is_win = os.name == "nt"
    carlsen_bin = "engines/uci-carlsen-mind/uci-carlsen-mind.cmd" if is_win else "engines/uci-carlsen-mind/uci-carlsen-mind.sh"
    theory_bin = "engines/uci-natural-theory/uci-natural-theory.cmd" if is_win else "engines/uci-natural-theory/uci-natural-theory.sh"
    playbook_bin = "engines/playbook-chess/playbook-chess.cmd" if is_win else "engines/playbook-chess/playbook_chess_uci.py"
    sf_bin = (
        "out/sf19/stockfish/stockfish-windows-x86-64-universal.exe"
        if is_win
        else "/home/marvijo/sf19/stockfish/stockfish-linux-x86-64-universal"
    )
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
        {
            "key": "playbook",
            "name": "Playbook-chess",
            "provider": "uci",
            "model": "playbook-chess",
            "path": playbook_bin,
            "options": {"Hash": "64"},
        },
        {
            "key": f"sf_d{sf_depth}",
            "name": f"Stockfish 19 (D{sf_depth})",
            "provider": "uci",
            "model": f"stockfish-19-d{sf_depth}",
            "depth": sf_depth,
            "path": sf_bin,
            "options": {"Threads": "1", "Hash": "64"},
        },
    ]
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

    @property
    def enabled(self) -> bool:
        return bool(self.ingest_url)

    def _headers(self, content_type: str = "application/json", gzipped: bool = False) -> dict[str, str]:
        h = {"Content-Type": content_type}
        if gzipped:
            h["Content-Encoding"] = "gzip"
        if self.token:
            h["X-Ingest-Token"] = self.token
        return h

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
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            print(f"[relay] /healthz probe failed ({exc}); skipping push for safety", flush=True)
            self.blocked_by_other = True
            return False

        tid = data.get("tournament_id")
        age = data.get("state_age_s")
        if tid and tid != own_slug and age is not None and float(age) < self.grace_seconds:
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
            with urllib.request.urlopen(req, timeout=10):
                return True
        except Exception as exc:
            print(f"[relay] state push failed: {exc}", flush=True)
            return False

    def push_thinking(self, own_slug: str, game_id: str, text: str) -> None:
        if not text or not self.can_publish(own_slug):
            return
        payload = {"game_id": game_id, "text": text, "updated_epoch_ms": int(time.time() * 1000)}
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.ingest_url + "/ingest/thinking",
            data=body,
            headers=self._headers("application/json", gzipped=False),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5):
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
            with urllib.request.urlopen(req, timeout=15):
                return True
        except Exception as exc:
            print(f"[relay] archive push failed: {exc}", flush=True)
            return False


def _extract_comment(lines: list[str]) -> str:
    for line in reversed(lines):
        if line.startswith("info string COMMENT "):
            return line[len("info string COMMENT "):].strip()
        if line.startswith("info string carlsen "):
            return line[len("info string "):].strip()
        if line.startswith("info string theory "):
            return line[len("info string "):].strip()
        if line.startswith("info string Depth "):
            return line[len("info string "):].strip()
    return ""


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
) -> dict[str, Any]:
    carlsen_ver = read_carlsen_version()
    if config_path is not None and config_path.exists():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        players_spec = list(cfg["players"])
        title = str(cfg.get("title", f"Carlsen Mind {carlsen_ver} Self-Improving Arena"))
        base_time_ms = max(60000, int(cfg.get("timeControlMs", cfg.get("baseTimeMs", max(60000, movetime_ms * 60)))))
        inc_ms = max(1000, int(cfg.get("incrementMs", movetime_ms)))
        max_attempts = int(cfg.get("maxAttempts", 1))
        fmt = str(cfg.get("format", "round-robin"))
        start_elo = float(cfg.get("startElo", 1500))
        elo_k = float(cfg.get("eloK", 32))
    else:
        players_spec = default_players(carlsen_ver, sf_depth=sf_depth, include_sf_d2=include_sf_d2)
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

    slug = f"carlsen-mind-{carlsen_ver.replace('.', '_')}-c{cycle_idx}-{time.strftime('%Y%m%d-%H%M%S')}"
    clients: dict[str, UciClient] = {}
    carlsen_player_name: str | None = None
    theory_player_name: str | None = None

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
    pgn_chunks: list[str] = []
    carlsen_training_prog: list[dict[str, Any]] = []
    theory_training_prog: list[dict[str, Any]] = []

    def build_and_save_state(current_round: int, finished_all: bool) -> dict[str, Any]:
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
        winner = standings[0]["name"] if finished_all and standings else None
        payload = {
            "id": slug,
            "title": title,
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
            "finished": finished_all,
            "winner": winner,
            "carlsen_version": carlsen_ver,
            "carlsen_training_progression": carlsen_training_prog,
            "theory_training_progression": theory_training_prog,
            "updated_epoch_ms": int(time.time() * 1000),
        }
        _atomic_write_text(state_path, json.dumps(payload, indent=2) + "\n")
        if relay.enabled:
            relay.push_state(payload)
        return payload

    try:
        for game_num, (white_name, black_name) in enumerate(schedule, start=1):
            gid = f"r{game_num}b1"
            w_cli = clients[white_name]
            b_cli = clients[black_name]
            w_cli.new_game()
            b_cli.new_game()

            board = chess.Board()
            moves_log: list[dict[str, Any]] = []
            pgn_game = chess.pgn.Game()
            pgn_game.headers["Event"] = title
            pgn_game.headers["Site"] = "Local"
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
            }
            rounds.append({
                "round": game_num,
                "status": "live",
                "pairings": [{"game_id": gid, "white": white_name, "black": black_name}],
            })
            build_and_save_state(game_num, False)

            result = "*"
            termination = ""
            while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
                stm_cli = w_cli if board.turn == chess.WHITE else b_cli
                side_str = "white" if board.turn == chess.WHITE else "black"
                mv, raw_lines, elapsed_ms = stm_cli.go(
                    board, movetime_ms, wtime_ms=clocks["white"], btime_ms=clocks["black"]
                )
                clocks[side_str] = max(500, clocks[side_str] - elapsed_ms + inc_ms)
                if mv is None:
                    result = "0-1" if board.turn == chess.WHITE else "1-0"
                    termination = f"{stm_cli.name} forfeit (0000)"
                    stats[stm_cli.name]["forfeits"] += 1
                    break
                san = board.san(mv)
                comment = _extract_comment(raw_lines)
                board.push(mv)
                pgn_node = pgn_node.add_variation(mv, comment=comment)
                moves_log.append({
                    "ply": board.ply(),
                    "side": side_str,
                    "san": san,
                    "uci": mv.uci(),
                    "tries": 1,
                    "elapsed_ms": elapsed_ms,
                    "comment": comment,
                })
                state_games[gid]["fen"] = board.fen()
                state_games[gid]["clocks"] = dict(clocks)
                if relay.enabled and stm_cli.thinking_file and stm_cli.thinking_file.exists():
                    try:
                        relay.push_thinking(slug, gid, stm_cli.thinking_file.read_text(encoding="utf-8"))
                    except OSError:
                        pass
                if board.ply() % 8 == 0:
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

        # Evaluate whether Carlsen Mind wisdom improved and bump VERSION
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

        summary = {
            "cycle": cycle_idx,
            "slug": slug,
            "title": title,
            "carlsen_version_before": carlsen_ver,
            "carlsen_version_after": bump_res["new_version"] if bump_res else carlsen_ver,
            "version_bump": bump_res,
            "games_played": len(schedule),
            "movetime_ms": movetime_ms,
            "standings": final_state["standings"],
            "carlsen_training_progression": carlsen_training_prog,
            "theory_training_progression": theory_training_prog,
            "state_path": str(state_path),
            "pgn_path": str(pgn_path),
            "updated_epoch_ms": int(time.time() * 1000),
        }
        _atomic_write_text(summary_path, json.dumps(summary, indent=2) + "\n")
        if relay.enabled:
            relay.push_archive(final_state, summary)
        return summary
    finally:
        for cli in clients.values():
            cli.close()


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
        )
        if args.max_tournaments <= 0 or cycle < args.max_tournaments:
            time.sleep(max(1, args.pause_seconds))

    print(json.dumps(last_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
