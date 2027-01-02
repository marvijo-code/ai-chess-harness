#!/usr/bin/env python3
"""uci-vijo-op against Stockfish 19 at fixed depth 1, 2, 3 ... shown on https://marvijo.com/ai-chess.

Rung rule (issue #161): colour-swapped pairs from tools/vijo_op_openings.txt, 8 to 60 games.
Pass = score over 50% and likelihood of superiority 99% or more, checked after whole pairs only.
Why 99%: the rule is checked up to 27 times. At 95% an equal engine passes by luck in about 20% of rungs, at 99% in
about 5% (simulated, 40,000 rungs).
Budget on every rung: uci-vijo-op 200,000 nodes per move, Stockfish fixed depth, both 1 thread and 16 MB hash.

Both engines are deterministic at these limits, so the same build replays the same games. A decided rung is
therefore never replayed with the same build, and an interrupted game is simply played again after a restart.

    nice -n 19 python3 tools/run_vijo_op_ladder.py                     # real ladder, live page
    nice -n 19 python3 tools/run_vijo_op_ladder.py --no-relay --engine SOME_ENGINE --nodes 2000 --out-dir /tmp/x
"""

from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import json
import math
import os
import queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parent.parent
OPENINGS_FILE = ROOT / "tools" / "vijo_op_openings.txt"
LADDER_DIR = ROOT / "engines" / "uci-vijo-op" / "ladder"
NET_FILE = ROOT / "engines" / "uci-vijo-op" / "net" / "vijo-op.nnue"
WORK_DIR = ROOT / "out" / "vijo-op-ladder"
DEFAULT_ENGINE = Path.home() / "vijo-op" / "bin" / "uci-vijo-op"
DEFAULT_SF = Path.home() / "sf19" / "stockfish" / "stockfish-linux-x86-64-universal"
TOKEN_FILE = Path.home() / ".aichess-ingest-token"
MACHINE_LOCK = Path.home() / ".cache" / "vijo-op-ladder.lock"
PUBLIC_API = "https://marvijo.com/api/aichess"

ENGINE_ID = "uci-vijo-op"
SF_NAME = "Stockfish 19"
NODES = 200_000
HASH_MB = 16
MIN_GAMES, MAX_GAMES = 8, 60
PASS_LIKELIHOOD = 0.99
HANG_S = 120.0              # uci-vijo-op: 200,000 nodes take about a second
SF_HANG_S = 900.0           # deep fixed-depth searches are allowed to be slow
SLOT_STALE_S = 300.0        # the live slot is free when its state is older than this
TURN_GAP_S = 30.0           # pause between live matches, so another engine can take the slot
LIVE_COMMENT_GAMES = 8      # newest finished games that keep their comments in the live state (upload size)
DASHES = str.maketrans({chr(c): "-" for c in range(0x2010, 0x2016)})

stop_event = threading.Event()


class Stopped(Exception):
    """SIGTERM, SIGINT or the deadline: the game in progress is dropped and played again after a restart."""


class EngineFault(Exception):
    """The engine crashed, hung or answered with an illegal move. The side that did it loses the game."""


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- rung rule

def likelihood(wins: int, losses: int) -> float:
    """Likelihood of superiority. Draws carry no information about who is stronger."""
    decided = wins + losses
    return 0.5 * (1 + math.erf((wins - losses) / math.sqrt(2 * decided))) if decided else 0.5


def verdict(wins: int, draws: int, losses: int) -> str | None:
    """"passed", "not_passed", or None while the rung is still open."""
    games = wins + draws + losses
    if games >= MIN_GAMES and wins > losses and likelihood(wins, losses) >= PASS_LIKELIHOOD:
        return "passed"
    best = wins + max(0, MAX_GAMES - games)      # every game still to come is won
    if games >= MAX_GAMES or best <= losses or likelihood(best, losses) < PASS_LIKELIHOOD:
        return "not_passed"
    return None


def load_openings(path: Path = OPENINGS_FILE) -> list[tuple[str, list[str]]]:
    """[(name, uci moves)], checked: legal, 4 to 8 plies, no two lines reach the same position."""
    openings, seen = [], {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        name, _, sans = line.partition("|")
        board = chess.Board()
        for san in sans.split():
            board.push_san(san)
        if not 4 <= len(board.move_stack) <= 8:
            raise ValueError(f"{path.name}:{number}: {len(board.move_stack)} plies, want 4 to 8")
        if board.epd() in seen:
            raise ValueError(f"{path.name}:{number}: same position as {seen[board.epd()]}")
        seen[board.epd()] = name.strip()
        openings.append((name.strip(), [m.uci() for m in board.move_stack]))
    if len(openings) * 2 < MAX_GAMES:
        raise ValueError(f"{len(openings)} openings, need {MAX_GAMES // 2}")
    return openings


# ---------------------------------------------------------------- engines

class Engine:
    """One UCI process. Starts again by itself after a fault."""

    def __init__(self, path: Path, hang_s: float) -> None:
        self.path, self.hang_s = path, hang_s
        self.id_name, self.net_line, self.net_off = "", "", False
        self.proc: subprocess.Popen | None = None
        self.start()

    def start(self) -> None:
        self.close()
        # Own session: Ctrl-C in the terminal must reach the runner, not kill an engine in the middle of a game.
        command = [sys.executable, str(self.path)] if self.path.suffix == ".py" else [str(self.path)]
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                                     bufsize=1, start_new_session=True)
        self.lines: queue.Queue[str | None] = queue.Queue()
        threading.Thread(target=self._pump, args=(self.proc, self.lines), daemon=True).start()
        self._send("uci")
        for line in self._read_until("uciok", 30):
            if line.startswith("id name "):
                self.id_name = line[8:].strip()
            elif line.startswith("info string NET "):
                self.net_line = line[16:].strip()
            elif line.startswith("option name UseNNUE ") and line.endswith("default false"):
                self.net_off = True
        self._send("setoption name Threads value 1")
        self._send(f"setoption name Hash value {HASH_MB}")
        self._send("isready")
        self._read_until("readyok", 30)

    @staticmethod
    def _pump(proc: subprocess.Popen, lines: queue.Queue) -> None:
        try:
            for line in proc.stdout:
                lines.put(line.strip())
        except (OSError, ValueError):
            pass
        lines.put(None)

    def _send(self, line: str) -> None:
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError) as exc:
            raise EngineFault("crash") from exc

    def _read_until(self, token: str, timeout: float) -> list[str]:
        out, end = [], time.monotonic() + timeout
        while True:
            if stop_event.is_set():
                raise Stopped
            try:
                line = self.lines.get(timeout=0.25)
            except queue.Empty:
                if time.monotonic() > end:
                    raise EngineFault("hang")
                continue
            if line is None:
                raise EngineFault("crash")
            out.append(line)
            if line.split(" ", 1)[0] == token:
                return out

    def new_game(self) -> None:
        try:
            self._send("ucinewgame")
            self._send("isready")
            self._read_until("readyok", 30)
        except EngineFault as exc:
            log(f"{self.path.name}: {exc} between games, starting it again")
            self.start()

    def go(self, moves: list[str], limit: str) -> tuple[str, list[str]]:
        self._send("position startpos" + (" moves " + " ".join(moves) if moves else ""))
        self._send(f"go {limit}")
        lines = self._read_until("bestmove", self.hang_s)
        words = lines[-1].split()
        return (words[1] if len(words) > 1 else "(none)"), lines

    def close(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            proc.stdin.write("quit\n")
            proc.stdin.close()
            proc.wait(timeout=1)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            proc.kill()
            proc.wait()


def parse_info(lines: list[str]) -> dict:
    """depth, nodes, cp or mate (side to move) and pv of the last complete info line."""
    info: dict = {}
    for line in lines:
        words = line.split()
        if words[:1] != ["info"] or "string" in words[:2]:
            continue
        for key in ("depth", "nodes"):
            if key in words[:-1] and words[words.index(key) + 1].isdigit():
                info[key] = int(words[words.index(key) + 1])
        if "score" in words and "lowerbound" not in words and "upperbound" not in words:
            i = words.index("score")
            if words[i + 1] in ("cp", "mate"):
                info.pop("cp", None)
                info.pop("mate", None)
                info[words[i + 1]] = int(words[i + 2])
        if "pv" in words:
            info["pv"] = words[words.index("pv") + 1:]
    return info


def clean_text(text: str, limit: int = 600) -> str:
    return " ".join(text.translate(DASHES).split())[:limit]


def main_line(board: chess.Board, pv: list[str], plies: int = 8) -> str:
    scratch, sans = board.copy(stack=False), []
    for uci in pv[:plies]:
        try:
            sans.append(scratch.san(scratch.parse_uci(uci)))
            scratch.push_uci(uci)
        except ValueError:
            break
    return " ".join(sans)


def move_comment(board: chess.Board, info: dict, lines: list[str]) -> str:
    """The engine's own words when it has any, otherwise depth, score (for the side that moved) and main line."""
    for line in reversed(lines):
        if line.startswith("info string COMMENT "):
            return clean_text(line[20:])
    parts = [f"Depth {info['depth']}"] if "depth" in info else []
    if "mate" in info:
        parts.append(f"mate in {info['mate']}" if info["mate"] > 0 else f"gets mated in {-info['mate']}")
    elif "cp" in info:
        parts.append(f"score {info['cp'] / 100:+.2f}")
    line = main_line(board, info.get("pv", []))
    if line:
        parts.append(f"main line {line}")
    return ", ".join(parts)


def thinking_text(name: str, board: chess.Board, move: chess.Move, info: dict, comment: str) -> str:
    """The thinking panel: the comment plus the search lines in the form the page reads (Eval, PV)."""
    rows = [comment] if comment and not comment.startswith("Depth ") else []
    rows += [f"Engine: {name}", f"Search: depth={info.get('depth', 0)} | nodes={info.get('nodes', 0)}"]
    if "mate" in info:
        rows.append(f"Eval: {'+' if info['mate'] > 0 else '-'}M{abs(info['mate'])}")
    elif "cp" in info:
        rows.append(f"Eval: {info['cp'] / 100:+.2f} pawns ({info['cp']:+d} cp)")
    rows += [f"PV: {main_line(board, info.get('pv', []))}", f"Decision: {board.san(move)} ({move.uci()})"]
    return "\n".join(rows)


# ---------------------------------------------------------------- ledger

class Ledger:
    """Append-only JSON lines: one "game" record per finished game, one "rung" record per decided rung."""

    def __init__(self, folder: Path) -> None:
        self.path, self.table = folder / "ledger.jsonl", folder / "LADDER.md"
        folder.mkdir(parents=True, exist_ok=True)
        self.records: list[dict] = []
        raw = self.path.read_text(encoding="utf-8") if self.path.exists() else ""
        lines = raw.split("\n")
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                self.records.append(json.loads(line))
            except ValueError:
                if number != len(lines):        # only a line cut short by a power loss may be unreadable
                    raise ValueError(f"{self.path}:{number} is not valid JSON")
                log("ledger: last line was cut short, that game is played again")
                with self.path.open("r+b") as handle:
                    handle.truncate(len("\n".join(lines[:-1]).encode("utf-8")) + 1)
        self.lock = threading.Lock()

    def append(self, record: dict) -> None:
        with self.lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, separators=(",", ":"), ensure_ascii=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            self.records.append(record)
            atomic_write(self.table, self.render())

    def games(self, depth: int, build: str) -> list[dict]:
        return [r for r in self.records if r["type"] == "game" and r["depth"] == depth and r["build"] == build]

    def rung(self, depth: int, build: str) -> dict | None:
        return next((r for r in self.records
                     if r["type"] == "rung" and r["depth"] == depth and r["build"] == build), None)

    def next_depth(self) -> int:
        passed = {r["depth"] for r in self.records if r["type"] == "rung" and r["status"] == "passed"}
        depth = 1
        while depth in passed:
            depth += 1
        return depth

    def attempt(self, depth: int, build: str) -> int:
        builds = list(dict.fromkeys(r["build"] for r in self.records if r["depth"] == depth))
        return builds.index(build) + 1 if build in builds else len(builds) + 1

    def render(self) -> str:
        rows = []
        for depth, build in dict.fromkeys((r["depth"], r["build"]) for r in self.records):
            rung = self.rung(depth, build)
            games = self.games(depth, build)
            s = tally(games)
            first = games[0] if games else rung
            status = {"passed": "passed", "not_passed": "not passed"}[rung["status"]] if rung else "in progress"
            rows.append((depth, first["at"],
                         f"| {depth} | {status} | {s['wins']}/{s['draws']}/{s['losses']} | {s['score_pct']:.1f}% "
                         f"| {s['likelihood'] * 100:.1f}% | {s['our_nodes_avg']:,} | {s['sf_nodes_avg']:,} "
                         f"| {s['forfeits']} | {first['version']} | {first['net']} | {build} |"))
        body = "\n".join(row for *_, row in sorted(rows)) or "| - | none played yet | | | | | | | | | |"
        return ("# uci-vijo-op ladder against Stockfish 19\n\n"
                "Generated by `tools/run_vijo_op_ladder.py` from `ledger.jsonl`. Do not edit by hand.\n\n"
                f"- Budget on every rung: uci-vijo-op {NODES:,} nodes per move, Stockfish 19 at the fixed depth, "
                f"both 1 thread and {HASH_MB} MB hash.\n"
                f"- Pass: {MIN_GAMES} to {MAX_GAMES} games in colour-swapped pairs, score over 50% and likelihood of "
                f"superiority {PASS_LIKELIHOOD:.0%} or more.\n"
                "- Forfeits: games lost by a crash, a hang or an illegal move, by either side.\n\n"
                "| Depth | Result | W/D/L | Score | Likelihood | Our nodes per move | Stockfish nodes per move "
                "| Forfeits | Engine version | Net hash | Build |\n"
                "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |\n" + body + "\n")


def tally(games: list[dict]) -> dict:
    wins, draws, losses = (sum(g["outcome"] == k for g in games) for k in ("win", "draw", "loss"))
    total = len(games)

    def average(side: str) -> int:
        return round(sum(g[f"{side}_nodes"] for g in games) / max(1, sum(g[f"{side}_moves"] for g in games)))

    return {"games": total, "wins": wins, "draws": draws, "losses": losses,
            "score": wins + draws / 2, "score_pct": 100 * (wins + draws / 2) / total if total else 0.0,
            "likelihood": round(likelihood(wins, losses), 4), "forfeits": sum(bool(g["forfeit"]) for g in games),
            "our_nodes_avg": average("our"), "sf_nodes_avg": average("sf")}


# ---------------------------------------------------------------- live page

class Publisher:
    """Sends the match to the relay from its own thread, so the network can never slow or break a game."""

    def __init__(self, url: str, token: str, ssh_host: str, number_floor: int) -> None:
        self.url, self.token, self.ssh_host = url.rstrip("/"), token, ssh_host
        self.number_floor = number_floor
        self.match: Match | None = None
        self.live = False                       # this match holds the live slot now
        self.dirty = threading.Event()
        self.thinking: deque = deque(maxlen=20)
        self.archives: deque = deque()
        self.closing = False
        self.ssh: subprocess.Popen | None = None
        self.ssh_at = self.slot_at = self.warned_at = -1e9
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    # --- called by the games, never blocks

    def show(self, match: "Match") -> None:
        self.match, self.live, self.slot_at = match, False, -1e9
        self.thinking.clear()
        self.dirty.set()

    def changed(self, thought: dict | None = None) -> None:
        if thought:
            self.thinking.append(thought)
        self.dirty.set()

    def archive(self, match: "Match") -> None:
        if match not in self.archives:
            self.archives.append(match)
        self.dirty.set()

    def close(self, timeout: float) -> None:
        """Wait for the last pushes, within the limit."""
        self.closing = True
        self.dirty.set()
        self.thread.join(timeout)
        if self.ssh:
            self.ssh.terminate()
            self.ssh.wait()

    # --- publisher thread

    def _run(self) -> None:
        while True:
            self.dirty.wait(timeout=60)         # also a heartbeat: a long think must not look like an idle match
            self.dirty.clear()
            closing = self.closing
            ok = False
            for _ in range(3 if closing else 1):
                try:
                    self._send_all()
                    ok = True
                    break
                except Exception as exc:        # the page is best effort, games go on
                    if time.monotonic() - self.warned_at > 60:
                        self.warned_at = time.monotonic()
                        log(f"live page: push failed, trying again later ({type(exc).__name__}: {exc})")
                    time.sleep(2)
            if closing:
                if not ok:
                    log("live page: the last update could not be sent")
                return
            if not ok:
                self.dirty.set()
            time.sleep(0.25)

    def _send_all(self) -> None:
        self._tunnel()
        match = self.match
        if match and not match.closed_on_page:
            self._number(match)
            self.live = self._slot_is_ours(match)
            if self.live:
                body, finished = match.encode(live=True)
                self._post("/ingest/state", body)
                match.closed_on_page = finished
                while self.thinking:
                    thought = self.thinking.popleft()
                    if thought["tournament_id"] == match.id:
                        self._post("/ingest/thinking", json.dumps(thought).encode())
            else:
                self.thinking.clear()
        while self.archives:
            match = self.archives[0]
            self._number(match)
            self._post("/ingest/archive", match.encode(live=False)[0])
            self.archives.popleft()

    def _tunnel(self) -> None:
        """Keep the ssh forward to the relay open. A forward that somebody else opened is used as it is."""
        host, port = self.url.split("//", 1)[1].split(":")
        with socket.socket() as probe:
            probe.settimeout(2)
            if probe.connect_ex((host, int(port))) == 0:
                return
        if not self.ssh_host:
            raise ConnectionError(f"nothing listens on {self.url}")
        if self.ssh is None or self.ssh.poll() is not None:
            if time.monotonic() - self.ssh_at < 15:
                raise ConnectionError("ssh forward is down")
            self.ssh_at = time.monotonic()
            self.ssh = subprocess.Popen(
                ["ssh", "-N", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ExitOnForwardFailure=yes",
                 "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
                 "-L", f"{host}:{port}:127.0.0.1:8781", self.ssh_host],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        for _ in range(40):
            time.sleep(0.25)
            with socket.socket() as probe:
                if probe.connect_ex((host, int(port))) == 0:
                    return
            if self.ssh.poll() is not None:
                break
        raise ConnectionError("ssh forward did not open")

    def _get(self, url: str) -> dict:
        request = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "ladder-runner/1.0"})
        with urllib.request.urlopen(request, timeout=6) as response:
            return json.loads(response.read())

    def _post(self, path: str, body: bytes) -> None:
        request = urllib.request.Request(
            self.url + path, data=gzip.compress(body, 6), method="POST",
            headers={"Content-Type": "application/json", "Content-Encoding": "gzip", "X-Ingest-Token": self.token})
        with urllib.request.urlopen(request, timeout=8) as response:
            response.read()

    def _number(self, match: "Match") -> None:
        """The relay keeps 300 earlier matches and drops the lowest numbers first, so ours must be the highest."""
        if match.state.get("number"):
            return
        rows = self._get(f"{PUBLIC_API}/api/tournaments").get("tournaments") or []
        top = max([self.number_floor, *(int(r["number"]) for r in rows if isinstance(r.get("number"), (int, float)))])
        with match.lock:
            match.state["number"] = self.number_floor = top + 1

    def _slot_is_ours(self, match: "Match") -> bool:
        if time.monotonic() - self.slot_at < (2 if self.live else 15) and not match.state["finished"]:
            return self.live
        self.slot_at = time.monotonic()
        health = self._get(self.url + "/healthz")
        holder, age = health.get("tournament_id"), health.get("state_age_s")
        if not holder or holder == match.id or age is None or age >= SLOT_STALE_S:
            free = True
        else:
            current = self._get(f"{PUBLIC_API}/api/tournament")
            free = current.get("id") == holder and bool(current.get("finished") or current.get("abandoned"))
        if free != self.live:
            log(f"live page: {'on air as ' + match.id if free else 'slot is held by ' + str(holder)}")
        return free


# ---------------------------------------------------------------- one rung

class Match:
    """One rung attempt = one tournament on the page."""

    def __init__(self, tid: str, depth: int, attempt: int, player: str, build: dict, state_dir: Path,
                 openings: list, nodes: int) -> None:
        self.id, self.depth, self.player, self.openings = tid, depth, player, openings
        self.path = state_dir / f"{tid}.json"
        self.lock = threading.RLock()
        self.closed_on_page = False
        self.games: list[dict] = []             # ledger records of this rung
        if self.path.exists():
            self.state = json.loads(self.path.read_text(encoding="utf-8"))
            self.state.update(finished=False, abandoned=False)
            return
        self.state = {
            "id": tid, "number": None,
            "title": f"{player} vs {SF_NAME} - ladder depth {depth}" + (f", attempt {attempt}" if attempt > 1 else ""),
            "live_url": f"https://marvijo.com/ai-chess?id={tid}",
            "players": [
                {"name": player, "provider": "uci",
                 "model": f"{nodes:,} nodes per move, 1 thread, {HASH_MB} MB hash, net {build['net']}"},
                {"name": SF_NAME, "provider": "uci",
                 "model": f"fixed depth {depth}, 1 thread, {HASH_MB} MB hash"}],
            "config": {"format": "match", "timeControlMs": 0, "incrementMs": 0, "maxAttempts": 1, "startElo": 1500,
                       "eloK": 32, "rounds": MAX_GAMES // 2},
            "games": {}, "rounds": [], "current_round": 1, "games_total": MAX_GAMES, "standings": [],
            "finished": False, "abandoned": False, "winner": None, "champion": None, "runner_up": None,
            "analysis_engine": None, "commentary": False, "created_at": iso_now()}

    def start_pair(self, pair: int) -> None:
        with self.lock:
            for number in (2 * pair + 1, 2 * pair + 2):
                self._game(number)
            self._pair_status()

    def _game(self, number: int) -> dict:
        """The page entry of game `number`, made on first use together with its pair."""
        gid, pair = f"g{number}", (number - 1) // 2
        if gid not in self.state["games"]:
            ours_white = number % 2 == 1
            white, black = (self.player, SF_NAME) if ours_white else (SF_NAME, self.player)
            self.state["games"][gid] = {
                "id": gid, "board": 2 - number % 2, "round": pair + 1, "white": white, "black": black,
                "status": "pending", "result": "*", "termination": "", "fen": chess.STARTING_FEN, "moves": [],
                "clocks": {"white": 0, "black": 0}, "time_control_ms": 0, "increment_ms": 0, "thinking": None,
                "stockfish_depth": self.depth}
            entry = {"game_id": gid, "board": 2 - number % 2, "white": white, "black": black}
            rounds = self.state["rounds"]
            if len(rounds) <= pair:
                rounds.append({"round": pair + 1, "label": f"Pair {pair + 1}: {self.openings[pair][0]}",
                               "status": "live", "pairings": []})
            rounds[pair]["pairings"].append(entry)
        return self.state["games"][gid]

    def _pair_status(self) -> None:
        for row in self.state["rounds"]:
            done = all(self.state["games"][p["game_id"]]["status"] == "finished" for p in row["pairings"])
            row["status"] = "finished" if done else "live"
        self.state["current_round"] = len(self.state["rounds"])

    def begin(self, number: int, opening: str, board: chess.Board) -> dict:
        with self.lock:
            game = self._game(number)
            game.update(status="live", result="*", termination="", moves=[], start=iso_now(),
                        clocks={"white": 0, "black": 0})
            replay = chess.Board()
            for move in board.move_stack:
                self._add(game, replay, move, f"Opening move, set by the test: {opening}", 0, None)
                replay.push(move)
            game["fen"] = board.fen()
            return game

    def _add(self, game: dict, board: chess.Board, move: chess.Move, comment: str, elapsed: int, info: dict | None):
        side = "white" if board.turn else "black"
        game["clocks"][side] += elapsed
        entry = {"ply": len(game["moves"]) + 1, "side": side, "san": board.san(move), "uci": move.uci(), "tries": 1,
                 "elapsed_ms": elapsed, "clock_ms": game["clocks"][side], "comment": comment}
        sign = 1 if board.turn else -1
        if info and ("cp" in info or "mate" in info):
            entry["eval_pov"] = "white"
            if "mate" in info:
                won = (info["mate"] > 0) == bool(board.turn)
                entry.update(mate=sign * info["mate"], eval_cp=10000 if won else -10000)
            else:
                entry["eval_cp"] = sign * info["cp"]
        game["moves"].append(entry)

    def think(self, game: dict, board: chess.Board) -> None:
        with self.lock:
            game["thinking"] = {"side": "white" if board.turn else "black", "since_epoch_ms": int(time.time() * 1000)}

    def moved(self, game: dict, board: chess.Board, move: chess.Move, comment: str, elapsed: int, info: dict) -> int:
        with self.lock:
            self._add(game, board, move, comment, elapsed, info)
            after = board.copy(stack=False)
            after.push(move)
            game.update(fen=after.fen(), thinking=None)
            return len(game["moves"])

    def record(self, record: dict) -> None:
        """A finished game, just played or read back from the ledger."""
        with self.lock:
            self.games.append(record)
            self.games.sort(key=lambda r: r["game"])
            game = self._game(record["game"])
            if len(game["moves"]) != record["plies"]:       # state file lost: rebuild the board from the ledger
                board = chess.Board()
                game.update(moves=[], clocks={"white": 0, "black": 0})
                for uci in record["moves"].split():
                    move = board.parse_uci(uci)
                    self._add(game, board, move, "", 0, None)
                    board.push(move)
                game["fen"] = board.fen()
            game.update(status="finished", result=record["result"], termination=record["termination"],
                        thinking=None, end=record["at"])
            self._pair_status()
            self._standings()

    def _standings(self) -> None:
        s = tally(self.games)
        ours_forfeit = sum(g["forfeit"] == "ours" for g in self.games)
        gain = 0.0                              # Elo of this match alone: both start at 1500, K = 32
        for game in self.games:
            expected = 1 / (1 + 10 ** (-2 * gain / 400))
            gain += 32 * ({"win": 1.0, "draw": 0.5, "loss": 0.0}[game["outcome"]] - expected)
        rows = [(self.player, s["score"], s["wins"], s["losses"], ours_forfeit, gain),
                (SF_NAME, s["games"] - s["score"], s["losses"], s["wins"], s["forfeits"] - ours_forfeit, -gain)]
        rows.sort(key=lambda r: -r[1])
        self.state["standings"] = [
            {"name": name, "rank": rank, "points": points, "played": s["games"], "wins": wins, "draws": s["draws"],
             "losses": losses, "elo": round(1500 + elo, 1), "elo_delta": round(elo, 1), "forfeits": forfeits, "flags": 0, "invalid_attempts": 0}
            for rank, (name, points, wins, losses, forfeits, elo) in enumerate(rows, 1)]
        self.state["rung"] = {k: s[k] for k in ("games", "wins", "draws", "losses", "likelihood", "forfeits")}

    def refresh(self, steps: list[dict]) -> None:
        with self.lock:
            self._standings()
            s = tally(self.games)
            self.state["ladder"] = {"player": SF_NAME, "start_depth": 1, "players": {self.player: {
                "depth": self.depth, "score": s["score"], "games": s["games"], "series_games": max(MIN_GAMES, s["games"]),
                "wins": s["wins"], "draws": s["draws"], "losses": s["losses"], "steps": steps}}}

    def finish(self, abandoned: bool) -> None:
        with self.lock:
            rows = self.state["standings"]
            decided = not abandoned and rows and rows[0]["points"] > rows[1]["points"]
            self.state.update(finished=True, abandoned=abandoned, winner=rows[0]["name"] if decided else None,
                              champion=rows[0]["name"] if decided else None,
                              runner_up=rows[1]["name"] if decided else None)
            for game in self.state["games"].values():
                if game["status"] != "finished":
                    game.update(status="stopped", thinking=None)
            self.save()

    def save(self) -> None:
        with self.lock:
            atomic_write(self.path, self.encode(live=None)[0].decode("utf-8"))

    def encode(self, live: bool | None) -> tuple[bytes, bool]:
        """(json body, finished). live: True = live slot, False = earlier-tournaments list, None = state file."""
        with self.lock:
            state = self.state
            state.update(updated_at=iso_now(), updated_epoch_ms=int(time.time() * 1000))
            if live:
                done = [gid for gid, g in state["games"].items() if g["status"] == "finished"][:-LIVE_COMMENT_GAMES]
                games = {gid: {**g, "moves": [{**m, "comment": ""} for m in g["moves"]]} if gid in done else g
                         for gid, g in state["games"].items()}
                body = {**state, "games": games}
            elif live is False:
                summary = {k: state.get(k) for k in ("id", "number", "title", "finished", "champion", "runner_up",
                                                     "created_at", "updated_at", "updated_epoch_ms")}
                summary.update(players=[p["name"] for p in state["players"]], games=len(self.games),
                               rounds=len(state["rounds"]))
                body = {"summary": summary, "state": state}
            else:
                body = state
            return json.dumps(body, separators=(",", ":"), ensure_ascii=True).encode("utf-8"), state["finished"]


class Runner:
    def __init__(self, args: argparse.Namespace, ledger: Ledger, build: dict, engine: Path) -> None:
        self.args, self.ledger, self.build, self.engine_path = args, ledger, build, engine
        self.openings = load_openings()
        self.state_dir = args.work_dir / "state"
        self.publisher: Publisher | None = None
        self.seats: queue.Queue = queue.Queue()
        self.engines: list[Engine] = []

    def open(self) -> None:
        for _ in range(self.args.concurrency):
            pair = []
            for path, hang in ((self.engine_path, HANG_S), (self.args.stockfish, SF_HANG_S)):
                pair.append(Engine(path, hang))
                self.engines.append(pair[-1])
            self.seats.put(tuple(pair))
        if not self.args.no_relay:
            known = [json.loads(p.read_text(encoding="utf-8")).get("number") or 0 for p in self.state_dir.glob("*.json")]
            self.publisher = Publisher(self.args.relay_url, TOKEN_FILE.read_text(encoding="utf-8").strip(),
                                       self.args.ssh_host, max(known, default=0))

    def close(self) -> None:
        for engine in self.engines:
            engine.close()
        if self.publisher:
            self.publisher.close(timeout=45)

    def steps(self) -> list[dict]:
        return [{"from": r["depth"], "to": r["depth"] + 1, "tournament": r["tournament"], "score": r["score"],
                 "games": r["games"], "at": r["at"]}
                for r in self.ledger.records if r["type"] == "rung" and r["status"] == "passed"]

    def play_rung(self, depth: int) -> str:
        build = self.build["build"]
        old = self.ledger.games(depth, build)
        attempt = self.ledger.attempt(depth, build)
        tid = old[0]["tournament"] if old else f"vijo-op-d{depth}-a{attempt}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
        match = Match(tid, depth, attempt, self.build["player"], self.build, self.state_dir, self.openings,
                      self.args.nodes)
        for record in old:
            match.record(record)
        match.refresh(self.steps())
        match.save()
        log(f"rung depth {depth}, attempt {attempt}: {tid}" + (f", continues after {len(old)} games" if old else ""))
        if self.publisher:
            self.publisher.show(match)
        try:
            with ThreadPoolExecutor(self.args.concurrency) as pool:
                for pair in range(MAX_GAMES // 2):
                    s = tally(match.games)
                    status = verdict(s["wins"], s["draws"], s["losses"]) if len(match.games) == 2 * pair else None
                    if status:
                        break
                    have = {g["game"] for g in match.games}
                    todo = [n for n in (2 * pair + 1, 2 * pair + 2) if n not in have]
                    if todo:
                        match.start_pair(pair)
                    for job in [pool.submit(self.play_game, match, n) for n in todo]:
                        job.result()
                else:
                    s = tally(match.games)
                    status = verdict(s["wins"], s["draws"], s["losses"])
        except BaseException:
            stop_event.set()                    # the other game of the pair stops too
            match.finish(abandoned=True)
            self.leave_page(match)
            raise
        s = tally(match.games)
        self.ledger.append({"type": "rung", "at": iso_now(), "tournament": tid, "depth": depth, "attempt": attempt,
                            "status": status, **s, "nodes_limit": self.args.nodes, **self.build_fields()})
        match.refresh(self.steps())
        match.finish(abandoned=False)
        self.leave_page(match)
        log(f"rung depth {depth} {status.upper()}: W{s['wins']} D{s['draws']} L{s['losses']}, score "
            f"{s['score_pct']:.1f}%, likelihood {s['likelihood']:.1%}, nodes per move {s['our_nodes_avg']:,} v "
            f"{s['sf_nodes_avg']:,}, forfeits {s['forfeits']}")
        return status

    def leave_page(self, match: Match) -> None:
        if self.publisher:
            if match.games:
                self.publisher.archive(match)
            self.publisher.changed()

    def build_fields(self) -> dict:
        return {k: self.build[k] for k in ("version", "net", "build", "stockfish")}

    def play_game(self, match: Match, number: int) -> None:
        name, opening = self.openings[(number - 1) // 2]
        ours_white = number % 2 == 1
        board = chess.Board()
        for uci in opening:
            board.push_uci(uci)
        game = match.begin(number, name, board)
        seat = self.seats.get()
        nodes, moves, most = {"ours": 0, "sf": 0}, {"ours": 0, "sf": 0}, 0
        forfeit = None
        try:
            for engine in seat:
                engine.new_game()
            shown_at = time.monotonic()
            while (outcome := board.outcome(claim_draw=True)) is None:
                side = "ours" if board.turn == ours_white else "sf"
                engine = seat[0] if side == "ours" else seat[1]
                limit = f"nodes {self.args.nodes}" if side == "ours" else f"depth {match.depth}"
                match.think(game, board)
                start = time.monotonic()
                try:
                    uci, lines = engine.go([m.uci() for m in board.move_stack], limit)
                    try:
                        move = board.parse_uci(uci)
                        if not move:
                            raise ValueError
                    except ValueError:
                        raise EngineFault(f"illegal move {clean_text(uci, 12)}")
                except EngineFault as exc:
                    # A service stop kills the engines together with the runner: that is not a loss.
                    if stop_event.wait(1.0):
                        raise Stopped
                    forfeit, termination = side, str(exc)
                    log(f"game {number}: {termination} by {match.player if side == 'ours' else SF_NAME}, FEN {board.fen()}")
                    engine.start()
                    break
                elapsed = round((time.monotonic() - start) * 1000)
                info = parse_info(lines)
                nodes[side] += info.get("nodes", 0)
                moves[side] += 1
                if side == "ours":
                    most = max(most, info.get("nodes", 0))
                comment = move_comment(board, info, lines)
                ply = match.moved(game, board, move, comment, elapsed, info)
                name_of_side = match.player if side == "ours" else SF_NAME
                thought = thinking_text(name_of_side, board, move, info, comment)
                board.push(move)
                if self.publisher:
                    self.publisher.changed({"tournament_id": match.id, "game": game["id"], "ply": ply, "from": 0,
                                            "text": thought})
                    if self.publisher.live:     # only the pace of a game people watch, never the thinking budget
                        wait = self.args.display_ply_ms / 1000 - (time.monotonic() - shown_at)
                        if stop_event.wait(max(0.0, wait)):
                            raise Stopped
                    shown_at = time.monotonic()
                if stop_event.is_set():
                    raise Stopped
        finally:
            self.seats.put(seat)
        if forfeit:
            winner = (forfeit == "sf") == ours_white            # True = White wins
            result = "1-0" if winner else "0-1"
        else:
            winner, result = outcome.winner, outcome.result()
            termination = outcome.termination.name.lower().replace("_", " ")
        points = "draw" if winner is None else "win" if winner == ours_white else "loss"
        record = {"type": "game", "at": iso_now(), "tournament": match.id, "depth": match.depth, "game": number,
                  "opening": name, "our_colour": "white" if ours_white else "black", "result": result,
                  "outcome": points, "termination": termination, "forfeit": forfeit, "plies": len(board.move_stack),
                  "our_nodes": nodes["ours"], "our_moves": moves["ours"], "our_nodes_max": most,
                  "sf_nodes": nodes["sf"], "sf_moves": moves["sf"], "nodes_limit": self.args.nodes,
                  **self.build_fields(), "moves": " ".join(m.uci() for m in board.move_stack)}
        self.ledger.append(record)
        match.record(record)
        match.refresh(self.steps())
        match.save()
        if self.publisher:
            self.publisher.changed()
            if not self.publisher.live:         # slot busy: the match can still be followed by its id
                self.publisher.archive(match)
        s = tally(match.games)
        log(f"game {number} ({name}, {record['our_colour']}): {points}, {termination}, {record['plies']} plies. "
            f"Now W{s['wins']} D{s['draws']} L{s['losses']}, likelihood {s['likelihood']:.1%}")


# ---------------------------------------------------------------- start

def identify(engine_path: Path, net_file: Path, sf_path: Path) -> dict:
    """Who is playing, read from the binaries themselves."""
    engine, stockfish = Engine(engine_path, 30), Engine(sf_path, 30)
    engine.close()
    stockfish.close()
    real = re.match(rf"{ENGINE_ID}\b", engine.id_name) is not None
    found = re.search(r"\d[\w.+-]*", engine.id_name[len(ENGINE_ID):] if real else "")
    version = found.group() if found else "unknown"
    binary = engine_path.read_bytes()
    net = clean_text(engine.net_line, 40) or "none reported"
    if engine.net_off:
        net = "none (hand-written evaluation)"
    elif not engine.net_line and net_file.is_file():
        weights = net_file.read_bytes()
        if weights and weights in binary:       # proof that this exact net is inside this exact binary
            net = hashlib.sha256(weights).hexdigest()[:12]
    return {"real": real, "version": version, "net": net, "build": hashlib.sha256(binary).hexdigest()[:12],
            "stockfish": stockfish.id_name,
            "player": f"{ENGINE_ID} v{version}" if real else f"stand-in {clean_text(engine.id_name, 40)}"}


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start-depth", type=int, help="default: the first depth not passed yet")
    p.add_argument("--max-depth", type=int, default=30)
    p.add_argument("--concurrency", type=int, choices=(1, 2), default=1, help="2 plays both games of a pair at once")
    p.add_argument("--no-relay", action="store_true", help="do not publish")
    p.add_argument("--deadline-minutes", type=float, help="stop cleanly after this time; a restart continues")
    p.add_argument("--display-ply-ms", type=int, default=600, help="least time between moves while on the live page")
    p.add_argument("--engine", type=Path, default=DEFAULT_ENGINE)
    p.add_argument("--net", type=Path, default=NET_FILE, help="net file, used for its hash when it is in the binary")
    p.add_argument("--stockfish", type=Path, default=DEFAULT_SF)
    p.add_argument("--nodes", type=int, default=NODES, help="tests only, needs --out-dir")
    p.add_argument("--out-dir", type=Path, help="throwaway folder for ledger, table and state (tests, stand-ins)")
    p.add_argument("--relay-url", default="http://127.0.0.1:18783")
    p.add_argument("--ssh-host", default="marvijo-free-vps", help="opens the forward when the port is closed")
    args = p.parse_args(argv)
    if args.out_dir and (args.out_dir.resolve() == LADDER_DIR or LADDER_DIR in args.out_dir.resolve().parents):
        p.error("--out-dir must not be the real ladder folder")
    if args.nodes != NODES and not args.out_dir:
        p.error("the real ladder always uses 200,000 nodes; give --out-dir for a test")
    if args.out_dir and not args.no_relay:
        p.error("--out-dir is for tests and needs --no-relay")
    if (args.start_depth or 1) < 1 or args.max_depth < (args.start_depth or 1):
        p.error("depths must be 1 or more, and --max-depth not below --start-depth")
    args.work_dir = args.out_dir or WORK_DIR
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    for path in (args.engine, args.stockfish):
        if not os.access(path, os.X_OK):
            log(f"not an executable file: {path}")
            return 2
    lock_path = args.out_dir / "ladder.lock" if args.out_dir else MACHINE_LOCK
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = lock_path.open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log(f"another ladder runner is active ({lock_path})")
        return 3
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop_event.set())
    if args.deadline_minutes:
        timer = threading.Timer(args.deadline_minutes * 60, stop_event.set)
        timer.daemon = True
        timer.start()

    # Play a copy: a rebuild during the match must not change the engine under test.
    digest = sha256_file(args.engine)[:12]
    engine = args.work_dir / "bin" / f"{args.engine.name}-{digest}"
    if not engine.exists():
        engine.parent.mkdir(parents=True, exist_ok=True)
        tmp = engine.with_name(f".{engine.name}.{os.getpid()}")
        shutil.copy2(args.engine, tmp)
        os.replace(tmp, engine)
    build = identify(engine, args.net, args.stockfish)
    if not args.out_dir and not (build["real"] and build["stockfish"].startswith(SF_NAME)):
        log(f"the real ladder needs {ENGINE_ID} and {SF_NAME}, got '{build['player']}' and '{build['stockfish']}'")
        return 2
    log(f"{build['player']} (net {build['net']}, build {build['build']}) v {build['stockfish']}")

    ledger = Ledger(args.out_dir / "ladder" if args.out_dir else LADDER_DIR)
    runner = Runner(args, ledger, build, engine)
    try:
        runner.open()
        for depth in range(args.start_depth or ledger.next_depth(), args.max_depth + 1):
            known = ledger.rung(depth, build["build"])
            if known is None:
                status = runner.play_rung(depth)
                if runner.publisher and status == "passed" and depth < args.max_depth:
                    if stop_event.wait(TURN_GAP_S):
                        raise Stopped
            else:
                status = known["status"]
                log(f"depth {depth} was already decided with this build: {status}")
            if status != "passed":
                log(f"the ladder stops at depth {depth}; a new build is needed, this one would replay the same games")
                break
    except Stopped:
        log("stopped; start again to continue from the ledger")
    finally:
        runner.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
