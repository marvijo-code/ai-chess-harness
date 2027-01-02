#!/usr/bin/env python3
"""Gives the engines that have no climb runner a turn on the shared live slot of marvijo.com/ai-chess.

The page has one live slot. uci-vijo-neo climbs on it non-stop, so the other engines were never seen.
This runner waits for the slot to be free, plays one two-game match (each colour) for the next engine
against Stockfish 19 at that engine's depth, then leaves the slot to the others. These are showing
matches: they write no ladder ledger and never move a ladder depth ("-turn-" in the match id).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import signal
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import chess

import run_vijo_op_ladder as ladder
from run_vijo_op_ladder import log, stop_event

ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = ROOT / "out" / "engine-turns"
LOCK_FILE = Path.home() / ".cache" / "chess-engine-turns.lock"
MAX_PLIES = 400
OTHERS_GAP_S = 90.0         # after a turn, the climb runner gets the slot first


def roster(op_engine: Path) -> list[dict]:
    carlsen = ROOT / "engines" / "uci-carlsen-mind"
    version = (carlsen / "VERSION").read_text(encoding="utf-8").strip()
    return [
        {"slug": "vijo-op", "name": f"uci-vijo-op v{op_engine.name.rsplit('-', 1)[-1]}", "path": op_engine,
         "depth": 8, "limit": "nodes 200000", "model": "200,000 nodes per move, 1 thread"},
        {"slug": "natural-theory", "name": "uci_natural_theory",
         "path": ROOT / "engines" / "uci-natural-theory" / "uci_natural_theory.py",
         "depth": 5, "limit": "movetime 1000", "model": "1 second per move, CPU"},
        {"slug": "carlsen-mind", "name": f"uci_carlsen_mind {version}", "path": carlsen / "uci_carlsen_mind.py",
         "depth": 7, "limit": "movetime 1000", "model": "1 second per move, CPU"},
    ]


def slot() -> tuple[str, bool]:
    """(match id on the live slot, free)."""
    try:
        request = urllib.request.Request(f"{ladder.PUBLIC_API}/api/tournament",
                                         headers={"User-Agent": "engine-turns/1.0"})
        with urllib.request.urlopen(request, timeout=8) as response:
            state = json.load(response)
    except Exception as exc:
        log(f"cannot read the live slot ({type(exc).__name__})")
        return "", False
    free = bool(state.get("finished") or state.get("abandoned")
                or (state.get("state_age_s") or 0) >= ladder.SLOT_STALE_S)
    return state.get("id") or "", free


def wait_for_slot() -> None:
    while not slot()[1]:
        if stop_event.wait(4):
            raise ladder.Stopped


def play_game(match: ladder.Match, publisher: ladder.Publisher, spec: dict, number: int,
              opening: tuple[str, list[str]], engines: tuple[ladder.Engine, ladder.Engine], ply_ms: int) -> None:
    name, moves = opening
    ours_white = number == 1
    board = chess.Board()
    for uci in moves:
        board.push_uci(uci)
    game = match.begin(number, name, board)
    for engine in engines:
        engine.new_game()
    nodes, counts, forfeit = {"ours": 0, "sf": 0}, {"ours": 0, "sf": 0}, None
    shown_at = time.monotonic()
    while (outcome := board.outcome(claim_draw=True)) is None and len(board.move_stack) < MAX_PLIES:
        side = "ours" if board.turn == ours_white else "sf"
        engine = engines[0] if side == "ours" else engines[1]
        mover = spec["name"] if side == "ours" else ladder.SF_NAME
        match.think(game, board)
        start = time.monotonic()
        try:
            uci, lines = engine.go([m.uci() for m in board.move_stack],
                                   spec["limit"] if side == "ours" else f"depth {spec['depth']}")
            try:
                move = board.parse_uci(uci)
                if not move:
                    raise ValueError
            except ValueError:
                raise ladder.EngineFault(f"illegal move {ladder.clean_text(uci, 12)}")
        except ladder.EngineFault as exc:
            if stop_event.wait(1.0):
                raise ladder.Stopped
            forfeit, termination = side, str(exc)
            log(f"{match.id}: {termination} by {mover}, FEN {board.fen()}")
            engine.start()
            break
        elapsed = round((time.monotonic() - start) * 1000)
        info = ladder.parse_info(lines)
        nodes[side] += info.get("nodes", 0)
        counts[side] += 1
        comment = ladder.move_comment(board, info, lines)
        ply = match.moved(game, board, move, comment, elapsed, info)
        thought = ladder.thinking_text(mover, board, move, info, comment)
        board.push(move)
        match.think(game, board)        # the next side is on the move while this ply is on show
        publisher.changed({"tournament_id": match.id, "game": game["id"], "ply": ply, "from": 0, "text": thought})
        if stop_event.wait(max(0.0, ply_ms / 1000 - (time.monotonic() - shown_at))):
            raise ladder.Stopped
        shown_at = time.monotonic()
    if forfeit:
        winner = (forfeit == "sf") == ours_white            # True = White wins
        result = "1-0" if winner else "0-1"
    elif outcome:
        winner, result = outcome.winner, outcome.result()
        termination = outcome.termination.name.lower().replace("_", " ")
    else:
        winner, result, termination = None, "1/2-1/2", f"{MAX_PLIES} ply limit"
    points = "draw" if winner is None else "win" if winner == ours_white else "loss"
    match.record({"game": number, "result": result, "outcome": points, "termination": termination,
                  "forfeit": forfeit, "plies": len(board.move_stack), "at": ladder.iso_now(),
                  "our_nodes": nodes["ours"], "our_moves": counts["ours"], "sf_nodes": nodes["sf"],
                  "sf_moves": counts["sf"], "moves": " ".join(m.uci() for m in board.move_stack)})
    match.save()
    publisher.changed()
    log(f"{match.id} game {number} ({name}): {points}, {termination}, {len(board.move_stack)} plies")


def quietly(what: str, write) -> None:
    """A local write that fails (full disk) never stops a match people are watching."""
    try:
        write()
    except OSError as exc:
        log(f"{what} not written ({exc})")


def play_turn(spec: dict, opening: tuple[str, list[str]], publisher: ladder.Publisher, args) -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    tid = f"{spec['slug']}-turn-d{spec['depth']}-{stamp}"
    match = ladder.Match(tid, spec["depth"], 1, spec["name"], {"net": ""}, WORK_DIR / "state", [opening], 0)
    save = match.save
    match.save = lambda: quietly("match state", save)     # the live page is fed from memory
    state = match.state
    state["title"] = f"{spec['name']} vs {ladder.SF_NAME} - depth {spec['depth']}"
    state["players"][0]["model"] = spec["model"]
    state["config"]["rounds"] = 1
    state["games_total"] = 2
    state["ladder"] = {"player": ladder.SF_NAME, "start_depth": 1,
                       "players": {spec["name"]: {"depth": spec["depth"]}}}
    engines: list[ladder.Engine] = []
    try:
        engines.append(ladder.Engine(spec["path"], ladder.HANG_S))
        engines.append(ladder.Engine(args.stockfish, ladder.SF_HANG_S))
        match.start_pair(0)
        match.save()
        publisher.show(match)
        log(f"turn: {tid}")
        for number in (1, 2):
            play_game(match, publisher, spec, number, opening, (engines[0], engines[1]), args.display_ply_ms)
        match.finish(abandoned=False)
    except BaseException:
        match.finish(abandoned=True)
        raise
    finally:
        for engine in engines:
            engine.close()
        if match.games:
            publisher.archive(match)
        publisher.changed()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--op-engine", type=Path, default=Path.home() / "vijo-op" / "bin" / "uci-vijo-op-0.1.1")
    p.add_argument("--stockfish", type=Path, default=ladder.DEFAULT_SF)
    p.add_argument("--display-ply-ms", type=int, default=900)
    p.add_argument("--relay-url", default="http://127.0.0.1:18783")
    p.add_argument("--ssh-host", default="marvijo-free-vps")
    args = p.parse_args(argv)
    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    lock = LOCK_FILE.open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("another engine-turns runner is active")
        return 3
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop_event.set())
    (WORK_DIR / "state").mkdir(parents=True, exist_ok=True)
    counter = WORK_DIR / "turns.txt"
    openings = ladder.load_openings()
    token = ladder.TOKEN_FILE.read_text(encoding="utf-8").strip()
    publisher = ladder.Publisher(args.relay_url, token, args.ssh_host, 0)
    turn = -1
    try:
        while not stop_event.is_set():
            stored = counter.read_text() if counter.exists() else ""     # empty after a full disk
            turn = max(turn + 1, int(stored or 0))
            engines = roster(args.op_engine)
            spec = engines[turn % len(engines)]
            wait_for_slot()
            # a broken engine must not block the others
            quietly("turn counter", lambda: counter.write_text(str(turn + 1)))
            try:
                play_turn(spec, openings[turn % len(openings)], publisher, args)
            except (ladder.EngineFault, OSError) as exc:
                log(f"turn for {spec['name']} failed ({type(exc).__name__}: {exc})")
            mine = f"{spec['slug']}-turn-"
            until = time.monotonic() + OTHERS_GAP_S
            while time.monotonic() < until and slot()[0].startswith(mine):
                if stop_event.wait(5):
                    break
    except ladder.Stopped:
        log("stopped")
    finally:
        publisher.close(timeout=45)
    return 0


if __name__ == "__main__":
    sys.exit(main())
