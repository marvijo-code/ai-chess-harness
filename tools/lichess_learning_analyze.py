#!/usr/bin/env python3
"""Production-grade, resumable 2-pass Stockfish 19 + full-career Lichess analyzer.

Usage:
    python tools/lichess_learning_analyze.py --user <username> --data-dir <dir> --out-dir <dir>
"""
from __future__ import annotations

import argparse
import atexit
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import chess
import chess.engine

SCHEMA_VERSION = 1
USER_AGENT = "marvijo-lichess-learning/1.0"
SAST_TZ = timezone(timedelta(hours=2))
UTC_TZ = timezone.utc

CLAMP_CP = 1000
MATE_SCORE_CP = 10000
SESSION_GAP_MS = 30 * 60 * 1000
REMATCH_GAP_MS = 15 * 60 * 1000

PIECE_CP = {
    chess.PAWN: 100,
    chess.KNIGHT: 300,
    chess.BISHOP: 320,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}

PIECE_NAMES = {
    chess.PAWN: "pawn",
    chess.KNIGHT: "knight",
    chess.BISHOP: "bishop",
    chess.ROOK: "rook",
    chess.QUEEN: "queen",
    chess.KING: "king",
}

NON_PAWN_POINTS = {
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}

PHASE_ORDER = [
    ("opening", "Opening (Moves 1-12)"),
    ("early_mid", "Early Middlegame (Moves 13-25)"),
    ("late_mid", "Late Middlegame (Moves 26-40)"),
    ("endgame", "Endgame (Moves 41+)"),
]

CLOCK_BUCKET_ORDER = [
    "> 120s",
    "60-120s",
    "30-60s",
    "15-30s",
    "5-15s",
    "< 5s",
]

MOTIF_META = [
    ("hung_piece", "Hung Piece"),
    ("missed_tactic", "Missed Tactic"),
    ("missed_mate", "Missed Mate"),
    ("allowed_mate", "Allowed Mate"),
    ("opening_trap", "Opening Trap"),
    ("endgame_throw", "Endgame Throw"),
    ("king_safety", "King Safety"),
]
MOTIF_LABELS = dict(MOTIF_META)

ENDGAME_TYPES = [
    "Pure Pawn",
    "Rook + Pawns",
    "Queen + Pawns",
    "Minor Piece (B/N)",
    "Rook + Minor",
    "Heavy Piece (Q+R)",
]

TERM_LABELS = {
    "mate": "Checkmate",
    "resign": "Resignation",
    "outoftime": "Out of Time",
    "timeout": "Timeout",
    "draw": "Draw",
    "stalemate": "Stalemate",
    "other": "Other",
}

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

OPP_BRACKETS = [
    ("lt_1600", "<1600", 0, 1599),
    ("1600_1799", "1600-1799", 1600, 1799),
    ("1800_1999", "1800-1999", 1800, 1999),
    ("2000_2199", "2000-2199", 2000, 2199),
    ("2200_plus", "2200+", 2200, 100000),
]

SESSION_BUCKETS = [
    ("1", "Game 1", 1, 1),
    ("2-3", "2-3", 2, 3),
    ("4-6", "4-6", 4, 6),
    ("7-10", "7-10", 7, 10),
    ("11+", "11+", 11, 100000),
]

PERF_HISTORY_MAP = {
    "UltraBullet": "ultraBullet",
    "Bullet": "bullet",
    "Blitz": "blitz",
    "Rapid": "rapid",
    "Classical": "classical",
    "Correspondence": "correspondence",
    "Puzzles": "puzzle",
    "Chess960": "chess960",
    "Crazyhouse": "crazyhouse",
    "Antichess": "antichess",
    "Atomic": "atomic",
    "Horde": "horde",
    "King of the Hill": "kingOfTheHill",
    "Racing Kings": "racingKings",
    "Three-check": "threeCheck",
}

# Worker process globals (populated by multiprocessing initializer)
_WORKER_ENGINE: chess.engine.SimpleEngine | None = None
_WORKER_SF_PATH: str = ""
_WORKER_PASS1_NODES: int = 800
_WORKER_PASS2_DEPTH: int = 16
_WORKER_PASS2_MULTIPV: int = 3


def log(msg: str) -> None:
    print(msg, flush=True)


def clamp_cp(cp: int) -> int:
    return max(-CLAMP_CP, min(CLAMP_CP, int(cp)))


def win_pct(cp: int) -> float:
    c = clamp_cp(cp)
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * c)) - 1.0)


def move_accuracy(win_drop: float) -> float:
    return max(0.0, min(100.0, 103.1668 * math.exp(-0.04354 * max(0.0, win_drop)) - 3.1669))


def elo_diff_from_score(score: float) -> float:
    s = max(0.015, min(0.985, score))
    return -400.0 * math.log10((1.0 / s) - 1.0)


def expected_score(my_rating: float, opp_rating: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((opp_rating - my_rating) / 400.0))


def performance_rating(avg_opp: float, score_rate: float) -> int:
    if avg_opp <= 0:
        return 0
    s = max(0.01, min(0.99, score_rate))
    dp = max(-800.0, min(800.0, elo_diff_from_score(s)))
    return int(round(avg_opp + dp))


def estimate_fide_from_lichess(lichess_rating: int) -> int:
    """Empirical piecewise linear mapping from Lichess Rapid/Blitz to FIDE classical."""
    if lichess_rating <= 0:
        return 0
    anchors = [
        (1000, 900),
        (1400, 1180),
        (1600, 1360),
        (1800, 1550),
        (2000, 1760),
        (2200, 1990),
        (2400, 2230),
        (2600, 2460),
        (2800, 2660),
    ]
    if lichess_rating <= anchors[0][0]:
        return max(800, int(round(lichess_rating - 100)))
    for i in range(len(anchors) - 1):
        x0, y0 = anchors[i]
        x1, y1 = anchors[i + 1]
        if x0 <= lichess_rating <= x1:
            t = (lichess_rating - x0) / float(x1 - x0)
            return int(round(y0 + t * (y1 - y0)))
    return int(round(2660 + (lichess_rating - 2800) * 0.9))


def format_duration(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    if secs < 60:
        return f"{secs}s"
    mins, rem = divmod(secs, 60)
    if mins < 60:
        return f"{mins}m{rem:02d}s"
    hrs, mins = divmod(mins, 60)
    return f"{hrs}h{mins:02d}m"


def format_cp(cp: int, mate: int | None = None) -> str:
    if mate is not None:
        if mate == 0:
            return "M0"
        return f"+M{mate}" if mate > 0 else f"-M{abs(mate)}"
    sign = "+" if cp > 0 else ""
    return f"{sign}{cp / 100.0:.2f}"


def atomic_write_json(path: Path, data: Any, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if compact:
        payload = json.dumps(data, separators=(",", ":"), ensure_ascii=True)
    else:
        payload = json.dumps(data, indent=2, ensure_ascii=True) + "\n"
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, path)


def detect_stockfish_path(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Stockfish binary not found at: {explicit}")

    env_sf = os.environ.get("STOCKFISH_PATH")
    if env_sf:
        p_env = Path(env_sf)
        if p_env.is_file():
            return p_env

    repo_root = Path(__file__).resolve().parents[1]
    candidates: list[Path] = []
    if sys.platform == "win32":
        candidates.extend([
            repo_root / "out/sf19/stockfish/stockfish-windows-x86-64-universal.exe",
            Path("out/sf19/stockfish/stockfish-windows-x86-64-universal.exe"),
            Path.home() / "sf19/stockfish/stockfish-windows-x86-64-universal.exe",
        ])
    else:
        candidates.extend([
            repo_root / "out/sf19/stockfish/stockfish-linux-x86-64-universal",
            Path("out/sf19/stockfish/stockfish-linux-x86-64-universal"),
            Path.home() / "sf19/stockfish/stockfish-linux-x86-64-universal",
        ])

    for cand in candidates:
        if cand.is_file():
            return cand

    which_sf = shutil.which("stockfish")
    if which_sf:
        return Path(which_sf)

    raise FileNotFoundError(
        "Could not auto-detect Stockfish 19 binary. Pass --stockfish <path> or set STOCKFISH_PATH."
    )


def open_stockfish(sf_path: str, hash_mb: int = 64) -> chess.engine.SimpleEngine:
    popen_kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    engine = chess.engine.SimpleEngine.popen_uci(sf_path, **popen_kwargs)
    try:
        engine.configure({"Threads": 1, "Hash": hash_mb})
    except Exception:
        pass
    return engine


def _close_worker_engine() -> None:
    global _WORKER_ENGINE
    if _WORKER_ENGINE is not None:
        try:
            _WORKER_ENGINE.quit()
        except Exception:
            pass
        _WORKER_ENGINE = None


def _init_pass1_worker(sf_path: str, pass1_nodes: int) -> None:
    global _WORKER_ENGINE, _WORKER_SF_PATH, _WORKER_PASS1_NODES
    _WORKER_SF_PATH = sf_path
    _WORKER_PASS1_NODES = pass1_nodes
    _WORKER_ENGINE = open_stockfish(sf_path, hash_mb=64)
    atexit.register(_close_worker_engine)


def _init_pass2_worker(sf_path: str, pass2_depth: int, pass2_multipv: int) -> None:
    global _WORKER_ENGINE, _WORKER_SF_PATH, _WORKER_PASS2_DEPTH, _WORKER_PASS2_MULTIPV
    _WORKER_SF_PATH = sf_path
    _WORKER_PASS2_DEPTH = pass2_depth
    _WORKER_PASS2_MULTIPV = pass2_multipv
    _WORKER_ENGINE = open_stockfish(sf_path, hash_mb=64)
    atexit.register(_close_worker_engine)


def _ensure_worker_engine() -> chess.engine.SimpleEngine:
    global _WORKER_ENGINE
    if _WORKER_ENGINE is None:
        _WORKER_ENGINE = open_stockfish(_WORKER_SF_PATH, hash_mb=64)
    return _WORKER_ENGINE


# ---------------------------------------------------------------------------
# Lichess API Downloaders
# ---------------------------------------------------------------------------

def _http_fetch_to_file(
    url: str,
    dest: Path,
    accept: str,
    stream_ndjson: bool = False,
    timeout: int = 120,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    headers = {
        "Accept": accept,
        "User-Agent": USER_AGENT,
    }
    max_retries = 5
    for attempt in range(max_retries):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if not stream_ndjson:
                    body = resp.read()
                    tmp.write_bytes(body)
                else:
                    lines_count = 0
                    next_log = 500
                    with tmp.open("wb") as out_f:
                        while True:
                            chunk = resp.read(65536)
                            if not chunk:
                                break
                            out_f.write(chunk)
                            lines_count += chunk.count(b"\n")
                            if lines_count >= next_log:
                                log(f"[Download] Streamed {lines_count} games...")
                                next_log = ((lines_count // 500) + 1) * 500
                    log(f"[Download] Saved {lines_count} lines -> {dest}")
            os.replace(tmp, dest)
            return
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < max_retries - 1:
                retry_after = exc.headers.get("Retry-After")
                sleep_s = int(retry_after) if (retry_after and retry_after.isdigit()) else (15 * (attempt + 1))
                log(f"[Download] HTTP 429 on {url}, retrying in {sleep_s}s...")
                time.sleep(sleep_s)
                continue
            if exc.code >= 500 and attempt < max_retries - 1:
                sleep_s = 5 * (attempt + 1)
                log(f"[Download] HTTP {exc.code} on {url}, retrying in {sleep_s}s...")
                time.sleep(sleep_s)
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt < max_retries - 1:
                sleep_s = 5 * (attempt + 1)
                log(f"[Download] Network error ({exc}) on {url}, retrying in {sleep_s}s...")
                time.sleep(sleep_s)
                continue
            raise


def ensure_lichess_data(username: str, data_dir: Path, skip_download: bool) -> tuple[Path, Path, Path]:
    profile_path = data_dir / "profile.json"
    history_path = data_dir / "rating_history.json"
    games_path = data_dir / "games.ndjson"

    if skip_download:
        if not games_path.is_file():
            raise FileNotFoundError(f"--skip-download set but {games_path} is missing.")
        return profile_path, history_path, games_path

    quoted = urllib.parse.quote(username)
    if not profile_path.is_file() or profile_path.stat().st_size == 0:
        log(f"[Download] Fetching Lichess profile for {username}...")
        _http_fetch_to_file(
            f"https://lichess.org/api/user/{quoted}",
            profile_path,
            accept="application/json",
            timeout=60,
        )
    if not history_path.is_file() or history_path.stat().st_size == 0:
        log(f"[Download] Fetching rating history for {username}...")
        _http_fetch_to_file(
            f"https://lichess.org/api/user/{quoted}/rating-history",
            history_path,
            accept="application/json",
            timeout=60,
        )
    if not games_path.is_file() or games_path.stat().st_size == 0:
        log(f"[Download] Streaming full game archive for {username}...")
        url = (
            f"https://lichess.org/api/games/user/{quoted}"
            "?clocks=true&evals=true&opening=true&accuracy=true&tags=true"
        )
        _http_fetch_to_file(
            url,
            games_path,
            accept="application/x-ndjson",
            stream_ndjson=True,
            timeout=600,
        )
    return profile_path, history_path, games_path


# ---------------------------------------------------------------------------
# Board / Chess Analysis Helpers
# ---------------------------------------------------------------------------

def ply_to_phase(ply: int) -> str:
    if ply <= 23:
        return "opening"
    if ply <= 49:
        return "early_mid"
    if ply <= 79:
        return "late_mid"
    return "endgame"


def clock_to_bucket(clock_sec: float) -> str:
    if clock_sec > 120.0:
        return "> 120s"
    if clock_sec > 60.0:
        return "60-120s"
    if clock_sec > 30.0:
        return "30-60s"
    if clock_sec > 15.0:
        return "15-30s"
    if clock_sec >= 5.0:
        return "5-15s"
    return "< 5s"


def classify_endgame(board: chess.Board) -> str | None:
    """Return endgame type if Queens are off or total non-pawn material <= 26, else None."""
    q = len(board.pieces(chess.QUEEN, chess.WHITE)) + len(board.pieces(chess.QUEEN, chess.BLACK))
    r = len(board.pieces(chess.ROOK, chess.WHITE)) + len(board.pieces(chess.ROOK, chess.BLACK))
    b = len(board.pieces(chess.BISHOP, chess.WHITE)) + len(board.pieces(chess.BISHOP, chess.BLACK))
    n = len(board.pieces(chess.KNIGHT, chess.WHITE)) + len(board.pieces(chess.KNIGHT, chess.BLACK))
    non_pawn = q * 9 + r * 5 + (b + n) * 3
    if q > 0 and non_pawn > 26:
        return None
    m = b + n
    if q == 0 and r == 0 and m == 0:
        return "Pure Pawn"
    if q > 0 and r > 0:
        return "Heavy Piece (Q+R)"
    if q > 0 and r == 0:
        return "Queen + Pawns"
    if q == 0 and r > 0 and m == 0:
        return "Rook + Pawns"
    if q == 0 and r > 0 and m > 0:
        return "Rook + Minor"
    return "Minor Piece (B/N)"


def static_exchange_gain(board: chess.Board, move: chess.Move) -> int:
    """Fast static exchange evaluation (SEE) in cp for a capture move on `board`."""
    if not board.is_capture(move):
        return 0
    target_sq = move.to_square
    if board.is_en_passant(move):
        captured_val = PIECE_CP[chess.PAWN]
    else:
        victim = board.piece_at(target_sq)
        if victim is None:
            return 0
        captured_val = PIECE_CP[victim.piece_type]

    mover = board.piece_at(move.from_square)
    if mover is None:
        return 0
    if move.promotion:
        occupant_val = PIECE_CP[move.promotion]
        captured_val += occupant_val - PIECE_CP[chess.PAWN]
    else:
        occupant_val = PIECE_CP[mover.piece_type]

    sim = board.copy(stack=False)
    sim.push(move)

    gains = [captured_val]
    while True:
        side = sim.turn
        attackers = sim.attackers(side, target_sq)
        if not attackers:
            break
        # Choose least valuable legal attacker
        best_mv = None
        best_val = 999999
        for sq in attackers:
            p = sim.piece_at(sq)
            if p is None:
                continue
            v = PIECE_CP[p.piece_type]
            if v < best_val:
                promo = chess.QUEEN if (
                    p.piece_type == chess.PAWN
                    and chess.square_rank(target_sq) in (0, 7)
                ) else None
                cand = chess.Move(sq, target_sq, promotion=promo)
                if cand in sim.legal_moves:
                    best_val = v
                    best_mv = cand
        if best_mv is None:
            break
        gains.append(occupant_val - gains[-1])
        if max(-gains[-2], gains[-1]) < 0:
            break
        occupant_val = best_val if not best_mv.promotion else PIECE_CP[chess.QUEEN]
        sim.push(best_mv)

    for i in range(len(gains) - 2, -1, -1):
        gains[i] = -max(-gains[i], gains[i + 1])
    return gains[0]


def has_hung_piece_after(board_after: chess.Board, played_move: chess.Move) -> bool:
    """Return True if opponent has an immediate profitable capture worth >= 200 cp."""
    opp = board_after.turn
    # 1. Check if the piece the user just moved can be profitably captured
    moved_sq = played_move.to_square
    for mv in board_after.legal_moves:
        if not board_after.is_capture(mv):
            continue
        gain = static_exchange_gain(board_after, mv)
        if mv.to_square == moved_sq and gain >= 200:
            return True
        victim = board_after.piece_at(mv.to_square)
        if victim is not None and PIECE_CP[victim.piece_type] >= 300 and gain >= 200:
            return True
    # Also detect undefended/overloaded piece where opponent attacks with lesser piece
    # (already covered by SEE >= 200 for any minor/rook/queen!)
    _ = opp
    return False


def is_king_safety_blunder(
    board_before: chess.Board,
    board_after: chess.Board,
    user_color: chess.Color,
    played_move: chess.Move,
) -> bool:
    """Detect back-rank vulnerability, king exposure, or heavy-piece penetration onto king zone."""
    king_sq = board_after.king(user_color)
    if king_sq is None:
        return False
    opp_color = not user_color
    back_rank = 0 if user_color == chess.WHITE else 7
    king_rank = chess.square_rank(king_sq)
    king_file = chess.square_file(king_sq)

    # Check 1: Back-rank vulnerability with opponent Rook/Queen check or penetration
    if king_rank == back_rank:
        second_rank = 1 if user_color == chess.WHITE else 6
        escape_squares = 0
        for df in (-1, 0, 1):
            nf = king_file + df
            if 0 <= nf <= 7:
                sq = chess.square(nf, second_rank)
                p = board_after.piece_at(sq)
                if p is None or p.color != user_color:
                    if not board_after.is_attacked_by(opp_color, sq):
                        escape_squares += 1
        opp_heavy = (
            len(board_after.pieces(chess.ROOK, opp_color))
            + len(board_after.pieces(chess.QUEEN, opp_color))
        )
        if escape_squares == 0 and opp_heavy > 0:
            for mv in board_after.legal_moves:
                if chess.square_rank(mv.to_square) == back_rank and board_after.gives_check(mv):
                    return True

    # Check 2: Opponent has immediate queen/rook checking penetration into king ring
    king_ring: set[int] = set()
    for df in (-1, 0, 1):
        for dr in (-1, 0, 1):
            nf, nr = king_file + df, king_rank + dr
            if 0 <= nf <= 7 and 0 <= nr <= 7:
                king_ring.add(chess.square(nf, nr))

    # Did user move a king-shield pawn or king itself into danger?
    moved_piece = board_before.piece_at(played_move.from_square)
    moved_shield = False
    if moved_piece is not None:
        if moved_piece.piece_type == chess.KING:
            moved_shield = True
        elif moved_piece.piece_type == chess.PAWN:
            if abs(chess.square_file(played_move.from_square) - king_file) <= 1 and abs(
                chess.square_rank(played_move.from_square) - king_rank
            ) <= 2:
                moved_shield = True

    heavy_checks_into_ring = 0
    for mv in board_after.legal_moves:
        if board_after.gives_check(mv):
            attacker = board_after.piece_at(mv.from_square)
            if attacker is not None and attacker.piece_type in (chess.QUEEN, chess.ROOK):
                if mv.to_square in king_ring or chess.square_rank(mv.to_square) in (
                    back_rank,
                    1 if user_color == chess.WHITE else 6,
                ):
                    heavy_checks_into_ring += 1

    if heavy_checks_into_ring > 0 and (moved_shield or king_rank == back_rank):
        return True
    if moved_shield and heavy_checks_into_ring > 0:
        return True
    # Check 3: King itself has >= 2 attackers hitting king ring with Queen on board
    if len(board_after.pieces(chess.QUEEN, opp_color)) > 0:
        ring_attacked = sum(1 for sq in king_ring if board_after.is_attacked_by(opp_color, sq))
        if ring_attacked >= 4 and (moved_shield or heavy_checks_into_ring > 0):
            return True
    return False


def classify_blunder_motif(
    board_before: chess.Board,
    board_after: chess.Board,
    user_color: chess.Color,
    played_move: chess.Move,
    ply: int,
    eval_before: int,
    mate_before: int | None,
    mate_after: int | None,
    in_endgame: bool,
) -> str:
    """Deterministic 7-motif blunder classifier."""
    if mate_before is not None and mate_before > 0 and (mate_after is None or mate_after < 0):
        return "missed_mate"
    if mate_after is not None and mate_after < 0 and (mate_before is None or mate_before > 0):
        return "allowed_mate"
    if ply <= 23:
        return "opening_trap"
    if (ply >= 60 or in_endgame) and eval_before >= 150:
        return "endgame_throw"
    if is_king_safety_blunder(board_before, board_after, user_color, played_move):
        return "king_safety"
    if has_hung_piece_after(board_after, played_move):
        return "hung_piece"
    return "missed_tactic"


def pov_score_to_cp_and_mate(
    score: chess.engine.PovScore,
    user_color: chess.Color,
) -> tuple[int, int | None]:
    pov = score.pov(user_color)
    mate = pov.mate()
    if mate is not None:
        cp = CLAMP_CP if mate >= 0 else -CLAMP_CP
        return cp, int(mate)
    raw = pov.score(mate_score=MATE_SCORE_CP)
    if raw is None:
        return 0, None
    return clamp_cp(int(raw)), None


def lichess_entry_to_cp_and_mate(
    entry: dict[str, Any] | None,
    user_color: chess.Color,
) -> tuple[int, int | None] | None:
    if not isinstance(entry, dict):
        return None
    sign = 1 if user_color == chess.WHITE else -1
    if "mate" in entry and entry["mate"] is not None:
        m = int(entry["mate"]) * sign
        cp = CLAMP_CP if m >= 0 else -CLAMP_CP
        return cp, m
    if "eval" in entry and entry["eval"] is not None:
        return clamp_cp(int(entry["eval"]) * sign), None
    return None


def terminal_eval(board: chess.Board, user_color: chess.Color) -> tuple[int, int | None] | None:
    if board.is_checkmate():
        # Side to move is checkmated -> winner is `not board.turn`
        winner = not board.turn
        if winner == user_color:
            return CLAMP_CP, 0
        return -CLAMP_CP, -1
    if (
        board.is_stalemate()
        or board.is_insufficient_material()
        or board.is_seventyfive_moves()
        or board.is_fivefold_repetition()
    ):
        return 0, None
    return None


def format_pv_san(board: chess.Board, pv: list[chess.Move], max_plies: int = 8) -> str:
    sim = board.copy(stack=False)
    parts: list[str] = []
    for idx, mv in enumerate(pv[:max_plies]):
        if mv not in sim.legal_moves:
            break
        san = sim.san(mv)
        if sim.turn == chess.WHITE:
            parts.append(f"{sim.fullmove_number}. {san}")
        else:
            if idx == 0:
                parts.append(f"{sim.fullmove_number}... {san}")
            else:
                parts.append(san)
        sim.push(mv)
    return " ".join(parts)


def pv_to_san_list(board: chess.Board, pv: list[chess.Move], max_plies: int = 8) -> list[str]:
    sim = board.copy(stack=False)
    out: list[str] = []
    for mv in pv[:max_plies]:
        if mv not in sim.legal_moves:
            break
        out.append(sim.san(mv))
        sim.push(mv)
    return out


# ---------------------------------------------------------------------------
# Pass 1: Per-Game Analysis (Worker Function)
# ---------------------------------------------------------------------------

def _eval_position_sf(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    user_color: chess.Color,
    nodes: int,
    game_token: object,
) -> tuple[int, int | None]:
    term = terminal_eval(board, user_color)
    if term is not None:
        return term
    info = engine.analyse(board, chess.engine.Limit(nodes=nodes), game=game_token)
    return pov_score_to_cp_and_mate(info["score"], user_color)


def _analyze_single_game_core(
    task: dict[str, Any],
    engine: chess.engine.SimpleEngine,
    pass1_nodes: int,
) -> dict[str, Any]:
    game_id: str = task["id"]
    user_color = chess.WHITE if task["color"] == "white" else chess.BLACK
    moves_str: str = task.get("moves") or ""
    initial_fen: str | None = task.get("initialFen")
    clocks: list[int] | None = task.get("clocks")
    clock_initial: float | None = task.get("clockInitial")
    analysis_arr: list[dict[str, Any]] | None = task.get("analysis")

    board = chess.Board(initial_fen) if initial_fen else chess.Board()
    san_tokens = [tok for tok in moves_str.split() if tok]

    # Parse all moves upfront
    parsed_moves: list[tuple[chess.Move, str]] = []
    parse_board = board.copy(stack=False)
    for tok in san_tokens:
        try:
            mv = parse_board.parse_san(tok)
            san = parse_board.san(mv)
            parsed_moves.append((mv, san))
            parse_board.push(mv)
        except Exception:
            break

    total_plies = len(parsed_moves)
    game_token = object()

    # Check if Lichess server analysis covers this game
    has_lichess_analysis = isinstance(analysis_arr, list) and len(analysis_arr) >= max(1, total_plies - 2)

    # Cache position evals by ply index (ply = number of moves already played on board)
    pos_eval_cache: dict[int, tuple[int, int | None]] = {}
    sf_positions_evaluated = 0
    used_lichess_evals = False

    def get_pos_eval(ply_idx: int, cur_board: chess.Board) -> tuple[int, int | None]:
        nonlocal sf_positions_evaluated, used_lichess_evals
        if ply_idx in pos_eval_cache:
            return pos_eval_cache[ply_idx]
        term = terminal_eval(cur_board, user_color)
        if term is not None:
            pos_eval_cache[ply_idx] = term
            return term
        if has_lichess_analysis and analysis_arr is not None:
            if ply_idx == 0:
                start_cp = 20 if user_color == chess.WHITE else -20
                res = (start_cp, None)
                pos_eval_cache[ply_idx] = res
                used_lichess_evals = True
                return res
            if ply_idx - 1 < len(analysis_arr):
                parsed = lichess_entry_to_cp_and_mate(analysis_arr[ply_idx - 1], user_color)
                if parsed is not None:
                    pos_eval_cache[ply_idx] = parsed
                    used_lichess_evals = True
                    return parsed
        res = _eval_position_sf(engine, cur_board, user_color, pass1_nodes, game_token)
        sf_positions_evaluated += 1
        pos_eval_cache[ply_idx] = res
        return res

    book_broken = False
    endgame_type = "None"
    endgame_entry_ply: int | None = None
    endgame_entry_eval: int | None = None
    eval_m12: int | None = None
    last_eval_cp: int | None = None

    max_adv: int | None = None
    min_adv: int | None = None

    acc_sum = 0.0
    cp_loss_sum = 0
    eval_moves = 0
    blunders = 0
    mistakes = 0
    inaccuracies = 0

    phase_stats: dict[str, list[float]] = {
        k: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # [moves, acc_sum, cp_loss_sum, bl, mi, in]
        for k, _ in PHASE_ORDER
    }
    clock_stats: dict[str, list[float]] = {
        b: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # [moves, acc_sum, cp_loss_sum, bl, mi, in]
        for b in CLOCK_BUCKET_ORDER
    }
    motif_stats: dict[str, list[float]] = {
        k: [0.0, 0.0, 0.0]  # [count, cp_loss_sum, win_drop_sum]
        for k, _ in MOTIF_META
    }
    candidates: list[dict[str, Any]] = []
    time_trouble_blunder = False
    opening_blunder = False
    endgame_blunder = False
    tactical_blunder = False

    prev_uci: str | None = None
    cur = board.copy(stack=False)

    for ply, (mv, san) in enumerate(parsed_moves):
        # Detect endgame entry on board state before move
        if endgame_type == "None":
            eg = classify_endgame(cur)
            if eg is not None:
                endgame_type = eg
                endgame_entry_ply = ply

        # Check book break during plies 0..5
        if ply < 6 and not book_broken:
            if cur.is_capture(mv) or cur.gives_check(mv):
                book_broken = True

        is_user_turn = (cur.turn == user_color)
        should_eval = is_user_turn and (ply >= 6 or book_broken)

        if should_eval:
            eval_before, mate_before = get_pos_eval(ply, cur)
            board_before = cur.copy(stack=False)
            cur.push(mv)
            eval_after, mate_after = get_pos_eval(ply + 1, cur)

            if max_adv is None or eval_before > max_adv:
                max_adv = eval_before
            if eval_after > max_adv:
                max_adv = eval_after
            if min_adv is None or eval_before < min_adv:
                min_adv = eval_before
            if eval_after < min_adv:
                min_adv = eval_after

            if ply == 24:
                eval_m12 = eval_before
            elif ply + 1 == 24:
                eval_m12 = eval_after
            last_eval_cp = eval_after

            if endgame_entry_ply is not None and endgame_entry_eval is None:
                if ply == endgame_entry_ply:
                    endgame_entry_eval = eval_before
                elif ply + 1 == endgame_entry_ply:
                    endgame_entry_eval = eval_after
                elif ply > endgame_entry_ply:
                    endgame_entry_eval = eval_before

            cp_loss = max(0, clamp_cp(eval_before) - clamp_cp(eval_after))
            win_drop = max(0.0, win_pct(eval_before) - win_pct(eval_after))
            m_acc = move_accuracy(win_drop)

            missed_mate = (
                mate_before is not None
                and mate_before > 0
                and (mate_after is None or mate_after < 0)
            )
            allowed_mate = (
                mate_after is not None
                and mate_after < 0
                and (mate_before is None or mate_before > 0)
            )

            is_blunder = (win_drop >= 20.0) or missed_mate or allowed_mate
            is_mistake = (not is_blunder) and (10.0 <= win_drop < 20.0)
            is_inacc = (not is_blunder) and (not is_mistake) and (5.0 <= win_drop < 10.0)

            eval_moves += 1
            acc_sum += m_acc
            cp_loss_sum += cp_loss
            if is_blunder:
                blunders += 1
            elif is_mistake:
                mistakes += 1
            elif is_inacc:
                inaccuracies += 1

            phase = ply_to_phase(ply)
            ps = phase_stats[phase]
            ps[0] += 1.0
            ps[1] += m_acc
            ps[2] += cp_loss
            if is_blunder:
                ps[3] += 1.0
            elif is_mistake:
                ps[4] += 1.0
            elif is_inacc:
                ps[5] += 1.0

            # User clock BEFORE this move
            clock_sec: float | None = None
            if clocks and len(clocks) > 0:
                if ply >= 2 and (ply - 2) < len(clocks):
                    clock_sec = clocks[ply - 2] / 100.0
                elif ply < 2 and clock_initial is not None:
                    clock_sec = float(clock_initial)
                elif ply < len(clocks):
                    clock_sec = clocks[ply] / 100.0

            if clock_sec is not None:
                cb = clock_to_bucket(clock_sec)
                cs = clock_stats[cb]
                cs[0] += 1.0
                cs[1] += m_acc
                cs[2] += cp_loss
                if is_blunder:
                    cs[3] += 1.0
                elif is_mistake:
                    cs[4] += 1.0
                elif is_inacc:
                    cs[5] += 1.0

            if is_blunder:
                in_eg = endgame_type != "None"
                motif = classify_blunder_motif(
                    board_before=board_before,
                    board_after=cur,
                    user_color=user_color,
                    played_move=mv,
                    ply=ply,
                    eval_before=eval_before,
                    mate_before=mate_before,
                    mate_after=mate_after,
                    in_endgame=in_eg,
                )
                ms = motif_stats[motif]
                ms[0] += 1.0
                ms[1] += cp_loss
                ms[2] += win_drop

                if ply <= 23:
                    opening_blunder = True
                if in_eg or phase == "endgame" or motif == "endgame_throw":
                    endgame_blunder = True
                if motif in ("hung_piece", "missed_tactic", "missed_mate", "allowed_mate"):
                    tactical_blunder = True
                if clock_sec is not None and clock_sec < 15.0:
                    time_trouble_blunder = True

                candidates.append({
                    "gameId": game_id,
                    "ply": ply,
                    "moveNumber": (ply // 2) + 1,
                    "phase": phase,
                    "fen": board_before.fen(),
                    "prevUci": prev_uci,
                    "playedUci": mv.uci(),
                    "playedSan": san,
                    "evalBeforeCp": eval_before,
                    "evalAfterCp": eval_after,
                    "mateBefore": mate_before,
                    "mateAfter": mate_after,
                    "cpLoss": cp_loss,
                    "winPctDrop": round(win_drop, 2),
                    "clockSec": round(clock_sec, 1) if clock_sec is not None else None,
                    "theme": motif,
                })
        else:
            cur.push(mv)
            # If endgame started right at this opponent ply, capture eval later or here
            if ply + 1 == 24 and eval_m12 is None:
                ev24, _ = get_pos_eval(24, cur)
                eval_m12 = ev24
                last_eval_cp = ev24

        prev_uci = mv.uci()

    # Check endgame on final board too
    if endgame_type == "None" and total_plies > 0:
        eg = classify_endgame(cur)
        if eg is not None:
            endgame_type = eg
            endgame_entry_ply = total_plies
            if last_eval_cp is not None:
                endgame_entry_eval = last_eval_cp

    # Fallback evalM12 if game was shorter than 24 plies
    if eval_m12 is None:
        if last_eval_cp is not None:
            eval_m12 = last_eval_cp
        elif total_plies > 0:
            ev_last, _ = get_pos_eval(total_plies, cur)
            eval_m12 = ev_last
            last_eval_cp = ev_last
        else:
            eval_m12 = 0

    if endgame_type != "None" and endgame_entry_eval is None:
        endgame_entry_eval = last_eval_cp if last_eval_cp is not None else eval_m12

    acc = round(acc_sum / eval_moves, 2) if eval_moves > 0 else None
    acpl = int(round(cp_loss_sum / eval_moves)) if eval_moves > 0 else None

    # Keep only compact non-zero phase/clock/motif entries in cache
    compact_phases = {k: v for k, v in phase_stats.items() if v[0] > 0}
    compact_clocks = {k: v for k, v in clock_stats.items() if v[0] > 0}
    compact_motifs = {k: v for k, v in motif_stats.items() if v[0] > 0}

    # Keep top 4 candidates per game by winPctDrop so cache stays compact
    candidates.sort(key=lambda c: (c["winPctDrop"], c["cpLoss"]), reverse=True)
    candidates = candidates[:4]

    return {
        "game_id": game_id,
        "plies": total_plies,
        "eval_moves": eval_moves,
        "acc": acc,
        "acpl": acpl,
        "bl": blunders,
        "mi": mistakes,
        "in": inaccuracies,
        "maxAdv": max_adv if max_adv is not None else eval_m12,
        "minAdv": min_adv if min_adv is not None else eval_m12,
        "evalM12": eval_m12,
        "lastEval": last_eval_cp if last_eval_cp is not None else eval_m12,
        "endgameType": endgame_type,
        "endgameEntryEval": endgame_entry_eval,
        "phases": compact_phases,
        "clocks": compact_clocks,
        "motifs": compact_motifs,
        "candidates": candidates,
        "openingBlunder": opening_blunder,
        "endgameBlunder": endgame_blunder,
        "tacticalBlunder": tactical_blunder,
        "timeTroubleBlunder": time_trouble_blunder,
        "positionsEvaluated": sf_positions_evaluated,
        "usedLichessEvals": used_lichess_evals,
    }


def _pass1_worker_task(task: dict[str, Any]) -> dict[str, Any]:
    global _WORKER_ENGINE
    for attempt in range(2):
        engine = _ensure_worker_engine()
        try:
            return _analyze_single_game_core(task, engine, _WORKER_PASS1_NODES)
        except (chess.engine.EngineTerminatedError, chess.engine.EngineError, BrokenPipeError):
            _close_worker_engine()
            if attempt == 1:
                raise
    raise RuntimeError(f"Pass 1 failed for game {task.get('id')}")


# ---------------------------------------------------------------------------
# Pass 2: Deep MultiPV Stockfish 19 Drill Analysis (Worker Function)
# ---------------------------------------------------------------------------

def build_coaching_note(
    theme: str,
    played_san: str,
    best_san: str,
    eval_before_cp: int,
    eval_after_cp: int,
    mate_before: int | None,
    mate_after: int | None,
    win_drop: float,
    best_pv_san: str,
    refutation_pv_san: str,
) -> str:
    ev_b = format_cp(eval_before_cp, mate_before)
    ev_a = format_cp(eval_after_cp, mate_after)
    ref_part = f", allowing {refutation_pv_san}" if refutation_pv_san else ""
    best_part = f"Best was {best_san} ({ev_b}" + (f", line: {best_pv_san})" if best_pv_san else ")")

    habits = {
        "hung_piece": "Habit: before releasing a move, scan every opponent capture and undefended piece on the board.",
        "missed_tactic": "Habit: check all forcing checks, captures, and double attacks before settling on a quiet move.",
        "missed_mate": "Habit: when ahead near the enemy king, calculate forcing check sequences to completion first.",
        "allowed_mate": "Habit: verify your king escape squares and opponent check threats before playing any non-defensive move.",
        "opening_trap": "Habit: verify concrete tactics in early opening sidelines before playing automatic developing moves.",
        "endgame_throw": "Habit: slow down in winning endgames, cut off counterplay, and trade into the simplest winning conversion.",
        "king_safety": "Habit: protect your back rank and king pawn shield before launching side attacks.",
    }
    habit = habits.get(theme, habits["missed_tactic"])

    if theme == "missed_mate":
        lead = f"Played {played_san} ({ev_b} -> {ev_a}, -{win_drop:.1f}% win chance), missing a forced checkmate{ref_part}."
    elif theme == "allowed_mate":
        lead = f"Played {played_san} ({ev_b} -> {ev_a}, -{win_drop:.1f}% win chance), walking into a forced mate{ref_part}."
    else:
        lead = f"Played {played_san} ({ev_b} -> {ev_a}, -{win_drop:.1f}% win chance){ref_part}."

    return f"{lead} {best_part}. {habit}"


def _parse_refutation_tokens_from_note(note: str) -> list[str]:
    """Extract raw SAN tokens following 'allowing ' in coachingNote."""
    if not note:
        return []
    m = re.search(r"\ballowing\s+(.+)", note)
    if not m:
        return []
    tail = m.group(1)
    for stopper in (". Best was ", ". Habit:", ". Best "):
        idx = tail.find(stopper)
        if idx >= 0:
            tail = tail[:idx]
            break
    tail = tail.strip().rstrip(".")
    out: list[str] = []
    for tok in tail.split():
        cleaned = tok.strip(",;")
        if not cleaned or re.match(r"^\d+\.+$", cleaned):
            continue
        cleaned = re.sub(r"^\d+\.+", "", cleaned)
        if cleaned:
            out.append(cleaned)
    return out


def _validate_san_sequence(
    start_board: chess.Board,
    tokens: list[str],
    max_plies: int = 8,
) -> tuple[list[str], list[chess.Move]]:
    """Validate and canonicalize SAN/UCI move tokens on a copy of start_board."""
    sim = start_board.copy(stack=False)
    san_list: list[str] = []
    mv_list: list[chess.Move] = []
    for raw_tok in tokens[:max_plies]:
        tok = str(raw_tok or "").strip().rstrip("!?")
        if not tok:
            break
        mv: chess.Move | None = None
        try:
            mv = sim.parse_san(tok)
        except Exception:
            try:
                cand = chess.Move.from_uci(tok)
                if cand in sim.legal_moves:
                    mv = cand
            except Exception:
                mv = None
        if mv is None or mv not in sim.legal_moves:
            break
        san_list.append(sim.san(mv))
        mv_list.append(mv)
        sim.push(mv)
    return san_list, mv_list


def _material_cp(board: chess.Board, color: chess.Color) -> int:
    total = 0
    for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        total += len(board.pieces(pt, color)) * PIECE_CP[pt]
    return total


def _piece_name_at(board: chess.Board, sq: int) -> str:
    p = board.piece_at(sq)
    if p is None:
        return "piece"
    return PIECE_NAMES.get(p.piece_type, "piece")


def _extract_eval_swing(drill: dict[str, Any]) -> tuple[str, str, int | None, int | None]:
    """Resolve formatted before/after eval labels and mate counts from drill fields + coachingNote."""
    top_lines = drill.get("topLines") or []
    mate_before: int | None = None
    if top_lines and isinstance(top_lines[0], dict) and top_lines[0].get("mate") is not None:
        mate_before = int(top_lines[0]["mate"])
    mate_after: int | None = None

    ev_b = int(drill.get("evalBeforeCp") or 0)
    ev_a = int(drill.get("evalAfterCp") or 0)
    ev_b_str = format_cp(ev_b, mate_before)
    ev_a_str = format_cp(ev_a, mate_after)

    note = str(drill.get("coachingNote") or "")
    m = re.search(r"\(([+-]?(?:M\d+|\d+\.\d+))\s*->\s*([+-]?(?:M\d+|\d+\.\d+))", note)
    if m:
        ev_b_str, ev_a_str = m.group(1), m.group(2)
        mb = re.match(r"^([+-])M(\d+)$", ev_b_str)
        if mb:
            mate_before = int(mb.group(2)) * (1 if mb.group(1) == "+" else -1)
        ma = re.match(r"^([+-])M(\d+)$", ev_a_str)
        if ma:
            mate_after = int(ma.group(2)) * (1 if ma.group(1) == "+" else -1)
    return ev_b_str, ev_a_str, mate_before, mate_after


def _detect_fork_targets(
    board_after_ref: chess.Board,
    ref_mv: chess.Move,
    target_color: chess.Color,
) -> list[str]:
    """Return high-value or undefended target pieces attacked from ref_mv.to_square."""
    mover = board_after_ref.piece_at(ref_mv.to_square)
    if mover is None:
        return []
    mover_val = PIECE_CP.get(mover.piece_type, 100)
    opp_color = not target_color
    targets: list[tuple[int, str]] = []
    for sq in board_after_ref.attacks(ref_mv.to_square):
        p = board_after_ref.piece_at(sq)
        if p is None or p.color != target_color:
            continue
        sq_name = chess.square_name(sq)
        if p.piece_type == chess.KING:
            targets.append((20000, f"king on {sq_name}"))
            continue
        p_val = PIECE_CP.get(p.piece_type, 100)
        defended = bool(board_after_ref.attackers(target_color, sq))
        if p_val > mover_val or (not defended and p_val >= 300) or (
            p_val >= 300 and len(board_after_ref.attackers(opp_color, sq)) > len(board_after_ref.attackers(target_color, sq))
        ):
            targets.append((p_val, f"{PIECE_NAMES[p.piece_type]} on {sq_name}"))
    targets.sort(key=lambda x: x[0], reverse=True)
    return [label for _, label in targets]


def _probe_fallback_refutation(board_after: chess.Board) -> tuple[list[str], list[chess.Move]]:
    """Fast deterministic 1-ply fallback refutation if no Stockfish PV is available."""
    if board_after.is_game_over():
        return [], []
    best_cap: tuple[int, chess.Move | None] = (0, None)
    best_fork: tuple[int, chess.Move | None] = (0, None)
    target_color = not board_after.turn
    for mv in board_after.legal_moves:
        sim = board_after.copy(stack=False)
        sim.push(mv)
        if sim.is_checkmate():
            return [board_after.san(mv)], [mv]
        if board_after.is_capture(mv):
            gain = static_exchange_gain(board_after, mv)
            if gain > best_cap[0]:
                best_cap = (gain, mv)
        if sim.is_check():
            ft = _detect_fork_targets(sim, mv, target_color)
            if len(ft) >= 2 and len(ft) > best_fork[0]:
                best_fork = (len(ft), mv)
    if best_cap[1] is not None and best_cap[0] >= 100:
        return [board_after.san(best_cap[1])], [best_cap[1]]
    if best_fork[1] is not None:
        return [board_after.san(best_fork[1])], [best_fork[1]]
    return [], []


def _format_clock_short(clock_sec: float) -> str:
    sec_int = max(0, int(round(clock_sec)))
    mins, secs = divmod(sec_int, 60)
    return f"{mins}m {secs:02d}s"


def _compute_jump_leaks(drill: dict[str, Any]) -> list[str]:
    """Map a drill to Stage-1/career Elo-leak buckets (guaranteed non-empty)."""
    leaks: list[str] = []
    ev_before = int(drill.get("evalBeforeCp") or 0)
    win_drop = float(drill.get("winPctDrop") or 0.0)
    theme = str(drill.get("theme") or "").lower()
    phase = str(drill.get("phase") or "").lower()
    clock_sec = drill.get("clockSec")

    if ev_before >= 200 and win_drop >= 25.0:
        leaks.append("winning_throws")
    if theme in ("missed_tactic", "hung_piece", "missed_mate", "allowed_mate"):
        leaks.append("tactical_blindspots")
    if clock_sec is not None and float(clock_sec) < 30.0:
        leaks.append("time_trouble")
    if phase == "endgame" or theme == "endgame_throw":
        leaks.append("endgame_leaks")
    if phase == "opening" or theme == "opening_trap":
        leaks.append("opening_leaks")
    if not leaks:
        leaks.append("tactical_blindspots")
    return leaks


def enrich_drill_diagnostics(
    drill: dict[str, Any],
    elo_leaks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Attach board-verified post-move coaching diagnostics and jumpLeaks to a drill dict."""
    fen = str(drill.get("fen") or "")
    played_uci = str(drill.get("playedUci") or "")
    best_uci = str(drill.get("bestUci") or "")
    played_san = str(drill.get("playedSan") or played_uci)
    best_san = str(drill.get("bestSan") or best_uci)
    theme = str(drill.get("theme") or "missed_tactic").lower()
    phase = str(drill.get("phase") or "").lower()
    ev_before = int(drill.get("evalBeforeCp") or 0)
    ev_after = int(drill.get("evalAfterCp") or 0)
    win_drop = float(drill.get("winPctDrop") or 0.0)
    clock_raw = drill.get("clockSec")
    clock_sec = float(clock_raw) if clock_raw is not None else None

    ev_b_str, ev_a_str, mate_before, mate_after = _extract_eval_swing(drill)
    swing_txt = f"{ev_b_str} -> {ev_a_str}, -{win_drop:.1f}% win chance"

    board = chess.Board(fen)
    user_color = board.turn
    opp_color = not user_color
    opp_side = "Black" if user_color == chess.WHITE else "White"

    played_mv: chess.Move | None = None
    try:
        cand_pm = chess.Move.from_uci(played_uci)
        if cand_pm in board.legal_moves:
            played_mv = cand_pm
            played_san = board.san(played_mv)
    except Exception:
        played_mv = None

    best_mv: chess.Move | None = None
    try:
        cand_bm = chess.Move.from_uci(best_uci)
        if cand_bm in board.legal_moves:
            best_mv = cand_bm
            best_san = board.san(best_mv)
    except Exception:
        best_mv = None

    board_after = board.copy(stack=False)
    moved_piece_name = "piece"
    played_gives_check = False
    played_is_capture = False
    if played_mv is not None:
        moved_piece_name = _piece_name_at(board, played_mv.from_square)
        played_gives_check = board.gives_check(played_mv)
        played_is_capture = board.is_capture(played_mv)
        board_after.push(played_mv)

    # 1. Validate/canonicalize opponent refutation PV after playedUci
    raw_ref = drill.get("refutationPvSan")
    if isinstance(raw_ref, list) and raw_ref:
        ref_tokens = [str(x) for x in raw_ref]
    elif isinstance(raw_ref, str) and raw_ref.strip():
        ref_tokens = [t for t in raw_ref.split() if not re.match(r"^\d+\.+$", t)]
    else:
        ref_tokens = _parse_refutation_tokens_from_note(str(drill.get("coachingNote") or ""))

    ref_san, ref_moves = _validate_san_sequence(board_after, ref_tokens, max_plies=6)
    if not ref_moves:
        ref_san, ref_moves = _probe_fallback_refutation(board_after)
    ref_first_uci = ref_moves[0].uci() if ref_moves else ""

    # 2. Validate best line PV
    top_lines = drill.get("topLines") or []
    raw_best_pv: list[str] = []
    if top_lines and isinstance(top_lines[0], dict):
        pv0 = top_lines[0].get("pvSan")
        if isinstance(pv0, list) and pv0:
            raw_best_pv = [str(x) for x in pv0]
    if not raw_best_pv and best_san:
        raw_best_pv = [best_san]
    best_pv_san, best_pv_moves = _validate_san_sequence(board, raw_best_pv, max_plies=8)

    # 3. Board-verified whyBlunderFails
    ref_mv0 = ref_moves[0] if ref_moves else None
    ref_san0 = ref_san[0] if ref_san else ""
    ref_ends_mate = bool(ref_san and ref_san[-1].endswith("#"))
    ref_captures_moved = bool(
        played_mv is not None
        and ref_mv0 is not None
        and board_after.is_capture(ref_mv0)
        and ref_mv0.to_square == played_mv.to_square
    )
    ref_captures_other = bool(
        ref_mv0 is not None
        and board_after.is_capture(ref_mv0)
        and (played_mv is None or ref_mv0.to_square != played_mv.to_square)
    )
    left_piece_undefended = False
    opened_line_to_piece = False

    # Simulate material delta across refutation PV
    mat_before_ref = _material_cp(board_after, user_color) - _material_cp(board_after, opp_color)
    sim_ref = board_after.copy(stack=False)
    for rmv in ref_moves:
        sim_ref.push(rmv)
    mat_after_ref = _material_cp(sim_ref, user_color) - _material_cp(sim_ref, opp_color)
    mat_loss_ref = mat_before_ref - mat_after_ref

    ref_line_short = " ".join(ref_san[:6])
    why_blunder = ""

    if ref_mv0 is not None:
        ref0_gives_check = board_after.gives_check(ref_mv0)
        sim_after_r0 = board_after.copy(stack=False)
        sim_after_r0.push(ref_mv0)
        fork_targets = _detect_fork_targets(sim_after_r0, ref_mv0, user_color)

        if ref_ends_mate or (mate_after is not None and mate_after < 0):
            mate_n = abs(mate_after) if (mate_after is not None and mate_after < 0) else max(1, (len(ref_san) + 1) // 2)
            mate_phrase = "checkmate in 1" if mate_n == 1 else f"a forced mate in {mate_n}"
            victim_piece_m = board_after.piece_at(ref_mv0.to_square) if ref_captures_other else None
            victim_val_m = PIECE_CP.get(victim_piece_m.piece_type, 0) if victim_piece_m else 0
            if ref_captures_moved and played_mv is not None and mate_n > 1:
                msq = chess.square_name(played_mv.to_square)
                chk = " with check" if ref0_gives_check else ""
                why_blunder = (
                    f"{played_san} puts your {moved_piece_name} on {msq} where {opp_side} simply takes {ref_san0}{chk}, "
                    f"handing over {mate_phrase} ({ref_line_short}) ({swing_txt})."
                )
            elif ref_captures_other and victim_val_m >= 300 and mate_n > 1:
                vsq = chess.square_name(ref_mv0.to_square)
                vname = _piece_name_at(board_after, ref_mv0.to_square)
                why_blunder = (
                    f"{played_san} drops your {vname} on {vsq} to {ref_san0} and walks into {mate_phrase} "
                    f"({ref_line_short}) ({swing_txt})."
                )
            elif mate_before is not None and mate_before > 0:
                why_blunder = (
                    f"{played_san} misses your own forced mate and walks into {mate_phrase} "
                    f"({ref_line_short}) ({swing_txt})."
                )
            else:
                why_blunder = (
                    f"{played_san} leaves your king exposed to {mate_phrase} "
                    f"({ref_line_short}) ({swing_txt})."
                )
        elif ref_captures_moved and played_mv is not None:
            msq = chess.square_name(played_mv.to_square)
            see_g = static_exchange_gain(board_after, ref_mv0)
            defended = bool(board_after.attackers(user_color, played_mv.to_square))
            chk = " with check" if ref0_gives_check else ""
            if not defended:
                why_blunder = (
                    f"{played_san} puts your {moved_piece_name} on an undefended square ({msq}), "
                    f"letting {opp_side} take it for free via {ref_san0}{chk} ({swing_txt})."
                )
            elif see_g >= 100:
                why_blunder = (
                    f"{played_san} puts your {moved_piece_name} on {msq} into a losing capture - "
                    f"{opp_side} plays {ref_san0}{chk} winning material ({swing_txt})."
                )
            else:
                why_blunder = (
                    f"{played_san} invites {ref_san0}{chk} on {msq}, unraveling your position "
                    f"({ref_line_short}) ({swing_txt})."
                )
        elif ref_captures_other:
            vsq = chess.square_name(ref_mv0.to_square)
            vpiece = board_after.piece_at(ref_mv0.to_square)
            vval = PIECE_CP.get(vpiece.piece_type, 100) if vpiece else 100
            vname = "pawn" if board_after.is_en_passant(ref_mv0) else _piece_name_at(board_after, ref_mv0.to_square)
            was_defended_by_from = bool(
                played_mv is not None and ref_mv0.to_square in board.attacks(played_mv.from_square)
            )
            was_already_attacked = board.is_attacked_by(opp_color, ref_mv0.to_square)
            chk = " with check" if ref0_gives_check else ""
            if was_defended_by_from:
                if vval >= 300:
                    left_piece_undefended = True
                why_blunder = (
                    f"{played_san} moves your {moved_piece_name} away from guarding your {vname} on {vsq}, "
                    f"letting {opp_side} capture {ref_san0}{chk} ({swing_txt})."
                )
            elif was_already_attacked:
                why_blunder = (
                    f"{played_san} ignores the attack on your {vname} on {vsq}, "
                    f"allowing {opp_side} to play {ref_san0}{chk} ({swing_txt})."
                )
            else:
                if vval >= 300:
                    opened_line_to_piece = True
                why_blunder = (
                    f"{played_san} opens the line against your {vname} on {vsq}, "
                    f"letting {opp_side} strike via {ref_san0}{chk} ({swing_txt})."
                )
        elif len(fork_targets) >= 2:
            t_txt = " and ".join(fork_targets[:2])
            why_blunder = (
                f"{played_san} allows {ref_san0}, forking your {t_txt} "
                f"({ref_line_short}) ({swing_txt})."
            )
        elif ref0_gives_check and mat_loss_ref >= 150:
            why_blunder = (
                f"{played_san} allows the forcing check {ref_san0} ({ref_line_short}), "
                f"costing material ({swing_txt})."
            )
        elif ref0_gives_check:
            why_blunder = (
                f"{played_san} lets {opp_side} seize the initiative with the check {ref_san0} "
                f"({ref_line_short}) ({swing_txt})."
            )
        elif mat_loss_ref >= 200:
            why_blunder = (
                f"{played_san} allows {ref_san0} ({ref_line_short}), losing material along the line "
                f"({swing_txt})."
            )
        elif mate_before is not None and mate_before > 0:
            why_blunder = (
                f"{played_san} misses a forced mate in {mate_before} and lets {opp_side} escape with "
                f"{ref_san0} ({ref_line_short}) ({swing_txt})."
            )
        elif ev_before >= 200:
            why_blunder = (
                f"{played_san} lets your winning edge slip as {opp_side} counters with {ref_san0} "
                f"({ref_line_short}) ({swing_txt})."
            )
        else:
            why_blunder = (
                f"{played_san} hands {opp_side} a strong reply in {ref_san0} "
                f"({ref_line_short}) ({swing_txt})."
            )
    else:
        why_blunder = f"{played_san} gives away the position ({swing_txt})."

    # 4. Personalized whyYouMissed (spoiler-free: does not name bestSan)
    wt_cost: int | None = None
    wt_rank: int | None = None
    if isinstance(elo_leaks, list):
        for idx_l, lk in enumerate(elo_leaks, start=1):
            if isinstance(lk, dict) and lk.get("key") == "winning_throws":
                wt_cost = int(lk.get("estimatedEloCost") or 0)
                wt_rank = idx_l
                break

    clock_sentence = ""
    if clock_sec is not None:
        if clock_sec < 5.0:
            clock_sentence = f"Only {clock_sec:.1f}s left - panic time-scramble move without a blunder check."
        elif clock_sec < 15.0:
            clock_sentence = f"Severe time pressure ({clock_sec:.1f}s left) rushed your calculation."
        elif clock_sec < 30.0:
            clock_sentence = f"Low clock ({int(round(clock_sec))}s left) cut your blunder scan short."
        elif clock_sec >= 60.0:
            clock_sentence = (
                f"You had plenty of time ({_format_clock_short(clock_sec)} left) - "
                "this was a scan/complacency miss, not clock panic."
            )
        else:
            clock_sentence = f"With {int(round(clock_sec))}s on the clock, you still had time for a 3-second safety check."

    if ev_before >= 300:
        if wt_cost and wt_rank == 1:
            pos_sentence = (
                f"You were already winning and relaxed instead of finishing with forcing moves - "
                f"your #1 Elo leak (-{wt_cost} Elo)."
            )
        elif wt_cost:
            pos_sentence = (
                f"You were already winning and relaxed instead of finishing with forcing moves - "
                f"a top Elo leak (-{wt_cost} Elo)."
            )
        else:
            pos_sentence = "You were already winning and relaxed instead of finishing with forcing moves."
    elif ev_before >= 100:
        pos_sentence = "You had the edge and stopped scanning opponent threats."
    elif ev_before <= -150:
        pos_sentence = "Under defensive pressure, you missed the sharpest counter-resource."
    else:
        pos_sentence = "In a sharp balanced fight, you skipped the concrete tactical check."

    best_is_forcing = bool(
        best_mv is not None
        and (board.gives_check(best_mv) or board.is_capture(best_mv) or (mate_before is not None and mate_before > 0))
    )
    played_is_quiet = (not played_gives_check) and (not played_is_capture)
    contrast_clause = ""
    if played_gives_check and ref_captures_moved:
        contrast_clause = "Playing an impulsive check onto a guarded square skipped the basic landing-safety check."
    elif played_is_quiet and best_is_forcing:
        if mate_before is not None and mate_before > 0:
            contrast_clause = "You played a quiet move while a forced checkmate sequence was on the board."
        else:
            contrast_clause = "You played a quiet move instead of calculating your forcing checks and captures first."
    elif mate_after is not None and mate_after < 0:
        contrast_clause = "You left your king open to a forcing check sequence."
    elif left_piece_undefended:
        contrast_clause = "Moving a defender away left another piece hanging."
    elif opened_line_to_piece:
        contrast_clause = "Moving that piece uncovered a direct attack on one of your own pieces."

    if clock_sentence and contrast_clause:
        why_missed = f"{clock_sentence} {pos_sentence} {contrast_clause}"
    elif clock_sentence:
        why_missed = f"{clock_sentence} {pos_sentence}"
    elif contrast_clause:
        why_missed = f"{pos_sentence} {contrast_clause}"
    else:
        why_missed = pos_sentence

    # 5. Board-verified whyBestWins (simulating topLines[0].pvSan)
    best_ends_mate = bool(best_pv_san and best_pv_san[-1].endswith("#"))
    best_line_short = " ".join(best_pv_san[:8] if best_ends_mate else best_pv_san[:6])
    why_best = ""

    if best_mv is not None:
        best_gives_check = board.gives_check(best_mv)
        best_is_cap = board.is_capture(best_mv)
        best_piece_name = _piece_name_at(board, best_mv.from_square)
        best_from_sq = chess.square_name(best_mv.from_square)
        best_to_sq = chess.square_name(best_mv.to_square)
        best_saves_attacked = board.is_attacked_by(opp_color, best_mv.from_square)

        mat_before_best = _material_cp(board, user_color) - _material_cp(board, opp_color)
        sim_best = board.copy(stack=False)
        for bmv in best_pv_moves:
            sim_best.push(bmv)
        mat_after_best = _material_cp(sim_best, user_color) - _material_cp(sim_best, opp_color)
        mat_gain_best = mat_after_best - mat_before_best

        if (mate_before is not None and mate_before > 0) or best_ends_mate:
            mate_n = mate_before if (mate_before is not None and mate_before > 0) else max(1, (len(best_pv_san) + 1) // 2)
            why_best = (
                f"{best_san} forces checkmate in {mate_n} ({best_line_short}), "
                f"leaving {opp_side} with no defense."
            )
        elif best_is_cap:
            vname = "pawn" if board.is_en_passant(best_mv) else _piece_name_at(board, best_mv.to_square)
            see_b = static_exchange_gain(board, best_mv)
            chk = " with check" if best_gives_check else ""
            if see_b >= 100 or mat_gain_best >= 100:
                why_best = (
                    f"{best_san} captures the {vname} on {best_to_sq}{chk} cleanly, "
                    f"keeping {ev_b_str} ({best_line_short})."
                )
            else:
                why_best = (
                    f"{best_san} removes the key {vname} on {best_to_sq}{chk} and keeps {ev_b_str} "
                    f"({best_line_short})."
                )
        elif theme == "allowed_mate" or (mate_after is not None and mate_after < 0):
            if best_gives_check:
                why_best = (
                    f"{best_san} seizes the tempo with check, shutting down {opp_side}'s mating attack "
                    f"and holding {ev_b_str} ({best_line_short})."
                )
            else:
                why_best = (
                    f"{best_san} neutralizes {opp_side}'s mating threat while safeguarding your king "
                    f"and keeping {ev_b_str} ({best_line_short})."
                )
        elif best_saves_attacked and PIECE_CP.get(board.piece_at(best_mv.from_square).piece_type, 0) >= 300:
            chk = " with check" if best_gives_check else ""
            why_best = (
                f"{best_san} rescues your attacked {best_piece_name} from {best_from_sq} to {best_to_sq}{chk}, "
                f"keeping {ev_b_str} ({best_line_short})."
            )
        elif best_gives_check:
            if mat_gain_best >= 150:
                why_best = (
                    f"{best_san} launches a forcing check sequence that wins material "
                    f"({best_line_short}, {ev_b_str})."
                )
            else:
                why_best = (
                    f"{best_san} keeps the initiative with a forcing check, restricting {opp_side}'s king "
                    f"at {ev_b_str} ({best_line_short})."
                )
        elif mat_gain_best >= 150:
            why_best = (
                f"{best_san} sets up an unstoppable tactical gain ({best_line_short}), "
                f"reaching {ev_b_str}."
            )
        elif phase == "endgame" or theme == "endgame_throw":
            why_best = (
                f"{best_san} locks down {opp_side}'s endgame counterplay and converts cleanly "
                f"at {ev_b_str} ({best_line_short})."
            )
        else:
            why_best = (
                f"{best_san} defends key squares and keeps control of the position at {ev_b_str} "
                f"({best_line_short})."
            )
    else:
        why_best = f"{best_san} is Stockfish 19's top continuation ({ev_b_str})."

    # 6. Tailored 1-line habitCue
    if played_gives_check and ref_captures_moved:
        habit_cue = "Before playing a check, verify the landing square is safe and scan all forcing checks first."
    elif clock_sec is not None and clock_sec < 10.0:
        habit_cue = "Even in time trouble, check if your target square is defended before releasing the piece."
    elif theme == "missed_mate" or (mate_before is not None and mate_before > 0):
        habit_cue = "When attacking the enemy king, calculate forcing checks to mate before settling on a quick move."
    elif theme == "allowed_mate" or (mate_after is not None and mate_after < 0):
        habit_cue = "Before any move, scan opponent checks and your king's escape squares first."
    elif left_piece_undefended:
        habit_cue = "Before moving a piece, check which ally it was defending so you never leave a piece hanging."
    elif theme == "hung_piece":
        habit_cue = "Run a 3-second capture scan on your target square and every loose piece before releasing a move."
    elif ev_before >= 300:
        habit_cue = "When winning (+3 or more), slow down and convert with forcing moves or clean trades - never relax."
    elif theme == "endgame_throw" or phase == "endgame":
        habit_cue = "In the endgame, stop opponent counterplay first and verify checks and pawn races one ply deeper."
    elif theme == "opening_trap" or phase == "opening":
        habit_cue = "In sharp opening sidelines, check concrete captures and checks before playing automatic developing moves."
    elif theme == "king_safety":
        habit_cue = "Verify back-rank safety and king-ring checks before launching a side attack."
    else:
        habit_cue = "Check all forcing checks, captures, and threats for both sides before choosing a quiet move."

    jump_leaks = _compute_jump_leaks(drill)

    drill["refutationPvSan"] = ref_san
    drill["refutationFirstUci"] = ref_first_uci
    drill["whyBlunderFails"] = why_blunder
    drill["whyYouMissed"] = why_missed
    drill["whyBestWins"] = why_best
    drill["habitCue"] = habit_cue
    drill["jumpLeaks"] = jump_leaks
    return drill


def enrich_analysis_file(analysis_path: Path) -> int:
    """Load an existing analysis JSON, enrich all drills deterministically, and write back atomically."""
    if not analysis_path.is_file():
        raise FileNotFoundError(f"Analysis JSON not found: {analysis_path}")
    t0 = time.monotonic()
    payload = json.loads(analysis_path.read_text(encoding="utf-8"))
    drills = payload.get("drills") or []
    elo_leaks = ((payload.get("slices") or {}).get("all") or {}).get("eloLeaks")
    for drill in drills:
        if isinstance(drill, dict):
            enrich_drill_diagnostics(drill, elo_leaks=elo_leaks)
    atomic_write_json(analysis_path, payload, compact=False)
    elapsed = time.monotonic() - t0
    log(f"[Enrich] Enriched {len(drills)} drills in {analysis_path} in {elapsed:.3f}s.")
    return 0


def _analyze_drill_core(
    cand: dict[str, Any],
    engine: chess.engine.SimpleEngine,
    depth: int,
    multipv: int,
) -> dict[str, Any] | None:
    board = chess.Board(cand["fen"])
    user_color = board.turn
    played_mv = chess.Move.from_uci(cand["playedUci"])
    if played_mv not in board.legal_moves:
        return None
    played_san = board.san(played_mv)

    game_token = object()
    infos = engine.analyse(
        board,
        chess.engine.Limit(depth=depth),
        multipv=multipv,
        game=game_token,
    )
    if isinstance(infos, dict):
        infos = [infos]
    if not infos:
        return None

    top_lines: list[dict[str, Any]] = []
    best_pv_str = ""
    for info in infos:
        pv = info.get("pv") or []
        if not pv:
            continue
        mv0 = pv[0]
        if mv0 not in board.legal_moves:
            continue
        cp_val, mate_val = pov_score_to_cp_and_mate(info["score"], user_color)
        if not top_lines:
            best_pv_str = format_pv_san(board, pv, max_plies=8)
        top_lines.append({
            "uci": mv0.uci(),
            "san": board.san(mv0),
            "cp": cp_val,
            "mate": mate_val,
            "pvSan": pv_to_san_list(board, pv, max_plies=8),
        })

    if not top_lines:
        return None

    best_line = top_lines[0]
    best_uci = best_line["uci"]
    best_san = best_line["san"]
    eval_before_cp = best_line["cp"]
    mate_before = best_line["mate"]

    # Evaluate position after played move to get exact refutation PV and evalAfter
    board_after = board.copy(stack=False)
    board_after.push(played_mv)
    term = terminal_eval(board_after, user_color)
    refutation_pv_san = ""
    refutation_pv_list: list[str] = []
    if term is not None:
        eval_after_cp, mate_after = term
    else:
        after_depth = max(10, depth - 2)
        info_after = engine.analyse(
            board_after,
            chess.engine.Limit(depth=after_depth),
            game=game_token,
        )
        eval_after_cp, mate_after = pov_score_to_cp_and_mate(info_after["score"], user_color)
        ref_pv = info_after.get("pv") or []
        if ref_pv:
            refutation_pv_san = format_pv_san(board_after, ref_pv, max_plies=6)
            refutation_pv_list = pv_to_san_list(board_after, ref_pv, max_plies=6)

    cp_loss = max(0, clamp_cp(eval_before_cp) - clamp_cp(eval_after_cp))
    win_drop = round(max(0.0, win_pct(eval_before_cp) - win_pct(eval_after_cp)), 2)

    # Filter out depth-16 false positives (where played move turns out to be best or tiny drop)
    missed_mate = mate_before is not None and mate_before > 0 and (mate_after is None or mate_after < 0)
    allowed_mate = mate_after is not None and mate_after < 0 and (mate_before is None or mate_before > 0)
    if best_uci == played_mv.uci():
        return None
    if win_drop < 8.0 and not missed_mate and not allowed_mate:
        return None

    # Re-confirm theme with deep mate/eval data
    in_eg = classify_endgame(board) is not None
    theme = classify_blunder_motif(
        board_before=board,
        board_after=board_after,
        user_color=user_color,
        played_move=played_mv,
        ply=cand["ply"],
        eval_before=eval_before_cp,
        mate_before=mate_before,
        mate_after=mate_after,
        in_endgame=in_eg,
    )

    if win_drop >= 40.0 or theme in ("missed_mate", "allowed_mate"):
        severity = "critical"
    elif win_drop >= 28.0:
        severity = "high"
    else:
        severity = "medium"

    note = build_coaching_note(
        theme=theme,
        played_san=played_san,
        best_san=best_san,
        eval_before_cp=eval_before_cp,
        eval_after_cp=eval_after_cp,
        mate_before=mate_before,
        mate_after=mate_after,
        win_drop=win_drop,
        best_pv_san=best_pv_str,
        refutation_pv_san=refutation_pv_san,
    )

    drill_obj = {
        "id": "",  # assigned sequentially after selection
        "gameId": cand["gameId"],
        "url": f"https://lichess.org/{cand['gameId']}#{cand['ply'] + 1}",
        "date": cand["date"],
        "perf": cand["perf"],
        "color": cand["color"],
        "myRating": cand["myRating"],
        "oppName": cand["oppName"],
        "oppRating": cand["oppRating"],
        "opening": cand["opening"],
        "eco": cand["eco"],
        "ply": cand["ply"],
        "moveNumber": cand["moveNumber"],
        "phase": cand["phase"],
        "fen": cand["fen"],
        "prevUci": cand["prevUci"],
        "playedUci": played_mv.uci(),
        "playedSan": played_san,
        "bestUci": best_uci,
        "bestSan": best_san,
        "evalBeforeCp": eval_before_cp,
        "evalAfterCp": eval_after_cp,
        "cpLoss": cp_loss,
        "winPctDrop": win_drop,
        "clockSec": cand["clockSec"],
        "theme": theme,
        "themeLabel": MOTIF_LABELS.get(theme, theme),
        "severity": severity,
        "coachingNote": note,
        "refutationPvSan": refutation_pv_list,
        "topLines": top_lines,
        "_priority": cand.get("_priority", win_drop),
    }
    return enrich_drill_diagnostics(drill_obj)


def _pass2_worker_task(cand: dict[str, Any]) -> dict[str, Any] | None:
    global _WORKER_ENGINE
    for attempt in range(2):
        engine = _ensure_worker_engine()
        try:
            return _analyze_drill_core(cand, engine, _WORKER_PASS2_DEPTH, _WORKER_PASS2_MULTIPV)
        except (chess.engine.EngineTerminatedError, chess.engine.EngineError, BrokenPipeError):
            _close_worker_engine()
            if attempt == 1:
                raise
    return None


# ---------------------------------------------------------------------------
# Game Loading & Normalization
# ---------------------------------------------------------------------------

def load_json_optional(path: Path) -> Any:
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def normalize_game_record(raw: dict[str, Any], user_lower: str) -> dict[str, Any] | None:
    variant = raw.get("variant") or "standard"
    if variant != "standard":
        return None
    status = raw.get("status") or "unknown"
    if status in ("aborted", "noStart"):
        return None
    moves_str = (raw.get("moves") or "").strip()
    if not moves_str:
        return None

    players = raw.get("players") or {}
    w_info = players.get("white") or {}
    b_info = players.get("black") or {}
    w_user = w_info.get("user") or {}
    b_user = b_info.get("user") or {}
    w_id = str(w_user.get("id") or w_user.get("name") or "").lower()
    b_id = str(b_user.get("id") or b_user.get("name") or "").lower()

    if w_id == user_lower:
        color = "white"
        me_info, opp_info = w_info, b_info
        opp_user = b_user
    elif b_id == user_lower:
        color = "black"
        me_info, opp_info = b_info, w_info
        opp_user = w_user
    else:
        return None

    winner = raw.get("winner")
    if winner == color:
        res = "W"
    elif winner is None:
        res = "D"
    else:
        res = "L"

    opp_name = str(opp_user.get("name") or opp_user.get("id") or "")
    opp_id = str(opp_user.get("id") or opp_name).lower()
    if not opp_name:
        ai_level = opp_info.get("aiLevel")
        if ai_level is not None:
            opp_name = f"Stockfish L{ai_level}"
            opp_id = f"stockfish_l{ai_level}"
        else:
            opp_name = "Anonymous"
            opp_id = "anonymous"

    opening = raw.get("opening") or {}
    eco = str(opening.get("eco") or "")
    opening_name = str(opening.get("name") or "Unknown")
    created_at = int(raw.get("createdAt") or 0)
    clock_meta = raw.get("clock") or {}
    clock_initial = clock_meta.get("initial")
    clock_increment = clock_meta.get("increment")

    perf = str(raw.get("perf") or raw.get("speed") or "other").lower()
    rating_diff = me_info.get("ratingDiff")
    my_rating = me_info.get("rating")
    opp_rating = opp_info.get("rating")

    first4 = moves_str.split()[:4]

    return {
        "id": str(raw.get("id") or ""),
        "ts": created_at,
        "perf": perf,
        "speed": str(raw.get("speed") or perf).lower(),
        "rated": bool(raw.get("rated", False)),
        "color": color,
        "res": res,
        "term": status,
        "myR": int(my_rating) if my_rating is not None else None,
        "oppR": int(opp_rating) if opp_rating is not None else None,
        "ratingDiff": int(rating_diff) if rating_diff is not None else 0,
        "opp": opp_name,
        "oppId": opp_id,
        "eco": eco,
        "opening": opening_name,
        "moves": moves_str,
        "first4": first4,
        "initialFen": raw.get("initialFen"),
        "clocks": raw.get("clocks"),
        "clockInitial": float(clock_initial) if clock_initial is not None else None,
        "clockIncrement": float(clock_increment) if clock_increment is not None else 0.0,
        "analysis": raw.get("analysis"),
    }


def load_games(games_path: Path, username: str, max_games: int) -> list[dict[str, Any]]:
    user_lower = username.lower()
    games: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with games_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                continue
            rec = normalize_game_record(raw, user_lower)
            if rec is None or not rec["id"] or rec["id"] in seen_ids:
                continue
            seen_ids.add(rec["id"])
            games.append(rec)
            if max_games > 0 and len(games) >= max_games:
                break
    return games


# ---------------------------------------------------------------------------
# Pass 1 Cache & Execution
# ---------------------------------------------------------------------------

def load_pass1_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not cache_path.is_file():
        return cache
    with cache_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            gid = rec.get("game_id")
            if gid:
                cache[gid] = rec
    return cache


def flush_cache_lines(cache_path: Path, buffer: list[dict[str, Any]]) -> None:
    if not buffer:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as f:
        for rec in buffer:
            f.write(json.dumps(rec, separators=(",", ":"), ensure_ascii=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
    buffer.clear()


def run_pass1(
    games: list[dict[str, Any]],
    sf_path: Path,
    workers: int,
    pass1_nodes: int,
    cache_path: Path,
    resume: bool,
) -> tuple[dict[str, dict[str, Any]], int]:
    cache: dict[str, dict[str, Any]] = {}
    if resume:
        cache = load_pass1_cache(cache_path)
        if cache:
            log(f"[Pass 1] Loaded {len(cache)} cached games from {cache_path}")
    elif cache_path.is_file():
        cache_path.unlink()

    pending_tasks: list[dict[str, Any]] = []
    for g in games:
        if g["id"] not in cache:
            pending_tasks.append({
                "id": g["id"],
                "color": g["color"],
                "moves": g["moves"],
                "initialFen": g["initialFen"],
                "clocks": g["clocks"],
                "clockInitial": g["clockInitial"],
                "analysis": g["analysis"],
            })

    total_games = len(games)
    done_initial = total_games - len(pending_tasks)
    if not pending_tasks:
        total_pos = sum(int(cache[g["id"]].get("positionsEvaluated", 0)) for g in games if g["id"] in cache)
        log(f"[Pass 1] All {total_games} games already in cache ({total_pos} positions).")
        return cache, total_pos

    log(
        f"[Pass 1] Analyzing {len(pending_tasks)}/{total_games} games "
        f"(workers={workers}, nodes={pass1_nodes})..."
    )

    t0 = time.monotonic()
    newly_done = 0
    newly_positions = 0
    write_buf: list[dict[str, Any]] = []

    def handle_result(res: dict[str, Any]) -> None:
        nonlocal newly_done, newly_positions
        gid = res["game_id"]
        cache[gid] = res
        write_buf.append(res)
        newly_done += 1
        newly_positions += int(res.get("positionsEvaluated", 0))

        if len(write_buf) >= 25:
            flush_cache_lines(cache_path, write_buf)

        completed_total = done_initial + newly_done
        if newly_done % 100 == 0 or completed_total == total_games:
            elapsed = max(0.001, time.monotonic() - t0)
            pos_rate = newly_positions / elapsed
            games_rate = newly_done / elapsed
            rem_games = len(pending_tasks) - newly_done
            eta_s = rem_games / games_rate if games_rate > 0 else 0.0
            pct = 100.0 * completed_total / max(1, total_games)
            log(
                f"[Pass 1] {completed_total}/{total_games} ({pct:.1f}%) "
                f"{pos_rate:.0f} pos/s ETA {format_duration(eta_s)}"
            )

    if workers <= 1 or len(pending_tasks) <= 2:
        engine = open_stockfish(str(sf_path), hash_mb=64)
        try:
            for task in pending_tasks:
                res = _analyze_single_game_core(task, engine, pass1_nodes)
                handle_result(res)
        finally:
            try:
                engine.quit()
            except Exception:
                pass
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=workers,
            initializer=_init_pass1_worker,
            initargs=(str(sf_path), pass1_nodes),
        ) as pool:
            for res in pool.imap_unordered(_pass1_worker_task, pending_tasks, chunksize=1):
                handle_result(res)

    flush_cache_lines(cache_path, write_buf)
    total_positions = sum(int(cache[g["id"]].get("positionsEvaluated", 0)) for g in games if g["id"] in cache)
    return cache, total_positions


# ---------------------------------------------------------------------------
# Pass 2: Candidate Selection & Deep MultiPV Execution
# ---------------------------------------------------------------------------

def select_drill_candidates(
    merged_games: list[dict[str, Any]],
    max_drills: int,
    anchor_ts: int,
) -> list[dict[str, Any]]:
    """Stratified selection across all 7 motifs & both colors, max 1 drill per game."""
    if max_drills <= 0:
        return []

    target_pool = int(max_drills * 1.25) + 8
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for g in merged_games:
        cands = g.get("candidates") or []
        if not cands:
            continue
        age_days = max(0.0, (anchor_ts - g["ts"]) / (86400.0 * 1000.0))
        recency_mult = 2.0 if age_days <= 730.0 else (1.3 if age_days <= 1460.0 else 1.0)
        date_str = datetime.fromtimestamp(g["ts"] / 1000.0, tz=UTC_TZ).strftime("%Y-%m-%d")

        for c in cands:
            impact = float(c["winPctDrop"]) + min(600.0, float(c["cpLoss"])) / 25.0
            priority = impact * recency_mult
            enriched = {
                **c,
                "date": date_str,
                "perf": g["perf"],
                "color": g["color"],
                "myRating": g["myR"],
                "oppName": g["opp"],
                "oppRating": g["oppR"],
                "opening": g["opening"],
                "eco": g["eco"],
                "_priority": round(priority, 3),
            }
            buckets[(c["theme"], g["color"])].append(enriched)

    for key in buckets:
        buckets[key].sort(key=lambda x: x["_priority"], reverse=True)

    # Round-robin across the 7 motifs, alternating White & Black, enforcing 1 drill per game
    motif_keys = [k for k, _ in MOTIF_META]
    pointers: dict[tuple[str, str], int] = defaultdict(int)
    seen_games: set[str] = set()
    selected: list[dict[str, Any]] = []

    while len(selected) < target_pool:
        picked_any = False
        for motif in motif_keys:
            for color in ("white", "black"):
                if len(selected) >= target_pool:
                    break
                bkey = (motif, color)
                arr = buckets.get(bkey)
                if not arr:
                    continue
                idx = pointers[bkey]
                while idx < len(arr) and arr[idx]["gameId"] in seen_games:
                    idx += 1
                pointers[bkey] = idx
                if idx < len(arr):
                    item = arr[idx]
                    pointers[bkey] = idx + 1
                    seen_games.add(item["gameId"])
                    selected.append(item)
                    picked_any = True
        if not picked_any:
            break

    return selected


def run_pass2(
    candidates: list[dict[str, Any]],
    sf_path: Path,
    workers: int,
    depth: int,
    multipv: int,
    max_drills: int,
) -> list[dict[str, Any]]:
    if not candidates or max_drills <= 0:
        return []

    log(
        f"[Pass 2] Deep-analyzing {len(candidates)} candidate drills "
        f"(depth={depth}, multipv={multipv}, workers={workers})..."
    )
    t0 = time.monotonic()
    verified: list[dict[str, Any]] = []
    done = 0

    if workers <= 1 or len(candidates) <= 2:
        engine = open_stockfish(str(sf_path), hash_mb=64)
        try:
            for cand in candidates:
                res = _analyze_drill_core(cand, engine, depth, multipv)
                done += 1
                if res is not None:
                    verified.append(res)
                if done % 20 == 0 or done == len(candidates):
                    log(f"[Pass 2] {done}/{len(candidates)} verified={len(verified)} ({time.monotonic() - t0:.1f}s)")
        finally:
            try:
                engine.quit()
            except Exception:
                pass
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=workers,
            initializer=_init_pass2_worker,
            initargs=(str(sf_path), depth, multipv),
        ) as pool:
            for res in pool.imap_unordered(_pass2_worker_task, candidates, chunksize=1):
                done += 1
                if res is not None:
                    verified.append(res)
                if done % 20 == 0 or done == len(candidates):
                    log(f"[Pass 2] {done}/{len(candidates)} verified={len(verified)} ({time.monotonic() - t0:.1f}s)")

    # Re-stratify verified drills to exact max_drills while preserving motif/color balance
    by_bucket: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for d in verified:
        by_bucket[(d["theme"], d["color"])].append(d)
    for key in by_bucket:
        by_bucket[key].sort(key=lambda x: x.get("_priority", x["winPctDrop"]), reverse=True)

    final_drills: list[dict[str, Any]] = []
    motif_keys = [k for k, _ in MOTIF_META]
    ptrs: dict[tuple[str, str], int] = defaultdict(int)
    while len(final_drills) < max_drills:
        picked = False
        for motif in motif_keys:
            for color in ("white", "black"):
                if len(final_drills) >= max_drills:
                    break
                bkey = (motif, color)
                arr = by_bucket.get(bkey)
                if not arr:
                    continue
                idx = ptrs[bkey]
                if idx < len(arr):
                    final_drills.append(arr[idx])
                    ptrs[bkey] = idx + 1
                    picked = True
        if not picked:
            break

    # Sort final drills by priority desc, strip internal field, assign clean IDs
    final_drills.sort(key=lambda x: x.get("_priority", x["winPctDrop"]), reverse=True)
    for idx, d in enumerate(final_drills, start=1):
        d.pop("_priority", None)
        d["id"] = f"drill-{idx:03d}"

    log(f"[Pass 2] Finished {len(final_drills)} drills in {time.monotonic() - t0:.1f}s.")
    return final_drills


# ---------------------------------------------------------------------------
# Profile & Rating History Builder
# ---------------------------------------------------------------------------

def build_profile_and_history(
    username: str,
    profile_raw: dict[str, Any] | None,
    history_raw: list[dict[str, Any]] | None,
    games: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, list[list[Any]]]]:
    rating_history: dict[str, list[list[Any]]] = {}
    peaks_by_perf: dict[str, tuple[int, str]] = {}

    if isinstance(history_raw, list):
        for entry in history_raw:
            name = str(entry.get("name") or "")
            pts = entry.get("points") or []
            if not name or not pts:
                continue
            formatted: list[list[Any]] = []
            best_r = -1
            best_date = ""
            for pt in pts:
                if not isinstance(pt, list) or len(pt) < 4:
                    continue
                y, m0, d, rating = int(pt[0]), int(pt[1]), int(pt[2]), int(pt[3])
                # Lichess rating-history months are 0-indexed (0=Jan, 11=Dec)
                month = max(1, min(12, m0 + 1))
                day = max(1, min(31, d))
                date_str = f"{y:04d}-{month:02d}-{day:02d}"
                formatted.append([date_str, rating])
                if rating >= best_r:
                    best_r = rating
                    best_date = date_str
            if formatted:
                formatted.sort(key=lambda x: x[0])
                rating_history[name] = formatted
                perf_key = PERF_HISTORY_MAP.get(name, name.lower())
                if best_r > 0:
                    peaks_by_perf[perf_key] = (best_r, best_date)

    # Fallback: synthesize exact daily rating history and peaks from games.ndjson
    # whenever Lichess /rating-history is empty or omits a perf.
    if games:
        label_by_perf = {
            "blitz": "Blitz",
            "bullet": "Bullet",
            "rapid": "Rapid",
            "classical": "Classical",
        }
        daily_by_perf: dict[str, dict[str, int]] = {}
        game_peaks: dict[str, tuple[int, str]] = {}
        for g in sorted(games, key=lambda x: int(x.get("ts") or 0)):
            pk = str(g.get("perf") or "").lower()
            if pk not in label_by_perf:
                continue
            my_r = g.get("myR")
            ts_ms = int(g.get("ts") or 0)
            if my_r is None or ts_ms <= 0:
                continue
            post_r = int(my_r) + int(g.get("ratingDiff") or 0)
            dt_sast = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc) + timedelta(hours=2)
            day_str = dt_sast.strftime("%Y-%m-%d")
            daily_by_perf.setdefault(pk, {})[day_str] = post_r
            cur_peak = game_peaks.get(pk)
            if cur_peak is None or post_r >= cur_peak[0]:
                game_peaks[pk] = (post_r, day_str)
        for pk, day_map in daily_by_perf.items():
            label = label_by_perf[pk]
            if label not in rating_history and day_map:
                rating_history[label] = [[d, day_map[d]] for d in sorted(day_map.keys())]
            if pk not in peaks_by_perf and pk in game_peaks:
                peaks_by_perf[pk] = game_peaks[pk]

    p_raw = profile_raw if isinstance(profile_raw, dict) else {}
    canon_user = str(p_raw.get("username") or username)
    perfs_out: dict[str, Any] = {}
    for pk, pv in (p_raw.get("perfs") or {}).items():
        if not isinstance(pv, dict):
            continue
        item: dict[str, Any] = {
            "games": int(pv.get("games") or 0),
            "rating": int(pv.get("rating") or 0),
            "rd": int(pv.get("rd") or 0),
            "prog": int(pv.get("prog") or 0),
        }
        if pk in peaks_by_perf:
            item["peak"], item["peakDate"] = peaks_by_perf[pk]
        elif item["rating"] > 0:
            item["peak"] = item["rating"]
            item["peakDate"] = None
        perfs_out[pk] = item

    play_time = p_raw.get("playTime") or {}
    profile_out = {
        "username": canon_user,
        "url": str(p_raw.get("url") or f"https://lichess.org/@/{canon_user}"),
        "createdAt": p_raw.get("createdAt"),
        "seenAt": p_raw.get("seenAt"),
        "playTimeSeconds": int(play_time.get("total") or 0),
        "perfs": perfs_out,
    }
    return profile_out, rating_history


# ---------------------------------------------------------------------------
# Slice Aggregator
# ---------------------------------------------------------------------------

def _build_opening_tree(games: list[dict[str, Any]], color: str) -> list[dict[str, Any]]:
    color_games = [g for g in games if g["color"] == color]
    if not color_games:
        return []
    min_games = 5 if len(color_games) >= 120 else (2 if len(color_games) >= 20 else 1)

    def make_node(move: str) -> dict[str, Any]:
        return {
            "move": move,
            "games": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "evalSum": 0.0,
            "evalCnt": 0,
            "children": {},
        }

    roots: dict[str, dict[str, Any]] = {}
    for g in color_games:
        seq = g.get("first4") or []
        if not seq:
            continue
        cur_map = roots
        ev = g.get("evalM12")
        for mv in seq[:4]:
            node = cur_map.get(mv)
            if node is None:
                node = make_node(mv)
                cur_map[mv] = node
            node["games"] += 1
            if g["res"] == "W":
                node["wins"] += 1
            elif g["res"] == "D":
                node["draws"] += 1
            else:
                node["losses"] += 1
            if ev is not None:
                node["evalSum"] += float(ev)
                node["evalCnt"] += 1
            cur_map = node["children"]

    def finalize(node_map: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for nd in sorted(node_map.values(), key=lambda x: x["games"], reverse=True):
            if nd["games"] < min_games:
                continue
            avg_ev = round(nd["evalSum"] / nd["evalCnt"], 1) if nd["evalCnt"] > 0 else None
            out.append({
                "move": nd["move"],
                "games": nd["games"],
                "wins": nd["wins"],
                "draws": nd["draws"],
                "losses": nd["losses"],
                "avgEvalM12": avg_ev,
                "children": finalize(nd["children"]),
            })
        return out

    return finalize(roots)


def _build_openings_table(games: list[dict[str, Any]], color: str) -> list[dict[str, Any]]:
    color_games = [g for g in games if g["color"] == color]
    if not color_games:
        return []
    min_games = 3 if len(color_games) >= 20 else 1

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in color_games:
        groups[g["opening"]].append(g)

    rows: list[dict[str, Any]] = []
    for name, items in groups.items():
        n = len(items)
        if n < min_games:
            continue
        wins = sum(1 for x in items if x["res"] == "W")
        draws = sum(1 for x in items if x["res"] == "D")
        losses = n - wins - draws
        score_rate = (wins + 0.5 * draws) / n
        opp_rs = [x["oppR"] for x in items if x["oppR"] is not None]
        avg_opp = round(sum(opp_rs) / len(opp_rs), 1) if opp_rs else 0.0
        perf = performance_rating(avg_opp, score_rate) if avg_opp > 0 else 0
        evals = [x["evalM12"] for x in items if x.get("evalM12") is not None]
        avg_ev = round(sum(evals) / len(evals), 1) if evals else None
        op_bl = sum(1 for x in items if x.get("openingBlunder"))
        net_elo = sum(int(x.get("ratingDiff") or 0) for x in items)
        eco_counts = Counter(x["eco"] for x in items if x.get("eco"))
        top_eco = eco_counts.most_common(1)[0][0] if eco_counts else ""
        # Sample most recent game ID
        sample_id = max(items, key=lambda x: x["ts"])["id"]
        rows.append({
            "eco": top_eco,
            "name": name,
            "games": n,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "winPct": round(100.0 * wins / n, 1),
            "scorePct": round(100.0 * score_rate, 1),
            "avgOpp": avg_opp,
            "perf": perf,
            "avgEvalM12": avg_ev,
            "openingBlunderPct": round(100.0 * op_bl / n, 1),
            "netElo": net_elo,
            "sampleGameId": sample_id,
        })

    rows.sort(key=lambda r: (r["games"], r["scorePct"]), reverse=True)
    return rows[:60]


def aggregate_slice(games: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(games)
    if n == 0:
        return {
            "games": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "winPct": 0.0,
            "scorePct": 0.0,
            "avgRating": 0.0,
            "avgOppRating": 0.0,
            "performanceRating": 0,
            "avgMoves": 0.0,
            "accuracy": None,
            "acpl": None,
            "blundersPerGame": 0.0,
            "blundersPer100": 0.0,
            "mistakesPer100": 0.0,
            "inaccuraciesPer100": 0.0,
            "terminations": [],
            "eloLeaks": [],
            "phases": [],
            "motifs": [],
            "endgames": [],
            "openingsWhite": [],
            "openingsBlack": [],
            "openingTreeWhite": [],
            "openingTreeBlack": [],
            "clockBuckets": [],
            "flaggingStats": {
                "totalOutOfTime": 0,
                "flaggedByOpp": 0,
                "flaggedTotal": 0,
                "oppFlaggedByMe": 0,
                "oppFlaggedTotal": 0,
                "flagLossPctOfGames": 0.0,
                "flagLossPctOfLosses": 0.0,
                "flaggedWhileWinning": 0,
                "flaggedWhileWinningPct": 0.0,
                "flaggedWhileEqual": 0,
                "flaggedWhileLosing": 0,
            },
            "tiltByStreak": [],
            "sessionCurve": [],
            "rematchStats": {
                "freshGames": 0,
                "freshWinPct": 0.0,
                "rematchGames": 0,
                "totalRematches": 0,
                "rematchWins": 0,
                "rematchDraws": 0,
                "rematchLosses": 0,
                "rematchWinPct": 0.0,
                "rematchScorePct": 0.0,
                "rematchNetElo": 0,
                "afterLossGames": 0,
                "afterLossWinPct": 0.0,
                "afterLossScorePct": 0.0,
                "afterLossNetElo": 0,
                "afterWinGames": 0,
                "afterWinWinPct": 0.0,
                "afterWinScorePct": 0.0,
                "afterWinNetElo": 0,
                "nonRematchScorePct": 0.0,
            },
            "hourOfDaySast": [],
            "dayOfWeekSast": [],
            "yearly": [],
            "oppBrackets": [],
        }

    # Sort chronologically for session/streak/rematch calculations
    chrono = sorted(games, key=lambda x: x["ts"])

    wins = sum(1 for g in chrono if g["res"] == "W")
    draws = sum(1 for g in chrono if g["res"] == "D")
    losses = n - wins - draws
    score_rate = (wins + 0.5 * draws) / n

    my_rs = [g["myR"] for g in chrono if g["myR"] is not None]
    opp_rs = [g["oppR"] for g in chrono if g["oppR"] is not None]
    avg_r = round(sum(my_rs) / len(my_rs), 1) if my_rs else 0.0
    avg_opp = round(sum(opp_rs) / len(opp_rs), 1) if opp_rs else 0.0
    perf_r = performance_rating(avg_opp, score_rate) if avg_opp > 0 else 0

    avg_moves = round(sum(g["plies"] for g in chrono) / (2.0 * n), 1)

    accs = [g["acc"] for g in chrono if g.get("acc") is not None]
    acpls = [g["acpl"] for g in chrono if g.get("acpl") is not None]
    mean_acc = round(sum(accs) / len(accs), 2) if accs else None
    mean_acpl = round(sum(acpls) / len(acpls), 1) if acpls else None

    total_eval_moves = sum(int(g.get("eval_moves") or 0) for g in chrono)
    total_bl = sum(int(g.get("bl") or 0) for g in chrono)
    total_mi = sum(int(g.get("mi") or 0) for g in chrono)
    total_in = sum(int(g.get("in") or 0) for g in chrono)

    bl_per_game = round(total_bl / n, 2)
    bl_per_100 = round(100.0 * total_bl / total_eval_moves, 2) if total_eval_moves > 0 else 0.0
    mi_per_100 = round(100.0 * total_mi / total_eval_moves, 2) if total_eval_moves > 0 else 0.0
    in_per_100 = round(100.0 * total_in / total_eval_moves, 2) if total_eval_moves > 0 else 0.0

    # Terminations
    term_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in chrono:
        st = g["term"] if g["term"] in TERM_LABELS else "other"
        term_map[st].append(g)
    terminations: list[dict[str, Any]] = []
    for k, items in sorted(term_map.items(), key=lambda kv: len(kv[1]), reverse=True):
        cnt = len(items)
        tw = sum(1 for x in items if x["res"] == "W")
        td = sum(1 for x in items if x["res"] == "D")
        tl = cnt - tw - td
        terminations.append({
            "key": k,
            "label": TERM_LABELS.get(k, k.title()),
            "games": cnt,
            "wins": tw,
            "draws": td,
            "losses": tl,
            "pctOfGames": round(100.0 * cnt / n, 1),
            "winPct": round(100.0 * tw / cnt, 1),
        })

    # Phases
    phase_acc: dict[str, list[float]] = {k: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for k, _ in PHASE_ORDER}
    for g in chrono:
        for pk, arr in (g.get("phases") or {}).items():
            if pk in phase_acc:
                for i in range(6):
                    phase_acc[pk][i] += float(arr[i])
    phases_out: list[dict[str, Any]] = []
    for pk, label in PHASE_ORDER:
        mv_cnt, a_sum, cp_sum, bl_c, mi_c, in_c = phase_acc[pk]
        m_int = int(mv_cnt)
        phases_out.append({
            "key": pk,
            "label": label,
            "moves": m_int,
            "accuracy": round(a_sum / mv_cnt, 2) if mv_cnt > 0 else None,
            "acpl": round(cp_sum / mv_cnt, 1) if mv_cnt > 0 else None,
            "blunders": int(bl_c),
            "mistakes": int(mi_c),
            "inaccuracies": int(in_c),
            "blundersPer100": round(100.0 * bl_c / mv_cnt, 2) if mv_cnt > 0 else 0.0,
            "mistakesPer100": round(100.0 * mi_c / mv_cnt, 2) if mv_cnt > 0 else 0.0,
            "inaccuraciesPer100": round(100.0 * in_c / mv_cnt, 2) if mv_cnt > 0 else 0.0,
        })

    # Clock buckets
    clk_acc: dict[str, list[float]] = {b: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for b in CLOCK_BUCKET_ORDER}
    think_sum: dict[str, float] = {b: 0.0 for b in CLOCK_BUCKET_ORDER}
    think_cnt: dict[str, int] = {b: 0 for b in CLOCK_BUCKET_ORDER}
    for g in chrono:
        for bk, arr in (g.get("clocks") or {}).items():
            if bk in clk_acc:
                for i in range(6):
                    clk_acc[bk][i] += float(arr[i])
        raw_clocks = g.get("rawClocks")
        if raw_clocks and isinstance(raw_clocks, list):
            clk_init = g.get("clockInitial")
            clk_inc = float(g.get("clockIncrement") or 0.0)
            start_ply = 0 if g.get("color") == "white" else 1
            for ply in range(start_ply, len(raw_clocks), 2):
                clk_after = raw_clocks[ply] / 100.0
                if ply >= 2 and (ply - 2) < len(raw_clocks):
                    clk_before = raw_clocks[ply - 2] / 100.0
                    think_sec = max(0.0, clk_before + clk_inc - clk_after)
                elif ply < 2 and clk_init is not None:
                    clk_before = float(clk_init)
                    think_sec = max(0.0, clk_before - clk_after)
                else:
                    continue
                cb = clock_to_bucket(clk_before)
                if cb in think_sum:
                    think_sum[cb] += think_sec
                    think_cnt[cb] += 1
    total_clk_moves = sum(v[0] for v in clk_acc.values())
    clock_buckets_out: list[dict[str, Any]] = []
    for bk in CLOCK_BUCKET_ORDER:
        mv_cnt, a_sum, cp_sum, bl_c, mi_c, in_c = clk_acc[bk]
        bl_p100 = round(100.0 * bl_c / mv_cnt, 2) if mv_cnt > 0 else 0.0
        avg_think = round(think_sum[bk] / think_cnt[bk], 1) if think_cnt[bk] > 0 else None
        clock_buckets_out.append({
            "bucket": bk,
            "moves": int(mv_cnt),
            "pctOfMoves": round(100.0 * mv_cnt / total_clk_moves, 1) if total_clk_moves > 0 else 0.0,
            "accuracy": round(a_sum / mv_cnt, 2) if mv_cnt > 0 else None,
            "acpl": round(cp_sum / mv_cnt, 1) if mv_cnt > 0 else None,
            "blunders": int(bl_c),
            "mistakes": int(mi_c),
            "inaccuracies": int(in_c),
            "blundersPer100": bl_p100,
            "blunderPct": bl_p100,
            "avgThinkSec": avg_think,
        })

    # Motifs
    motif_acc: dict[str, list[float]] = {k: [0.0, 0.0, 0.0, 0.0] for k, _ in MOTIF_META}
    for g in chrono:
        for mk, arr in (g.get("motifs") or {}).items():
            if mk in motif_acc and arr[0] > 0:
                motif_acc[mk][0] += float(arr[0])
                motif_acc[mk][1] += float(arr[1])
                motif_acc[mk][2] += float(arr[2])
                motif_acc[mk][3] += 1.0
    total_motif_bl = sum(v[0] for v in motif_acc.values())
    motifs_out: list[dict[str, Any]] = []
    for mk, label in MOTIF_META:
        cnt, cp_sum, wd_sum, g_cnt = motif_acc[mk]
        pct_bl = round(100.0 * cnt / total_motif_bl, 1) if total_motif_bl > 0 else 0.0
        motifs_out.append({
            "key": mk,
            "label": label,
            "count": int(cnt),
            "pctOfBlunders": pct_bl,
            "pct": pct_bl,
            "games": int(g_cnt),
            "pctOfGames": round(100.0 * g_cnt / n, 1),
            "avgCpLoss": round(cp_sum / cnt, 1) if cnt > 0 else 0.0,
            "avgWinDrop": round(wd_sum / cnt, 1) if cnt > 0 else 0.0,
        })
    motifs_out.sort(key=lambda x: x["count"], reverse=True)

    # Endgames
    eg_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in chrono:
        et = g.get("endgameType") or "None"
        if et != "None":
            eg_map[et].append(g)
    endgames_out: list[dict[str, Any]] = []
    for et in ENDGAME_TYPES:
        items = eg_map.get(et) or []
        if not items:
            continue
        ecnt = len(items)
        ew = sum(1 for x in items if x["res"] == "W")
        ed = sum(1 for x in items if x["res"] == "D")
        el = ecnt - ew - ed
        entry_evals = [x["endgameEntryEval"] for x in items if x.get("endgameEntryEval") is not None]
        win_ent = [x for x in items if (x.get("endgameEntryEval") or 0) >= 200]
        win_conv = sum(1 for x in win_ent if x["res"] == "W")
        eq_ent = [x for x in items if -200 < (x.get("endgameEntryEval") or 0) < 200]
        eq_score = (
            100.0 * (sum(1 for x in eq_ent if x["res"] == "W") + 0.5 * sum(1 for x in eq_ent if x["res"] == "D")) / len(eq_ent)
            if eq_ent else None
        )
        los_ent = [x for x in items if (x.get("endgameEntryEval") or 0) <= -200]
        los_saved = sum(1 for x in los_ent if x["res"] != "L")
        eg_accs = [x["acc"] for x in items if x.get("acc") is not None]
        win_conv_pct = round(100.0 * win_conv / len(win_ent), 1) if win_ent else None
        los_saved_pct = round(100.0 * los_saved / len(los_ent), 1) if los_ent else None
        endgames_out.append({
            "type": et,
            "games": ecnt,
            "wins": ew,
            "draws": ed,
            "losses": el,
            "winPct": round(100.0 * ew / ecnt, 1),
            "scorePct": round(100.0 * (ew + 0.5 * ed) / ecnt, 1),
            "avgEntryEval": round(sum(entry_evals) / len(entry_evals), 1) if entry_evals else None,
            "winningEntered": len(win_ent),
            "winningConverted": win_conv,
            "winningConversionPct": win_conv_pct,
            "conversionWhenAheadPct": win_conv_pct,
            "equalEntered": len(eq_ent),
            "equalScorePct": round(eq_score, 1) if eq_score is not None else None,
            "losingEntered": len(los_ent),
            "losingSavedPct": los_saved_pct,
            "saveWhenBehindPct": los_saved_pct,
            "accuracy": round(sum(eg_accs) / len(eg_accs), 2) if eg_accs else None,
            "blundersPerGame": round(sum(int(x.get("bl") or 0) for x in items) / ecnt, 2),
        })
    endgames_out.sort(key=lambda x: x["games"], reverse=True)

    # Flagging stats
    oot_games = [g for g in chrono if g["term"] in ("outoftime", "timeout")]
    flagged_by_opp = [g for g in oot_games if g["res"] == "L"]
    opp_flagged_by_me = [g for g in oot_games if g["res"] == "W"]
    flagged_win = sum(1 for g in flagged_by_opp if (g.get("lastEval") or 0) >= 200)
    flagged_eq = sum(1 for g in flagged_by_opp if -200 < (g.get("lastEval") or 0) < 200)
    flagged_los = sum(1 for g in flagged_by_opp if (g.get("lastEval") or 0) <= -200)
    flagging_stats = {
        "totalOutOfTime": len(oot_games),
        "flaggedByOpp": len(flagged_by_opp),
        "flaggedTotal": len(flagged_by_opp),
        "oppFlaggedByMe": len(opp_flagged_by_me),
        "oppFlaggedTotal": len(opp_flagged_by_me),
        "flagLossPctOfGames": round(100.0 * len(flagged_by_opp) / n, 1),
        "flagLossPctOfLosses": round(100.0 * len(flagged_by_opp) / losses, 1) if losses > 0 else 0.0,
        "flaggedWhileWinning": flagged_win,
        "flaggedWhileWinningPct": round(100.0 * flagged_win / len(flagged_by_opp), 1) if flagged_by_opp else 0.0,
        "flaggedWhileEqual": flagged_eq,
        "flaggedWhileLosing": flagged_los,
    }

    # Sessions, Tilt by Streak, and Rematches (chronological scan)
    streak_groups: dict[str, list[dict[str, Any]]] = {k: [] for k in ("0", "1", "2", "3+")}
    session_groups: dict[str, list[dict[str, Any]]] = {k: [] for k, _, _, _ in SESSION_BUCKETS}
    rematch_all: list[dict[str, Any]] = []
    rematch_after_loss: list[dict[str, Any]] = []
    rematch_after_win: list[dict[str, Any]] = []
    non_rematch: list[dict[str, Any]] = []
    tilt_game_ids: set[str] = set()

    prev_g: dict[str, Any] | None = None
    session_idx = 0
    loss_streak = 0

    for g in chrono:
        if prev_g is None or (g["ts"] - prev_g["ts"]) > SESSION_GAP_MS:
            session_idx = 1
            loss_streak = 0
        else:
            session_idx += 1

        # Record prior streak bucket BEFORE updating streak with current game result
        s_key = "3+" if loss_streak >= 3 else str(loss_streak)
        streak_groups[s_key].append(g)

        # Record session curve bucket
        for bkey, _, lo, hi in SESSION_BUCKETS:
            if lo <= session_idx <= hi:
                session_groups[bkey].append(g)
                break

        if loss_streak >= 2 or session_idx >= 10:
            tilt_game_ids.add(g["id"])

        # Immediate rematch check (within 15 min vs same opponent ID)
        is_rematch = (
            prev_g is not None
            and (g["ts"] - prev_g["ts"]) <= REMATCH_GAP_MS
            and g["oppId"] == prev_g["oppId"]
            and g["oppId"] != "anonymous"
        )
        if is_rematch and prev_g is not None:
            rematch_all.append(g)
            if prev_g["res"] == "L":
                rematch_after_loss.append(g)
            elif prev_g["res"] == "W":
                rematch_after_win.append(g)
        else:
            non_rematch.append(g)

        if g["res"] == "L":
            loss_streak += 1
        else:
            loss_streak = 0
        prev_g = g

    def _summarize_bucket_games(items: list[dict[str, Any]]) -> dict[str, Any]:
        cnt = len(items)
        if cnt == 0:
            return {
                "games": 0,
                "wins": 0,
                "draws": 0,
                "losses": 0,
                "winPct": 0.0,
                "scorePct": 0.0,
                "accuracy": None,
                "acpl": None,
                "blundersPerGame": 0.0,
                "blundersPer100": 0.0,
                "netElo": 0,
            }
        w_c = sum(1 for x in items if x["res"] == "W")
        d_c = sum(1 for x in items if x["res"] == "D")
        l_c = cnt - w_c - d_c
        a_list = [x["acc"] for x in items if x.get("acc") is not None]
        cp_list = [x["acpl"] for x in items if x.get("acpl") is not None]
        bl_total = sum(int(x.get("bl") or 0) for x in items)
        ev_moves = sum(int(x.get("eval_moves") or 0) for x in items)
        return {
            "games": cnt,
            "wins": w_c,
            "draws": d_c,
            "losses": l_c,
            "winPct": round(100.0 * w_c / cnt, 1),
            "scorePct": round(100.0 * (w_c + 0.5 * d_c) / cnt, 1),
            "accuracy": round(sum(a_list) / len(a_list), 2) if a_list else None,
            "acpl": round(sum(cp_list) / len(cp_list), 1) if cp_list else None,
            "blundersPerGame": round(bl_total / cnt, 2),
            "blundersPer100": round(100.0 * bl_total / ev_moves, 2) if ev_moves > 0 else 0.0,
            "netElo": sum(int(x.get("ratingDiff") or 0) for x in items),
        }

    streak_labels = {
        "0": "Fresh (0 losses)",
        "1": "After 1 Loss",
        "2": "After 2 Losses",
        "3+": "After 3+ Losses",
    }
    tilt_by_streak = [
        {"streak": sk, "label": streak_labels[sk], **_summarize_bucket_games(streak_groups[sk])}
        for sk in ("0", "1", "2", "3+")
    ]

    session_curve = [
        {"bucket": bkey, "label": blabel, "gameNum": blabel, **_summarize_bucket_games(session_groups[bkey])}
        for bkey, blabel, _, _ in SESSION_BUCKETS
    ]

    rm_all_s = _summarize_bucket_games(rematch_all)
    rm_los_s = _summarize_bucket_games(rematch_after_loss)
    rm_win_s = _summarize_bucket_games(rematch_after_win)
    non_rm_s = _summarize_bucket_games(non_rematch)
    rematch_stats = {
        "freshGames": non_rm_s["games"],
        "freshWinPct": non_rm_s["winPct"],
        "rematchGames": rm_all_s["games"],
        "totalRematches": rm_all_s["games"],
        "rematchWins": rm_all_s["wins"],
        "rematchDraws": rm_all_s["draws"],
        "rematchLosses": rm_all_s["losses"],
        "rematchWinPct": rm_all_s["winPct"],
        "rematchScorePct": rm_all_s["scorePct"],
        "rematchNetElo": rm_all_s["netElo"],
        "afterLossGames": rm_los_s["games"],
        "afterLossWinPct": rm_los_s["winPct"],
        "afterLossScorePct": rm_los_s["scorePct"],
        "afterLossNetElo": rm_los_s["netElo"],
        "afterWinGames": rm_win_s["games"],
        "afterWinWinPct": rm_win_s["winPct"],
        "afterWinScorePct": rm_win_s["scorePct"],
        "afterWinNetElo": rm_win_s["netElo"],
        "nonRematchScorePct": non_rm_s["scorePct"],
    }

    # Hour of day & Day of week in SAST (UTC+2)
    hour_map: dict[int, list[dict[str, Any]]] = {h: [] for h in range(24)}
    dow_map: dict[int, list[dict[str, Any]]] = {d: [] for d in range(7)}
    year_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for g in chrono:
        dt_sast = datetime.fromtimestamp(g["ts"] / 1000.0, tz=SAST_TZ)
        hour_map[dt_sast.hour].append(g)
        dow_map[dt_sast.weekday()].append(g)
        year_map[dt_sast.year].append(g)

    hour_of_day_sast = [
        {"hour": h, "label": f"{h:02d}:00", **_summarize_bucket_games(hour_map[h])}
        for h in range(24)
    ]
    day_of_week_sast = [
        {"dayIndex": d, "day": DAY_NAMES[d], **_summarize_bucket_games(dow_map[d])}
        for d in range(7)
    ]

    yearly: list[dict[str, Any]] = []
    for yr in sorted(year_map.keys()):
        items = year_map[yr]
        s = _summarize_bucket_games(items)
        rs = [x["myR"] for x in items if x["myR"] is not None]
        yearly.append({
            "year": yr,
            "games": s["games"],
            "wins": s["wins"],
            "draws": s["draws"],
            "losses": s["losses"],
            "winPct": s["winPct"],
            "scorePct": s["scorePct"],
            "avgRating": round(sum(rs) / len(rs), 1) if rs else 0.0,
            "peakRating": max(rs) if rs else 0,
            "accuracy": s["accuracy"],
            "acpl": s["acpl"],
            "blundersPerGame": s["blundersPerGame"],
        })

    # Opponent rating brackets (absolute opponent Elo)
    bracket_map: dict[str, list[dict[str, Any]]] = {k: [] for k, _, _, _ in OPP_BRACKETS}
    for g in chrono:
        opp_r = g.get("oppR")
        if opp_r is None:
            continue
        for bk, _, lo, hi in OPP_BRACKETS:
            if lo <= opp_r <= hi:
                bracket_map[bk].append(g)
                break
    opp_brackets: list[dict[str, Any]] = []
    for bk, blabel, _, _ in OPP_BRACKETS:
        items = bracket_map[bk]
        s = _summarize_bucket_games(items)
        if items:
            rated_pairs = [x for x in items if x.get("myR") is not None and x.get("oppR") is not None]
            exp_s = (
                100.0 * sum(expected_score(x["myR"], x["oppR"]) for x in rated_pairs) / len(rated_pairs)
                if rated_pairs else 0.0
            )
            avg_o = round(sum(x["oppR"] for x in items) / len(items), 1)
            overperf = round(s["scorePct"] - exp_s, 1) if rated_pairs else 0.0
        else:
            exp_s = 0.0
            avg_o = 0.0
            overperf = 0.0
        opp_brackets.append({
            "key": bk,
            "bracket": blabel,
            "label": blabel,
            "games": s["games"],
            "wins": s["wins"],
            "draws": s["draws"],
            "losses": s["losses"],
            "winPct": s["winPct"],
            "scorePct": s["scorePct"],
            "expectedScorePct": round(exp_s, 1),
            "overperformancePct": overperf,
            "avgOpp": avg_o,
            "accuracy": s["accuracy"],
            "blundersPerGame": s["blundersPerGame"],
            "netElo": s["netElo"],
        })

    # Quantified Elo Leaks (6 categories)
    leak_defs = [
        (
            "opening_leaks",
            "Opening Leaks",
            [g for g in chrono if (g.get("evalM12") is not None and g["evalM12"] <= -150) or g.get("openingBlunder")],
            None,
        ),
        (
            "tactical_blindspots",
            "Tactical Blindspots",
            [g for g in chrono if g.get("tacticalBlunder")],
            None,
        ),
        (
            "winning_throws",
            "Winning Position Throws",
            [g for g in chrono if (g.get("maxAdv") or 0) >= 300 and g["res"] != "W"],
            0.90,
        ),
        (
            "time_trouble",
            "Time Trouble & Flagging",
            [g for g in chrono if (g["term"] in ("outoftime", "timeout") and g["res"] == "L") or g.get("timeTroubleBlunder")],
            None,
        ),
        (
            "endgame_leaks",
            "Endgame Leaks",
            [
                g for g in chrono
                if (g.get("endgameType") not in (None, "None"))
                and (g.get("endgameBlunder") or ((g.get("endgameEntryEval") or 0) >= 200 and g["res"] != "W"))
            ],
            None,
        ),
        (
            "tilt_sessions",
            "Tilt & Fatigue Sessions",
            [g for g in chrono if g["id"] in tilt_game_ids],
            None,
        ),
    ]

    elo_leaks: list[dict[str, Any]] = []
    base_elo = elo_diff_from_score(score_rate)
    for lkey, llabel, leak_games, explicit_target in leak_defs:
        k_cnt = len(leak_games)
        if k_cnt == 0:
            elo_leaks.append({
                "key": lkey,
                "label": llabel,
                "games": 0,
                "pctOfGames": 0.0,
                "lossRate": 0.0,
                "estimatedEloCost": 0,
            })
            continue
        leak_ids = {g["id"] for g in leak_games}
        l_wins = sum(1 for g in leak_games if g["res"] == "W")
        l_draws = sum(1 for g in leak_games if g["res"] == "D")
        l_losses = k_cnt - l_wins - l_draws
        leak_score = (l_wins + 0.5 * l_draws) / k_cnt

        if explicit_target is not None:
            target_score = explicit_target
        else:
            clean_games = [g for g in chrono if g["id"] not in leak_ids]
            if clean_games:
                cw = sum(1 for g in clean_games if g["res"] == "W")
                cd = sum(1 for g in clean_games if g["res"] == "D")
                target_score = (cw + 0.5 * cd) / len(clean_games)
            else:
                target_score = score_rate

        recoverable_gain = 0.5 * (k_cnt / float(n)) * max(0.0, target_score - leak_score)
        new_score = min(0.97, score_rate + recoverable_gain)
        elo_cost = max(0, int(round(elo_diff_from_score(new_score) - base_elo)))

        elo_leaks.append({
            "key": lkey,
            "label": llabel,
            "games": k_cnt,
            "pctOfGames": round(100.0 * k_cnt / n, 1),
            "lossRate": round(100.0 * l_losses / k_cnt, 1),
            "estimatedEloCost": elo_cost,
        })
    elo_leaks.sort(key=lambda x: x["estimatedEloCost"], reverse=True)

    return {
        "games": n,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "winPct": round(100.0 * wins / n, 1),
        "scorePct": round(100.0 * score_rate, 1),
        "avgRating": avg_r,
        "avgOppRating": avg_opp,
        "performanceRating": perf_r,
        "avgMoves": avg_moves,
        "accuracy": mean_acc,
        "acpl": mean_acpl,
        "blundersPerGame": bl_per_game,
        "blundersPer100": bl_per_100,
        "mistakesPer100": mi_per_100,
        "inaccuraciesPer100": in_per_100,
        "terminations": terminations,
        "eloLeaks": elo_leaks,
        "phases": phases_out,
        "motifs": motifs_out,
        "endgames": endgames_out,
        "openingsWhite": _build_openings_table(chrono, "white"),
        "openingsBlack": _build_openings_table(chrono, "black"),
        "openingTreeWhite": _build_opening_tree(chrono, "white"),
        "openingTreeBlack": _build_opening_tree(chrono, "black"),
        "clockBuckets": clock_buckets_out,
        "flaggingStats": flagging_stats,
        "tiltByStreak": tilt_by_streak,
        "sessionCurve": session_curve,
        "rematchStats": rematch_stats,
        "hourOfDaySast": hour_of_day_sast,
        "dayOfWeekSast": day_of_week_sast,
        "yearly": yearly,
        "oppBrackets": opp_brackets,
    }


# ---------------------------------------------------------------------------
# Data-Driven GM Roadmap Builder
# ---------------------------------------------------------------------------

def build_gm_roadmap(
    profile: dict[str, Any],
    slices: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    perfs = profile.get("perfs") or {}
    blitz_r = int((perfs.get("blitz") or {}).get("rating") or 0)
    rapid_r = int((perfs.get("rapid") or {}).get("rating") or 0)
    bullet_r = int((perfs.get("bullet") or {}).get("rating") or 0)
    puzzle_r = int((perfs.get("puzzle") or {}).get("rating") or 0)

    # Pick primary perf by volume among blitz/rapid/bullet
    perf_counts = [
        ("blitz", int((perfs.get("blitz") or {}).get("games") or 0), blitz_r),
        ("rapid", int((perfs.get("rapid") or {}).get("games") or 0), rapid_r),
        ("bullet", int((perfs.get("bullet") or {}).get("games") or 0), bullet_r),
    ]
    perf_counts.sort(key=lambda x: x[1], reverse=True)
    primary_perf = perf_counts[0][0] if perf_counts[0][1] > 0 else "blitz"
    primary_rating = perf_counts[0][2] or blitz_r or rapid_r or bullet_r or 1500

    anchor_rating = rapid_r if rapid_r > 0 else primary_rating
    fide_est = estimate_fide_from_lichess(anchor_rating)
    rapid_blitz_gap = (rapid_r - blitz_r) if (rapid_r > 0 and blitz_r > 0) else 0

    all_slice = slices.get("all") or {}
    recent_slice = slices.get("recent_12m") or {}
    ref = recent_slice if (recent_slice.get("games") or 0) >= 80 else all_slice

    leaks = ref.get("eloLeaks") or []

    # Extract actual worst openings, phase, endgame, tilt, clock stats
    w_ops = [o for o in (all_slice.get("openingsWhite") or []) if o["games"] >= 8] or (all_slice.get("openingsWhite") or [])
    b_ops = [o for o in (all_slice.get("openingsBlack") or []) if o["games"] >= 8] or (all_slice.get("openingsBlack") or [])
    worst_w = sorted(w_ops, key=lambda o: (o["scorePct"], o["netElo"]))[:3]
    worst_b = sorted(b_ops, key=lambda o: (o["scorePct"], o["netElo"]))[:3]

    phases = [p for p in (ref.get("phases") or []) if p["moves"] > 0]
    worst_phase = max(phases, key=lambda p: p["blundersPer100"]) if phases else None

    endgames = [e for e in (all_slice.get("endgames") or []) if e["games"] >= 5] or (all_slice.get("endgames") or [])
    worst_eg = min(endgames, key=lambda e: e["scorePct"]) if endgames else None

    motifs = ref.get("motifs") or []
    top_motif = motifs[0] if motifs else None

    tilt_rows = {t["streak"]: t for t in (all_slice.get("tiltByStreak") or [])}
    t0 = tilt_rows.get("0") or {}
    t3 = tilt_rows.get("3+") or {}
    tilt_drop = round((t0.get("scorePct") or 0.0) - (t3.get("scorePct") or 0.0), 1) if (t0.get("games") and t3.get("games")) else 0.0

    clk_rows = {c["bucket"]: c for c in (ref.get("clockBuckets") or [])}
    low_clk = clk_rows.get("< 5s") or {}
    mid_clk = clk_rows.get("5-15s") or {}
    hi_clk = clk_rows.get("> 120s") or {}
    flag_stats = all_slice.get("flaggingStats") or {}

    worst_w_text = ", ".join(f"{o['name']} ({o['scorePct']}% in {o['games']}g)" for o in worst_w) or "none flagged yet"
    worst_b_text = ", ".join(f"{o['name']} ({o['scorePct']}% in {o['games']}g)" for o in worst_b) or "none flagged yet"

    bl_pg = ref.get("blundersPerGame") or 0.0
    bl_p100 = ref.get("blundersPer100") or 0.0
    acc_val = ref.get("accuracy")
    acpl_val = ref.get("acpl")
    acc_str = f"{acc_val:.1f}%" if acc_val is not None else "n/a"
    acpl_str = f"{acpl_val:.1f} cp" if acpl_val is not None else "n/a"
    flagged_win_cnt = int(flag_stats.get("flaggedWhileWinning") or 0)

    def _leak_meta(lkey: str, lrow: dict[str, Any]) -> tuple[str, str, str]:
        if lkey == "opening_leaks":
            return (
                f"{lrow['pctOfGames']}% of games",
                "< 12% of games",
                f"Repair worst lines - White: {worst_w_text}; Black: {worst_b_text}.",
            )
        if lkey == "tactical_blindspots":
            now_txt = (
                f"{bl_p100:.2f}/100 ({top_motif['label']} {top_motif['pctOfBlunders']}%)"
                if top_motif else f"{bl_p100:.2f} blunders/100"
            )
            return (
                now_txt,
                "< 3.5 blunders/100",
                "Run a 3-second checks/captures/threats scan before every move and drill personal Pass-2 blunders.",
            )
        if lkey == "winning_throws":
            return (
                f"{lrow['games']} thrown wins ({lrow['pctOfGames']}%)",
                ">= 90% conversion from +3.0",
                "Slow down once ahead +3.0, trade pieces cleanly, and neutralize counterplay before pushing.",
            )
        if lkey == "time_trouble":
            return (
                f"{low_clk.get('blundersPer100', 0.0)}/100 under 5s, {flagged_win_cnt} flagged winning",
                "< 15/100 under 5s, 0 flagged winning",
                "Shift volume to 10+5 or 15+10 Rapid, keep >= 20s in critical positions, and simplify when ahead.",
            )
        if lkey == "endgame_leaks":
            now_txt = (
                f"{worst_eg['type']} {worst_eg['scorePct']}% score"
                if worst_eg else f"{lrow['pctOfGames']}% of games"
            )
            act_txt = (
                f"Drill {worst_eg['type']} conversion and king activity against Stockfish."
                if worst_eg else "Study theoretical Rook, Pawn, and Minor-Piece endgames."
            )
            return (now_txt, ">= 80% ahead conversion", act_txt)
        if lkey == "tilt_sessions":
            now_txt = (
                f"{t0.get('scorePct', 0.0)}% fresh vs {t3.get('scorePct', 0.0)}% after 3+ losses"
                if t3.get("games") else f"{lrow['games']} games in streak/long sessions"
            )
            return (
                now_txt,
                "Hard stop after 2 losses",
                "Stop rated sessions immediately after 2 consecutive losses and cap blocks at 6 games.",
            )
        return (
            f"{lrow['pctOfGames']}% of games",
            "Cut by 50%",
            "Review worst-scoring games weekly and eliminate repeat error patterns.",
        )

    top_leaks_ranked = []
    for l in leaks[:5]:
        m_now, m_target, m_action = _leak_meta(l["key"], l)
        top_leaks_ranked.append({
            "key": l["key"],
            "label": l["label"],
            "gamesAffected": l["games"],
            "estimatedEloGain": l["estimatedEloCost"],
            "estimatedEloCost": l["estimatedEloCost"],
            "pctOfGames": l["pctOfGames"],
            "metricNow": m_now,
            "metricTarget": m_target,
            "action": m_action,
        })

    top_leak_label = top_leaks_ranked[0]["label"] if top_leaks_ranked else "Tactical Consistency"
    top_leak_elo = top_leaks_ranked[0]["estimatedEloGain"] if top_leaks_ranked else 0

    diagnosis_headline = (
        f"Primary {primary_perf.title()} {primary_rating} (est. FIDE ~{fide_est}): "
        f"biggest Elo drain is {top_leak_label} (~{top_leak_elo} Elo recoverable)"
        + (f", led by {top_motif['label']} ({top_motif['pctOfBlunders']}% of blunders)." if top_motif else ".")
    )

    stage1_findings = [
        f"Current baseline: {acc_str} accuracy and {bl_pg:.2f} blunders/game across {ref.get('games', 0)} games.",
        (
            f"Top blunder motif: {top_motif['label']} ({top_motif['count']} times, {top_motif['pctOfBlunders']}% of blunders)."
            if top_motif else "Build blunder-check habit on every move."
        ),
        f"Time-pressure blunder rate: {low_clk.get('blundersPer100', 0.0)}/100 under 5s and {mid_clk.get('blundersPer100', 0.0)}/100 in 5-15s vs {hi_clk.get('blundersPer100', 0.0)}/100 over 120s.",
        f"Flagged while winning: {flagged_win_cnt} games ({flag_stats.get('flaggedWhileWinningPct', 0.0)}% of all time losses).",
    ]
    if t3.get("games", 0) > 0:
        stage1_findings.append(
            f"Tilt drop: score falls from {t0.get('scorePct', 0.0)}% (0 losses) to {t3.get('scorePct', 0.0)}% after 3+ consecutive losses ({tilt_drop:+.1f}% delta)."
        )

    stage2_findings = [
        f"Worst leaking White openings: {worst_w_text}.",
        f"Worst leaking Black openings: {worst_b_text}.",
        (
            f"Weakest game phase: {worst_phase['label']} ({worst_phase['blundersPer100']} blunders/100 moves, accuracy {worst_phase['accuracy']}%)."
            if worst_phase else "Audit middlegame transition moves 12-25."
        ),
        (
            f"Weakest endgame type: {worst_eg['type']} ({worst_eg['scorePct']}% score across {worst_eg['games']} games, winning conversion {worst_eg['winningConversionPct']}%)."
            if worst_eg else "Drill Rook and Pawn endgame technique."
        ),
    ]

    rep_actions_stage1: list[dict[str, str]] = []
    if worst_w:
        o = worst_w[0]
        m12 = f"{o['avgEvalM12']:+.0f} cp" if o.get("avgEvalM12") is not None else "n/a"
        rep_actions_stage1.append({
            "color": "white",
            "opening": o["name"],
            "issue": f"{o['scorePct']}% score in {o['games']}g (move-12 avg {m12})",
            "fix": f"Audit early tactical blunders in {o['name']} and lock in a clean move-10 setup.",
        })
    if worst_b:
        o = worst_b[0]
        m12 = f"{o['avgEvalM12']:+.0f} cp" if o.get("avgEvalM12") is not None else "n/a"
        rep_actions_stage1.append({
            "color": "black",
            "opening": o["name"],
            "issue": f"{o['scorePct']}% score in {o['games']}g (move-12 avg {m12})",
            "fix": f"Eliminate move 1-12 tactical traps against {o['name']} with safe king development.",
        })
    if not rep_actions_stage1:
        rep_actions_stage1.append({
            "color": "white",
            "opening": "Core Repertoire",
            "issue": "Baseline sample still building",
            "fix": "Focus on classical center control and rapid castling before side attacks.",
        })

    rep_actions_stage2: list[dict[str, str]] = []
    for o in worst_w[:2]:
        m12 = f"{o['avgEvalM12']:+.0f} cp" if o.get("avgEvalM12") is not None else "n/a"
        rep_actions_stage2.append({
            "color": "white",
            "opening": o["name"],
            "issue": f"{o['scorePct']}% score in {o['games']}g (m12 avg {m12}, net {o['netElo']:+d} Elo)",
            "fix": f"Repair key move 6-12 sidelines in {o['name']} or switch to a higher-scoring White system.",
        })
    for o in worst_b[:2]:
        m12 = f"{o['avgEvalM12']:+.0f} cp" if o.get("avgEvalM12") is not None else "n/a"
        rep_actions_stage2.append({
            "color": "black",
            "opening": o["name"],
            "issue": f"{o['scorePct']}% score in {o['games']}g (m12 avg {m12}, net {o['netElo']:+d} Elo)",
            "fix": f"Prepare concrete equalizing plans against {o['name']} through move 12.",
        })
    if not rep_actions_stage2:
        rep_actions_stage2.append({
            "color": "black",
            "opening": "Main Defenses",
            "issue": "Consolidate move-12 evaluation",
            "fix": "Review top 5 Black defenses and verify move-12 eval >= -0.3.",
        })

    worst_eg_label = (
        f"{worst_eg['type']} ({worst_eg['scorePct']}% score)"
        if worst_eg else "Endgame technique"
    )
    worst_eg_conv = (
        f"{worst_eg['conversionWhenAheadPct']}%"
        if (worst_eg and worst_eg.get("conversionWhenAheadPct") is not None) else "n/a"
    )

    stages = [
        {
            "stage": 1,
            "title": "Blunder Elimination & Practical Discipline",
            "fromRating": primary_rating,
            "toRating": 2050,
            "targetTitle": "2050 Lichess (~1800 FIDE)",
            "estimatedMonths": "3-6 months",
            "timelineMonths": "3-6",
            "weeklyHours": "6-8",
            "focusSummary": f"Cut {top_leak_label} (~{top_leak_elo} Elo), eliminate one-move tactical drops, and enforce a strict 2-loss tilt stop rule.",
            "focusSplit": [
                {"area": "Tactics & Blunder Check", "pct": 40},
                {"area": "Rapid Games & Review", "pct": 35},
                {"area": "Opening Survival", "pct": 15},
                {"area": "Basic Endgames", "pct": 10},
            ],
            "kpiGates": [
                {"metric": "Blunders / 100 moves", "current": f"{bl_p100:.2f}", "target": "< 3.5"},
                {"metric": "Mean Accuracy", "current": acc_str, "target": ">= 82.0%"},
                {"metric": "Average CPL", "current": acpl_str, "target": "< 45 cp"},
                {"metric": "Flagged While Winning", "current": str(flagged_win_cnt), "target": "0"},
            ],
            "repertoireActions": rep_actions_stage1,
            "dailyHabits": [
                "Run a mandatory 3-second blunder check (checks, captures, threats) before every move.",
                "Complete 15 min of personal Pass-2 drills in spaced repetition until 90%+ recall.",
                "Stop rated sessions automatically after 2 consecutive losses to remove tilt Elo burn.",
                "Play 10+5 or 15+10 Rapid instead of low-increment bullet/blitz tilt marathons.",
            ],
            "dataFindings": stage1_findings,
            "actionPlan": [
                "Run a mandatory 3-second blunder check (checks, captures, threats) before every move.",
                "Play through all personal Pass-2 drills in spaced repetition until 90%+ first-try recall.",
                "Stop rated sessions automatically after 2 consecutive losses to remove tilt Elo burn.",
                "Switch majority of training volume from bullet/blitz to 10+5 or 15+10 Rapid to build calculation depth.",
            ],
            "weeklyRoutine": [
                "5x 20 min targeted tactical drills (focusing on top 2 measured motifs).",
                "3x 15+10 Rapid games with self-annotation before turning on Stockfish.",
                "1x weekly review of all games with win-chance drops >= 20%.",
            ],
            "exitCriteria": [
                "Blunders/game below 1.2 in Rapid and below 1.6 in Blitz.",
                "Stable 2050+ Lichess Rapid and 1950+ Blitz over 100+ rated games.",
            ],
        },
        {
            "stage": 2,
            "title": "Repertoire Repair & Endgame Conversion",
            "fromRating": 2050,
            "toRating": 2200,
            "targetTitle": "2200 Lichess (~2000 FIDE / CM Track)",
            "estimatedMonths": "6-12 months",
            "timelineMonths": "6-12",
            "weeklyHours": "8-12",
            "focusSummary": "Plug the highest-bleeding White and Black openings and convert +3.0 winning positions cleanly.",
            "focusSplit": [
                {"area": "Opening Leak Repair", "pct": 30},
                {"area": "Endgame Conversion", "pct": 30},
                {"area": "Calculation & Middlegame", "pct": 25},
                {"area": "Slow Games & Annotation", "pct": 15},
            ],
            "kpiGates": [
                {"metric": "Weakest Endgame Score", "current": worst_eg_label, "target": ">= 55%"},
                {"metric": "Endgame Ahead Conversion", "current": worst_eg_conv, "target": ">= 85%"},
                {"metric": "Mean Accuracy", "current": acc_str, "target": ">= 85.0%"},
                {"metric": "Blunders / 100 moves", "current": f"{bl_p100:.2f}", "target": "< 2.5"},
            ],
            "repertoireActions": rep_actions_stage2,
            "dailyHabits": [
                "Review 2 leaking opening lines for 20 min with concrete move-12 plans.",
                "Spar 2 winning (+2.5 to +3.0) or equal endgame positions vs Stockfish without time trouble.",
                "Annotate every Rapid/Classical loss without engine first, then compare with Stockfish.",
            ],
            "dataFindings": stage2_findings,
            "actionPlan": [
                f"Repair or replace leaking White lines: {worst_w_text}.",
                f"Repair or replace leaking Black lines: {worst_b_text}.",
                (
                    f"Dedicate 2 study blocks/week to {worst_eg['type']} technique (Lucena, Philidor, opposition, king activity)."
                    if worst_eg else "Master theoretical Rook, Pawn, and Minor-Piece endgames."
                ),
                "Practice winning-position conversion drills against Stockfish from +3.0 positions without time trouble.",
            ],
            "weeklyRoutine": [
                "2x 45 min opening repair sessions focusing strictly on moves 1-12 where evalM12 drops below -1.5.",
                "2x 30 min theoretical + practical endgame sparring.",
                "4x slow Rapid (15+10) or Classical (30+20) games with full post-mortem.",
            ],
            "exitCriteria": [
                "Average move-12 eval >= -0.3 across top 10 White and Black openings.",
                "Winning position (+3.0) conversion rate >= 88%.",
                "Stable 2200+ Lichess Rapid and entry into FIDE-rated OTB tournaments.",
            ],
        },
        {
            "stage": 3,
            "title": "Classical Calculation & FIDE Master Standard",
            "fromRating": 2200,
            "toRating": 2300,
            "targetTitle": "2300 FIDE (FM Title)",
            "estimatedMonths": "12-24 months",
            "timelineMonths": "12-24",
            "weeklyHours": "12-15",
            "focusSummary": "Transition from online speed chess to 90+30 classical OTB calculation, prophylaxis, and deep positional planning.",
            "focusSplit": [
                {"area": "Deep Calculation (4-6 ply)", "pct": 35},
                {"area": "Classical OTB & Review", "pct": 30},
                {"area": "Pawn Structure Mastery", "pct": 20},
                {"area": "Theoretical Endgames", "pct": 15},
            ],
            "kpiGates": [
                {"metric": "Estimated FIDE Rating", "current": f"~{fide_est}", "target": "2300 FIDE (FM)"},
                {"metric": "Average CPL", "current": acpl_str, "target": "< 30 cp"},
                {"metric": "Blunders / 100 moves", "current": f"{bl_p100:.2f}", "target": "< 1.8"},
            ],
            "repertoireActions": [
                {
                    "color": "white",
                    "opening": "Narrow Tournament White Repertoire",
                    "issue": "Move-15 middlegame plans under classical 90+30 scrutiny",
                    "fix": "Pair every White opening with 10 annotated model GM games in the exact pawn structure.",
                },
                {
                    "color": "black",
                    "opening": "Solid Classical Black Defenses",
                    "issue": "Rapid-to-Blitz gap and OTB preparation depth",
                    "fix": "Build two reliable Black weapons against 1.e4 and 1.d4 with clear counterplay plans.",
                },
            ],
            "dailyHabits": [
                "Solve 4-6 hard calculation studies per day strictly without moving pieces.",
                "Study one annotated GM classical game in your core pawn structures.",
                "Play 40-60 FIDE-rated 90+30 games per year and log every critical decision.",
            ],
            "dataFindings": [
                f"Estimated current FIDE equivalent: ~{fide_est} (gap to FM 2300: {max(0, 2300 - fide_est)} FIDE Elo).",
                f"Rapid-to-Blitz gap: {rapid_blitz_gap:+d} points (classical OTB rewards deep calculation over intuition alone).",
            ],
            "actionPlan": [
                "Play 40-60 FIDE-rated classical games (90+30) per year against 2000-2350 opposition.",
                "Work systematically through candidate-move visualization (4-6 ply trees without moving pieces).",
                "Build a cohesive, narrow tournament repertoire with concrete move-15 plans rather than memorized traps.",
                "Study annotated master games in your exact pawn structures (Carlsbad, Maroczy, IQP, Hedgehog).",
            ],
            "weeklyRoutine": [
                "4 hours calculation & visualization exercises (hard studies + complex middlegames).",
                "3 hours classical game analysis without engine first, then deep Stockfish check.",
                "2 hours endgame mastery (Dvoretsky-level theoretical positions).",
            ],
            "exitCriteria": [
                "Consistent 2250-2300+ FIDE OTB performance across 30+ rated classical games.",
                "Reach 2300 published FIDE classical rating for the FM title.",
            ],
        },
        {
            "stage": 4,
            "title": "International Master Track (2400 FIDE + 3 IM Norms)",
            "fromRating": 2300,
            "toRating": 2400,
            "targetTitle": "2400 FIDE (IM Title + 3 IM Norms)",
            "estimatedMonths": "18-36 months",
            "timelineMonths": "18-36",
            "weeklyHours": "15-20",
            "focusSummary": "Develop dynamic imbalance handling, deep opponent preparation, and 2450+ norm-event stamina.",
            "focusSplit": [
                {"area": "Calculation & Endgames", "pct": 40},
                {"area": "Opening Prep & Model Games", "pct": 35},
                {"area": "OTB Norm Review & Coaching", "pct": 25},
            ],
            "kpiGates": [
                {"metric": "Estimated FIDE Rating", "current": f"~{fide_est}", "target": "2400 FIDE (IM)"},
                {"metric": "IM Norm Performances", "current": "0 / 3", "target": "3 norms (2450+ TPR)"},
                {"metric": "Mean Accuracy", "current": acc_str, "target": ">= 88.5%"},
            ],
            "repertoireActions": [
                {
                    "color": "white",
                    "opening": "Dual-Track White Weapons",
                    "issue": "Predictability in round-robin and Swiss norm events",
                    "fix": "Maintain both a sharp critical line and a low-risk positional squeeze against main defenses.",
                },
                {
                    "color": "black",
                    "opening": "Must-Win & Must-Hold Black Lines",
                    "issue": "Adapting risk profile to tournament standings",
                    "fix": "Pair an ultra-solid drawing weapon with an unbalanced fighting defense.",
                },
            ],
            "dailyHabits": [
                "Run 60 min of deep calculation and Dvoretsky-level endgame drills daily.",
                "Audit recurring strategic blindspots weekly with an IM/GM coach.",
                "Train 5-hour physical and mental endurance to stay sharp through moves 35-40.",
            ],
            "dataFindings": [
                f"Required FIDE gain from current estimate (~{fide_est}): {max(0, 2400 - fide_est)} Elo plus 3 nine-round IM norms (2450+ TPR).",
            ],
            "actionPlan": [
                "Work with an IM/GM coach to audit recurring strategic blindspots from OTB classical games.",
                "Expand repertoire to dual-track weapons (solid vs sharp) to adapt to round-robin and Swiss pairings.",
                "Target 3-4 IM norm round-robin or strong international opens per year.",
                "Train 5-hour game physical and mental endurance to eliminate move-35-40 time-control blunders.",
            ],
            "weeklyRoutine": [
                "12-18 hours/week structured training: 40% calculation/endgames, 35% opening novelty/model games, 25% OTB review.",
                "Regular sparring matches against 2350-2500 players.",
            ],
            "exitCriteria": [
                "Score 3 FIDE IM norms (2450+ performance rating across >= 27 rated norm games).",
                "Cross 2400 FIDE classical rating.",
            ],
        },
        {
            "stage": 5,
            "title": "Grandmaster Summit (2500+ FIDE + 3 GM Norms)",
            "fromRating": 2400,
            "toRating": 2500,
            "targetTitle": "2500+ FIDE (GM Title + 3 GM Norms)",
            "estimatedMonths": "24-48 months",
            "timelineMonths": "24-48",
            "weeklyHours": "20-30",
            "focusSummary": "Achieve 2600+ tournament peak performances, cutting-edge opening preparation, and ruthless endgame precision.",
            "focusSplit": [
                {"area": "GM Opening Prep & Novelties", "pct": 35},
                {"area": "Elite Calculation & Endgames", "pct": 35},
                {"area": "Norm Events & Conditioning", "pct": 30},
            ],
            "kpiGates": [
                {"metric": "Estimated FIDE Rating", "current": f"~{fide_est}", "target": "2500+ FIDE (GM)"},
                {"metric": "GM Norm Performances", "current": "0 / 3", "target": "3 norms (2600+ TPR)"},
                {"metric": "Average CPL", "current": acpl_str, "target": "< 20 cp"},
            ],
            "repertoireActions": [
                {
                    "color": "white",
                    "opening": "Engine-Backed White Novelties",
                    "issue": "Creating practical problems against 2500+ preparation",
                    "fix": "Build cloud-Stockfish fresh ideas in asymmetric middlegames with a dedicated second.",
                },
                {
                    "color": "black",
                    "opening": "GM-Grade Black Counterplay",
                    "issue": "Neutralizing elite White prep without passive endgames",
                    "fix": "Maintain dynamic counter-punching systems backed by deep move-20 analysis.",
                },
            ],
            "dailyHabits": [
                "Dedicated 2-hour opening novelty lab with Stockfish and database cross-checks.",
                "Daily endgame grinding and high-intensity visualization against 2500+ sparring partners.",
                "Consistent aerobic conditioning and sleep protocol across 9-round GM norm events.",
            ],
            "dataFindings": [
                f"Required FIDE gain from current estimate (~{fide_est}): {max(0, 2500 - fide_est)} Elo plus 3 GM norms (2600+ TPR across >= 27 games).",
            ],
            "actionPlan": [
                "Build GM-grade opening preparation with Stockfish + cloud hardware targeting practical imbalance creation.",
                "Compete in strong GM norm round-robins and 2500+ average-rating international Swiss opens.",
                "Eliminate technical inaccuracies in equal and slightly better endgames to grind 2400-2550 opponents.",
                "Maintain full-time or semi-pro tournament calendar (60-90 FIDE classical games/year) with dedicated second/coach.",
            ],
            "weeklyRoutine": [
                "20-30 hours/week: opponent-specific prep, deep endgame research, high-intensity calculation, and physical conditioning.",
            ],
            "exitCriteria": [
                "Score 3 FIDE GM norms (2600+ performance rating, meeting federation and GM-opponent quotas).",
                "Reach 2500+ FIDE classical rating to earn the Grandmaster title.",
            ],
        },
    ]

    return {
        "currentSnapshot": {
            "primaryPerf": primary_perf,
            "blitzRating": blitz_r,
            "rapidRating": rapid_r,
            "bulletRating": bullet_r,
            "puzzleRating": puzzle_r,
            "estimatedFideEquivalent": fide_est,
            "rapidBlitzGap": rapid_blitz_gap,
            "diagnosisHeadline": diagnosis_headline,
            "topLeaksRanked": top_leaks_ranked,
        },
        "stages": stages,
    }


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def probe_engine_name(sf_path: Path) -> str:
    try:
        eng = open_stockfish(str(sf_path), hash_mb=16)
        name = str(eng.id.get("name") or "Stockfish 19")
        eng.quit()
        return name
    except Exception:
        return "Stockfish 19"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Resumable 2-pass Stockfish 19 + full-career Lichess analyzer."
    )
    p.add_argument("--user", default="", help="Lichess username (required unless --enrich-only is set)")
    p.add_argument(
        "--enrich-only",
        default="",
        help="Path to an existing <user>-analysis.json to enrich drills in place without Lichess API or Stockfish",
    )
    p.add_argument(
        "--data-dir",
        default="",
        help="Folder containing profile.json, rating_history.json, games.ndjson",
    )
    p.add_argument(
        "--out-dir",
        default="",
        help="Output folder for <user>-analysis.json and <user>-games.json",
    )
    p.add_argument(
        "--stockfish",
        default="",
        help="Path to Stockfish 19 binary (auto-detected if omitted)",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=max(1, os.cpu_count() or 2),
        help="Number of Stockfish worker processes",
    )
    p.add_argument(
        "--pass1-nodes",
        type=int,
        default=800,
        help="Stockfish Pass 1 node budget per evaluated position (default: 800)",
    )
    p.add_argument(
        "--pass2-depth",
        type=int,
        default=16,
        help="Stockfish Pass 2 search depth for critical drills (default: 16)",
    )
    p.add_argument(
        "--pass2-multipv",
        type=int,
        default=3,
        help="Stockfish Pass 2 MultiPV lines per drill (default: 3)",
    )
    p.add_argument(
        "--max-drills",
        type=int,
        default=120,
        help="Maximum Pass 2 deep-analyzed drills (default: 120)",
    )
    p.add_argument(
        "--max-games",
        type=int,
        default=0,
        help="Cap number of games analyzed (0 = ALL games)",
    )
    p.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume Pass 1 from <data-dir>/sf_pass1_cache.jsonl (default: True)",
    )
    p.add_argument(
        "--skip-download",
        action="store_true",
        help="Use existing files in --data-dir without hitting Lichess API",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.enrich_only:
        return enrich_analysis_file(Path(args.enrich_only))
    if not args.user.strip():
        raise SystemExit("Error: --user is required unless --enrich-only is provided.")
    t_start = time.monotonic()

    username = args.user.strip()
    data_dir = Path(args.data_dir) if args.data_dir else Path("out/lichess-learning") / username / "data"
    out_dir = Path(args.out_dir) if args.out_dir else Path("out/lichess-learning")
    sf_path = detect_stockfish_path(args.stockfish or None)
    workers = max(1, int(args.workers))

    log(f"[Init] User={username} Stockfish={sf_path} Workers={workers}")
    profile_path, history_path, games_path = ensure_lichess_data(
        username=username,
        data_dir=data_dir,
        skip_download=bool(args.skip_download),
    )

    profile_raw = load_json_optional(profile_path)
    history_raw = load_json_optional(history_path)
    canon_username = str((profile_raw or {}).get("username") or username)

    games = load_games(games_path, canon_username, max_games=max(0, int(args.max_games)))
    log(f"[Load] Loaded {len(games)} standard games for {canon_username} from {games_path}")
    profile_obj, rating_history = build_profile_and_history(
        username, profile_raw, history_raw, games=games
    )
    canon_username = profile_obj["username"]

    engine_name = probe_engine_name(sf_path)
    cache_path = data_dir / "sf_pass1_cache.jsonl"

    pass1_map, total_positions = run_pass1(
        games=games,
        sf_path=sf_path,
        workers=workers,
        pass1_nodes=max(100, int(args.pass1_nodes)),
        cache_path=cache_path,
        resume=bool(args.resume),
    )

    # Merge game metadata + Pass 1 Stockfish analysis
    merged_games: list[dict[str, Any]] = []
    for g in games:
        p1 = pass1_map.get(g["id"])
        if p1 is None:
            continue
        merged_games.append({
            **g,
            "rawClocks": g.get("clocks"),
            "plies": p1["plies"],
            "eval_moves": p1["eval_moves"],
            "acc": p1["acc"],
            "acpl": p1["acpl"],
            "bl": p1["bl"],
            "mi": p1["mi"],
            "in": p1["in"],
            "maxAdv": p1["maxAdv"],
            "minAdv": p1["minAdv"],
            "evalM12": p1["evalM12"],
            "lastEval": p1.get("lastEval", p1["evalM12"]),
            "endgameType": p1["endgameType"],
            "endgameEntryEval": p1["endgameEntryEval"],
            "phases": p1["phases"],
            "clocks": p1["clocks"],
            "motifs": p1["motifs"],
            "candidates": p1["candidates"],
            "openingBlunder": p1.get("openingBlunder", False),
            "endgameBlunder": p1.get("endgameBlunder", False),
            "tacticalBlunder": p1.get("tacticalBlunder", False),
            "timeTroubleBlunder": p1.get("timeTroubleBlunder", False),
        })

    anchor_ts = max((g["ts"] for g in merged_games), default=int(time.time() * 1000))
    cutoff_12m = anchor_ts - (365 * 86400 * 1000)
    cutoff_90d = anchor_ts - (90 * 86400 * 1000)

    # Pass 2 deep analysis on top drills
    drill_candidates = select_drill_candidates(
        merged_games=merged_games,
        max_drills=max(0, int(args.max_drills)),
        anchor_ts=anchor_ts,
    )
    drills = run_pass2(
        candidates=drill_candidates,
        sf_path=sf_path,
        workers=workers,
        depth=max(6, int(args.pass2_depth)),
        multipv=max(1, int(args.pass2_multipv)),
        max_drills=max(0, int(args.max_drills)),
    )

    # Build all 8 required slices
    log("[Aggregate] Computing slices, opening trees, elo leaks, and GM roadmap...")
    slice_filters: dict[str, list[dict[str, Any]]] = {
        "all": merged_games,
        "blitz": [g for g in merged_games if g["perf"] == "blitz"],
        "bullet": [g for g in merged_games if g["perf"] == "bullet"],
        "rapid": [g for g in merged_games if g["perf"] == "rapid"],
        "recent_12m": [g for g in merged_games if g["ts"] >= cutoff_12m],
        "recent_90d": [g for g in merged_games if g["ts"] >= cutoff_90d],
        "white": [g for g in merged_games if g["color"] == "white"],
        "black": [g for g in merged_games if g["color"] == "black"],
    }
    slices = {k: aggregate_slice(v) for k, v in slice_filters.items()}
    all_elo_leaks = (slices.get("all") or {}).get("eloLeaks")
    for d in drills:
        enrich_drill_diagnostics(d, elo_leaks=all_elo_leaks)
    gm_roadmap = build_gm_roadmap(profile_obj, slices)

    analysis_payload = {
        "schemaVersion": SCHEMA_VERSION,
        "generatedAt": datetime.now(tz=UTC_TZ).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "username": canon_username,
        "engine": {
            "name": engine_name,
            "pass1Nodes": int(args.pass1_nodes),
            "pass2Depth": int(args.pass2_depth),
            "pass2Multipv": int(args.pass2_multipv),
            "gamesAnalyzed": len(merged_games),
            "positionsEvaluated": total_positions,
        },
        "profile": profile_obj,
        "ratingHistory": rating_history,
        "slices": slices,
        "drills": drills,
        "gmRoadmap": gm_roadmap,
    }

    # Build compact <user>-games.json sorted newest-first
    newest_first = sorted(merged_games, key=lambda x: x["ts"], reverse=True)
    games_columns = [
        "id", "ts", "perf", "color", "res", "term",
        "myR", "oppR", "opp", "eco", "opening", "plies",
        "acc", "acpl", "bl", "mi", "in", "maxAdv", "minAdv", "evalM12",
    ]
    res_map = {"W": "win", "D": "draw", "L": "loss"}
    games_rows = [
        [
            g["id"],
            g["ts"],
            g["perf"],
            g["color"],
            res_map.get(g["res"], g["res"]),
            g["term"],
            g["myR"],
            g["oppR"],
            g["opp"],
            g["eco"],
            g["opening"],
            g["plies"],
            g["acc"],
            g["acpl"],
            g["bl"],
            g["mi"],
            g["in"],
            g["maxAdv"],
            g["minAdv"],
            g["evalM12"],
        ]
        for g in newest_first
    ]
    games_payload = {
        "columns": games_columns,
        "rows": games_rows,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    user_file_stem = username.lower()
    analysis_out = out_dir / f"{user_file_stem}-analysis.json"
    games_out = out_dir / f"{user_file_stem}-games.json"
    atomic_write_json(analysis_out, analysis_payload, compact=False)
    atomic_write_json(games_out, games_payload, compact=True)

    elapsed = time.monotonic() - t_start
    log(
        f"[Done] Wrote {analysis_out} and {games_out} "
        f"({len(merged_games)} games, {len(drills)} drills) in {format_duration(elapsed)}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
