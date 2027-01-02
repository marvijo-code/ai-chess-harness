#!/usr/bin/env python3
"""Extract a clean, quiet Texel tuning dataset from a Lichess GM PGN.gz file.

Outputs pipe-delimited rows:
    <fen>|<eval_cp_white_pov>|<result_white_pov>|<game_idx>

Sampling is bounded per game so all games are represented evenly, and game_idx
enables leak-free train/validation splits by game.
"""

from __future__ import annotations

import argparse
import gzip
import multiprocessing as mp
import re
import sys
import time
from typing import Iterable

import chess

TOKEN_RE = re.compile(
    r"(O-O-O[+#]?|O-O[+#]?|[PNBRQK]?[a-h]?[1-8]?x?[a-h][1-8](?:=[NBRQ])?[+#]?)"
    r"[!?]*(?:\s*\{([^}]*)\})?"
)
EVAL_RE = re.compile(r"\[%eval\s+([^\]]+)\]")

RESULT_MAP = {
    "1-0": "1.0",
    "0-1": "0.0",
    "1/2-1/2": "0.5",
}


def iter_raw_games(pgn_gz_path: str) -> Iterable[tuple[int, str, str]]:
    """Yield (game_idx, result_str, movetext) for Standard games with known result."""
    game_idx = 0
    headers: dict[str, str] = {}
    moves_parts: list[str] = []
    in_moves = False

    def emit():
        nonlocal game_idx
        if not headers or not moves_parts:
            return None
        res = RESULT_MAP.get(headers.get("Result", ""))
        variant = headers.get("Variant", "Standard")
        if res is None or variant != "Standard":
            return None
        movetext = " ".join(moves_parts)
        if "[%eval" not in movetext:
            return None
        idx = game_idx
        game_idx += 1
        return (idx, res, movetext)

    with gzip.open(pgn_gz_path, "rt", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                if in_moves:
                    item = emit()
                    if item is not None:
                        yield item
                    headers = {}
                    moves_parts = []
                    in_moves = False
                continue
            if line.startswith("[") and not in_moves:
                sp = line.find(" ")
                if sp > 1 and line.endswith('"]'):
                    key = line[1:sp]
                    val = line[sp + 2 : -2]
                    headers[key] = val
            else:
                in_moves = True
                moves_parts.append(line)

    if in_moves:
        item = emit()
        if item is not None:
            yield item


def process_chunk(args: tuple[list[tuple[int, str, str]], int, int, int]) -> tuple[list[str], int, int]:
    """Replay a chunk of games and return quiet sampled rows."""
    games, min_ply, max_cp, max_per_game = args
    out_rows: list[str] = []
    parse_errors = 0
    total_candidates = 0

    for game_idx, res_str, movetext in games:
        tokens = TOKEN_RE.findall(movetext)
        if len(tokens) <= min_ply + 1:
            continue

        board = chess.Board()
        candidates: list[tuple[str, int]] = []
        n_tok = len(tokens)

        for ply_idx in range(n_tok):
            san, comment = tokens[ply_idx]
            try:
                move = board.parse_san(san)
            except Exception:
                parse_errors += 1
                break
            board.push(move)

            ply_num = ply_idx + 1
            if ply_num < min_ply or ply_idx + 1 >= n_tok:
                continue
            if not comment:
                continue
            m_eval = EVAL_RE.search(comment)
            if not m_eval:
                continue
            ev_txt = m_eval.group(1).strip()
            if not ev_txt or ev_txt[0] == "#":
                continue
            try:
                ev_cp = int(round(float(ev_txt) * 100.0))
            except ValueError:
                continue
            if abs(ev_cp) > max_cp:
                continue

            # Quiet filter: not in check, and next played move is not a capture or promotion
            if board.is_check():
                continue
            next_san = tokens[ply_idx + 1][0]
            if "x" in next_san or "=" in next_san:
                continue

            candidates.append((board.fen(), ev_cp))

        total_candidates += len(candidates)
        if not candidates:
            continue

        if len(candidates) <= max_per_game:
            chosen = candidates
        else:
            # Evenly spaced deterministic sampling across the game's phases
            n = len(candidates)
            chosen = [candidates[(i * (n - 1)) // (max_per_game - 1)] for i in range(max_per_game)]

        for fen, ev_cp in chosen:
            out_rows.append(f"{fen}|{ev_cp}|{res_str}|{game_idx}\n")

    return out_rows, parse_errors, total_candidates


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract quiet GM positions for Texel tuning.")
    ap.add_argument("--pgn", required=True, help="Input .pgn.gz file with [%eval] comments")
    ap.add_argument("--out", required=True, help="Output .epd file path")
    ap.add_argument("--min-ply", type=int, default=10, help="Skip plies before this")
    ap.add_argument("--max-cp", type=int, default=1500, help="Skip positions with |eval_cp| > max_cp")
    ap.add_argument("--max-per-game", type=int, default=26, help="Max sampled positions per game")
    ap.add_argument("--max-samples", type=int, default=0, help="Optional cap on total sampled positions (0 = all)")
    ap.add_argument("--workers", type=int, default=2, help="Worker processes (<= 2)")
    ap.add_argument("--max-games", type=int, default=0, help="Optional cap on games (0 = all)")
    args = ap.parse_args()

    t0 = time.monotonic()
    chunk_size = 250
    chunks: list[tuple[list[tuple[int, str, str]], int, int, int]] = []
    cur: list[tuple[int, str, str]] = []
    total_games = 0

    for item in iter_raw_games(args.pgn):
        cur.append(item)
        total_games += 1
        if len(cur) >= chunk_size:
            chunks.append((cur, args.min_ply, args.max_cp, args.max_per_game))
            cur = []
        if args.max_games > 0 and total_games >= args.max_games:
            break
    if cur:
        chunks.append((cur, args.min_ply, args.max_cp, args.max_per_game))

    t_read = time.monotonic()
    print(
        f"Loaded {total_games} eval-annotated games in {t_read - t0:.2f}s ({len(chunks)} chunks)",
        flush=True,
    )

    total_written = 0
    total_errors = 0
    total_candidates = 0
    workers = max(1, min(args.workers, 2))

    with open(args.out, "w", encoding="utf-8") as fout:
        if workers == 1:
            for ch in chunks:
                rows, errs, cands = process_chunk(ch)
                if args.max_samples > 0 and total_written + len(rows) > args.max_samples:
                    rows = rows[: args.max_samples - total_written]
                fout.writelines(rows)
                total_written += len(rows)
                total_errors += errs
                total_candidates += cands
                if args.max_samples > 0 and total_written >= args.max_samples:
                    break
        else:
            with mp.Pool(processes=workers) as pool:
                for rows, errs, cands in pool.imap(process_chunk, chunks):
                    if args.max_samples > 0 and total_written + len(rows) > args.max_samples:
                        rows = rows[: args.max_samples - total_written]
                    fout.writelines(rows)
                    total_written += len(rows)
                    total_errors += errs
                    total_candidates += cands
                    if args.max_samples > 0 and total_written >= args.max_samples:
                        pool.terminate()
                        break

    dt = time.monotonic() - t0
    print(
        f"Done in {dt:.2f}s: games={total_games} quiet_candidates={total_candidates} "
        f"sampled={total_written} parse_errors={total_errors} out={args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
