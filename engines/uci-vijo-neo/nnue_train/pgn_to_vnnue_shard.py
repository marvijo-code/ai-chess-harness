#!/usr/bin/env python3
"""Convert GM/master PGN archives with [%eval ...] annotations to 32-byte .bin shards.

Emits packed 32-byte VijoTrainSample records matching engines/uci-vijo-neo/nnue_train/format.py
and datagen.cpp:
  occ:    uint64 (bitboard of occupied squares, a1=0..h8=63)
  pieces: uint8[16] (4-bit nibbles in occ LSB order: 0..5 White P..K, 6..11 Black P..K)
  score:  int16 (White-POV centipawns; format.unpack_samples_csr converts to STM-POV score_stm)
  wdl:    uint8 (0=Black win, 1=Draw, 2=White win; format.unpack_samples_csr converts to wdl_stm)
  stm:    uint8 (0=White, 1=Black)
  ply:    uint8 (game ply clamped 0..255)
  flags:  uint8 (0)
  extra:  uint16 (0)

Supports .pgn, .pgn.gz, and .pgn.zst inputs and works with both python-chess v1 and v2.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import format as vfmt  # noqa: E402

_SAMPLE_STRUCT = struct.Struct("<Q16shBBBBH")
assert _SAMPLE_STRUCT.size == vfmt.SAMPLE_SIZE == 32

_PGN_EVAL_RE = re.compile(r"\[%eval\s+([^\]]+)\]")


def parse_pgn_eval_cp(comment: str | None) -> int | None:
    """Parse a Lichess PGN [%eval ...] comment into White-POV centipawns.

    Pawn evals are clamped to [-20000, 20000]. Mate scores map to:
      #N / +#N  -> +29000 - min(abs(N), 500)
      #-N / -#N -> -29000 + min(abs(N), 500)
    """
    if not comment:
        return None
    m = _PGN_EVAL_RE.search(comment)
    if m is None:
        return None
    raw = m.group(1).strip()
    if not raw:
        return None
    if "#" in raw:
        if raw.startswith("#"):
            rest = raw[1:].strip()
            neg = rest.startswith("-")
            num_s = rest[1:] if rest[:1] in ("+", "-") else rest
        elif raw.startswith("-#") or raw.startswith("+#"):
            neg = raw.startswith("-#")
            num_s = raw[2:].strip()
        else:
            return None
        if not num_s or not num_s.isdigit():
            return None
        mate_plies = min(int(num_s), 500)
        return (-29000 + mate_plies) if neg else (29000 - mate_plies)
    try:
        pawns = float(raw)
    except ValueError:
        return None
    if not math.isfinite(pawns):
        return None
    cp = int(round(pawns * 100.0))
    return max(-20000, min(20000, cp))


def _node_comment_text(node: Any) -> str:
    """Read node comment across python-chess v1 (node.comment) and v2 (node.comments)."""
    comment = getattr(node, "comment", None)
    if isinstance(comment, str) and comment:
        return comment
    comments = getattr(node, "comments", None)
    if comments:
        if isinstance(comments, str):
            return comments
        return " ".join(str(c) for c in comments if c)
    return ""


def _parse_header_elo(value: str | None) -> int | None:
    if not value:
        return None
    try:
        return int(value.strip())
    except ValueError:
        return None


def _open_pgn_text(path: Path) -> Iterator[io.TextIOBase]:
    """Yield text stream for .pgn, .pgn.gz, or .pgn.zst."""
    suffix = path.suffix.lower()
    if suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            yield fh
        return
    if suffix == ".zst":
        try:
            import zstandard  # type: ignore

            with path.open("rb") as fh:
                dctx = zstandard.ZstdDecompressor()
                with dctx.stream_reader(fh) as reader:
                    yield io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
            return
        except ImportError:
            zstd_bin = shutil.which("zstd")
            if not zstd_bin:
                raise RuntimeError("Need either 'zstandard' Python package or 'zstd' CLI to read .pgn.zst")
            proc = subprocess.Popen([zstd_bin, "-dc", str(path)], stdout=subprocess.PIPE)
            assert proc.stdout is not None
            try:
                yield io.TextIOWrapper(proc.stdout, encoding="utf-8", errors="replace")
            finally:
                proc.stdout.close()
                proc.wait()
            return
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        yield fh


def pack_board_sample(board: Any, white_score_cp: int, white_wdl: int, ply: int) -> bytes:
    """Pack a python-chess Board into a 32-byte VijoTrainSample binary record.

    white_score_cp is White-POV centipawns; format.unpack_samples_csr() flips it for stm==1
    to yield STM-POV score_stm for NNUE training.
    """
    occ = int(board.occupied)
    pieces = bytearray(16)
    black_bb = int(board.occupied_co[False])
    pawns = int(board.pawns)
    knights = int(board.knights)
    bishops = int(board.bishops)
    rooks = int(board.rooks)
    queens = int(board.queens)

    bb = occ
    idx = 0
    while bb and idx < 32:
        lsb = bb & -bb
        bb ^= lsb
        if lsb & pawns:
            pt = 0
        elif lsb & knights:
            pt = 1
        elif lsb & bishops:
            pt = 2
        elif lsb & rooks:
            pt = 3
        elif lsb & queens:
            pt = 4
        else:
            pt = 5
        nib = pt + (6 if (lsb & black_bb) else 0)
        if (idx & 1) == 0:
            pieces[idx >> 1] = nib
        else:
            pieces[idx >> 1] |= nib << 4
        idx += 1

    clamped_cp = max(-30000, min(30000, int(white_score_cp)))
    stm = 0 if board.turn else 1
    clamped_ply = max(0, min(255, int(ply)))
    return _SAMPLE_STRUCT.pack(occ, bytes(pieces), clamped_cp, int(white_wdl), stm, clamped_ply, 0, 0)


def convert_pgns_to_vnnue_shard(
    pgn_paths: list[Path],
    out_path: Path,
    min_ply: int = 8,
    max_abs_cp: int = 1500,
    skip_checks: bool = True,
    skip_captures: bool = True,
    max_samples: int = 1_000_000,
    max_per_game: int = 40,
    min_mover_elo: int = 2400,
    min_elo: int = 0,
    max_blunder_cp: int = 150,
    seed: int = 42,
    progress_every: int = 500,
) -> dict[str, Any]:
    """Parse PGN files with [%eval ...] comments into a shuffled 32-byte .bin shard."""
    import chess
    import chess.pgn

    t0 = time.time()
    rng = random.Random(seed)
    buf = bytearray()
    total_collected = 0
    cap_samples = int(max_samples) if int(max_samples) > 0 else 0

    games_seen = 0
    games_used = 0
    games_without_eval = 0
    skipped_elo = 0
    skipped_no_eval = 0
    skipped_abs_cp = 0
    skipped_checks = 0
    skipped_captures = 0
    skipped_blunder = 0
    stm_white_count = 0
    stm_black_count = 0

    for pgn_path in pgn_paths:
        if not pgn_path.is_file():
            raise FileNotFoundError(f"PGN file not found: {pgn_path}")
        for stream in _open_pgn_text(pgn_path):
            while cap_samples == 0 or total_collected < cap_samples:
                game = chess.pgn.read_game(stream)
                if game is None:
                    break
                games_seen += 1

                if progress_every > 0 and (games_seen % progress_every) == 0:
                    print(
                        f"[pgn_to_vnnue] games_seen={games_seen} games_used={games_used} "
                        f"samples={total_collected} elapsed={time.time() - t0:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )

                res_str = game.headers.get("Result", "*")
                if res_str == "1-0":
                    white_wdl = 2
                elif res_str == "0-1":
                    white_wdl = 0
                elif res_str == "1/2-1/2":
                    white_wdl = 1
                else:
                    continue

                w_elo = _parse_header_elo(game.headers.get("WhiteElo"))
                b_elo = _parse_header_elo(game.headers.get("BlackElo"))
                if min_mover_elo > 0:
                    w_ok = w_elo is not None and w_elo >= min_mover_elo
                    b_ok = b_elo is not None and b_elo >= min_mover_elo
                    if not w_ok and not b_ok:
                        skipped_elo += 1
                        continue
                elif min_elo > 0:
                    if w_elo is None or b_elo is None or w_elo < min_elo or b_elo < min_elo:
                        skipped_elo += 1
                        continue

                nodes = list(game.mainline())
                if len(nodes) <= min_ply:
                    continue

                board = game.board()
                prev_eval_white_cp: int | None = None
                game_has_eval = False
                game_records: list[tuple[bytes, int]] = []

                for ply, node in enumerate(nodes):
                    mv = node.move
                    stm_black = board.turn == chess.BLACK
                    post_eval_white_cp = parse_pgn_eval_cp(_node_comment_text(node))
                    if post_eval_white_cp is not None:
                        game_has_eval = True
                    if post_eval_white_cp == 29000 and stm_black:
                        board.push(mv)
                        if board.is_checkmate():
                            post_eval_white_cp = -29000
                        board.pop()

                    if ply >= min_ply:
                        if prev_eval_white_cp is None:
                            skipped_no_eval += 1
                        else:
                            keep = True
                            if min_mover_elo > 0:
                                mover_elo = b_elo if stm_black else w_elo
                                if mover_elo is None or mover_elo < min_mover_elo:
                                    skipped_elo += 1
                                    keep = False

                            if keep and max_abs_cp > 0 and abs(prev_eval_white_cp) > max_abs_cp:
                                skipped_abs_cp += 1
                                keep = False

                            if keep and skip_checks and board.is_check():
                                skipped_checks += 1
                                keep = False

                            if keep and skip_captures and (board.is_capture(mv) or mv.promotion is not None):
                                skipped_captures += 1
                                keep = False

                            if keep and max_blunder_cp > 0 and post_eval_white_cp is not None:
                                stm_prev_cp = -prev_eval_white_cp if stm_black else prev_eval_white_cp
                                stm_post_cp = -post_eval_white_cp if stm_black else post_eval_white_cp
                                if (
                                    stm_prev_cp > -600
                                    and stm_post_cp < 600
                                    and (stm_prev_cp - stm_post_cp) > max_blunder_cp
                                ):
                                    skipped_blunder += 1
                                    keep = False

                            if keep and board.occupied.bit_count() <= 32:
                                rec = pack_board_sample(board, prev_eval_white_cp, white_wdl, ply)
                                game_records.append((rec, 1 if stm_black else 0))

                    prev_eval_white_cp = post_eval_white_cp
                    board.push(mv)

                if not game_has_eval:
                    games_without_eval += 1
                    continue
                if not game_records:
                    continue

                games_used += 1
                if max_per_game > 0 and len(game_records) > max_per_game:
                    game_records = rng.sample(game_records, max_per_game)
                if cap_samples > 0 and total_collected + len(game_records) > cap_samples:
                    game_records = game_records[: cap_samples - total_collected]

                for rec, stm_flag in game_records:
                    buf.extend(rec)
                    if stm_flag == 0:
                        stm_white_count += 1
                    else:
                        stm_black_count += 1
                total_collected += len(game_records)

            if cap_samples > 0 and total_collected >= cap_samples:
                break

    if total_collected == 0:
        raise ValueError("Extracted 0 valid [%eval ...] NNUE samples from provided PGNs")

    arr = np.frombuffer(buf, dtype=vfmt.SAMPLE_DTYPE).copy()
    np_rng = np.random.default_rng(seed)
    np_rng.shuffle(arr)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")
    arr.tofile(tmp_path)
    os.replace(tmp_path, out_path)

    file_bytes = out_path.stat().st_size
    assert file_bytes == total_collected * vfmt.SAMPLE_SIZE

    return {
        "ok": True,
        "out_path": str(out_path),
        "samples": total_collected,
        "bytes": file_bytes,
        "games_seen": games_seen,
        "games_used": games_used,
        "games_without_eval": games_without_eval,
        "stm_white": stm_white_count,
        "stm_black": stm_black_count,
        "skipped_elo": skipped_elo,
        "skipped_no_eval": skipped_no_eval,
        "skipped_abs_cp": skipped_abs_cp,
        "skipped_checks": skipped_checks,
        "skipped_captures": skipped_captures,
        "skipped_blunder": skipped_blunder,
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Convert GM/master .pgn/.pgn.gz/.pgn.zst with [%eval ...] to 32-byte NNUE v1 .bin shard"
    )
    p.add_argument(
        "pgn_pos",
        nargs="*",
        type=Path,
        help="Optional positional input .pgn/.pgn.gz/.pgn.zst paths",
    )
    p.add_argument(
        "--pgn",
        "--pgns",
        dest="pgn",
        nargs="+",
        type=Path,
        default=[],
        help="Input .pgn, .pgn.gz, or .pgn.zst archive(s)",
    )
    p.add_argument("--out", type=Path, required=True, help="Output 32-byte VijoTrainSample .bin path")
    p.add_argument("--min-ply", type=int, default=8, help="Minimum game ply to sample (default: 8)")
    p.add_argument("--max-abs-cp", type=int, default=1500, help="Skip |eval| > N cp (default: 1500, 0 disables)")
    p.add_argument(
        "--skip-checks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip positions where side to move is in check (default: True)",
    )
    p.add_argument(
        "--skip-captures",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip positions where the played move is a capture or promotion (default: True)",
    )
    p.add_argument(
        "--max-samples",
        type=int,
        default=1_000_000,
        help="Maximum samples to emit (default: 1000000, 0 = all)",
    )
    p.add_argument(
        "--max-per-game",
        type=int,
        default=40,
        help="Maximum randomly subsampled positions per game (default: 40, 0 = all)",
    )
    p.add_argument(
        "--min-mover-elo",
        type=int,
        default=2400,
        help="Minimum Elo of side-to-move player (default: 2400, 0 disables)",
    )
    p.add_argument(
        "--min-elo",
        type=int,
        default=0,
        help="Minimum White and Black Elo when --min-mover-elo is 0 (default: 0)",
    )
    p.add_argument(
        "--max-blunder-cp",
        type=int,
        default=150,
        help="Skip moves whose STM eval drops more than N cp in non-decided positions (default: 150, 0 disables)",
    )
    p.add_argument("--seed", type=int, default=42, help="PRNG seed for subsampling and shuffle (default: 42)")
    p.add_argument(
        "--progress-every",
        type=int,
        default=500,
        help="Log progress to stderr every N games (default: 500, 0 = quiet)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    pgn_paths = list(args.pgn_pos) + list(args.pgn)
    if not pgn_paths:
        print("Error: provide at least one PGN file via --pgn or positional arguments", file=sys.stderr)
        return 2
    info = convert_pgns_to_vnnue_shard(
        pgn_paths=pgn_paths,
        out_path=args.out,
        min_ply=args.min_ply,
        max_abs_cp=args.max_abs_cp,
        skip_checks=args.skip_checks,
        skip_captures=args.skip_captures,
        max_samples=args.max_samples,
        max_per_game=args.max_per_game,
        min_mover_elo=args.min_mover_elo,
        min_elo=args.min_elo,
        max_blunder_cp=args.max_blunder_cp,
        seed=args.seed,
        progress_every=args.progress_every,
    )
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
