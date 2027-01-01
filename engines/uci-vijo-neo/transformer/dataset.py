#!/usr/bin/env python3
"""Dataset builder & loader for uci-vijo-neo 64-Square Chess Transformer (.vds shards).

Supports:
1. Lichess Elite / Master PGN archives (.pgn or .pgn.zst) with Elo filtering.
2. Optional UCI engine labeling (uci-vijo-neo self-play or Stockfish evaluation-only,
   STRICTLY training-only, NEVER at runtime) for search_cp + top-3 soft policy targets.
3. Fast local --smoke-generate mode for tiny <= 4,000-sample verification shards.

Binary shard format: VIJODS01 (16-byte header + N * 84-byte fixed VtfSample records).
All board squares & move indices are stored already normalized to side-to-move POV!
"""

from __future__ import annotations

import argparse
import io
import json
import math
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

import format as vtf_fmt  # noqa: E402

VDS_MAGIC = b"VIJODS01"
VDS_HEADER_FMT = "<8sQ"
VDS_HEADER_SIZE = struct.calcsize(VDS_HEADER_FMT)  # 16 bytes

# VtfSample: 84 bytes fixed
#   pieces[64]:     uint8 (0=empty, 1..6 friendly P..K, 7..12 enemy P..K, STM POV)
#   ep_rel_sq:      uint8 (0..63 or 64=none)
#   castling_rel:   uint8 (bit0=usK, bit1=usQ, bit2=themK, bit3=themQ)
#   rule50:         uint8 (0..100)
#   wdl_class:      uint8 (0=Loss, 1=Draw, 2=Win from STM POV)
#   best_policy:    uint16 (0..4167 STM POV)
#   search_cp:      int16 (-30000..30000 STM POV; 32767 = unset)
#   moves_left:     uint16 (remaining plies to end of game)
#   top_k_idx[3]:   uint16[3] (65535 = unused)
#   top_k_prob[3]:  uint8[3] (0..255 quantized probs)
#   reserved:       uint8 (0)
SAMPLE_FMT = "<64sBBBBHhH3H3BB"
SAMPLE_SIZE = struct.calcsize(SAMPLE_FMT)
assert SAMPLE_SIZE == 84
SEARCH_CP_UNSET = 32767
TOP_K_UNUSED = 65535

SAMPLE_DTYPE = np.dtype(
    [
        ("pieces", "u1", (64,)),
        ("ep_rel_sq", "u1"),
        ("castling_rel", "u1"),
        ("rule50", "u1"),
        ("wdl_class", "u1"),
        ("best_policy", "<u2"),
        ("search_cp", "<i2"),
        ("moves_left", "<u2"),
        ("top_k_idx", "<u2", (3,)),
        ("top_k_prob", "u1", (3,)),
        ("reserved", "u1"),
    ]
)
assert SAMPLE_DTYPE.itemsize == SAMPLE_SIZE


def pack_sample_from_fen(
    fen: str,
    best_move_uci: str,
    wdl_class: int,
    moves_left: int,
    search_cp: int = SEARCH_CP_UNSET,
    top_k: list[tuple[str, float]] | None = None,
) -> bytes:
    """Encode a FEN + target move/WDL/MLH/top-K into an 84-byte VtfSample record."""
    parts = fen.strip().split()
    board_str, stm_str, castle_str, ep_str = parts[0], parts[1], parts[2], parts[3]
    halfmove = min(max(int(parts[4]) if len(parts) >= 5 else 0, 0), 100)
    stm_black = stm_str.lower() == "b"
    stm_color = 1 if stm_black else 0

    pieces = bytearray(64)
    ranks = board_str.split("/")
    for fen_r, rank_str in enumerate(ranks):
        r = 7 - fen_r
        f = 0
        for ch in rank_str:
            if "1" <= ch <= "8":
                f += ord(ch) - ord("0")
            else:
                p_col, p_type = vtf_fmt._PIECE_CHAR_MAP[ch]
                rel_sq = vtf_fmt.relative_square((r << 3) | f, stm_black)
                pieces[rel_sq] = (p_type + 1) if p_col == stm_color else (7 + p_type)
                f += 1

    ep_rel = 64
    if ep_str != "-" and len(ep_str) == 2:
        ep_rel = vtf_fmt.relative_square(vtf_fmt.parse_square_name(ep_str), stm_black)

    wk = 1 if "K" in castle_str else 0
    wq = 1 if "Q" in castle_str else 0
    bk = 1 if "k" in castle_str else 0
    bq = 1 if "q" in castle_str else 0
    if not stm_black:
        castle_rel = wk | (wq << 1) | (bk << 2) | (bq << 3)
    else:
        castle_rel = bk | (bq << 1) | (wk << 2) | (wq << 3)

    best_idx = vtf_fmt.move_uci_to_policy_index(best_move_uci, stm_black)
    cp_val = SEARCH_CP_UNSET if search_cp == SEARCH_CP_UNSET else max(-30000, min(30000, int(search_cp)))
    ml_val = max(1, min(65535, int(moves_left)))

    tk_idx = [TOP_K_UNUSED, TOP_K_UNUSED, TOP_K_UNUSED]
    tk_prob = [0, 0, 0]
    if top_k:
        cleaned: list[tuple[int, float]] = []
        for mv_u, pr in top_k[:3]:
            if pr > 0.0:
                cleaned.append((vtf_fmt.move_uci_to_policy_index(mv_u, stm_black), float(pr)))
        total_p = sum(p for _, p in cleaned)
        if total_p > 0.0:
            rem = 255
            for i, (m_idx, pr) in enumerate(cleaned):
                q_p = min(rem, max(1, int(round((pr / total_p) * 255.0))))
                tk_idx[i] = m_idx
                tk_prob[i] = q_p
                rem -= q_p
                if rem <= 0:
                    break

    return struct.pack(
        SAMPLE_FMT,
        bytes(pieces),
        ep_rel,
        castle_rel,
        halfmove,
        max(0, min(2, int(wdl_class))),
        best_idx,
        cp_val,
        ml_val,
        tk_idx[0],
        tk_idx[1],
        tk_idx[2],
        tk_prob[0],
        tk_prob[1],
        tk_prob[2],
        0,
    )


def write_vds_shard(path: Path, records: list[bytes]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack(VDS_HEADER_FMT, VDS_MAGIC, len(records)))
        for rec in records:
            f.write(rec)
    tmp.replace(path)
    return {"path": str(path), "samples": len(records), "bytes": path.stat().st_size}


def load_vds_shards(paths: list[Path], max_samples: int = 0) -> np.ndarray:
    """Load one or more .vds shards into a structured NumPy array."""
    arrays: list[np.ndarray] = []
    total = 0
    for p in paths:
        raw = p.read_bytes()
        if len(raw) < VDS_HEADER_SIZE:
            raise ValueError(f"Shard too small: {p}")
        magic, count = struct.unpack(VDS_HEADER_FMT, raw[:VDS_HEADER_SIZE])
        if magic != VDS_MAGIC:
            raise ValueError(f"Invalid shard magic in {p}: {magic!r}")
        expected = VDS_HEADER_SIZE + count * SAMPLE_SIZE
        if len(raw) < expected:
            raise ValueError(f"Truncated shard {p}: expected {expected}, got {len(raw)}")
        arr = np.frombuffer(raw, dtype=SAMPLE_DTYPE, count=count, offset=VDS_HEADER_SIZE)
        if max_samples > 0 and total + len(arr) > max_samples:
            arr = arr[: max_samples - total]
        arrays.append(arr.copy())
        total += len(arr)
        if max_samples > 0 and total >= max_samples:
            break
    if not arrays:
        return np.empty(0, dtype=SAMPLE_DTYPE)
    return np.concatenate(arrays, axis=0)


_COORD_RANK = (np.arange(64, dtype=np.float32) // 8) / 7.0
_COORD_FILE = (np.arange(64, dtype=np.float32) % 8) / 7.0


def samples_to_tokens_batch(batch: np.ndarray) -> np.ndarray:
    """Vectorized unpack of structured VtfSample batch -> (B, 64, 20) float32 tokens."""
    bsz = len(batch)
    tokens = np.zeros((bsz, 64, vtf_fmt.IN_FEATURES), dtype=np.float32)
    pieces = batch["pieces"]  # (B, 64) values 0..12
    for code in range(1, 13):
        tokens[:, :, code - 1] = (pieces == code).astype(np.float32)

    ep = batch["ep_rel_sq"]
    valid_ep = ep < 64
    if np.any(valid_ep):
        b_idx = np.nonzero(valid_ep)[0]
        tokens[b_idx, ep[valid_ep], 12] = 1.0

    castle = batch["castling_rel"]
    tokens[:, :, 13] = ((castle & 1) != 0).astype(np.float32)[:, None]
    tokens[:, :, 14] = ((castle & 2) != 0).astype(np.float32)[:, None]
    tokens[:, :, 15] = ((castle & 4) != 0).astype(np.float32)[:, None]
    tokens[:, :, 16] = ((castle & 8) != 0).astype(np.float32)[:, None]
    tokens[:, :, 17] = (np.minimum(batch["rule50"], 100).astype(np.float32) / 100.0)[:, None]
    tokens[:, :, 18] = _COORD_RANK[None, :]
    tokens[:, :, 19] = _COORD_FILE[None, :]
    return tokens


def _open_pgn_text(path: Path) -> Iterator[io.TextIOBase]:
    """Yield text stream for .pgn or .pgn.zst (supports zstandard pkg or zstd CLI)."""
    if path.suffix.lower() == ".zst":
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


class _UciLabeler:
    """Optional training-only UCI engine labeler (NEVER used at runtime!)."""

    def __init__(self, engine_path: str, depth: int = 8, multipv: int = 3, threads: int = 1) -> None:
        self.depth = max(1, int(depth))
        self.multipv = max(1, min(3, int(multipv)))
        self.proc = subprocess.Popen(
            [engine_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert self.proc.stdin and self.proc.stdout
        self._send("uci")
        self._wait_for("uciok")
        self._send(f"setoption name Threads value {max(1, threads)}")
        self._send(f"setoption name MultiPV value {self.multipv}")
        self._send("isready")
        self._wait_for("readyok")

    def _send(self, line: str) -> None:
        assert self.proc.stdin
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _wait_for(self, token: str) -> list[str]:
        assert self.proc.stdout
        lines: list[str] = []
        for raw in self.proc.stdout:
            s = raw.strip()
            lines.append(s)
            if s.startswith(token):
                break
        return lines

    def label_fen(self, fen: str) -> tuple[str | None, int, list[tuple[str, float]]]:
        self._send(f"position fen {fen}")
        self._send(f"go depth {self.depth}")
        lines = self._wait_for("bestmove")
        pv_scores: dict[int, tuple[str, int]] = {}
        best_move: str | None = None
        for ln in lines:
            if ln.startswith("bestmove "):
                parts = ln.split()
                if len(parts) >= 2 and parts[1] != "(none)":
                    best_move = parts[1]
            elif ln.startswith("info ") and " pv " in ln and " score " in ln:
                toks = ln.split()
                mpv = 1
                cp = 0
                mv = None
                i = 0
                while i < len(toks):
                    t = toks[i]
                    if t == "multipv" and i + 1 < len(toks):
                        mpv = int(toks[i + 1])
                        i += 2
                    elif t == "score" and i + 2 < len(toks):
                        kind, val = toks[i + 1], int(toks[i + 2])
                        cp = (30000 if val > 0 else -30000) if kind == "mate" else val
                        i += 3
                    elif t == "pv" and i + 1 < len(toks):
                        mv = toks[i + 1]
                        break
                    else:
                        i += 1
                if mv:
                    pv_scores[mpv] = (mv, cp)

        if not pv_scores:
            return best_move, SEARCH_CP_UNSET, []
        ordered = [pv_scores[k] for k in sorted(pv_scores.keys())[:3]]
        top_mv, top_cp = ordered[0]
        if best_move is None:
            best_move = top_mv
        # Softmax over centipawn differences with temperature 100 cp
        scores = np.array([s for _, s in ordered], dtype=np.float64)
        scores = (scores - np.max(scores)) / 100.0
        probs = np.exp(np.clip(scores, -20.0, 0.0))
        probs /= np.sum(probs)
        top_k = [(mv, float(p)) for (mv, _), p in zip(ordered, probs)]
        return best_move, int(top_cp), top_k

    def close(self) -> None:
        try:
            self._send("quit")
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


_PGN_EVAL_RE = re.compile(r"\[%eval\s+([^\]]+)\]")


def parse_pgn_eval_cp(comment: str | None) -> int | None:
    """Parse a Lichess PGN [%eval ...] comment into White-POV centipawns.

    Pawn evals are clamped to [-20000, 20000]. Mate scores map to:
      #N  -> +29000 - min(abs(N), 500)
      #-N -> -29000 + min(abs(N), 500)
      #0  -> +29000 (handled safely as mate)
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


def build_from_pgns(
    pgn_paths: list[Path],
    out_path: Path,
    max_samples: int = 200_000,
    min_elo: int = 2200,
    min_ply: int = 8,
    sample_every: int = 1,
    seed: int = 42,
    label_engine: str | None = None,
    label_depth: int = 6,
    min_mover_elo: int = 0,
    max_blunder_cp: int = 150,
    parse_pgn_evals: bool = True,
) -> dict[str, Any]:
    """Parse master .pgn / .pgn.zst files into a .vds training shard."""
    import chess
    import chess.pgn

    rng = random.Random(seed)
    records: list[bytes] = []
    games_seen = 0
    games_used = 0
    eval_tagged_samples = 0
    blunders_skipped = 0
    mover_elo_skipped = 0
    labeler = _UciLabeler(label_engine, depth=label_depth) if label_engine else None

    try:
        for pgn_path in pgn_paths:
            for stream in _open_pgn_text(pgn_path):
                while len(records) < max_samples:
                    game = chess.pgn.read_game(stream)
                    if game is None:
                        break
                    games_seen += 1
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
                            nodes_skip = list(game.mainline())
                            total_skip = len(nodes_skip)
                            if total_skip >= min_ply + 4:
                                for ply_idx in range(min_ply, total_skip):
                                    if sample_every <= 1 or (ply_idx % sample_every) == 0:
                                        mover_elo_skipped += 1
                            continue
                    elif min_elo > 0:
                        if w_elo is None or b_elo is None or w_elo < min_elo or b_elo < min_elo:
                            continue

                    nodes = list(game.mainline())
                    total_plies = len(nodes)
                    if total_plies < min_ply + 4:
                        continue

                    games_used += 1
                    board = game.board()
                    prev_eval_white_cp: int | None = None
                    if parse_pgn_evals:
                        first_eval = parse_pgn_eval_cp(_node_comment_text(nodes[0]))
                        if first_eval is not None:
                            prev_eval_white_cp = 20

                    for ply, node in enumerate(nodes):
                        mv = node.move
                        stm_black = board.turn == chess.BLACK
                        post_eval_white_cp = parse_pgn_eval_cp(_node_comment_text(node)) if parse_pgn_evals else None
                        if post_eval_white_cp == 29000 and stm_black:
                            board.push(mv)
                            if board.is_checkmate():
                                post_eval_white_cp = -29000
                            board.pop()

                        if ply >= min_ply and (sample_every <= 1 or (ply % sample_every) == 0):
                            if len(records) >= max_samples:
                                break
                            if min_mover_elo > 0:
                                mover_elo = b_elo if stm_black else w_elo
                                if mover_elo is None or mover_elo < min_mover_elo:
                                    mover_elo_skipped += 1
                                    prev_eval_white_cp = post_eval_white_cp
                                    board.push(mv)
                                    continue

                            stm_prev_cp: int | None = None
                            if prev_eval_white_cp is not None:
                                stm_prev_cp = -prev_eval_white_cp if stm_black else prev_eval_white_cp
                            stm_post_cp: int | None = None
                            if post_eval_white_cp is not None:
                                stm_post_cp = -post_eval_white_cp if stm_black else post_eval_white_cp

                            if (
                                max_blunder_cp > 0
                                and stm_prev_cp is not None
                                and stm_post_cp is not None
                                and stm_prev_cp > -600
                                and stm_post_cp < 600
                                and (stm_prev_cp - stm_post_cp) > max_blunder_cp
                            ):
                                blunders_skipped += 1
                                prev_eval_white_cp = post_eval_white_cp
                                board.push(mv)
                                continue

                            fen = board.fen()
                            wdl_stm = (2 - white_wdl) if stm_black else white_wdl
                            moves_left = max(1, total_plies - ply)
                            target_uci = mv.uci()
                            search_cp = stm_prev_cp if stm_prev_cp is not None else SEARCH_CP_UNSET
                            top_k: list[tuple[str, float]] | None = None
                            if labeler is not None:
                                l_mv, l_cp, l_tk = labeler.label_fen(fen)
                                if l_mv is not None:
                                    search_cp = l_cp
                                    top_k = l_tk
                            if search_cp != SEARCH_CP_UNSET:
                                eval_tagged_samples += 1
                            records.append(
                                pack_sample_from_fen(
                                    fen=fen,
                                    best_move_uci=target_uci,
                                    wdl_class=wdl_stm,
                                    moves_left=moves_left,
                                    search_cp=search_cp,
                                    top_k=top_k,
                                )
                            )
                        prev_eval_white_cp = post_eval_white_cp
                        board.push(mv)
                if len(records) >= max_samples:
                    break
    finally:
        if labeler is not None:
            labeler.close()

    rng.shuffle(records)
    info = write_vds_shard(out_path, records)
    info.update(
        {
            "games_seen": games_seen,
            "games_used": games_used,
            "eval_tagged_samples": eval_tagged_samples,
            "blunders_skipped": blunders_skipped,
            "mover_elo_skipped": mover_elo_skipped,
            "source": "pgn",
        }
    )
    return info


_SMOKE_OPENINGS: list[list[str]] = [
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1", "f8e7"],
    ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6", "c1g5", "f8e7", "e2e3", "e8g8"],
    ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6"],
    ["c2c4", "e7e5", "b1c3", "g8f6", "g1f3", "b8c6", "g2g3", "f8b4", "f1g2", "e8g8"],
    ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6", "g1f3", "e8g8"],
    ["e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "g8f6", "e4e5", "f6d7", "f2f4", "c7c5"],
]

_PIECE_VALS = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}


def generate_smoke_shard(out_path: Path, num_samples: int = 1024, seed: int = 42) -> dict[str, Any]:
    """Generate a tiny synthetic tactical/opening .vds shard for CPU smoke tests."""
    import chess

    rng = random.Random(seed)
    records: list[bytes] = []
    games = 0

    while len(records) < num_samples:
        board = chess.Board()
        opening = _SMOKE_OPENINGS[games % len(_SMOKE_OPENINGS)]
        games += 1
        game_states: list[tuple[str, str, int]] = []  # (fen, move_uci, cp_est)

        for mv_uci in opening:
            mv = chess.Move.from_uci(mv_uci)
            if mv in board.legal_moves:
                board.push(mv)

        for _ in range(70):
            if board.is_game_over(claim_draw=True):
                break
            legal = list(board.legal_moves)
            if not legal:
                break
            # Heuristic move preference: captures/checks favored so policy has learnable signal
            scored: list[tuple[float, chess.Move]] = []
            for mv in legal:
                sc = rng.random() * 0.6
                if board.is_capture(mv):
                    cap = board.piece_at(mv.to_square)
                    sc += 2.0 + (0.4 * _PIECE_VALS.get(cap.piece_type, 1) if cap else 0.5)
                if mv.promotion == chess.QUEEN:
                    sc += 4.0
                if board.gives_check(mv):
                    sc += 1.0
                scored.append((sc, mv))
            scored.sort(key=lambda x: x[0], reverse=True)
            chosen = scored[0][1] if rng.random() < 0.78 else scored[min(1, len(scored) - 1)][1]

            # Simple material estimate in cp from STM POV
            w_mat = sum(_PIECE_VALS[p.piece_type] for p in board.piece_map().values() if p.color == chess.WHITE)
            b_mat = sum(_PIECE_VALS[p.piece_type] for p in board.piece_map().values() if p.color == chess.BLACK)
            diff_cp = (w_mat - b_mat) * 100
            if board.turn == chess.BLACK:
                diff_cp = -diff_cp
            game_states.append((board.fen(), chosen.uci(), diff_cp))
            board.push(chosen)

        outcome = board.outcome(claim_draw=True)
        if outcome is None or outcome.winner is None:
            w_mat = sum(_PIECE_VALS[p.piece_type] for p in board.piece_map().values() if p.color == chess.WHITE)
            b_mat = sum(_PIECE_VALS[p.piece_type] for p in board.piece_map().values() if p.color == chess.BLACK)
            if w_mat >= b_mat + 3:
                white_wdl = 2
            elif b_mat >= w_mat + 3:
                white_wdl = 0
            else:
                white_wdl = 1
        elif outcome.winner == chess.WHITE:
            white_wdl = 2
        else:
            white_wdl = 0

        total_states = len(game_states)
        for idx, (fen, mv_uci, cp_est) in enumerate(game_states):
            if len(records) >= num_samples:
                break
            stm_black = fen.split()[1] == "b"
            wdl_stm = (2 - white_wdl) if stm_black else white_wdl
            ml = max(1, total_states - idx)
            records.append(
                pack_sample_from_fen(
                    fen=fen,
                    best_move_uci=mv_uci,
                    wdl_class=wdl_stm,
                    moves_left=ml,
                    search_cp=cp_est,
                )
            )

    rng.shuffle(records)
    info = write_vds_shard(out_path, records[:num_samples])
    info.update({"games_generated": games, "source": "smoke_generate"})
    return info


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build .vds training shards for uci-vijo-neo Transformer")
    p.add_argument("--pgn", nargs="*", type=Path, default=[], help="Input .pgn or .pgn.zst archives")
    p.add_argument("--out", type=Path, required=True, help="Output .vds shard path")
    p.add_argument("--max-samples", type=int, default=100_000, help="Maximum samples to emit")
    p.add_argument("--min-elo", type=int, default=2200, help="Minimum White/Black Elo for PGN filtering")
    p.add_argument(
        "--min-mover-elo",
        type=int,
        default=0,
        help="Minimum mover Elo (checks WhiteElo on White turn, BlackElo on Black turn; overrides --min-elo when > 0)",
    )
    p.add_argument(
        "--max-blunder-cp",
        type=int,
        default=150,
        help="Skip moves whose mover eval drops more than N cp in non-decided positions (0 disables)",
    )
    p.add_argument(
        "--parse-pgn-evals",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Parse [%eval ...] PGN comments for search_cp supervision and blunder filtering",
    )
    p.add_argument("--min-ply", type=int, default=8, help="Minimum ply to start sampling")
    p.add_argument("--sample-every", type=int, default=1, help="Sample every N plies")
    p.add_argument("--seed", type=int, default=42, help="Shuffle RNG seed")
    p.add_argument("--label-engine", type=str, default=None, help="Optional training-only UCI labeler binary")
    p.add_argument("--label-depth", type=int, default=6, help="Labeler search depth")
    p.add_argument("--smoke-generate", type=int, default=0, help="Generate N synthetic smoke samples instead of PGN")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.time()
    if args.smoke_generate > 0:
        info = generate_smoke_shard(args.out, num_samples=args.smoke_generate, seed=args.seed)
    elif args.pgn:
        info = build_from_pgns(
            pgn_paths=args.pgn,
            out_path=args.out,
            max_samples=args.max_samples,
            min_elo=args.min_elo,
            min_ply=args.min_ply,
            sample_every=args.sample_every,
            seed=args.seed,
            label_engine=args.label_engine,
            label_depth=args.label_depth,
            min_mover_elo=args.min_mover_elo,
            max_blunder_cp=args.max_blunder_cp,
            parse_pgn_evals=args.parse_pgn_evals,
        )
    else:
        raise SystemExit("Provide either --pgn <files...> or --smoke-generate <N>")
    info["elapsed_seconds"] = round(time.time() - t0, 2)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
