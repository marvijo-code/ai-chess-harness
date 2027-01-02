#!/usr/bin/env python3
"""PyTorch CUDA .vnnue v3 Factorized (K*768 -> H)x2 -> B SCReLU NNUE trainer.

Supports both Pure NNUE (flags=0) and Residual NNUE (flags=FLAG_RESIDUAL|FLAG_WDL_TRAINED),
mirrored 4-king-bucket and 8-king-bucket layouts, 8 piece-count output buckets,
factorized feature transformer W_export[kb*768 + f] = W_shared[f] + W_bucket[kb*768 + f],
QAT-aware weight clamping, AdamW with decoupled shared/bucket weight decay, cosine LR,
SWA over the final epochs, and exact .vnnue v3 binary export + verification.

Includes an exact NumPy CPU fallback for tiny local smoke tests (--allow-cpu-smoke)
when PyTorch is not installed on CPU-only hosts.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import format as vfmt  # noqa: E402

# Exact .vnnue v3 binary contract matching engines/uci-vijo-neo/src/nnue.{hpp,cpp}
MAGIC_V3 = b"VNNUE03\x00"
VERSION_V3 = 3
INPUT_SIZE = 768
QA = 255
QB = 64
EVAL_SCALE = 400
FLAG_RESIDUAL = 1
FLAG_WDL_TRAINED = 2
FLAG_WIDE_RESIDUAL = 4
FLAG_KNOWN_MASK = FLAG_RESIDUAL | FLAG_WDL_TRAINED | FLAG_WIDE_RESIDUAL

HEADER_V3_FMT = "<8s10I"
HEADER_V3_SIZE = struct.calcsize(HEADER_V3_FMT)
assert HEADER_V3_SIZE == 48

FT_FLOAT_CLAMP = 1.98
FT_PART_CLAMP = 1.50
OUT_W_INT_MAX = 127
OUT_W_FLOAT_CLAMP = OUT_W_INT_MAX / float(QB)
OUT_B_INT_MAX = 32767
OUT_B_FLOAT_CLAMP = OUT_B_INT_MAX / float(QA * QB)

WDL_EVAL_ONLY = 255
SAMPLE_FLAG_HAS_CLASSICAL = 1
MAX_CPU_SMOKE_SAMPLES = 50_000


def expected_vnnue_v3_size(king_buckets: int, hidden_size: int, out_buckets: int) -> int:
    payload_i16 = (
        king_buckets * INPUT_SIZE * hidden_size
        + hidden_size
        + out_buckets * 2 * hidden_size
        + out_buckets
    )
    return HEADER_V3_SIZE + payload_i16 * 2


def output_bucket(piece_count: int, num_buckets: int = 8) -> int:
    """Piece-count output bucket index matching nnue.hpp::output_bucket."""
    if num_buckets <= 1:
        return 0
    div = (32 + num_buckets - 1) // num_buckets
    b = (max(int(piece_count), 2) - 2) // div
    return max(0, min(num_buckets - 1, b))


def king_mirror_mask(persp: int, ksq: int, mirrored: bool = True) -> int:
    """Horizontal mirror mask (0 or 7) matching nnue.hpp::king_mirror_mask."""
    if not mirrored:
        return 0
    rel_ksq = ksq if persp == 0 else (ksq ^ 56)
    return 7 if (rel_ksq & 7) >= 4 else 0


def king_bucket(persp: int, ksq: int, num_king_buckets: int = 8, mirrored: bool = True) -> int:
    """Mirrored king bucket index matching nnue.hpp (4-KB) and 8-KB layout."""
    if num_king_buckets <= 1:
        return 0
    rel_ksq = ksq if persp == 0 else (ksq ^ 56)
    m_mask = (7 if (rel_ksq & 7) >= 4 else 0) if mirrored else 0
    m_ksq = rel_ksq ^ m_mask
    mfile = m_ksq & 7
    rank = m_ksq >> 3

    if num_king_buckets == 8:
        if rank == 0:
            return 0 if mfile <= 1 else 1
        if rank == 1:
            return 2 if mfile <= 1 else 3
        if rank == 2:
            return 4 if mfile <= 1 else 5
        if rank == 3:
            return 6
        return 7

    if rank <= 1:
        b = 0 if mfile <= 1 else 1
    elif rank <= 3:
        b = 2
    else:
        b = 3
    return min(b, num_king_buckets - 1)


def feature_index_kb(
    persp: int,
    kb: int,
    mirror_mask: int,
    piece_color: int,
    pt_idx: int,
    sq: int,
) -> int:
    """Mirrored king-bucketed feature index matching nnue.hpp::feature_index_kb."""
    rel_color = 0 if piece_color == persp else 1
    rel_sq = sq if persp == 0 else (sq ^ 56)
    return kb * INPUT_SIZE + rel_color * 384 + pt_idx * 64 + (rel_sq ^ mirror_mask)


def build_king_lut(num_king_buckets: int, mirrored: bool) -> tuple[np.ndarray, np.ndarray]:
    """Precompute (2, 64) LUTs for king_bucket and king_mirror_mask."""
    kb_lut = np.zeros((2, 64), dtype=np.int32)
    mir_lut = np.zeros((2, 64), dtype=np.int32)
    for persp in (0, 1):
        for ksq in range(64):
            kb_lut[persp, ksq] = king_bucket(persp, ksq, num_king_buckets, mirrored)
            mir_lut[persp, ksq] = king_mirror_mask(persp, ksq, mirrored)
    return kb_lut, mir_lut


@dataclasses.dataclass
class VnnueV3Weights:
    king_buckets: int
    mirrored: bool
    hidden_size: int
    out_buckets: int
    eval_scale: int
    flags: int
    ft_weights: np.ndarray   # (king_buckets * 768, hidden_size), int16
    ft_biases: np.ndarray    # (hidden_size,), int16
    out_weights: np.ndarray  # (out_buckets, 2, hidden_size), int16 in [-127, 127]
    out_biases: np.ndarray   # (out_buckets,), int16

    def validate(self) -> None:
        if self.king_buckets < 1 or self.king_buckets > 8:
            raise ValueError(f"Unsupported king_buckets={self.king_buckets}")
        if self.hidden_size not in (128, 256, 512):
            raise ValueError(f"Unsupported hidden_size={self.hidden_size}")
        if self.out_buckets < 1 or self.out_buckets > 8:
            raise ValueError(f"Unsupported out_buckets={self.out_buckets}")
        if (self.flags & ~FLAG_KNOWN_MASK) != 0:
            raise ValueError(f"Unsupported flags={self.flags}")
        exp_ft = (self.king_buckets * INPUT_SIZE, self.hidden_size)
        if self.ft_weights.shape != exp_ft or self.ft_weights.dtype != np.int16:
            raise ValueError(f"ft_weights shape/dtype mismatch: {self.ft_weights.shape} {self.ft_weights.dtype}")
        if self.ft_biases.shape != (self.hidden_size,) or self.ft_biases.dtype != np.int16:
            raise ValueError(f"ft_biases shape/dtype mismatch: {self.ft_biases.shape} {self.ft_biases.dtype}")
        exp_out = (self.out_buckets, 2, self.hidden_size)
        if self.out_weights.shape != exp_out or self.out_weights.dtype != np.int16:
            raise ValueError(f"out_weights shape/dtype mismatch: {self.out_weights.shape} {self.out_weights.dtype}")
        if self.out_biases.shape != (self.out_buckets,) or self.out_biases.dtype != np.int16:
            raise ValueError(f"out_biases shape/dtype mismatch: {self.out_biases.shape} {self.out_biases.dtype}")
        max_ow = int(np.max(np.abs(self.out_weights))) if self.out_weights.size else 0
        if max_ow > OUT_W_INT_MAX:
            raise ValueError(f"out_weights max magnitude {max_ow} exceeds {OUT_W_INT_MAX}")


def fold_and_quantize_v3(
    ft_shared: np.ndarray,
    ft_bucket: np.ndarray,
    ft_biases: np.ndarray,
    out_weights: np.ndarray,
    out_biases: np.ndarray,
    king_buckets: int,
    mirrored: bool,
    hidden_size: int,
    out_buckets: int,
    flags: int,
    eval_scale: int = EVAL_SCALE,
) -> VnnueV3Weights:
    """Fold W_export[kb*768 + f] = W_shared[f] + W_bucket[kb*768 + f] and quantize to int16."""
    shared_f = np.asarray(ft_shared, dtype=np.float64)
    bucket_f = np.asarray(ft_bucket, dtype=np.float64).reshape(king_buckets, INPUT_SIZE, hidden_size)
    folded = (bucket_f + shared_f[None, :, :]).reshape(king_buckets * INPUT_SIZE, hidden_size)

    ft_w_q = np.rint(np.clip(folded, -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP) * QA).astype(np.int16)
    ft_b_q = np.rint(np.clip(np.asarray(ft_biases, dtype=np.float64), -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP) * QA).astype(np.int16)
    out_w_q = np.clip(
        np.rint(np.clip(np.asarray(out_weights, dtype=np.float64), -OUT_W_FLOAT_CLAMP, OUT_W_FLOAT_CLAMP) * QB),
        -OUT_W_INT_MAX,
        OUT_W_INT_MAX,
    ).astype(np.int16)
    out_b_q = np.clip(
        np.rint(np.asarray(out_biases, dtype=np.float64) * QA * QB),
        -OUT_B_INT_MAX,
        OUT_B_INT_MAX,
    ).astype(np.int16)

    w = VnnueV3Weights(
        king_buckets=king_buckets,
        mirrored=mirrored,
        hidden_size=hidden_size,
        out_buckets=out_buckets,
        eval_scale=eval_scale,
        flags=flags,
        ft_weights=np.ascontiguousarray(ft_w_q, dtype=np.int16),
        ft_biases=np.ascontiguousarray(ft_b_q, dtype=np.int16),
        out_weights=np.ascontiguousarray(out_w_q, dtype=np.int16),
        out_biases=np.ascontiguousarray(out_b_q, dtype=np.int16),
    )
    w.validate()
    return w


def write_vnnue_v3(path: Path | str, w: VnnueV3Weights) -> dict[str, Any]:
    """Atomically write a .vnnue v3 binary file matching nnue.cpp bit-for-bit."""
    w.validate()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")

    header = struct.pack(
        HEADER_V3_FMT,
        MAGIC_V3,
        VERSION_V3,
        INPUT_SIZE,
        int(w.king_buckets),
        1 if w.mirrored else 0,
        int(w.hidden_size),
        int(w.out_buckets),
        QA,
        QB,
        int(w.eval_scale),
        int(w.flags),
    )
    buf = bytearray(header)
    buf.extend(np.ascontiguousarray(w.ft_weights, dtype="<i2").tobytes())
    buf.extend(np.ascontiguousarray(w.ft_biases, dtype="<i2").tobytes())
    buf.extend(np.ascontiguousarray(w.out_weights, dtype="<i2").tobytes())
    buf.extend(np.ascontiguousarray(w.out_biases, dtype="<i2").tobytes())

    exp_size = expected_vnnue_v3_size(w.king_buckets, w.hidden_size, w.out_buckets)
    if len(buf) != exp_size:
        raise RuntimeError(f"v3 size error: got {len(buf)}, expected {exp_size}")

    tmp_path.write_bytes(buf)
    os.replace(tmp_path, out_path)
    digest = hashlib.sha256(buf).hexdigest()
    return {"path": str(out_path), "file_size": len(buf), "expected_file_size": exp_size, "sha256": digest}


def read_vnnue_v3(path: Path | str) -> VnnueV3Weights:
    """Read and strictly validate a .vnnue v3 binary file."""
    in_path = Path(path)
    raw = in_path.read_bytes()
    if len(raw) < HEADER_V3_SIZE:
        raise ValueError(f"{in_path}: truncated v3 header ({len(raw)} bytes)")
    (
        magic,
        version,
        input_size,
        king_buckets,
        mirrored,
        hidden_size,
        out_buckets,
        qa,
        qb,
        eval_scale,
        flags,
    ) = struct.unpack_from(HEADER_V3_FMT, raw, 0)

    if magic != MAGIC_V3:
        raise ValueError(f"{in_path}: invalid magic {magic!r}")
    if version != VERSION_V3:
        raise ValueError(f"{in_path}: unsupported version {version}")
    if input_size != INPUT_SIZE or qa != QA or qb != QB:
        raise ValueError(f"{in_path}: constant mismatch input={input_size} qa={qa} qb={qb}")
    if mirrored not in (0, 1):
        raise ValueError(f"{in_path}: invalid mirrored={mirrored}")
    if eval_scale == 0 or eval_scale > 4096:
        raise ValueError(f"{in_path}: invalid eval_scale={eval_scale}")

    exp_size = expected_vnnue_v3_size(king_buckets, hidden_size, out_buckets)
    if len(raw) != exp_size:
        raise ValueError(f"{in_path}: size {len(raw)} != expected {exp_size}")

    off = HEADER_V3_SIZE
    ft_cnt = king_buckets * INPUT_SIZE * hidden_size
    ft_w = np.frombuffer(raw, dtype="<i2", count=ft_cnt, offset=off).reshape((king_buckets * INPUT_SIZE, hidden_size))
    off += ft_cnt * 2
    ft_b = np.frombuffer(raw, dtype="<i2", count=hidden_size, offset=off)
    off += hidden_size * 2
    out_cnt = out_buckets * 2 * hidden_size
    out_w = np.frombuffer(raw, dtype="<i2", count=out_cnt, offset=off).reshape((out_buckets, 2, hidden_size))
    off += out_cnt * 2
    out_b = np.frombuffer(raw, dtype="<i2", count=out_buckets, offset=off)
    off += out_buckets * 2
    assert off == exp_size

    w = VnnueV3Weights(
        king_buckets=int(king_buckets),
        mirrored=bool(mirrored),
        hidden_size=int(hidden_size),
        out_buckets=int(out_buckets),
        eval_scale=int(eval_scale),
        flags=int(flags),
        ft_weights=np.array(ft_w, dtype=np.int16, copy=True),
        ft_biases=np.array(ft_b, dtype=np.int16, copy=True),
        out_weights=np.array(out_w, dtype=np.int16, copy=True),
        out_biases=np.array(out_b, dtype=np.int16, copy=True),
    )
    w.validate()
    return w


def eval_vnnue_v3_int(
    w: VnnueV3Weights,
    stm_feats: Sequence[int],
    opp_feats: Sequence[int],
    piece_count: int,
) -> int:
    """Exact quantized integer forward pass matching nnue.cpp::evaluate_scalar bit-for-bit."""
    b = output_bucket(piece_count, w.out_buckets)

    acc_us = w.ft_biases.astype(np.int32, copy=True)
    for f in stm_feats:
        acc_us += w.ft_weights[int(f)].astype(np.int32)
    acc_us_i16 = acc_us.astype(np.int16)

    acc_them = w.ft_biases.astype(np.int32, copy=True)
    for f in opp_feats:
        acc_them += w.ft_weights[int(f)].astype(np.int32)
    acc_them_i16 = acc_them.astype(np.int16)

    v_us = np.clip(acc_us_i16, 0, QA).astype(np.int64)
    v_them = np.clip(acc_them_i16, 0, QA).astype(np.int64)
    w_us = w.out_weights[b, 0].astype(np.int64)
    w_them = w.out_weights[b, 1].astype(np.int64)

    sum_us = int(np.sum(v_us * v_us * w_us, dtype=np.int64))
    sum_them = int(np.sum(v_them * v_them * w_them, dtype=np.int64))
    total = sum_us + sum_them + int(w.out_biases[b]) * QA
    return vfmt.trunc_div(total * int(w.eval_scale), QA * QA * QB)


def decode_sample_kb_features(
    occ: int,
    pieces_bytes: bytes | np.ndarray,
    stm: int,
    num_king_buckets: int,
    mirrored: bool,
) -> tuple[list[int], list[int], int]:
    """Decode one 32-byte record into (stm_kb_feats, opp_kb_feats, piece_count)."""
    coords: list[tuple[int, int, int]] = []
    wksq = 4
    bksq = 60
    bb = int(occ)
    idx = 0
    while bb and idx < 32:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        byte_val = int(pieces_bytes[idx >> 1])
        nib = (byte_val & 0x0F) if ((idx & 1) == 0) else ((byte_val >> 4) & 0x0F)
        pcol = 0 if nib < 6 else 1
        pt = nib % 6
        if pt == 5:
            if pcol == 0:
                wksq = sq
            else:
                bksq = sq
        coords.append((pcol, pt, sq))
        idx += 1

    opp = stm ^ 1
    ksq_stm = wksq if stm == 0 else bksq
    ksq_opp = bksq if stm == 0 else wksq
    kb_stm = king_bucket(stm, ksq_stm, num_king_buckets, mirrored)
    mir_stm = king_mirror_mask(stm, ksq_stm, mirrored)
    kb_opp = king_bucket(opp, ksq_opp, num_king_buckets, mirrored)
    mir_opp = king_mirror_mask(opp, ksq_opp, mirrored)

    stm_feats = [feature_index_kb(stm, kb_stm, mir_stm, pc, pt, sq) for pc, pt, sq in coords]
    opp_feats = [feature_index_kb(opp, kb_opp, mir_opp, pc, pt, sq) for pc, pt, sq in coords]
    return stm_feats, opp_feats, len(coords)


def sample_to_fen(occ: int, pieces_bytes: bytes | np.ndarray, stm: int) -> str:
    """Convert a 32-byte VijoTrainSample board state to a valid FEN string."""
    chars = ["P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]
    board = [""] * 64
    bb = int(occ)
    idx = 0
    while bb and idx < 32:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        byte_val = int(pieces_bytes[idx >> 1])
        nib = (byte_val & 0x0F) if ((idx & 1) == 0) else ((byte_val >> 4) & 0x0F)
        board[sq] = chars[nib]
        idx += 1
    ranks: list[str] = []
    for r in range(7, -1, -1):
        empty = 0
        row = []
        for f in range(8):
            ch = board[r * 8 + f]
            if not ch:
                empty += 1
            else:
                if empty:
                    row.append(str(empty))
                    empty = 0
                row.append(ch)
        if empty:
            row.append(str(empty))
        ranks.append("".join(row))
    side = "w" if stm == 0 else "b"
    return f"{'/'.join(ranks)} {side} - - 0 1"


def unpack_records_padded_v3(
    records: np.ndarray,
    king_buckets: int,
    mirrored: bool,
    out_buckets: int,
    wdl_lambda: float,
    chunk_size: int = 250_000,
) -> dict[str, np.ndarray]:
    """Vectorized chunked unpack into compact (N, 32) int16 padded feature tensors.

    Memory for 5M samples: ~675 MB total (stm_pad 320 MB + opp_pad 320 MB + targets 35 MB).
    """
    n = len(records)
    pad_kb = king_buckets * INPUT_SIZE
    stm_pad = np.full((n, 32), pad_kb, dtype=np.int16)
    opp_pad = np.full((n, 32), pad_kb, dtype=np.int16)
    out_b = np.empty(n, dtype=np.uint8)
    target_wdl = np.empty(n, dtype=np.float32)
    classical_stm = np.zeros(n, dtype=np.int16)

    kb_lut, mir_lut = build_king_lut(king_buckets, mirrored)
    out_div = (32 + out_buckets - 1) // out_buckets if out_buckets > 1 else 32

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        rec = records[start:end]
        m = end - start

        occ = np.ascontiguousarray(rec["occ"], dtype="<u8")
        pieces = np.ascontiguousarray(rec["pieces"], dtype=np.uint8)
        score_white = rec["score"].astype(np.float32)
        wdl_raw = rec["wdl"].astype(np.uint8)
        stm = rec["stm"].astype(np.uint8)
        flags = rec["flags"].astype(np.uint8)
        extra_i16 = rec["extra"].view("<i2")

        is_black = stm == 1
        score_stm = np.where(is_black, -score_white, score_white).astype(np.float32)
        score_wdl = 1.0 / (1.0 + np.exp(-np.clip(score_stm / float(EVAL_SCALE), -40.0, 40.0)))

        has_wdl = wdl_raw <= 2
        wdl_white = np.where(has_wdl, wdl_raw.astype(np.float32) * 0.5, 0.5)
        wdl_stm = np.where(is_black, 1.0 - wdl_white, wdl_white)
        lam = np.where(has_wdl, float(wdl_lambda), 0.0).astype(np.float32)
        tgt = (1.0 - lam) * score_wdl + lam * wdl_stm
        target_wdl[start:end] = np.clip(tgt, 1e-6, 1.0 - 1e-6).astype(np.float32)

        cl_white = np.where((flags & SAMPLE_FLAG_HAS_CLASSICAL) != 0, extra_i16, np.int16(0))
        classical_stm[start:end] = np.where(is_black, -cl_white, cl_white).astype(np.int16)

        occ_bytes = occ.view(np.uint8).reshape(m, 8)
        bits = np.unpackbits(occ_bytes, axis=1, bitorder="little")
        counts = bits.sum(axis=1, dtype=np.int32)
        if np.any(counts > 32):
            raise ValueError("Corrupt shard record: piece count > 32")

        if out_buckets <= 1:
            out_b[start:end] = 0
        else:
            ob = np.clip((np.maximum(counts, 2) - 2) // out_div, 0, out_buckets - 1)
            out_b[start:end] = ob.astype(np.uint8)

        offsets = np.cumsum(counts, dtype=np.int64) - counts.astype(np.int64)
        row_idx, sq_idx = np.nonzero(bits)
        pos_in_row = np.arange(len(row_idx), dtype=np.int64) - np.repeat(offsets, counts)

        nibbles = np.empty((m, 32), dtype=np.uint8)
        nibbles[:, 0::2] = pieces & 0x0F
        nibbles[:, 1::2] = pieces >> 4
        flat_nib = nibbles[row_idx, pos_in_row]

        # Locate White King (nib==5) and Black King (nib==11) per row
        wksq = np.full(m, 4, dtype=np.int32)
        bksq = np.full(m, 60, dtype=np.int32)
        wk_mask = flat_nib == 5
        bk_mask = flat_nib == 11
        wksq[row_idx[wk_mask]] = sq_idx[wk_mask].astype(np.int32)
        bksq[row_idx[bk_mask]] = sq_idx[bk_mask].astype(np.int32)

        stm_i = stm.astype(np.int32)
        opp_i = stm_i ^ 1
        ksq_stm = np.where(stm_i == 0, wksq, bksq)
        ksq_opp = np.where(stm_i == 0, bksq, wksq)

        kb_stm_row = kb_lut[stm_i, ksq_stm]
        mir_stm_row = mir_lut[stm_i, ksq_stm]
        kb_opp_row = kb_lut[opp_i, ksq_opp]
        mir_opp_row = mir_lut[opp_i, ksq_opp]

        flat_pcolor = (flat_nib >= 6).astype(np.int32)
        flat_pt = (flat_nib % 6).astype(np.int32)
        flat_sq = sq_idx.astype(np.int32)
        flat_stm = stm_i[row_idx]

        rel_c_stm = (flat_pcolor != flat_stm).astype(np.int32)
        rel_sq_stm = np.where(flat_stm == 0, flat_sq, flat_sq ^ 56) ^ mir_stm_row[row_idx]
        f_stm = (kb_stm_row[row_idx] * INPUT_SIZE + rel_c_stm * 384 + flat_pt * 64 + rel_sq_stm).astype(np.int16)

        rel_c_opp = 1 - rel_c_stm
        rel_sq_opp = np.where(flat_stm == 0, flat_sq ^ 56, flat_sq) ^ mir_opp_row[row_idx]
        f_opp = (kb_opp_row[row_idx] * INPUT_SIZE + rel_c_opp * 384 + flat_pt * 64 + rel_sq_opp).astype(np.int16)

        stm_pad[start + row_idx, pos_in_row] = f_stm
        opp_pad[start + row_idx, pos_in_row] = f_opp

    return {
        "stm_pad": stm_pad,
        "opp_pad": opp_pad,
        "out_bucket": out_b,
        "target_wdl": target_wdl,
        "classical_stm": classical_stm,
    }


def _eval_quantized_val_mse(
    w: VnnueV3Weights,
    val_records: np.ndarray,
    val_targets: np.ndarray,
    val_classical_stm: np.ndarray,
    mode: str,
    max_check: int = 2048,
) -> float:
    n_chk = min(len(val_records), max_check)
    preds = np.empty(n_chk, dtype=np.float64)
    for i in range(n_chk):
        rec = val_records[i]
        stm_f, opp_f, pc = decode_sample_kb_features(
            int(rec["occ"]), rec["pieces"], int(rec["stm"]), w.king_buckets, w.mirrored
        )
        nn_cp = eval_vnnue_v3_int(w, stm_f, opp_f, pc)
        total_cp = (float(val_classical_stm[i]) + float(nn_cp)) if mode == "residual" else float(nn_cp)
        preds[i] = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, total_cp / float(w.eval_scale)))))
    diff = preds - val_targets[:n_chk].astype(np.float64)
    return float(np.mean(diff * diff))


def _train_pytorch_v3(
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray],
    args: argparse.Namespace,
    device_str: str,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn

    torch.manual_seed(args.seed)
    if device_str == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    else:
        torch.set_num_threads(min(2, os.cpu_count() or 1))

    device = torch.device(device_str)
    gpu_name = str(torch.cuda.get_device_name(0)) if device_str == "cuda" else ""
    K = int(args.king_buckets)
    H = int(args.hidden)
    B = int(args.out_buckets)
    pad_kb = K * INPUT_SIZE
    pad_base = INPUT_SIZE
    is_residual = args.mode == "residual"

    class FactorizedNnueV3(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ft_shared = nn.EmbeddingBag(INPUT_SIZE + 1, H, mode="sum", padding_idx=pad_base)
            self.ft_bucket = nn.EmbeddingBag(pad_kb + 1, H, mode="sum", padding_idx=pad_kb)
            self.ft_bias = nn.Parameter(torch.full((H,), 0.05))
            self.out_weights = nn.Parameter(torch.empty(B, 2, H))
            self.out_biases = nn.Parameter(torch.zeros(B))
            self.register_buffer("pad_base_t", torch.tensor(pad_base, dtype=torch.long))
            self.reset_parameters()

        def reset_parameters(self) -> None:
            nn.init.normal_(self.ft_shared.weight, mean=0.0, std=1.0 / math.sqrt(32.0))
            nn.init.zeros_(self.ft_bucket.weight)
            with torch.no_grad():
                self.ft_shared.weight[pad_base].zero_()
                self.ft_bucket.weight[pad_kb].zero_()
            nn.init.constant_(self.ft_bias, 0.05)
            nn.init.normal_(self.out_weights, mean=0.0, std=1.0 / math.sqrt(H))
            nn.init.zeros_(self.out_biases)
            self.clamp_weights_()

        @torch.no_grad()
        def clamp_weights_(self) -> None:
            self.ft_shared.weight.clamp_(-FT_PART_CLAMP, FT_PART_CLAMP)
            self.ft_bucket.weight.clamp_(-FT_PART_CLAMP, FT_PART_CLAMP)
            self.ft_shared.weight[pad_base].zero_()
            self.ft_bucket.weight[pad_kb].zero_()
            self.ft_bias.clamp_(-FT_FLOAT_CLAMP, FT_FLOAT_CLAMP)
            self.out_weights.clamp_(-OUT_W_FLOAT_CLAMP, OUT_W_FLOAT_CLAMP)
            self.out_biases.clamp_(-OUT_B_FLOAT_CLAMP, OUT_B_FLOAT_CLAMP)

        def forward(
            self,
            stm_kb: torch.Tensor,
            opp_kb: torch.Tensor,
            bucket_idx: torch.Tensor,
        ) -> torch.Tensor:
            stm_long = stm_kb.to(torch.long)
            opp_long = opp_kb.to(torch.long)
            stm_base = torch.where(stm_long == pad_kb, self.pad_base_t, stm_long.remainder(INPUT_SIZE))
            opp_base = torch.where(opp_long == pad_kb, self.pad_base_t, opp_long.remainder(INPUT_SIZE))

            acc_us = self.ft_shared(stm_base) + self.ft_bucket(stm_long) + self.ft_bias
            acc_them = self.ft_shared(opp_base) + self.ft_bucket(opp_long) + self.ft_bias
            h_us = torch.clamp(acc_us, 0.0, 1.0).square()
            h_them = torch.clamp(acc_them, 0.0, 1.0).square()

            b_idx = bucket_idx.to(torch.long)
            ow = self.out_weights[b_idx]  # (batch, 2, H)
            ob = self.out_biases[b_idx]   # (batch,)
            raw_out = (h_us * ow[:, 0, :]).sum(dim=-1) + (h_them * ow[:, 1, :]).sum(dim=-1) + ob
            return raw_out

    model = FactorizedNnueV3().to(device)

    param_groups = [
        {"params": [model.ft_shared.weight], "weight_decay": float(args.wd_shared)},
        {"params": [model.ft_bucket.weight], "weight_decay": float(args.wd_bucket)},
        {"params": [model.out_weights], "weight_decay": float(args.wd_shared)},
        {"params": [model.ft_bias, model.out_biases], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=float(args.lr))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(args.epochs)), eta_min=float(args.lr_min)
    )

    if args.resume and Path(args.resume).is_file():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        model.clamp_weights_()

    # Keep datasets directly in VRAM when GPU has ample free memory (L4 = 24 GB, 5M shard ~ 700 MB)
    pin_on_gpu = False
    if device_str == "cuda":
        free_vram, _total_vram = torch.cuda.mem_get_info(0)
        est_bytes = (
            train_data["stm_pad"].nbytes * 2
            + val_data["stm_pad"].nbytes * 2
            + 512 * 1024 * 1024
        )
        pin_on_gpu = free_vram > est_bytes * 2

    target_dev = device if pin_on_gpu else torch.device("cpu")
    tr_stm = torch.from_numpy(train_data["stm_pad"]).to(target_dev)
    tr_opp = torch.from_numpy(train_data["opp_pad"]).to(target_dev)
    tr_ob = torch.from_numpy(train_data["out_bucket"]).to(target_dev)
    tr_tgt = torch.from_numpy(train_data["target_wdl"]).to(target_dev)
    tr_cl = torch.from_numpy(train_data["classical_stm"]).to(target_dev)

    va_stm = torch.from_numpy(val_data["stm_pad"]).to(target_dev)
    va_opp = torch.from_numpy(val_data["opp_pad"]).to(target_dev)
    va_ob = torch.from_numpy(val_data["out_bucket"]).to(target_dev)
    va_tgt = torch.from_numpy(val_data["target_wdl"]).to(target_dev)
    va_cl = torch.from_numpy(val_data["classical_stm"]).to(target_dev)

    n_train = len(train_data["target_wdl"])
    n_val = len(val_data["target_wdl"])

    def snapshot_state() -> dict[str, np.ndarray]:
        return {
            "ft_shared": model.ft_shared.weight[:INPUT_SIZE].detach().cpu().numpy().copy(),
            "ft_bucket": model.ft_bucket.weight[:pad_kb].detach().cpu().numpy().copy(),
            "ft_biases": model.ft_bias.detach().cpu().numpy().copy(),
            "out_weights": model.out_weights.detach().cpu().numpy().copy(),
            "out_biases": model.out_biases.detach().cpu().numpy().copy(),
        }

    def load_snapshot(st: dict[str, np.ndarray]) -> None:
        with torch.no_grad():
            model.ft_shared.weight[:INPUT_SIZE].copy_(torch.from_numpy(st["ft_shared"]).to(device))
            model.ft_bucket.weight[:pad_kb].copy_(torch.from_numpy(st["ft_bucket"]).to(device))
            model.ft_bias.copy_(torch.from_numpy(st["ft_biases"]).to(device))
            model.out_weights.copy_(torch.from_numpy(st["out_weights"]).to(device))
            model.out_biases.copy_(torch.from_numpy(st["out_biases"]).to(device))
            model.clamp_weights_()

    @torch.no_grad()
    def eval_val() -> float:
        model.eval()
        loss_sum = 0.0
        bs = max(4096, int(args.batch_size) * 2)
        for i in range(0, n_val, bs):
            s = va_stm[i : i + bs].to(device, non_blocking=True)
            o = va_opp[i : i + bs].to(device, non_blocking=True)
            b = va_ob[i : i + bs].to(device, non_blocking=True)
            t = va_tgt[i : i + bs].to(device, non_blocking=True)
            raw = model(s, o, b)
            if is_residual:
                cl = va_cl[i : i + bs].to(device, non_blocking=True).float()
                pred_wdl = torch.sigmoid(cl / float(EVAL_SCALE) + raw)
            else:
                pred_wdl = torch.sigmoid(raw)
            loss_sum += float(((pred_wdl - t) ** 2).sum().item())
        return loss_sum / max(1, n_val)

    initial_val_loss = eval_val()
    best_val_loss = initial_val_loss
    best_state = snapshot_state()

    swa_k = min(int(args.swa_epochs), max(1, int(args.epochs))) if int(args.swa_epochs) > 0 else 0
    swa_start = int(args.epochs) - swa_k + 1
    swa_accum: dict[str, np.ndarray] | None = None
    swa_count = 0

    history: list[dict[str, float]] = []
    gen = torch.Generator(device=target_dev)
    gen.manual_seed(int(args.seed) + 101)

    for epoch in range(1, int(args.epochs) + 1):
        t_ep = time.time()
        model.train()
        perm = torch.randperm(n_train, generator=gen, device=target_dev)
        train_loss_sum = 0.0

        bs = int(args.batch_size)
        for i in range(0, n_train, bs):
            idx = perm[i : i + bs]
            s = tr_stm[idx].to(device, non_blocking=True)
            o = tr_opp[idx].to(device, non_blocking=True)
            b = tr_ob[idx].to(device, non_blocking=True)
            t = tr_tgt[idx].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            raw = model(s, o, b)
            if is_residual:
                cl = tr_cl[idx].to(device, non_blocking=True).float()
                pred_wdl = torch.sigmoid(cl / float(EVAL_SCALE) + raw)
            else:
                pred_wdl = torch.sigmoid(raw)
            loss = ((pred_wdl - t) ** 2).mean()
            loss.backward()
            optimizer.step()
            model.clamp_weights_()

            train_loss_sum += float(loss.item()) * len(idx)

        scheduler.step()
        train_loss = train_loss_sum / max(1, n_train)
        val_loss = eval_val()
        lr_now = float(optimizer.param_groups[0]["lr"])
        ep_sec = time.time() - t_ep
        pos_per_s = n_train / max(1e-3, ep_sec)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = snapshot_state()

        if swa_k > 0 and epoch >= swa_start:
            cur = snapshot_state()
            if swa_accum is None:
                swa_accum = {k: v.astype(np.float64, copy=True) for k, v in cur.items()}
            else:
                for k in swa_accum:
                    swa_accum[k] += cur[k].astype(np.float64)
            swa_count += 1

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": round(train_loss, 7),
                "val_loss": round(val_loss, 7),
                "lr": round(lr_now, 8),
                "pos_per_sec": round(pos_per_s, 1),
            }
        )
        print(
            f"[train_nnue_v3] epoch={epoch}/{args.epochs} train_mse={train_loss:.6f} "
            f"val_mse={val_loss:.6f} best_val={best_val_loss:.6f} lr={lr_now:.6g} "
            f"speed={pos_per_s:,.0f} pos/s gpu_resident={pin_on_gpu}",
            flush=True,
        )

        if args.checkpoint:
            ckpt_path = Path(args.checkpoint)
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_ckpt = ckpt_path.with_name(f"{ckpt_path.name}.{os.getpid()}.tmp")
            torch.save(
                {
                    "epoch": epoch,
                    "king_buckets": K,
                    "hidden": H,
                    "out_buckets": B,
                    "mode": args.mode,
                    "model_state": model.state_dict(),
                    "best_val_loss": best_val_loss,
                },
                tmp_ckpt,
            )
            os.replace(tmp_ckpt, ckpt_path)

    swa_used = False
    swa_val_loss: float | None = None
    if swa_accum is not None and swa_count > 1:
        swa_state = {k: (v / float(swa_count)).astype(np.float32) for k, v in swa_accum.items()}
        load_snapshot(swa_state)
        swa_val_loss = eval_val()
        print(
            f"[train_nnue_v3] SWA({swa_count} epochs) val_mse={swa_val_loss:.6f} vs best_single={best_val_loss:.6f}",
            flush=True,
        )
        if swa_val_loss <= best_val_loss:
            best_val_loss = swa_val_loss
            best_state = swa_state
            swa_used = True

    return {
        "backend": "pytorch-cuda" if device_str == "cuda" else "pytorch-cpu-smoke",
        "device": device_str,
        "gpu_name": gpu_name,
        "gpu_resident": pin_on_gpu,
        "torch_version": str(torch.__version__),
        "initial_val_loss": initial_val_loss,
        "best_val_loss": best_val_loss,
        "swa_val_loss": swa_val_loss,
        "swa_used": swa_used,
        "history": history,
        "best_state": best_state,
    }


def _train_numpy_cpu_smoke_v3(
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Exact NumPy fallback ONLY for --allow-cpu-smoke when PyTorch is unavailable."""
    rng = np.random.default_rng(args.seed)
    K = int(args.king_buckets)
    H = int(args.hidden)
    B = int(args.out_buckets)
    pad_kb = K * INPUT_SIZE
    pad_base = INPUT_SIZE
    is_residual = args.mode == "residual"

    ft_shared = np.zeros((INPUT_SIZE + 1, H), dtype=np.float32)
    ft_shared[:INPUT_SIZE] = rng.normal(0.0, 1.0 / math.sqrt(32.0), size=(INPUT_SIZE, H)).astype(np.float32)
    ft_bucket = np.zeros((pad_kb + 1, H), dtype=np.float32)
    ft_bias = np.full((H,), 0.05, dtype=np.float32)
    out_w = rng.normal(0.0, 1.0 / math.sqrt(H), size=(B, 2, H)).astype(np.float32)
    out_b = np.zeros((B,), dtype=np.float32)

    def clamp_weights() -> None:
        np.clip(ft_shared[:INPUT_SIZE], -FT_PART_CLAMP, FT_PART_CLAMP, out=ft_shared[:INPUT_SIZE])
        ft_shared[pad_base].fill(0.0)
        np.clip(ft_bucket[:pad_kb], -FT_PART_CLAMP, FT_PART_CLAMP, out=ft_bucket[:pad_kb])
        ft_bucket[pad_kb].fill(0.0)
        np.clip(ft_bias, -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP, out=ft_bias)
        np.clip(out_w, -OUT_W_FLOAT_CLAMP, OUT_W_FLOAT_CLAMP, out=out_w)
        np.clip(out_b, -OUT_B_FLOAT_CLAMP, OUT_B_FLOAT_CLAMP, out=out_b)

    clamp_weights()

    def kb_to_base(kb_ids: np.ndarray) -> np.ndarray:
        return np.where(kb_ids == pad_kb, pad_base, kb_ids % INPUT_SIZE)

    def forward_batch(data: dict[str, np.ndarray], idx: np.ndarray):
        s_kb = data["stm_pad"][idx].astype(np.int32)
        o_kb = data["opp_pad"][idx].astype(np.int32)
        s_base = kb_to_base(s_kb)
        o_base = kb_to_base(o_kb)
        ob = data["out_bucket"][idx].astype(np.int32)

        acc_us = ft_shared[s_base].sum(axis=1) + ft_bucket[s_kb].sum(axis=1) + ft_bias
        acc_them = ft_shared[o_base].sum(axis=1) + ft_bucket[o_kb].sum(axis=1) + ft_bias
        c_us = np.clip(acc_us, 0.0, 1.0)
        c_them = np.clip(acc_them, 0.0, 1.0)
        h_us = c_us * c_us
        h_them = c_them * c_them
        ow = out_w[ob]
        raw = (h_us * ow[:, 0, :]).sum(axis=1) + (h_them * ow[:, 1, :]).sum(axis=1) + out_b[ob]
        if is_residual:
            logits = data["classical_stm"][idx].astype(np.float32) / float(EVAL_SCALE) + raw
        else:
            logits = raw
        pred = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
        return pred, s_kb, o_kb, s_base, o_base, ob, acc_us, acc_them, c_us, c_them, h_us, h_them

    def eval_val() -> float:
        n_v = len(val_data["target_wdl"])
        loss_sum = 0.0
        bs = max(512, int(args.batch_size))
        for i in range(0, n_v, bs):
            idx = np.arange(i, min(n_v, i + bs))
            pred, *_ = forward_batch(val_data, idx)
            diff = pred - val_data["target_wdl"][idx]
            loss_sum += float(np.sum(diff * diff))
        return loss_sum / max(1, n_v)

    def snapshot() -> dict[str, np.ndarray]:
        return {
            "ft_shared": ft_shared[:INPUT_SIZE].copy(),
            "ft_bucket": ft_bucket[:pad_kb].copy(),
            "ft_biases": ft_bias.copy(),
            "out_weights": out_w.copy(),
            "out_biases": out_b.copy(),
        }

    # AdamW moments
    m_sh, v_sh = np.zeros((INPUT_SIZE, H), dtype=np.float32), np.zeros((INPUT_SIZE, H), dtype=np.float32)
    m_bk, v_bk = np.zeros((pad_kb, H), dtype=np.float32), np.zeros((pad_kb, H), dtype=np.float32)
    m_fb, v_fb = np.zeros_like(ft_bias), np.zeros_like(ft_bias)
    m_ow, v_ow = np.zeros_like(out_w), np.zeros_like(out_w)
    m_ob, v_ob = np.zeros_like(out_b), np.zeros_like(out_b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    def adamw(param: np.ndarray, grad: np.ndarray, m: np.ndarray, v: np.ndarray, lr: float, wd: float) -> None:
        m[:] = beta1 * m + (1.0 - beta1) * grad
        v[:] = beta2 * v + (1.0 - beta2) * (grad * grad)
        mh = m / (1.0 - beta1**step)
        vh = v / (1.0 - beta2**step)
        param[:] = param * (1.0 - lr * wd) - lr * mh / (np.sqrt(vh) + eps)

    initial_val = eval_val()
    best_val = initial_val
    best_state = snapshot()
    history: list[dict[str, float]] = []

    n_train = len(train_data["target_wdl"])
    t_max = max(1, int(args.epochs))
    swa_k = min(int(args.swa_epochs), t_max) if int(args.swa_epochs) > 0 else 0
    swa_start = t_max - swa_k + 1
    swa_accum: dict[str, np.ndarray] | None = None
    swa_count = 0

    for epoch in range(1, t_max + 1):
        t_ep = time.time()
        lr_now = float(args.lr_min) + 0.5 * (float(args.lr) - float(args.lr_min)) * (
            1.0 + math.cos(math.pi * (epoch - 1) / t_max)
        )
        perm = rng.permutation(n_train)
        tr_sum = 0.0
        bs = int(args.batch_size)

        for i in range(0, n_train, bs):
            idx = perm[i : i + bs]
            m_b = len(idx)
            pred, s_kb, o_kb, s_base, o_base, ob, acc_us, acc_them, c_us, c_them, h_us, h_them = forward_batch(
                train_data, idx
            )
            tgt = train_data["target_wdl"][idx]
            diff = pred - tgt
            tr_sum += float(np.sum(diff * diff))

            # dL/d(raw) = (2/m_b) * (pred - tgt) * pred * (1 - pred)
            d_raw = ((2.0 / float(m_b)) * diff * pred * (1.0 - pred)).astype(np.float32)

            d_ow = np.zeros_like(out_w)
            d_ob = np.zeros_like(out_b)
            for b_i in range(B):
                bm = ob == b_i
                if np.any(bm):
                    dr = d_raw[bm]
                    d_ow[b_i, 0] = (dr[:, None] * h_us[bm]).sum(axis=0)
                    d_ow[b_i, 1] = (dr[:, None] * h_them[bm]).sum(axis=0)
                    d_ob[b_i] = dr.sum()

            mask_us = ((acc_us > 0.0) & (acc_us < 1.0)).astype(np.float32)
            mask_them = ((acc_them > 0.0) & (acc_them < 1.0)).astype(np.float32)
            ow_b = out_w[ob]
            d_acc_us = (d_raw[:, None] * (2.0 * c_us * mask_us)) * ow_b[:, 0, :]
            d_acc_them = (d_raw[:, None] * (2.0 * c_them * mask_them)) * ow_b[:, 1, :]

            d_fb = (d_acc_us + d_acc_them).sum(axis=0)

            # Vectorized zero-BLAS sparse scatter-add via sort + reduceat (immune to OpenBLAS contention)
            def _scatter_add(dst: np.ndarray, ids: np.ndarray, grads: np.ndarray, limit: int) -> None:
                flat_f = ids.reshape(-1)
                mask = flat_f < limit
                valid_f = flat_f[mask]
                if valid_f.size == 0:
                    return
                valid_r = np.broadcast_to(np.arange(len(grads), dtype=np.int32)[:, None], ids.shape).reshape(-1)[mask]
                order = np.argsort(valid_f, kind="mergesort")
                sf = valid_f[order]
                sr = valid_r[order]
                uniq_f, start_idx = np.unique(sf, return_index=True)
                dst[uniq_f] += np.add.reduceat(grads[sr], start_idx, axis=0)

            d_sh = np.zeros((INPUT_SIZE, H), dtype=np.float32)
            _scatter_add(d_sh, s_base, d_acc_us, INPUT_SIZE)
            _scatter_add(d_sh, o_base, d_acc_them, INPUT_SIZE)

            d_bk = np.zeros((pad_kb, H), dtype=np.float32)
            _scatter_add(d_bk, s_kb, d_acc_us, pad_kb)
            _scatter_add(d_bk, o_kb, d_acc_them, pad_kb)

            step += 1
            adamw(ft_shared[:INPUT_SIZE], d_sh, m_sh, v_sh, lr_now, float(args.wd_shared))
            adamw(ft_bucket[:pad_kb], d_bk, m_bk, v_bk, lr_now, float(args.wd_bucket))
            adamw(ft_bias, d_fb, m_fb, v_fb, lr_now, 0.0)
            adamw(out_w, d_ow, m_ow, v_ow, lr_now, float(args.wd_shared))
            adamw(out_b, d_ob, m_ob, v_ob, lr_now, 0.0)
            clamp_weights()

        tr_loss = tr_sum / max(1, n_train)
        val_loss = eval_val()
        if val_loss < best_val:
            best_val = val_loss
            best_state = snapshot()
        if swa_k > 0 and epoch >= swa_start:
            cur = snapshot()
            if swa_accum is None:
                swa_accum = {k: v.astype(np.float64, copy=True) for k, v in cur.items()}
            else:
                for k in swa_accum:
                    swa_accum[k] += cur[k].astype(np.float64)
            swa_count += 1

        pos_per_s = n_train / max(1e-3, time.time() - t_ep)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": round(tr_loss, 7),
                "val_loss": round(val_loss, 7),
                "lr": round(lr_now, 8),
                "pos_per_sec": round(pos_per_s, 1),
            }
        )
        print(
            f"[train_nnue_v3] epoch={epoch}/{t_max} train_mse={tr_loss:.6f} "
            f"val_mse={val_loss:.6f} best_val={best_val:.6f} lr={lr_now:.6g} "
            f"speed={pos_per_s:,.0f} pos/s backend=numpy-cpu-smoke",
            flush=True,
        )

    swa_used = False
    swa_val_loss: float | None = None
    if swa_accum is not None and swa_count > 1:
        swa_state = {k: (v / float(swa_count)).astype(np.float32) for k, v in swa_accum.items()}
        ft_shared[:INPUT_SIZE] = swa_state["ft_shared"]
        ft_bucket[:pad_kb] = swa_state["ft_bucket"]
        ft_bias[:] = swa_state["ft_biases"]
        out_w[:] = swa_state["out_weights"]
        out_b[:] = swa_state["out_biases"]
        clamp_weights()
        swa_val_loss = eval_val()
        if swa_val_loss <= best_val:
            best_val = swa_val_loss
            best_state = swa_state
            swa_used = True

    return {
        "backend": "numpy-cpu-smoke",
        "device": "cpu",
        "gpu_name": "",
        "gpu_resident": False,
        "torch_version": "",
        "initial_val_loss": initial_val,
        "best_val_loss": best_val,
        "swa_val_loss": swa_val_loss,
        "swa_used": swa_used,
        "history": history,
        "best_state": best_state,
    }


def verify_export_cli(net_path: Path, data_path: Path | None, limit: int = 200) -> dict[str, Any]:
    """Validate a .vnnue v3 file header, exact byte size, weight bounds, and forward math."""
    w = read_vnnue_v3(net_path)
    actual_size = net_path.stat().st_size
    exp_size = expected_vnnue_v3_size(w.king_buckets, w.hidden_size, w.out_buckets)

    scores: list[int] = []
    if data_path is not None and data_path.is_file():
        recs = vfmt.load_samples_raw([data_path], max_samples=limit)
        for rec in recs:
            sf, of, pc = decode_sample_kb_features(
                int(rec["occ"]), rec["pieces"], int(rec["stm"]), w.king_buckets, w.mirrored
            )
            scores.append(eval_vnnue_v3_int(w, sf, of, pc))
    else:
        # Synthetic check on startpos features (32 pieces)
        start_feats = list(range(32))
        scores.append(eval_vnnue_v3_int(w, start_feats, start_feats, 32))

    # Verify AVX2 int16 product bound (max |QA * out_w| <= 255 * 127 = 32385 < 32767)
    max_abs_ow = int(np.max(np.abs(w.out_weights)))
    max_prod_i16 = QA * max_abs_ow
    if max_prod_i16 > 32767:
        raise ValueError(f"AVX2 int16 overflow risk: QA * max|out_w| = {max_prod_i16}")

    return {
        "ok": actual_size == exp_size and max_abs_ow <= OUT_W_INT_MAX,
        "path": str(net_path),
        "file_size": actual_size,
        "expected_file_size": exp_size,
        "sha256": vfmt.sha256_file(net_path),
        "king_buckets": w.king_buckets,
        "mirrored": w.mirrored,
        "hidden_size": w.hidden_size,
        "out_buckets": w.out_buckets,
        "eval_scale": w.eval_scale,
        "flags": w.flags,
        "mode": "residual" if (w.flags & FLAG_RESIDUAL) else "pure",
        "max_abs_out_weight": max_abs_ow,
        "positions_evaluated": len(scores),
        "min_cp": min(scores) if scores else 0,
        "max_cp": max(scores) if scores else 0,
    }


def write_v3_manifest(
    net_path: Path,
    w: VnnueV3Weights,
    manifest_path: Path | None,
    extra: dict[str, Any] | None = None,
) -> Path:
    out_p = manifest_path if manifest_path is not None else Path(f"{net_path}.manifest.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "format": "vnnue-v3",
        "magic": "VNNUE03",
        "version": VERSION_V3,
        "architecture": (
            f"Factorized Mirrored ({w.king_buckets}x{INPUT_SIZE}->{w.hidden_size})x2->{w.out_buckets} SCReLU"
        ),
        "mode": "residual" if (w.flags & FLAG_RESIDUAL) else "pure",
        "constants": {
            "input_size": INPUT_SIZE,
            "king_buckets": w.king_buckets,
            "mirrored": 1 if w.mirrored else 0,
            "hidden_size": w.hidden_size,
            "out_buckets": w.out_buckets,
            "qa": QA,
            "qb": QB,
            "eval_scale": w.eval_scale,
            "flags": w.flags,
        },
        "file_name": net_path.name,
        "file_size": net_path.stat().st_size,
        "sha256": vfmt.sha256_file(net_path),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if extra:
        manifest.update(extra)
    tmp_p = out_p.with_name(f"{out_p.name}.{os.getpid()}.tmp")
    tmp_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_p, out_p)
    return out_p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="PyTorch CUDA .vnnue v3 Factorized (K*768 -> H)x2 -> B SCReLU trainer & verifier"
    )
    p.add_argument("--verify-export", type=Path, default=None, help="Verify an exported .vnnue v3 file and exit")
    p.add_argument("--data", nargs="+", default=[], help="Train 32-byte .bin shard path(s)")
    p.add_argument("--val-data", nargs="*", default=[], help="Optional held-out validation 32-byte .bin shard(s)")
    p.add_argument("--out", type=Path, default=None, help="Output .vnnue v3 path")
    p.add_argument("--manifest", type=Path, default=None, help="Output JSON manifest path")
    p.add_argument("--king-buckets", type=int, default=8, choices=[1, 4, 8], help="King buckets (default: 8)")
    p.add_argument("--mirrored", action=argparse.BooleanOptionalAction, default=True, help="Horizontal mirroring (default: True)")
    p.add_argument("--hidden", type=int, default=512, choices=[128, 256, 512], help="Hidden size (default: 512)")
    p.add_argument("--out-buckets", type=int, default=8, help="Piece-count output buckets 1..8 (default: 8)")
    p.add_argument("--mode", choices=["pure", "residual"], default="pure", help="pure (flags=0) or residual (flags=3)")
    p.add_argument("--epochs", type=int, default=30, help="Training epochs (default: 30)")
    p.add_argument("--swa-epochs", type=int, default=5, help="SWA window over final N epochs (default: 5)")
    p.add_argument("--batch-size", type=int, default=16384, help="Batch size (default: 16384)")
    p.add_argument("--lr", type=float, default=1e-3, help="Initial AdamW LR (default: 1e-3)")
    p.add_argument("--lr-min", type=float, default=5e-5, help="Cosine final LR (default: 5e-5)")
    p.add_argument("--wd-shared", type=float, default=1e-4, help="Weight decay for shared FT & out weights (default: 1e-4)")
    p.add_argument("--wd-bucket", type=float, default=1e-3, help="Weight decay for king-bucket deltas (default: 1e-3)")
    p.add_argument("--wdl-lambda", type=float, default=0.25, help="Game outcome weight for WDL positions (default: 0.25; 0 for eval-only)")
    p.add_argument("--val-split", type=float, default=0.05, help="Val split when --val-data not given (default: 0.05)")
    p.add_argument("--max-samples", type=int, default=0, help="Optional cap on loaded train samples (0=all)")
    p.add_argument("--max-val-samples", type=int, default=0, help="Optional cap on loaded val samples (0=all)")
    p.add_argument("--seed", type=int, default=42, help="PRNG seed (default: 42)")
    p.add_argument("--checkpoint", type=Path, default=None, help="Optional PyTorch checkpoint output path")
    p.add_argument("--resume", type=Path, default=None, help="Optional PyTorch checkpoint to resume")
    p.add_argument("--baseline-val-loss", type=float, default=None, help="Optional baseline val loss gate")
    p.add_argument("--allow-cpu-smoke", action="store_true", help=f"Allow CPU execution for tiny smoke runs (<= {MAX_CPU_SMOKE_SAMPLES})")
    p.add_argument("--json", action="store_true", help="Print JSON summary")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.time()

    if args.verify_export is not None:
        data_p = Path(args.data[0]) if args.data else None
        rep = verify_export_cli(args.verify_export, data_p)
        print(json.dumps(rep, indent=2), flush=True)
        return 0 if rep["ok"] else 1

    if not args.data or args.out is None:
        print("Error: --data and --out are required unless --verify-export is used", file=sys.stderr)
        return 2

    torch_ok = False
    cuda_ok = False
    try:
        import torch  # noqa: F401

        torch_ok = True
        cuda_ok = bool(torch.cuda.is_available())
    except ImportError:
        torch_ok = False
        cuda_ok = False

    if not cuda_ok and not args.allow_cpu_smoke:
        print(
            "Error: CUDA GPU required for .vnnue v3 training. Use tools/train_vijo_neo_nnue_colab.py --v3,\n"
            f"or pass --allow-cpu-smoke for tiny local tests (<= {MAX_CPU_SMOKE_SAMPLES} samples).",
            file=sys.stderr,
        )
        return 2

    train_records = vfmt.load_samples_raw(args.data, max_samples=args.max_samples)
    if args.val_data:
        val_records = vfmt.load_samples_raw(args.val_data, max_samples=args.max_val_samples)
    else:
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(len(train_records))
        v_cnt = max(64, int(round(len(train_records) * args.val_split)))
        v_cnt = min(v_cnt, len(train_records) - 64)
        val_records = train_records[perm[:v_cnt]]
        train_records = train_records[perm[v_cnt:]]

    if not cuda_ok and len(train_records) > MAX_CPU_SMOKE_SAMPLES:
        print(
            f"Error: --allow-cpu-smoke refuses > {MAX_CPU_SMOKE_SAMPLES} train samples (got {len(train_records)}).",
            file=sys.stderr,
        )
        return 2

    print(
        f"[train_nnue_v3] arch=({args.king_buckets}x768->{args.hidden})x2->{args.out_buckets} "
        f"mode={args.mode} train={len(train_records):,} val={len(val_records):,} "
        f"epochs={args.epochs} swa={args.swa_epochs} bs={args.batch_size} cuda={cuda_ok} torch={torch_ok}",
        flush=True,
    )

    t_unp = time.time()
    train_data = unpack_records_padded_v3(
        train_records, args.king_buckets, args.mirrored, args.out_buckets, args.wdl_lambda
    )
    val_data = unpack_records_padded_v3(
        val_records, args.king_buckets, args.mirrored, args.out_buckets, args.wdl_lambda
    )
    print(f"[train_nnue_v3] unpacked shards in {time.time() - t_unp:.2f}s", flush=True)

    if cuda_ok:
        res = _train_pytorch_v3(train_data, val_data, args, "cuda")
    elif torch_ok:
        res = _train_pytorch_v3(train_data, val_data, args, "cpu")
    else:
        res = _train_numpy_cpu_smoke_v3(train_data, val_data, args)

    flags = 0 if args.mode == "pure" else (FLAG_RESIDUAL | FLAG_WDL_TRAINED)
    st = res["best_state"]
    quantized = fold_and_quantize_v3(
        ft_shared=st["ft_shared"],
        ft_bucket=st["ft_bucket"],
        ft_biases=st["ft_biases"],
        out_weights=st["out_weights"],
        out_biases=st["out_biases"],
        king_buckets=args.king_buckets,
        mirrored=args.mirrored,
        hidden_size=args.hidden,
        out_buckets=args.out_buckets,
        flags=flags,
        eval_scale=EVAL_SCALE,
    )
    quant_val = _eval_quantized_val_mse(
        quantized, val_records, val_data["target_wdl"], val_data["classical_stm"], args.mode
    )
    write_info = write_vnnue_v3(args.out, quantized)

    init_val = float(res["initial_val_loss"])
    best_val = float(res["best_val_loss"])
    kept = (best_val < init_val) and (args.baseline_val_loss is None or best_val < float(args.baseline_val_loss))
    elapsed = round(time.time() - t0, 3)

    summary: dict[str, Any] = {
        "ok": True,
        "format": "vnnue-v3",
        "kept": kept,
        "backend": res["backend"],
        "device": res["device"],
        "gpu_name": res["gpu_name"],
        "gpu_resident": res["gpu_resident"],
        "torch_version": res["torch_version"],
        "king_buckets": args.king_buckets,
        "mirrored": args.mirrored,
        "hidden_size": args.hidden,
        "out_buckets": args.out_buckets,
        "mode": args.mode,
        "flags": flags,
        "train_samples": int(len(train_records)),
        "val_samples": int(len(val_records)),
        "epochs": int(args.epochs),
        "swa_epochs": int(args.swa_epochs),
        "swa_used": bool(res["swa_used"]),
        "swa_val_loss": res["swa_val_loss"],
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "lr_min": float(args.lr_min),
        "wd_shared": float(args.wd_shared),
        "wd_bucket": float(args.wd_bucket),
        "wdl_lambda": float(args.wdl_lambda),
        "val_loss_before": round(init_val, 7),
        "val_loss_after": round(best_val, 7),
        "val_loss_before_raw": init_val,
        "val_loss_after_raw": best_val,
        "val_loss_delta": round(best_val - init_val, 7),
        "quantized_val_loss": round(quant_val, 7),
        "out_path": write_info["path"],
        "file_size": write_info["file_size"],
        "expected_file_size": write_info["expected_file_size"],
        "sha256": write_info["sha256"],
        "elapsed_seconds": elapsed,
        "history": res["history"],
    }

    manifest_path = write_v3_manifest(
        args.out,
        quantized,
        args.manifest,
        extra={"training": {k: v for k, v in summary.items() if k not in ("out_path", "file_size", "sha256", "history")}},
    )
    summary["manifest_path"] = str(manifest_path)

    print(
        f"[train_nnue_v3] DONE out={args.out} size={write_info['file_size']:,}B "
        f"sha256={write_info['sha256'][:16]} val_mse={init_val:.6f}->{best_val:.6f} "
        f"quant_val={quant_val:.6f} swa_used={res['swa_used']} elapsed={elapsed:.2f}s",
        flush=True,
    )
    if args.json:
        print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
