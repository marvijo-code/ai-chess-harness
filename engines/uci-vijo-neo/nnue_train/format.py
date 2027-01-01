"""Single source of truth for the uci-vijo-neo .vnnue v1 binary contract and 32-byte datagen records.

Architecture: Perspective HalfKP-768 (768 -> 512)x2 -> 1 with SCReLU (clamp(x, 0, QA)^2).
Constants:
  INPUT_SIZE = 768
  HIDDEN_SIZE = 512
  QA = 255
  QB = 64
  EVAL_SCALE = 400
  EXPECTED_FILE_SIZE = 789,538 bytes
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import struct
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

MAGIC = b"VNNUE01\x00"
VERSION = 1
INPUT_SIZE = 768
HIDDEN_SIZE = 512
QA = 255
QB = 64
EVAL_SCALE = 400
HEADER_FMT = "<8s6I"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 32 bytes (magic[8] + 6x uint32; 32-byte AVX2 aligned)

FT_WEIGHT_COUNT = INPUT_SIZE * HIDDEN_SIZE  # 393,216
FT_BIAS_COUNT = HIDDEN_SIZE  # 512
OUT_WEIGHT_COUNT = 2 * HIDDEN_SIZE  # 1,024
OUT_BIAS_COUNT = 1

EXPECTED_FILE_SIZE = (
    HEADER_SIZE
    + FT_WEIGHT_COUNT * 2
    + FT_BIAS_COUNT * 2
    + OUT_WEIGHT_COUNT * 2
    + OUT_BIAS_COUNT * 2
)  # 789,538 bytes

assert HEADER_SIZE == 32
assert EXPECTED_FILE_SIZE == 789_538

# Quantization clamping bounds matching C++ int16/AVX2 overflow-free invariants
FT_FLOAT_CLAMP = 1.98
OUT_W_INT_MAX = 127
OUT_W_FLOAT_CLAMP = OUT_W_INT_MAX / float(QB)  # 127 / 64 = 1.984375
OUT_B_INT_MAX = 32767
OUT_B_FLOAT_CLAMP = OUT_B_INT_MAX / float(QA * QB)

# 32-byte packed VijoTrainSample binary record layout (little-endian)
SAMPLE_DTYPE = np.dtype(
    [
        ("occ", "<u8"),
        ("pieces", "u1", (16,)),
        ("score", "<i2"),
        ("wdl", "u1"),
        ("stm", "u1"),
        ("ply", "u1"),
        ("flags", "u1"),
        ("extra", "<u2"),
    ]
)
SAMPLE_SIZE = SAMPLE_DTYPE.itemsize
assert SAMPLE_SIZE == 32


@dataclasses.dataclass
class VnnueV1Weights:
    """Quantized int16 weights for .vnnue v1."""

    ft_weights: np.ndarray  # shape (768, 512), dtype int16
    ft_biases: np.ndarray  # shape (512,), dtype int16
    out_weights: np.ndarray  # shape (2, 512), dtype int16, strictly in [-127, 127]
    out_bias: int  # signed int16 in [-32767, 32767]

    def validate(self) -> None:
        if self.ft_weights.shape != (INPUT_SIZE, HIDDEN_SIZE) or self.ft_weights.dtype != np.int16:
            raise ValueError(
                f"ft_weights must be int16 ({INPUT_SIZE}, {HIDDEN_SIZE}), got {self.ft_weights.dtype} {self.ft_weights.shape}"
            )
        if self.ft_biases.shape != (HIDDEN_SIZE,) or self.ft_biases.dtype != np.int16:
            raise ValueError(
                f"ft_biases must be int16 ({HIDDEN_SIZE},), got {self.ft_biases.dtype} {self.ft_biases.shape}"
            )
        if self.out_weights.shape != (2, HIDDEN_SIZE) or self.out_weights.dtype != np.int16:
            raise ValueError(
                f"out_weights must be int16 (2, {HIDDEN_SIZE}), got {self.out_weights.dtype} {self.out_weights.shape}"
            )
        max_out = int(np.max(np.abs(self.out_weights))) if self.out_weights.size else 0
        if max_out > OUT_W_INT_MAX:
            raise ValueError(
                f"out_weights magnitude {max_out} exceeds strict AVX2 int16 bound {OUT_W_INT_MAX}"
            )
        if not (-OUT_B_INT_MAX <= int(self.out_bias) <= OUT_B_INT_MAX):
            raise ValueError(f"out_bias {self.out_bias} outside [-{OUT_B_INT_MAX}, {OUT_B_INT_MAX}]")


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def quantize_float_weights(
    ft_weights: np.ndarray,
    ft_biases: np.ndarray,
    out_weights: np.ndarray,
    out_bias: float,
) -> VnnueV1Weights:
    """Quantize float32/float64 NNUE weights to exact .vnnue v1 int16 representation."""
    ft_w_clamped = np.clip(np.asarray(ft_weights, dtype=np.float64), -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP)
    ft_b_clamped = np.clip(np.asarray(ft_biases, dtype=np.float64), -FT_FLOAT_CLAMP, FT_FLOAT_CLAMP)
    out_w_clamped = np.clip(
        np.asarray(out_weights, dtype=np.float64), -OUT_W_FLOAT_CLAMP, OUT_W_FLOAT_CLAMP
    )

    ft_w_q = np.rint(ft_w_clamped * QA).astype(np.int16)
    ft_b_q = np.rint(ft_b_clamped * QA).astype(np.int16)
    out_w_q = np.clip(np.rint(out_w_clamped * QB), -OUT_W_INT_MAX, OUT_W_INT_MAX).astype(np.int16)
    out_b_q = int(np.clip(np.rint(float(out_bias) * QA * QB), -OUT_B_INT_MAX, OUT_B_INT_MAX))

    w = VnnueV1Weights(
        ft_weights=np.ascontiguousarray(ft_w_q, dtype=np.int16),
        ft_biases=np.ascontiguousarray(ft_b_q, dtype=np.int16),
        out_weights=np.ascontiguousarray(out_w_q, dtype=np.int16),
        out_bias=out_b_q,
    )
    w.validate()
    return w


def write_vnnue_v1(path: Path | str, weights: VnnueV1Weights) -> dict[str, Any]:
    """Atomically write a .vnnue v1 binary file and return size + SHA-256 metadata."""
    weights.validate()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")

    header = struct.pack(
        HEADER_FMT,
        MAGIC,
        VERSION,
        INPUT_SIZE,
        HIDDEN_SIZE,
        QA,
        QB,
        EVAL_SCALE,
    )
    payload = bytearray(header)
    payload.extend(np.ascontiguousarray(weights.ft_weights, dtype="<i2").tobytes())
    payload.extend(np.ascontiguousarray(weights.ft_biases, dtype="<i2").tobytes())
    payload.extend(np.ascontiguousarray(weights.out_weights, dtype="<i2").tobytes())
    payload.extend(struct.pack("<h", int(weights.out_bias)))

    if len(payload) != EXPECTED_FILE_SIZE:
        raise RuntimeError(
            f"Internal serialization error: got {len(payload)} bytes, expected {EXPECTED_FILE_SIZE}"
        )

    tmp_path.write_bytes(payload)
    os.replace(tmp_path, out_path)

    digest = hashlib.sha256(payload).hexdigest()
    return {
        "path": str(out_path),
        "file_size": len(payload),
        "sha256": digest,
    }


def read_vnnue_v1(path: Path | str) -> VnnueV1Weights:
    """Read and strictly validate a .vnnue v1 binary file."""
    in_path = Path(path)
    raw = in_path.read_bytes()
    if len(raw) != EXPECTED_FILE_SIZE:
        raise ValueError(
            f"{in_path}: expected exact size {EXPECTED_FILE_SIZE} bytes, got {len(raw)}"
        )

    magic, version, input_size, hidden_size, qa, qb, eval_scale = struct.unpack_from(
        HEADER_FMT, raw, 0
    )
    if magic != MAGIC:
        raise ValueError(f"{in_path}: invalid magic {magic!r}, expected {MAGIC!r}")
    if version != VERSION:
        raise ValueError(f"{in_path}: unsupported version {version}, expected {VERSION}")
    if (input_size, hidden_size, qa, qb, eval_scale) != (
        INPUT_SIZE,
        HIDDEN_SIZE,
        QA,
        QB,
        EVAL_SCALE,
    ):
        raise ValueError(
            f"{in_path}: header mismatch "
            f"(input={input_size}, hidden={hidden_size}, qa={qa}, qb={qb}, scale={eval_scale})"
        )

    offset = HEADER_SIZE
    ft_bytes = FT_WEIGHT_COUNT * 2
    ft_w = np.frombuffer(raw, dtype="<i2", count=FT_WEIGHT_COUNT, offset=offset).reshape(
        (INPUT_SIZE, HIDDEN_SIZE)
    )
    offset += ft_bytes

    ft_b = np.frombuffer(raw, dtype="<i2", count=FT_BIAS_COUNT, offset=offset)
    offset += FT_BIAS_COUNT * 2

    out_w = np.frombuffer(raw, dtype="<i2", count=OUT_WEIGHT_COUNT, offset=offset).reshape(
        (2, HIDDEN_SIZE)
    )
    offset += OUT_WEIGHT_COUNT * 2

    (out_b,) = struct.unpack_from("<h", raw, offset)
    offset += 2
    assert offset == EXPECTED_FILE_SIZE

    w = VnnueV1Weights(
        ft_weights=np.array(ft_w, dtype=np.int16, copy=True),
        ft_biases=np.array(ft_b, dtype=np.int16, copy=True),
        out_weights=np.array(out_w, dtype=np.int16, copy=True),
        out_bias=int(out_b),
    )
    w.validate()
    return w


def write_manifest(
    net_path: Path | str,
    manifest_path: Path | str | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write an atomic JSON manifest for a .vnnue v1 network file."""
    net_p = Path(net_path)
    out_p = Path(manifest_path) if manifest_path is not None else Path(f"{net_p}.manifest.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    size = net_p.stat().st_size
    if size != EXPECTED_FILE_SIZE:
        raise ValueError(f"Refusing manifest for {net_p}: size {size} != {EXPECTED_FILE_SIZE}")

    manifest: dict[str, Any] = {
        "format": "vnnue-v1",
        "magic": "VNNUE01",
        "version": VERSION,
        "architecture": f"HalfKP-768 ({INPUT_SIZE}->{HIDDEN_SIZE})x2->1 SCReLU",
        "constants": {
            "input_size": INPUT_SIZE,
            "hidden_size": HIDDEN_SIZE,
            "qa": QA,
            "qb": QB,
            "eval_scale": EVAL_SCALE,
        },
        "file_name": net_p.name,
        "file_size": size,
        "sha256": sha256_file(net_p),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if extra:
        manifest.update(extra)

    tmp_p = out_p.with_name(f"{out_p.name}.{os.getpid()}.tmp")
    tmp_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_p, out_p)
    return out_p


def feature_index(piece_color: int, pt_idx: int, sq: int, persp: int) -> int:
    """Compute HalfKP-768 feature index (0..767) matching frozen contract.

    piece_color: 0=White, 1=Black
    pt_idx: 0=P, 1=N, 2=B, 3=R, 4=Q, 5=K
    sq: 0..63 (a1=0..h8=63)
    persp: 0=White, 1=Black
    """
    rel_color = 0 if piece_color == persp else 1
    rel_sq = sq if persp == 0 else (sq ^ 56)
    return rel_color * 384 + pt_idx * 64 + rel_sq


def decode_sample_features(occ: int, pieces_bytes: bytes | np.ndarray, stm: int) -> tuple[list[int], list[int]]:
    """Decode one 32-byte sample's occ + pieces into (stm_features, opp_features)."""
    stm_feats: list[int] = []
    opp_feats: list[int] = []
    opp = stm ^ 1
    bb = int(occ)
    idx = 0
    while bb and idx < 32:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        byte_val = int(pieces_bytes[idx >> 1])
        nib = (byte_val & 0x0F) if ((idx & 1) == 0) else ((byte_val >> 4) & 0x0F)
        piece_color = 0 if nib < 6 else 1
        pt_idx = nib % 6
        stm_feats.append(feature_index(piece_color, pt_idx, sq, stm))
        opp_feats.append(feature_index(piece_color, pt_idx, sq, opp))
        idx += 1
    return stm_feats, opp_feats


def trunc_div(num: int, den: int) -> int:
    """Signed integer division truncating toward zero (exact C++ '/' semantics)."""
    if num >= 0:
        return num // den
    return -((-num) // den)


def eval_vnnue_int(
    weights: VnnueV1Weights,
    stm_features: Sequence[int],
    opp_features: Sequence[int],
) -> int:
    """Exact Python reference integer forward pass matching C++ AVX2 bit-for-bit."""
    acc_us = weights.ft_biases.astype(np.int32, copy=True)
    for f in stm_features:
        acc_us += weights.ft_weights[f].astype(np.int32)
    acc_us_i16 = acc_us.astype(np.int16)

    acc_them = weights.ft_biases.astype(np.int32, copy=True)
    for f in opp_features:
        acc_them += weights.ft_weights[f].astype(np.int32)
    acc_them_i16 = acc_them.astype(np.int16)

    v_us = np.clip(acc_us_i16, 0, QA).astype(np.int64)
    v_them = np.clip(acc_them_i16, 0, QA).astype(np.int64)
    w_us = weights.out_weights[0].astype(np.int64)
    w_them = weights.out_weights[1].astype(np.int64)

    sum_us = int(np.sum(v_us * v_us * w_us, dtype=np.int64))
    sum_them = int(np.sum(v_them * v_them * w_them, dtype=np.int64))
    total = sum_us + sum_them + int(weights.out_bias) * QA
    return trunc_div(total * EVAL_SCALE, QA * QA * QB)


def resolve_data_files(data_specs: Sequence[str | Path]) -> list[Path]:
    """Expand files and directories into a sorted list of non-empty .bin shard paths."""
    files: list[Path] = []
    for raw in data_specs:
        p = Path(raw)
        if p.is_dir():
            files.extend(sorted(f for f in p.glob("*.bin") if f.is_file() and f.stat().st_size > 0))
        elif p.is_file():
            files.append(p)
        else:
            matches = sorted(Path().glob(str(raw))) if not p.is_absolute() else sorted(p.parent.glob(p.name))
            files.extend(f for f in matches if f.is_file() and f.stat().st_size > 0)
    # Deduplicate preserving order
    seen: set[Path] = set()
    unique: list[Path] = []
    for f in files:
        rf = f.resolve()
        if rf not in seen:
            seen.add(rf)
            unique.append(f)
    return unique


def load_samples_raw(data_specs: Sequence[str | Path], max_samples: int = 0) -> np.ndarray:
    """Load packed 32-byte VijoTrainSample records from one or more binary shards."""
    files = resolve_data_files(data_specs)
    if not files:
        raise FileNotFoundError(f"No datagen .bin files found for: {list(data_specs)}")

    chunks: list[np.ndarray] = []
    remaining = int(max_samples) if max_samples > 0 else 0

    for fp in files:
        size = fp.stat().st_size
        if size % SAMPLE_SIZE != 0:
            raise ValueError(
                f"{fp}: file size {size} is not a multiple of {SAMPLE_SIZE} bytes"
            )
        n_file = size // SAMPLE_SIZE
        if n_file == 0:
            continue
        count = min(n_file, remaining) if remaining > 0 else n_file
        arr = np.fromfile(fp, dtype=SAMPLE_DTYPE, count=count)
        chunks.append(arr)
        if remaining > 0:
            remaining -= len(arr)
            if remaining <= 0:
                break

    if not chunks:
        raise ValueError("Loaded 0 samples from provided data files")
    if len(chunks) == 1:
        return chunks[0]
    return np.concatenate(chunks, axis=0)


def unpack_samples_csr(records: np.ndarray) -> dict[str, np.ndarray]:
    """Vectorized unpack of 32-byte records into CSR feature arrays + STM-POV targets.

    Returns dict with:
      stm_feats: (M,) int32 flat feature indices for side-to-move perspective
      opp_feats: (M,) int32 flat feature indices for opponent perspective
      offsets:   (N,) int64 starting index in stm_feats/opp_feats for each sample
      counts:    (N,) int32 piece count for each sample
      score_stm: (N,) float32 STM-POV search score in cp
      wdl_stm:   (N,) float32 STM-POV game outcome in {0.0, 0.5, 1.0}
      stm:       (N,) uint8 side to move (0=White, 1=Black)
      ply:       (N,) uint8 game ply
    """
    n = len(records)
    occ = np.ascontiguousarray(records["occ"], dtype="<u8")
    pieces = np.ascontiguousarray(records["pieces"], dtype=np.uint8)
    score_white = records["score"].astype(np.float32)
    wdl_white = records["wdl"].astype(np.float32) * 0.5  # 0->0.0, 1->0.5, 2->1.0
    stm = records["stm"].astype(np.uint8)
    ply = records["ply"].astype(np.uint8)

    # Convert White-POV score & WDL to STM-POV to match (acc_us, acc_them) perspective
    is_black = stm == 1
    score_stm = np.where(is_black, -score_white, score_white).astype(np.float32)
    wdl_stm = np.where(is_black, 1.0 - wdl_white, wdl_white).astype(np.float32)

    # Bit-unpack occ (little-endian uint64 -> (N, 64) bits with column sq = 0..63)
    occ_bytes = occ.view(np.uint8).reshape(n, 8)
    bits = np.unpackbits(occ_bytes, axis=1, bitorder="little")

    counts = bits.sum(axis=1, dtype=np.int32)
    if np.any(counts > 32):
        raise ValueError("Corrupt sample: more than 32 pieces on board")

    offsets = np.cumsum(counts, dtype=np.int64) - counts.astype(np.int64)
    row_idx, sq_idx = np.nonzero(bits)
    pos_in_row = np.arange(len(row_idx), dtype=np.int64) - np.repeat(offsets, counts)

    nibbles = np.empty((n, 32), dtype=np.uint8)
    nibbles[:, 0::2] = pieces & 0x0F
    nibbles[:, 1::2] = pieces >> 4

    flat_nib = nibbles[row_idx, pos_in_row]
    if np.any(flat_nib >= 12):
        raise ValueError("Corrupt sample: piece nibble >= 12")

    flat_pcolor = (flat_nib >= 6).astype(np.int32)
    flat_pt = (flat_nib % 6).astype(np.int32)
    flat_sq = sq_idx.astype(np.int32)
    flat_stm = np.repeat(stm.astype(np.int32), counts)

    rel_c_stm = (flat_pcolor != flat_stm).astype(np.int32)
    rel_sq_stm = np.where(flat_stm == 0, flat_sq, flat_sq ^ 56)
    stm_feats = (rel_c_stm * 384 + flat_pt * 64 + rel_sq_stm).astype(np.int32)

    rel_c_opp = 1 - rel_c_stm
    rel_sq_opp = np.where(flat_stm == 0, flat_sq ^ 56, flat_sq)
    opp_feats = (rel_c_opp * 384 + flat_pt * 64 + rel_sq_opp).astype(np.int32)

    return {
        "stm_feats": stm_feats,
        "opp_feats": opp_feats,
        "offsets": offsets,
        "counts": counts,
        "score_stm": score_stm,
        "wdl_stm": wdl_stm,
        "stm": stm,
        "ply": ply,
    }


def make_random_weights(seed: int = 12345) -> VnnueV1Weights:
    """Create deterministic random quantized .vnnue v1 weights for testing/parity checks."""
    rng = np.random.default_rng(seed)
    ft_w = rng.uniform(-0.8, 0.8, size=(INPUT_SIZE, HIDDEN_SIZE))
    ft_b = rng.uniform(-0.2, 0.2, size=(HIDDEN_SIZE,))
    out_w = rng.uniform(-1.5, 1.5, size=(2, HIDDEN_SIZE))
    out_b = float(rng.uniform(-0.2, 0.2))
    return quantize_float_weights(ft_w, ft_b, out_w, out_b)
