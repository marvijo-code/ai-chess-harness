#!/usr/bin/env python3
"""Binary .vtf INT8 format, tokenization, and pure-NumPy reference forward pass.

Format: VIJOTF01 (little-endian)
- 64-byte fixed header:
    magic[8]       = b"VIJOTF01"
    version        = uint32 (1)
    d_model        = uint32
    n_layers       = uint32
    n_heads        = uint32
    d_ff           = uint32
    smolgen_dim    = uint32
    d_pol          = uint32
    d_val          = uint32
    d_mlh          = uint32
    in_features    = uint32 (20)
    flags          = uint32 (0)
    payload_bytes  = uint64
    reserved       = uint32 (0)
- Payload: ordered per-row symmetric INT8 matrices (int8 weights + float32 row scales
  + optional float32 bias) and float32 RMSNorm gains / positional embeddings.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

VTF_MAGIC = b"VIJOTF01"
VTF_VERSION = 1
VTF_HEADER_FMT = "<8s11IQI"
VTF_HEADER_SIZE = struct.calcsize(VTF_HEADER_FMT)
assert VTF_HEADER_SIZE == 64

NUM_SQUARES = 64
IN_FEATURES = 20
POLICY_BASE_SIZE = 4096
POLICY_UNDERPROMO_SIZE = 72  # 8 from_files * 3 dirs (-1,0,+1) * 3 pieces (N,B,R)
POLICY_SIZE = POLICY_BASE_SIZE + POLICY_UNDERPROMO_SIZE  # 4168
RMS_EPS = 1e-5
EVAL_SCALE_CP = 200.0

PRESETS: dict[str, dict[str, int]] = {
    "micro": {
        "d_model": 128,
        "n_layers": 4,
        "n_heads": 4,
        "d_ff": 384,
        "smolgen_dim": 32,
        "d_pol": 32,
        "d_val": 64,
        "d_mlh": 32,
    },
    "base": {
        "d_model": 256,
        "n_layers": 6,
        "n_heads": 8,
        "d_ff": 768,
        "smolgen_dim": 32,
        "d_pol": 64,
        "d_val": 128,
        "d_mlh": 32,
    },
    "strong": {
        "d_model": 384,
        "n_layers": 8,
        "n_heads": 8,
        "d_ff": 1024,
        "smolgen_dim": 48,
        "d_pol": 64,
        "d_val": 128,
        "d_mlh": 32,
    },
}

_PIECE_CHAR_MAP = {
    "P": (0, 0),
    "N": (0, 1),
    "B": (0, 2),
    "R": (0, 3),
    "Q": (0, 4),
    "K": (0, 5),
    "p": (1, 0),
    "n": (1, 1),
    "b": (1, 2),
    "r": (1, 3),
    "q": (1, 4),
    "k": (1, 5),
}

_PROMO_TO_IDX = {"n": 0, "b": 1, "r": 2}
_IDX_TO_PROMO = {0: "n", 1: "b", 2: "r"}


@dataclass(frozen=True)
class VtfConfig:
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    smolgen_dim: int
    d_pol: int
    d_val: int
    d_mlh: int = 32
    in_features: int = IN_FEATURES
    flags: int = 0

    @classmethod
    def from_preset(cls, name: str) -> "VtfConfig":
        key = name.strip().lower()
        if key not in PRESETS:
            raise ValueError(f"Unknown preset {name!r}; expected one of {sorted(PRESETS)}")
        return cls(**PRESETS[key])

    @property
    def head_dim(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} not divisible by n_heads={self.n_heads}")
        return self.d_model // self.n_heads

    def preset_name(self) -> str:
        for name, spec in PRESETS.items():
            if all(getattr(self, k) == v for k, v in spec.items()):
                return name
        return f"custom_d{self.d_model}_l{self.n_layers}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset_name(),
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "d_ff": self.d_ff,
            "smolgen_dim": self.smolgen_dim,
            "d_pol": self.d_pol,
            "d_val": self.d_val,
            "d_mlh": self.d_mlh,
            "in_features": self.in_features,
            "flags": self.flags,
        }


@dataclass
class QuantLinear:
    q: np.ndarray  # int8 [out_dim, in_dim]
    scale: np.ndarray  # float32 [out_dim]
    bias: np.ndarray | None  # float32 [out_dim] or None

    @property
    def out_dim(self) -> int:
        return int(self.q.shape[0])

    @property
    def in_dim(self) -> int:
        return int(self.q.shape[1])


@dataclass
class QuantBlock:
    norm1_w: np.ndarray  # float32 [d_model]
    qkv: QuantLinear  # [3 * d_model, d_model]
    smol1: QuantLinear  # [smolgen_dim, d_model]
    smol2: QuantLinear  # [n_heads * smolgen_dim, smolgen_dim]
    attn_out: QuantLinear  # [d_model, d_model]
    norm2_w: np.ndarray  # float32 [d_model]
    ffn_gate: QuantLinear  # [d_ff, d_model]
    ffn_up: QuantLinear  # [d_ff, d_model]
    ffn_down: QuantLinear  # [d_model, d_ff]


@dataclass
class VtfModelWeights:
    config: VtfConfig
    in_proj: QuantLinear  # [d_model, in_features] + bias
    pos_emb: np.ndarray  # float32 [64, d_model]
    smol_basis: QuantLinear  # [4096, smolgen_dim]
    blocks: list[QuantBlock]
    final_norm_w: np.ndarray  # float32 [d_model]
    pol_q: QuantLinear  # [d_pol, d_model] + bias
    pol_k: QuantLinear  # [d_pol, d_model] + bias
    pol_promo: QuantLinear  # [3, d_model] + bias
    val_pool: QuantLinear  # [1, d_model] + bias
    val_fc1: QuantLinear  # [d_val, d_model] + bias
    val_fc2: QuantLinear  # [3, d_val] + bias
    mlh_fc1: QuantLinear  # [d_mlh, d_model] + bias
    mlh_fc2: QuantLinear  # [1, d_mlh] + bias


def relative_square(sq: int, stm_black: bool) -> int:
    return sq ^ 56 if stm_black else sq


def parse_square_name(name: str) -> int:
    f = ord(name[0]) - ord("a")
    r = ord(name[1]) - ord("1")
    if not (0 <= f < 8 and 0 <= r < 8):
        raise ValueError(f"Invalid square name: {name!r}")
    return (r << 3) | f


def square_to_name(sq: int) -> str:
    return f"{chr(ord('a') + (sq & 7))}{chr(ord('1') + (sq >> 3))}"


def move_uci_to_policy_index(uci: str, stm_black: bool) -> int:
    """Map UCI move string (e.g. 'e2e4', 'e7e8q', 'e7e8n') to flat policy index [0..4167]."""
    u = uci.strip().lower()
    if len(u) < 4:
        raise ValueError(f"Invalid UCI move: {uci!r}")
    from_sq = relative_square(parse_square_name(u[0:2]), stm_black)
    to_sq = relative_square(parse_square_name(u[2:4]), stm_black)
    if len(u) == 5 and u[4] in _PROMO_TO_IDX:
        p_idx = _PROMO_TO_IDX[u[4]]
        file_from = from_sq & 7
        file_to = to_sq & 7
        dir_idx = (file_to - file_from) + 1
        if not (0 <= dir_idx <= 2):
            raise ValueError(f"Invalid promotion geometry: {uci!r}")
        return POLICY_BASE_SIZE + (file_from * 3 + dir_idx) * 3 + p_idx
    return from_sq * 64 + to_sq


def policy_index_to_uci(idx: int, stm_black: bool) -> str:
    """Map flat policy index [0..4167] back to UCI string (underpromos carry suffix)."""
    if idx < POLICY_BASE_SIZE:
        rel_from = idx // 64
        rel_to = idx % 64
        f_sq = relative_square(rel_from, stm_black)
        t_sq = relative_square(rel_to, stm_black)
        return square_to_name(f_sq) + square_to_name(t_sq)
    rem = idx - POLICY_BASE_SIZE
    p_idx = rem % 3
    rem //= 3
    dir_idx = rem % 3
    file_from = rem // 3
    file_to = file_from + (dir_idx - 1)
    rel_from = (6 << 3) | file_from
    rel_to = (7 << 3) | file_to
    f_sq = relative_square(rel_from, stm_black)
    t_sq = relative_square(rel_to, stm_black)
    return square_to_name(f_sq) + square_to_name(t_sq) + _IDX_TO_PROMO[p_idx]


def fen_to_tokens(fen: str) -> tuple[np.ndarray, bool]:
    """Convert FEN into (64, 20) float32 side-to-move POV tokens + stm_black flag."""
    parts = fen.strip().split()
    if len(parts) < 4:
        raise ValueError(f"Invalid FEN: {fen!r}")
    board_str, stm_str, castle_str, ep_str = parts[0], parts[1], parts[2], parts[3]
    halfmove = int(parts[4]) if len(parts) >= 5 else 0
    stm_black = stm_str.lower() == "b"
    stm_color = 1 if stm_black else 0

    tokens = np.zeros((NUM_SQUARES, IN_FEATURES), dtype=np.float32)

    ranks = board_str.split("/")
    if len(ranks) != 8:
        raise ValueError(f"Invalid board ranks in FEN: {fen!r}")
    for fen_r, rank_str in enumerate(ranks):
        r = 7 - fen_r
        f = 0
        for ch in rank_str:
            if "1" <= ch <= "8":
                f += ord(ch) - ord("0")
            elif ch in _PIECE_CHAR_MAP:
                p_col, p_type = _PIECE_CHAR_MAP[ch]
                sq = (r << 3) | f
                rel_sq = relative_square(sq, stm_black)
                feat_idx = p_type if p_col == stm_color else (6 + p_type)
                tokens[rel_sq, feat_idx] = 1.0
                f += 1
            else:
                raise ValueError(f"Unexpected FEN char {ch!r} in {fen!r}")

    if ep_str != "-" and len(ep_str) == 2:
        ep_sq = parse_square_name(ep_str)
        tokens[relative_square(ep_sq, stm_black), 12] = 1.0

    wk = 1.0 if "K" in castle_str else 0.0
    wq = 1.0 if "Q" in castle_str else 0.0
    bk = 1.0 if "k" in castle_str else 0.0
    bq = 1.0 if "q" in castle_str else 0.0
    if not stm_black:
        us_k, us_q, them_k, them_q = wk, wq, bk, bq
    else:
        us_k, us_q, them_k, them_q = bk, bq, wk, wq

    tokens[:, 13] = us_k
    tokens[:, 14] = us_q
    tokens[:, 15] = them_k
    tokens[:, 16] = them_q
    tokens[:, 17] = float(min(max(halfmove, 0), 100)) / 100.0

    for rel_sq in range(NUM_SQUARES):
        tokens[rel_sq, 18] = float(rel_sq >> 3) / 7.0
        tokens[rel_sq, 19] = float(rel_sq & 7) / 7.0

    return tokens, stm_black


def quantize_linear(weight: np.ndarray, bias: np.ndarray | None = None) -> QuantLinear:
    """Per-row symmetric INT8 quantization."""
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {w.shape}")
    max_abs = np.max(np.abs(w), axis=1)
    scale = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w / scale[:, None]), -127.0, 127.0).astype(np.int8)
    b = None if bias is None else np.asarray(bias, dtype=np.float32).reshape(-1).copy()
    return QuantLinear(q=np.ascontiguousarray(q), scale=np.ascontiguousarray(scale), bias=b)


def _pack_qlinear(ql: QuantLinear) -> bytes:
    parts = [ql.q.astype("<i1", copy=False).tobytes(), ql.scale.astype("<f4", copy=False).tobytes()]
    if ql.bias is not None:
        parts.append(ql.bias.astype("<f4", copy=False).tobytes())
    return b"".join(parts)


def _unpack_qlinear(buf: memoryview, offset: int, out_dim: int, in_dim: int, has_bias: bool) -> tuple[QuantLinear, int]:
    q_bytes = out_dim * in_dim
    q = np.frombuffer(buf[offset : offset + q_bytes], dtype="<i1").reshape(out_dim, in_dim).copy()
    offset += q_bytes
    s_bytes = out_dim * 4
    scale = np.frombuffer(buf[offset : offset + s_bytes], dtype="<f4").copy()
    offset += s_bytes
    bias = None
    if has_bias:
        bias = np.frombuffer(buf[offset : offset + s_bytes], dtype="<f4").copy()
        offset += s_bytes
    return QuantLinear(q=q, scale=scale, bias=bias), offset


def _pack_f32(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr, dtype="<f4").tobytes()


def _unpack_f32(buf: memoryview, offset: int, shape: tuple[int, ...]) -> tuple[np.ndarray, int]:
    count = 1
    for dim in shape:
        count *= dim
    nbytes = count * 4
    arr = np.frombuffer(buf[offset : offset + nbytes], dtype="<f4").reshape(shape).copy()
    return arr, offset + nbytes


def save_vtf(
    weights: VtfModelWeights,
    path: Path,
    manifest_path: Path | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize quantized VtfModelWeights to binary .vtf and optional JSON manifest."""
    cfg = weights.config
    chunks: list[bytes] = [
        _pack_qlinear(weights.in_proj),
        _pack_f32(weights.pos_emb),
        _pack_qlinear(weights.smol_basis),
    ]
    for blk in weights.blocks:
        chunks.extend([
            _pack_f32(blk.norm1_w),
            _pack_qlinear(blk.qkv),
            _pack_qlinear(blk.smol1),
            _pack_qlinear(blk.smol2),
            _pack_qlinear(blk.attn_out),
            _pack_f32(blk.norm2_w),
            _pack_qlinear(blk.ffn_gate),
            _pack_qlinear(blk.ffn_up),
            _pack_qlinear(blk.ffn_down),
        ])
    chunks.extend([
        _pack_f32(weights.final_norm_w),
        _pack_qlinear(weights.pol_q),
        _pack_qlinear(weights.pol_k),
        _pack_qlinear(weights.pol_promo),
        _pack_qlinear(weights.val_pool),
        _pack_qlinear(weights.val_fc1),
        _pack_qlinear(weights.val_fc2),
        _pack_qlinear(weights.mlh_fc1),
        _pack_qlinear(weights.mlh_fc2),
    ])

    payload = b"".join(chunks)
    header = struct.pack(
        VTF_HEADER_FMT,
        VTF_MAGIC,
        VTF_VERSION,
        cfg.d_model,
        cfg.n_layers,
        cfg.n_heads,
        cfg.d_ff,
        cfg.smolgen_dim,
        cfg.d_pol,
        cfg.d_val,
        cfg.d_mlh,
        cfg.in_features,
        cfg.flags,
        len(payload),
        0,
    )
    raw = header + payload
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)

    sha256 = hashlib.sha256(raw).hexdigest()
    info: dict[str, Any] = {
        "format": "VIJOTF01",
        "version": VTF_VERSION,
        "file": str(path),
        "bytes": len(raw),
        "sha256": sha256,
        "config": cfg.to_dict(),
    }
    if extra_meta:
        info.update(extra_meta)
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        mtmp = manifest_path.with_name(f"{manifest_path.name}.tmp")
        mtmp.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        mtmp.replace(manifest_path)
    return info


def load_vtf(path: Path) -> VtfModelWeights:
    """Load binary .vtf file into VtfModelWeights."""
    raw = path.read_bytes()
    if len(raw) < VTF_HEADER_SIZE:
        raise ValueError(f"File too small for .vtf header: {len(raw)} bytes")
    fields = struct.unpack(VTF_HEADER_FMT, raw[:VTF_HEADER_SIZE])
    magic, version = fields[0], fields[1]
    if magic != VTF_MAGIC:
        raise ValueError(f"Invalid .vtf magic: {magic!r}")
    if version != VTF_VERSION:
        raise ValueError(f"Unsupported .vtf version: {version}")

    cfg = VtfConfig(
        d_model=fields[2],
        n_layers=fields[3],
        n_heads=fields[4],
        d_ff=fields[5],
        smolgen_dim=fields[6],
        d_pol=fields[7],
        d_val=fields[8],
        d_mlh=fields[9],
        in_features=fields[10],
        flags=fields[11],
    )
    payload_bytes = fields[12]
    if VTF_HEADER_SIZE + payload_bytes != len(raw):
        raise ValueError(
            f"Payload size mismatch: header says {payload_bytes}, file has {len(raw) - VTF_HEADER_SIZE}"
        )

    mv = memoryview(raw)
    off = VTF_HEADER_SIZE

    in_proj, off = _unpack_qlinear(mv, off, cfg.d_model, cfg.in_features, True)
    pos_emb, off = _unpack_f32(mv, off, (NUM_SQUARES, cfg.d_model))
    smol_basis, off = _unpack_qlinear(mv, off, NUM_SQUARES * NUM_SQUARES, cfg.smolgen_dim, False)

    blocks: list[QuantBlock] = []
    for _ in range(cfg.n_layers):
        norm1_w, off = _unpack_f32(mv, off, (cfg.d_model,))
        qkv, off = _unpack_qlinear(mv, off, 3 * cfg.d_model, cfg.d_model, False)
        smol1, off = _unpack_qlinear(mv, off, cfg.smolgen_dim, cfg.d_model, False)
        smol2, off = _unpack_qlinear(mv, off, cfg.n_heads * cfg.smolgen_dim, cfg.smolgen_dim, False)
        attn_out, off = _unpack_qlinear(mv, off, cfg.d_model, cfg.d_model, False)
        norm2_w, off = _unpack_f32(mv, off, (cfg.d_model,))
        ffn_gate, off = _unpack_qlinear(mv, off, cfg.d_ff, cfg.d_model, False)
        ffn_up, off = _unpack_qlinear(mv, off, cfg.d_ff, cfg.d_model, False)
        ffn_down, off = _unpack_qlinear(mv, off, cfg.d_model, cfg.d_ff, False)
        blocks.append(
            QuantBlock(
                norm1_w=norm1_w,
                qkv=qkv,
                smol1=smol1,
                smol2=smol2,
                attn_out=attn_out,
                norm2_w=norm2_w,
                ffn_gate=ffn_gate,
                ffn_up=ffn_up,
                ffn_down=ffn_down,
            )
        )

    final_norm_w, off = _unpack_f32(mv, off, (cfg.d_model,))
    pol_q, off = _unpack_qlinear(mv, off, cfg.d_pol, cfg.d_model, True)
    pol_k, off = _unpack_qlinear(mv, off, cfg.d_pol, cfg.d_model, True)
    pol_promo, off = _unpack_qlinear(mv, off, 3, cfg.d_model, True)
    val_pool, off = _unpack_qlinear(mv, off, 1, cfg.d_model, True)
    val_fc1, off = _unpack_qlinear(mv, off, cfg.d_val, cfg.d_model, True)
    val_fc2, off = _unpack_qlinear(mv, off, 3, cfg.d_val, True)
    mlh_fc1, off = _unpack_qlinear(mv, off, cfg.d_mlh, cfg.d_model, True)
    mlh_fc2, off = _unpack_qlinear(mv, off, 1, cfg.d_mlh, True)

    if off != len(raw):
        raise ValueError(f"Unconsumed trailing bytes in .vtf: off={off}, len={len(raw)}")

    return VtfModelWeights(
        config=cfg,
        in_proj=in_proj,
        pos_emb=pos_emb,
        smol_basis=smol_basis,
        blocks=blocks,
        final_norm_w=final_norm_w,
        pol_q=pol_q,
        pol_k=pol_k,
        pol_promo=pol_promo,
        val_pool=val_pool,
        val_fc1=val_fc1,
        val_fc2=val_fc2,
        mlh_fc1=mlh_fc1,
        mlh_fc2=mlh_fc2,
    )


def _silu_np(x: np.ndarray) -> np.ndarray:
    x_f = x.astype(np.float32, copy=False)
    return x_f / (1.0 + np.exp(-np.clip(x_f, -40.0, 40.0), dtype=np.float32))


def _softplus_scalar(x: float) -> float:
    if x > 20.0:
        return float(x)
    if x < -20.0:
        return float(math.exp(x))
    return float(math.log1p(math.exp(x)))


def _rmsnorm_np(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    inv = 1.0 / np.sqrt(ms + np.float32(RMS_EPS))
    return (x * inv) * w


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m, dtype=np.float32)
    return e / np.sum(e, axis=axis, keepdims=True, dtype=np.float32)


def _qlinear_np(x: np.ndarray, ql: QuantLinear) -> np.ndarray:
    w_deq = ql.q.astype(np.float32) * ql.scale[:, None]
    y = x @ w_deq.T
    if ql.bias is not None:
        y = y + ql.bias
    return y.astype(np.float32, copy=False)


def forward_vtf_numpy(
    weights: VtfModelWeights,
    tokens: np.ndarray,
) -> dict[str, Any]:
    """Exact reference forward pass matching C++ INT8 AVX2 engine."""
    cfg = weights.config
    d_model = cfg.d_model
    n_heads = cfg.n_heads
    head_dim = cfg.head_dim
    attn_scale = np.float32(1.0 / math.sqrt(head_dim))

    x = _silu_np(_qlinear_np(tokens.astype(np.float32, copy=False), weights.in_proj) + weights.pos_emb)

    smol_basis_deq = weights.smol_basis.q.astype(np.float32) * weights.smol_basis.scale[:, None]  # [4096, smol_dim]

    for blk in weights.blocks:
        h = _rmsnorm_np(x, blk.norm1_w)

        qkv = _qlinear_np(h, blk.qkv)  # [64, 3*d_model]
        q = qkv[:, 0:d_model].reshape(NUM_SQUARES, n_heads, head_dim)
        k = qkv[:, d_model : 2 * d_model].reshape(NUM_SQUARES, n_heads, head_dim)
        v = qkv[:, 2 * d_model : 3 * d_model].reshape(NUM_SQUARES, n_heads, head_dim)

        # Smolgen: global pool -> bottleneck -> per-head 64x64 bias
        g_pool = np.mean(h, axis=0, dtype=np.float32)  # [d_model]
        s1 = _silu_np(_qlinear_np(g_pool, blk.smol1))  # [smolgen_dim]
        s2 = _qlinear_np(s1, blk.smol2).reshape(n_heads, cfg.smolgen_dim)  # [n_heads, smolgen_dim]
        smol_bias = (s2 @ smol_basis_deq.T).reshape(n_heads, NUM_SQUARES, NUM_SQUARES)

        ctx = np.empty((NUM_SQUARES, n_heads, head_dim), dtype=np.float32)
        for hi in range(n_heads):
            scores = (q[:, hi, :] @ k[:, hi, :].T) * attn_scale + smol_bias[hi]
            probs = _softmax_np(scores, axis=-1)
            ctx[:, hi, :] = probs @ v[:, hi, :]

        attn_proj = _qlinear_np(ctx.reshape(NUM_SQUARES, d_model), blk.attn_out)
        x = x + attn_proj

        h2 = _rmsnorm_np(x, blk.norm2_w)
        gate = _qlinear_np(h2, blk.ffn_gate)
        up = _qlinear_np(h2, blk.ffn_up)
        ffn_out = _qlinear_np(_silu_np(gate) * up, blk.ffn_down)
        x = x + ffn_out

    x = _rmsnorm_np(x, weights.final_norm_w)

    # Policy head: bilinear from-to + enemy back-rank underpromotion bias
    pol_q = _qlinear_np(x, weights.pol_q)  # [64, d_pol]
    pol_k = _qlinear_np(x, weights.pol_k)  # [64, d_pol]
    from_to = (pol_q @ pol_k.T) * np.float32(1.0 / math.sqrt(cfg.d_pol))  # [64, 64]
    promo_bias = _qlinear_np(x[56:64], weights.pol_promo)  # [8, 3]

    # WDL Value head
    pool_logits = _qlinear_np(x, weights.val_pool).reshape(NUM_SQUARES)
    pool_w = _softmax_np(pool_logits, axis=0)
    val_pooled = pool_w @ x  # [d_model]
    vh = _silu_np(_qlinear_np(val_pooled, weights.val_fc1))
    wdl_logits = _qlinear_np(vh, weights.val_fc2)
    wdl_probs = _softmax_np(wdl_logits, axis=0)

    # MLH head
    mh = _silu_np(_qlinear_np(val_pooled, weights.mlh_fc1))
    mlh_raw = float(_qlinear_np(mh, weights.mlh_fc2)[0])
    mlh = _softplus_scalar(mlh_raw)

    return {
        "from_to_logits": from_to,
        "promo_bias": promo_bias,
        "wdl_logits": wdl_logits,
        "wdl_probs": wdl_probs,
        "mlh": mlh,
    }


def move_logit_from_heads(
    from_to_logits: np.ndarray,
    promo_bias: np.ndarray,
    uci: str,
    stm_black: bool,
) -> float:
    u = uci.strip().lower()
    rel_from = relative_square(parse_square_name(u[0:2]), stm_black)
    rel_to = relative_square(parse_square_name(u[2:4]), stm_black)
    val = float(from_to_logits[rel_from, rel_to])
    if len(u) == 5 and u[4] in _PROMO_TO_IDX:
        val += float(promo_bias[rel_to & 7, _PROMO_TO_IDX[u[4]]])
    return val
