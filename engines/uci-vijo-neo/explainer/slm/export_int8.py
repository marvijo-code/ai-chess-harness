#!/usr/bin/env python3
"""Per-channel (per-row) symmetric INT8 weight exporter & loader for .vslm v1.

Binary .vslm v1 layout (little-endian):
  Header (64 bytes):
    magic[4]            = b"VSLM"
    version             = uint32 (1)
    vocab_size          = uint32
    d_model             = uint32
    n_layers            = uint32
    n_heads             = uint32
    n_kv_heads          = uint32
    d_ff                = uint32
    max_seq_len         = uint32
    rope_theta          = float32
    rms_eps             = float32
    quant_mode          = uint32 (1 = per-row symmetric int8 + fp32 scales)
    embedded_vtok_bytes = uint32 (0 if companion .vtok used, else blob byte size)
    reserved[3]         = uint32[3] (0, 0, 0)

  Tensors in deterministic order:
    tok_emb: qmat(vocab_size, d_model)   [tied input embedding & LM head]
    For l in 0..n_layers-1:
      attn_norm: fvec(d_model)
      wq:        qmat(d_model, d_model)
      wk:        qmat(kv_dim, d_model)
      wv:        qmat(kv_dim, d_model)
      wo:        qmat(d_model, d_model)
      ffn_norm:  fvec(d_model)
      w_gate:    qmat(d_ff, d_model)
      w_up:      qmat(d_ff, d_model)
      w_down:    qmat(d_model, d_ff)
    final_norm: fvec(d_model)
    Optional embedded .vtok bytes (embedded_vtok_bytes bytes)

Where:
  qmat(rows, cols) = float32 scales[rows] + int8 data[rows * cols]
  fvec(len)        = float32 data[len]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

VSLM_MAGIC = b"VSLM"
VSLM_VERSION = 1
VSLM_HEADER_FMT = "<4sIIIIIIIIffIIIII"
VSLM_HEADER_BYTES = struct.calcsize(VSLM_HEADER_FMT)
assert VSLM_HEADER_BYTES == 64

QUANT_MODE_PER_ROW_INT8 = 1


def quantize_rowwise_int8(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a 2D float32 matrix [rows, cols] into symmetric per-row int8 + fp32 scales."""
    w = np.asarray(mat, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {w.shape}")
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w / scales[:, None]), -127.0, 127.0).astype(np.int8)
    return scales, q


def dequantize_rowwise_int8(scales: np.ndarray, q: np.ndarray) -> np.ndarray:
    return q.astype(np.float32) * scales[:, None].astype(np.float32)


def _write_qmat(chunks: list[bytes], mat: np.ndarray) -> None:
    scales, q = quantize_rowwise_int8(mat)
    chunks.append(np.ascontiguousarray(scales, dtype="<f4").tobytes())
    chunks.append(np.ascontiguousarray(q, dtype=np.int8).tobytes())


def _write_fvec(chunks: list[bytes], vec: np.ndarray) -> None:
    v = np.ascontiguousarray(np.asarray(vec, dtype="<f4"))
    chunks.append(v.tobytes())


def export_state_dict_to_vslm(
    cfg_dict: dict[str, Any],
    state_dict: dict[str, np.ndarray],
    out_path: Path,
    vtok_bytes: bytes = b"",
) -> dict[str, Any]:
    """Serialize config + float32 numpy weight dict into .vslm v1 binary file."""
    vocab_size = int(cfg_dict["vocab_size"])
    d_model = int(cfg_dict["d_model"])
    n_layers = int(cfg_dict["n_layers"])
    n_heads = int(cfg_dict["n_heads"])
    n_kv_heads = int(cfg_dict["n_kv_heads"])
    d_ff = int(cfg_dict["d_ff"])
    max_seq_len = int(cfg_dict["max_seq_len"])
    rope_theta = float(cfg_dict.get("rope_theta", 10000.0))
    rms_eps = float(cfg_dict.get("rms_eps", 1e-5))

    header = struct.pack(
        VSLM_HEADER_FMT,
        VSLM_MAGIC,
        VSLM_VERSION,
        vocab_size,
        d_model,
        n_layers,
        n_heads,
        n_kv_heads,
        d_ff,
        max_seq_len,
        rope_theta,
        rms_eps,
        QUANT_MODE_PER_ROW_INT8,
        len(vtok_bytes),
        0,
        0,
        0,
    )

    chunks: list[bytes] = [header]
    _write_qmat(chunks, state_dict["tok_emb.weight"])

    for l in range(n_layers):
        p = f"layers.{l}"
        _write_fvec(chunks, state_dict[f"{p}.attn_norm.weight"])
        _write_qmat(chunks, state_dict[f"{p}.attn.wq.weight"])
        _write_qmat(chunks, state_dict[f"{p}.attn.wk.weight"])
        _write_qmat(chunks, state_dict[f"{p}.attn.wv.weight"])
        _write_qmat(chunks, state_dict[f"{p}.attn.wo.weight"])
        _write_fvec(chunks, state_dict[f"{p}.ffn_norm.weight"])
        _write_qmat(chunks, state_dict[f"{p}.ffn.w_gate.weight"])
        _write_qmat(chunks, state_dict[f"{p}.ffn.w_up.weight"])
        _write_qmat(chunks, state_dict[f"{p}.ffn.w_down.weight"])

    _write_fvec(chunks, state_dict["final_norm.weight"])
    if vtok_bytes:
        chunks.append(vtok_bytes)

    blob = b"".join(chunks)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)

    head_dim = d_model // n_heads
    kv_dim = n_kv_heads * head_dim
    param_count = (
        vocab_size * d_model
        + n_layers
        * (
            2 * d_model
            + d_model * d_model
            + kv_dim * d_model
            + kv_dim * d_model
            + d_model * d_model
            + 3 * d_ff * d_model
        )
        + d_model
    )

    return {
        "ok": True,
        "out_path": str(out_path),
        "file_bytes": len(blob),
        "file_mb": round(len(blob) / (1024.0 * 1024.0), 3),
        "param_count": param_count,
        "embedded_vtok_bytes": len(vtok_bytes),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "config": {
            "vocab_size": vocab_size,
            "d_model": d_model,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "d_ff": d_ff,
            "max_seq_len": max_seq_len,
            "rope_theta": rope_theta,
            "rms_eps": rms_eps,
        },
    }


def export_torch_model_to_vslm(
    model: Any,
    out_path: Path,
    vtok_path: Path | None = None,
) -> dict[str, Any]:
    """Export a VijoExplainerSLM PyTorch model to .vslm v1."""
    sd_np = {k: v.detach().float().cpu().numpy() for k, v in model.state_dict().items()}
    vtok_bytes = vtok_path.read_bytes() if (vtok_path is not None and vtok_path.is_file()) else b""
    return export_state_dict_to_vslm(model.cfg.to_dict(), sd_np, out_path, vtok_bytes=vtok_bytes)


def load_vslm_dequantized(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray], bytes]:
    """Load a .vslm v1 file back into (config_dict, dequantized_fp32_state_dict, embedded_vtok)."""
    blob = path.read_bytes()
    if len(blob) < VSLM_HEADER_BYTES:
        raise ValueError("vslm file shorter than 64-byte header")

    (
        magic,
        version,
        vocab_size,
        d_model,
        n_layers,
        n_heads,
        n_kv_heads,
        d_ff,
        max_seq_len,
        rope_theta,
        rms_eps,
        quant_mode,
        embedded_vtok_bytes,
        _r0,
        _r1,
        _r2,
    ) = struct.unpack_from(VSLM_HEADER_FMT, blob, 0)

    if magic != VSLM_MAGIC:
        raise ValueError(f"Invalid vslm magic: {magic!r}")
    if version != VSLM_VERSION:
        raise ValueError(f"Unsupported vslm version: {version}")
    if quant_mode != QUANT_MODE_PER_ROW_INT8:
        raise ValueError(f"Unsupported quant_mode: {quant_mode}")

    cfg = {
        "vocab_size": vocab_size,
        "d_model": d_model,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "d_ff": d_ff,
        "max_seq_len": max_seq_len,
        "rope_theta": rope_theta,
        "rms_eps": rms_eps,
    }
    head_dim = d_model // n_heads
    kv_dim = n_kv_heads * head_dim
    offset = VSLM_HEADER_BYTES

    def read_fvec(length: int) -> np.ndarray:
        nonlocal offset
        nbytes = length * 4
        arr = np.frombuffer(blob, dtype="<f4", count=length, offset=offset).copy()
        offset += nbytes
        return arr

    def read_qmat(rows: int, cols: int) -> np.ndarray:
        nonlocal offset
        scales = np.frombuffer(blob, dtype="<f4", count=rows, offset=offset).copy()
        offset += rows * 4
        q = np.frombuffer(blob, dtype=np.int8, count=rows * cols, offset=offset).reshape(rows, cols).copy()
        offset += rows * cols
        return dequantize_rowwise_int8(scales, q)

    sd: dict[str, np.ndarray] = {}
    sd["tok_emb.weight"] = read_qmat(vocab_size, d_model)
    for l in range(n_layers):
        p = f"layers.{l}"
        sd[f"{p}.attn_norm.weight"] = read_fvec(d_model)
        sd[f"{p}.attn.wq.weight"] = read_qmat(d_model, d_model)
        sd[f"{p}.attn.wk.weight"] = read_qmat(kv_dim, d_model)
        sd[f"{p}.attn.wv.weight"] = read_qmat(kv_dim, d_model)
        sd[f"{p}.attn.wo.weight"] = read_qmat(d_model, d_model)
        sd[f"{p}.ffn_norm.weight"] = read_fvec(d_model)
        sd[f"{p}.ffn.w_gate.weight"] = read_qmat(d_ff, d_model)
        sd[f"{p}.ffn.w_up.weight"] = read_qmat(d_ff, d_model)
        sd[f"{p}.ffn.w_down.weight"] = read_qmat(d_model, d_ff)
    sd["final_norm.weight"] = read_fvec(d_model)

    vtok_blob = b""
    if embedded_vtok_bytes > 0:
        vtok_blob = blob[offset : offset + embedded_vtok_bytes]
        offset += embedded_vtok_bytes

    if offset != len(blob):
        raise ValueError(f"Trailing bytes in vslm file: parsed {offset}, total {len(blob)}")

    return cfg, sd, vtok_blob


def export_random_preset(
    preset: str,
    out_path: Path,
    vtok_path: Path | None = None,
    vocab_size: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Export deterministic random INT8 weights for a named preset (no PyTorch required)."""
    presets: dict[str, dict[str, Any]] = {
        "prod": {
            "vocab_size": vocab_size or 4096,
            "d_model": 384,
            "n_layers": 9,
            "n_heads": 6,
            "n_kv_heads": 2,
            "d_ff": 1024,
            "max_seq_len": 160,
            "rope_theta": 10000.0,
            "rms_eps": 1e-5,
        },
        "large": {
            "vocab_size": vocab_size or 4096,
            "d_model": 384,
            "n_layers": 11,
            "n_heads": 6,
            "n_kv_heads": 2,
            "d_ff": 1024,
            "max_seq_len": 160,
            "rope_theta": 10000.0,
            "rms_eps": 1e-5,
        },
        "tiny": {
            "vocab_size": vocab_size or 512,
            "d_model": 64,
            "n_layers": 2,
            "n_heads": 4,
            "n_kv_heads": 2,
            "d_ff": 192,
            "max_seq_len": 128,
            "rope_theta": 10000.0,
            "rms_eps": 1e-5,
        },
    }
    if preset not in presets:
        raise ValueError(f"Unknown preset: {preset}")
    cfg = presets[preset]
    vtok_bytes = b""
    if vtok_path is not None and vtok_path.is_file():
        vtok_bytes = vtok_path.read_bytes()
        # Read actual vocab_size from vtok header
        _, _, tok_vocab, _, _ = struct.unpack_from("<4sIIII", vtok_bytes, 0)
        if vocab_size is None:
            cfg["vocab_size"] = int(tok_vocab)

    rng = np.random.default_rng(seed)
    dm = cfg["d_model"]
    kv = cfg["n_kv_heads"] * (dm // cfg["n_heads"])
    ff = cfg["d_ff"]
    sd: dict[str, np.ndarray] = {
        "tok_emb.weight": rng.normal(0.0, 0.04, size=(cfg["vocab_size"], dm)).astype(np.float32),
        "final_norm.weight": rng.uniform(0.85, 1.15, size=(dm,)).astype(np.float32),
    }
    for l in range(cfg["n_layers"]):
        p = f"layers.{l}"
        sd[f"{p}.attn_norm.weight"] = rng.uniform(0.85, 1.15, size=(dm,)).astype(np.float32)
        sd[f"{p}.attn.wq.weight"] = rng.normal(0.0, 0.04, size=(dm, dm)).astype(np.float32)
        sd[f"{p}.attn.wk.weight"] = rng.normal(0.0, 0.04, size=(kv, dm)).astype(np.float32)
        sd[f"{p}.attn.wv.weight"] = rng.normal(0.0, 0.04, size=(kv, dm)).astype(np.float32)
        sd[f"{p}.attn.wo.weight"] = rng.normal(0.0, 0.03, size=(dm, dm)).astype(np.float32)
        sd[f"{p}.ffn_norm.weight"] = rng.uniform(0.85, 1.15, size=(dm,)).astype(np.float32)
        sd[f"{p}.ffn.w_gate.weight"] = rng.normal(0.0, 0.04, size=(ff, dm)).astype(np.float32)
        sd[f"{p}.ffn.w_up.weight"] = rng.normal(0.0, 0.04, size=(ff, dm)).astype(np.float32)
        sd[f"{p}.ffn.w_down.weight"] = rng.normal(0.0, 0.03, size=(dm, ff)).astype(np.float32)

    return export_state_dict_to_vslm(cfg, sd, out_path, vtok_bytes=vtok_bytes)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export PyTorch checkpoint or random preset to .vslm INT8 v1")
    p.add_argument("--checkpoint", type=Path, default=None, help="Input PyTorch .pt checkpoint from train.py")
    p.add_argument("--random-preset", type=str, default=None, choices=["tiny", "prod", "large"], help="Export random INT8 weights for preset")
    p.add_argument("--vtok", type=Path, default=None, help="Optional .vtok file to embed inside .vslm")
    p.add_argument("--vocab-size", type=int, default=None, help="Override vocab size for --random-preset")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for --random-preset")
    p.add_argument("--out", type=Path, required=True, help="Output .vslm file path")
    args = p.parse_args(argv)

    if args.random_preset is not None:
        info = export_random_preset(
            preset=args.random_preset,
            out_path=args.out,
            vtok_path=args.vtok,
            vocab_size=args.vocab_size,
            seed=args.seed,
        )
    elif args.checkpoint is not None:
        import torch

        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        cfg_dict = ckpt["config"]
        sd_np = {k: v.detach().float().cpu().numpy() for k, v in ckpt["model_state_dict"].items()}
        vtok_bytes = args.vtok.read_bytes() if (args.vtok is not None and args.vtok.is_file()) else b""
        info = export_state_dict_to_vslm(cfg_dict, sd_np, args.out, vtok_bytes=vtok_bytes)
    else:
        p.error("Must pass either --checkpoint or --random-preset")
        return 2

    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
