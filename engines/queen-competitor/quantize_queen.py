#!/usr/bin/env python3
"""Quantize princeton-nlp/queen_pawn-8 decoder weights to W4A16 Marlin-compatible 4-bit.

Produces a drop-in Queen checkpoint directory in `compressed-tensors` `pack-quantized`
format (compatible with vLLM Marlin W4A16 kernels and CUDA graphs), keeping `lc0/`
board encoder, embeddings, norms, and `lm_head` in `bfloat16`, and copying/linking all
Queen runtime assets (`lc0/`, `xattn.pt`, `inference_config.json`, `models/`, `utils/`,
tokenizer files, and Python scripts).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

SKIP_SUFFIXES = (
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
)
KEEP_ASSET_FILES = (
    "xattn.pt",
)
SKIP_COPY_NAMES = {
    "model.safetensors",
    "model.safetensors.index.json",
    "config.json",
    ".git",
    ".cache",
    "__pycache__",
}


def is_decoder_linear_weight(name: str, shape: tuple[int, ...], group_size: int) -> bool:
    """Return True if tensor is a 2D SmolLM3 decoder linear weight eligible for W4A16."""
    if len(shape) != 2:
        return False
    if not name.endswith(".weight"):
        return False
    if not name.startswith("model.layers."):
        return False
    if "layernorm" in name.lower() or "norm" in name.lower():
        return False
    if "embed" in name.lower() or "lm_head" in name.lower():
        return False
    out_features, in_features = shape
    if in_features % group_size != 0 or in_features % 8 != 0:
        return False
    if out_features % 16 != 0:
        return False
    return True


def build_compressed_tensors_quant_config(
    *,
    group_size: int = 128,
    num_bits: int = 4,
    symmetric: bool = True,
    ignore: list[str] | None = None,
) -> dict[str, Any]:
    """Build vLLM-compatible compressed-tensors pack-quantized W4A16 config dict."""
    return {
        "config_groups": {
            "group_0": {
                "input_activations": None,
                "output_activations": None,
                "targets": ["Linear"],
                "weights": {
                    "actorder": None,
                    "block_structure": None,
                    "dynamic": False,
                    "group_size": int(group_size),
                    "num_bits": int(num_bits),
                    "observer": "minmax",
                    "observer_kwargs": {},
                    "strategy": "group",
                    "symmetric": bool(symmetric),
                    "type": "int",
                },
            }
        },
        "format": "pack-quantized",
        "global_compression_ratio": None,
        "ignore": list(ignore) if ignore is not None else ["lm_head"],
        "kv_cache_scheme": None,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
    }


def _quantize_group_symmetric_int4(
    weight: Any,
    *,
    group_size: int = 128,
    clip_grid: int = 12,
    scale_dtype: Any = None,
) -> tuple[Any, Any]:
    """Quantize 2D weight [out, in] to signed int8 in [-8, 7] and per-group scale."""
    import torch  # type: ignore[import-not-found]

    out_features, in_features = weight.shape
    num_groups = in_features // group_size
    w_f32 = weight.to(dtype=torch.float32).reshape(out_features, num_groups, group_size)
    max_abs = w_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)

    if clip_grid <= 1:
        best_scale = max_abs / 7.0
    else:
        best_scale = max_abs / 7.0
        best_err = torch.full(
            (out_features, num_groups),
            float("inf"),
            dtype=torch.float32,
            device=w_f32.device,
        )
        for step in range(clip_grid):
            alpha = 0.78 + (0.22 * step / max(1, clip_grid - 1))
            cand_scale = (max_abs * alpha) / 7.0
            q_cand = torch.clamp(torch.round(w_f32 / cand_scale), -8.0, 7.0)
            err = ((w_f32 - q_cand * cand_scale) ** 2).mean(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_scale = torch.where(better.unsqueeze(-1), cand_scale, best_scale)

    q_s8 = torch.clamp(torch.round(w_f32 / best_scale), -8, 7).to(torch.int8)
    q_s8 = q_s8.reshape(out_features, in_features)
    out_scale_dtype = scale_dtype if scale_dtype is not None else torch.bfloat16
    scale = best_scale.squeeze(-1).to(dtype=out_scale_dtype)
    return q_s8, scale


def pack_int4_to_int32(q_s8: Any) -> Any:
    """Pack signed int8 values in [-8, 7] into compressed-tensors pack-quantized int32."""
    import torch  # type: ignore[import-not-found]

    try:
        from compressed_tensors.compressors import pack_to_int32  # type: ignore[import-not-found]

        return pack_to_int32(q_s8, num_bits=4)
    except Exception:
        pass

    # Fallback matching compressed_tensors pack_to_int32 (offset-binary unsigned 4-bit, LSB-first).
    out_features, in_features = q_s8.shape
    if in_features % 8 != 0:
        raise ValueError(f"in_features ({in_features}) must be divisible by 8")
    q_u4 = (q_s8.to(torch.int32) + 8) & 0xF
    q_u4 = q_u4.reshape(out_features, in_features // 8, 8)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=q_u4.device)
    packed = torch.zeros((out_features, in_features // 8), dtype=torch.int32, device=q_u4.device)
    for i in range(8):
        packed |= q_u4[:, :, i] << shifts[i]
    return packed


def _load_source_tensors(src_dir: Path) -> tuple[dict[str, Path], list[Path]]:
    """Return mapping of tensor_name -> shard_path and list of shard paths."""
    index_file = src_dir / "model.safetensors.index.json"
    if index_file.is_file():
        idx = json.loads(index_file.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = idx.get("weight_map") or {}
        tensor_to_file = {k: src_dir / v for k, v in weight_map.items()}
        shards = sorted({src_dir / v for v in weight_map.values()})
        return tensor_to_file, shards

    single = src_dir / "model.safetensors"
    if single.is_file():
        from safetensors import safe_open  # type: ignore[import-not-found]

        with safe_open(str(single), framework="pt", device="cpu") as f:
            keys = list(f.keys())
        return {k: single for k in keys}, [single]

    raise FileNotFoundError(f"No model.safetensors or model.safetensors.index.json found in {src_dir}")


def _copy_queen_assets(src_dir: Path, dst_dir: Path, *, symlink_large: bool = False) -> list[str]:
    """Copy or symlink all non-decoder Queen runtime files into dst_dir."""
    copied: list[str] = []
    for entry in sorted(src_dir.iterdir(), key=lambda p: p.name):
        name = entry.name
        if name in SKIP_COPY_NAMES:
            continue
        if entry.is_file() and name.startswith("model-") and name.endswith(".safetensors"):
            continue
        target = dst_dir / name
        if target.exists() or target.is_symlink():
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            else:
                target.unlink()
        if entry.is_dir():
            if symlink_large and name == "lc0":
                os.symlink(entry.resolve(), target, target_is_directory=True)
            else:
                shutil.copytree(entry, target)
            copied.append(name + "/")
        else:
            if symlink_large and name in KEEP_ASSET_FILES:
                os.symlink(entry.resolve(), target)
            else:
                shutil.copy2(entry, target)
            copied.append(name)
    return copied


def quantize_queen_checkpoint(
    src_dir: Path,
    dst_dir: Path,
    *,
    group_size: int = 128,
    clip_grid: int = 12,
    device: str = "auto",
    symlink_large: bool = False,
) -> dict[str, Any]:
    """Quantize SmolLM3-3B decoder of Queen to W4A16 compressed-tensors Marlin format."""
    import torch  # type: ignore[import-not-found]
    from safetensors import safe_open  # type: ignore[import-not-found]
    from safetensors.torch import save_file  # type: ignore[import-not-found]

    src_dir = src_dir.resolve()
    dst_dir = dst_dir.resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)

    if device == "auto":
        run_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        run_device = device

    cfg_path = src_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {src_dir}")
    config = json.loads(cfg_path.read_text(encoding="utf-8"))

    t0 = time.monotonic()
    _, shards = _load_source_tensors(src_dir)
    out_tensors: dict[str, Any] = {}
    quantized_names: list[str] = []
    kept_names: list[str] = []
    bytes_before = 0
    bytes_after = 0
    total_mse_sum = 0.0
    total_mse_count = 0

    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                bytes_before += tensor.numel() * tensor.element_size()
                if is_decoder_linear_weight(key, tuple(tensor.shape), group_size):
                    w_dev = tensor.to(device=run_device)
                    q_s8, scale = _quantize_group_symmetric_int4(
                        w_dev,
                        group_size=group_size,
                        clip_grid=clip_grid,
                        scale_dtype=torch.bfloat16,
                    )
                    # Measure reconstruction error on GPU before moving to CPU.
                    w_rec = (
                        q_s8.to(torch.float32).reshape(w_dev.shape[0], -1, group_size)
                        * scale.to(torch.float32).unsqueeze(-1)
                    ).reshape_as(w_dev)
                    rel_rmse = float(
                        torch.sqrt(((w_dev.to(torch.float32) - w_rec) ** 2).mean())
                        / w_dev.to(torch.float32).std().clamp(min=1e-8)
                    )
                    total_mse_sum += rel_rmse
                    total_mse_count += 1

                    packed = pack_int4_to_int32(q_s8).cpu().contiguous()
                    scale_cpu = scale.cpu().contiguous()
                    shape_cpu = torch.tensor(list(tensor.shape), dtype=torch.int64)

                    prefix = key[: -len(".weight")]
                    out_tensors[f"{prefix}.weight_packed"] = packed
                    out_tensors[f"{prefix}.weight_scale"] = scale_cpu
                    out_tensors[f"{prefix}.weight_shape"] = shape_cpu

                    bytes_after += (
                        packed.numel() * packed.element_size()
                        + scale_cpu.numel() * scale_cpu.element_size()
                        + shape_cpu.numel() * shape_cpu.element_size()
                    )
                    quantized_names.append(key)
                    del w_dev, q_s8, scale, w_rec
                else:
                    t_cpu = tensor.contiguous()
                    out_tensors[key] = t_cpu
                    bytes_after += t_cpu.numel() * t_cpu.element_size()
                    kept_names.append(key)

    if run_device.startswith("cuda"):
        torch.cuda.empty_cache()

    # Save single consolidated safetensors file (~1.9-2.2 GiB fits cleanly in one shard).
    out_safetensors = dst_dir / "model.safetensors"
    save_file(out_tensors, str(out_safetensors), metadata={"format": "pt"})

    # Update config.json with compressed-tensors quantization_config.
    ignore_list = ["lm_head"]
    for k in kept_names:
        if k.endswith(".weight") and k.startswith("model.layers."):
            ignore_list.append(k[: -len(".weight")])
    config["quantization_config"] = build_compressed_tensors_quant_config(
        group_size=group_size,
        num_bits=4,
        symmetric=True,
        ignore=ignore_list,
    )
    (dst_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    copied_assets = _copy_queen_assets(src_dir, dst_dir, symlink_large=symlink_large)
    elapsed_s = round(time.monotonic() - t0, 2)
    manifest = {
        "source_dir": str(src_dir),
        "output_dir": str(dst_dir),
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "scheme": "W4A16",
        "bits": 4,
        "symmetric": True,
        "group_size": int(group_size),
        "clip_grid": int(clip_grid),
        "quantized_tensor_count": len(quantized_names),
        "kept_bf16_tensor_count": len(kept_names),
        "decoder_bytes_before": int(bytes_before),
        "decoder_bytes_after": int(bytes_after),
        "decoder_compression_ratio": round(bytes_before / max(1, bytes_after), 3),
        "mean_rel_rmse": round(total_mse_sum / max(1, total_mse_count), 5),
        "copied_assets": copied_assets,
        "elapsed_s": elapsed_s,
    }
    (dst_dir / "quantize_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Quantize Queen (princeton-nlp/queen_pawn-8) decoder to W4A16 Marlin 4-bit."
    )
    parser.add_argument(
        "--src-dir",
        required=True,
        help="Path to BF16 Queen model directory (e.g. /content/queen/queen_pawn-8).",
    )
    parser.add_argument(
        "--dst-dir",
        required=True,
        help="Output path for drop-in W4A16 Queen checkpoint directory.",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=128,
        choices=[32, 64, 128],
        help="Symmetric group quantization size (default: 128; 64 gives tighter accuracy).",
    )
    parser.add_argument(
        "--clip-grid",
        type=int,
        default=12,
        help="Per-group MSE scale clipping grid steps (1 disables clipping; default: 12).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Compute device for quantization ('auto', 'cuda', or 'cpu').",
    )
    parser.add_argument(
        "--symlink-large",
        action="store_true",
        help="Symlink lc0/ and xattn.pt instead of copying to save local disk space.",
    )
    args = parser.parse_args(argv)

    manifest = quantize_queen_checkpoint(
        Path(args.src_dir),
        Path(args.dst_dir),
        group_size=args.group_size,
        clip_grid=args.clip_grid,
        device=args.device,
        symlink_large=args.symlink_large,
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
