#!/usr/bin/env python3
"""PyTorch CUDA NNUE v1 trainer and quantizer for uci-vijo-neo.

Architecture: Perspective HalfKP-768 (768 -> 512)x2 -> 1 with SCReLU (clamp(x, 0, 1)^2).
Loss: WDL sigmoid cross-entropy blending search score and game outcome:
  target = wdl_lambda * sigmoid(score_stm / EVAL_SCALE) + (1 - wdl_lambda) * outcome_stm

CPU Safety Guard:
  Refuses CPU training by default so heavy jobs run on Colab Pro+ GPU
  (tools/train_vijo_neo_nnue_colab.py). Pass --allow-cpu-smoke ONLY for tiny
  smoke tests (<= 20,000 samples).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import format as vfmt  # noqa: E402

MAX_CPU_SMOKE_SAMPLES = 20_000


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _bce_with_logits_np(logits: np.ndarray, targets: np.ndarray) -> float:
    # Stable binary cross-entropy with logits: max(x,0) - x*y + log(1 + exp(-|x|))
    loss = np.maximum(logits, 0.0) - logits * targets + np.log1p(np.exp(-np.abs(logits)))
    return float(np.mean(loss))


def _compute_targets(score_stm: np.ndarray, wdl_stm: np.ndarray, wdl_lambda: float) -> np.ndarray:
    score_wdl = _sigmoid_np(score_stm / float(vfmt.EVAL_SCALE))
    targets = float(wdl_lambda) * score_wdl + (1.0 - float(wdl_lambda)) * wdl_stm
    return np.clip(targets, 1e-6, 1.0 - 1e-6).astype(np.float32)


def _csr_to_padded(
    stm_feats: np.ndarray,
    opp_feats: np.ndarray,
    offsets: np.ndarray,
    counts: np.ndarray,
    indices: np.ndarray,
    pad_idx: int = vfmt.INPUT_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Build padded (B, 32) feature arrays for fast batch lookup."""
    b = len(indices)
    stm_pad = np.full((b, 32), pad_idx, dtype=np.int32)
    opp_pad = np.full((b, 32), pad_idx, dtype=np.int32)
    for row_i, sample_i in enumerate(indices):
        c = int(counts[sample_i])
        if c > 0:
            s = int(offsets[sample_i])
            stm_pad[row_i, :c] = stm_feats[s : s + c]
            opp_pad[row_i, :c] = opp_feats[s : s + c]
    return stm_pad, opp_pad


def _eval_quantized_val_loss(
    weights: vfmt.VnnueV1Weights,
    unpacked: dict[str, np.ndarray],
    val_indices: np.ndarray,
    targets: np.ndarray,
    max_check: int = 2048,
) -> float:
    """Measure WDL BCE loss directly on quantized integer .vnnue forward pass."""
    check_idx = val_indices[: min(len(val_indices), max_check)]
    stm_feats = unpacked["stm_feats"]
    opp_feats = unpacked["opp_feats"]
    offsets = unpacked["offsets"]
    counts = unpacked["counts"]

    logits = np.empty(len(check_idx), dtype=np.float64)
    for i, sample_i in enumerate(check_idx):
        s = int(offsets[sample_i])
        c = int(counts[sample_i])
        cp = vfmt.eval_vnnue_int(
            weights,
            stm_feats[s : s + c],
            opp_feats[s : s + c],
        )
        logits[i] = float(cp) / float(vfmt.EVAL_SCALE)
    return _bce_with_logits_np(logits, targets[check_idx].astype(np.float64))


def _train_pytorch(
    unpacked: dict[str, np.ndarray],
    targets: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    args: argparse.Namespace,
    device_str: str,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(args.seed)
    if device_str == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    else:
        torch.set_num_threads(min(2, os.cpu_count() or 1))

    device = torch.device(device_str)
    gpu_name = str(torch.cuda.get_device_name(0)) if device_str == "cuda" else ""

    class VijoNnueV1(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ft = nn.EmbeddingBag(vfmt.INPUT_SIZE, vfmt.HIDDEN_SIZE, mode="sum", sparse=False)
            self.ft_bias = nn.Parameter(torch.full((vfmt.HIDDEN_SIZE,), 0.05))
            self.out_weights = nn.Parameter(torch.empty(2, vfmt.HIDDEN_SIZE))
            self.out_bias = nn.Parameter(torch.zeros(1))
            self.reset_parameters()

        def reset_parameters(self) -> None:
            nn.init.normal_(self.ft.weight, mean=0.0, std=1.0 / math.sqrt(32.0))
            nn.init.constant_(self.ft_bias, 0.05)
            nn.init.normal_(self.out_weights, mean=0.0, std=1.0 / math.sqrt(vfmt.HIDDEN_SIZE))
            nn.init.zeros_(self.out_bias)
            self.clamp_weights_()

        @torch.no_grad()
        def clamp_weights_(self) -> None:
            self.ft.weight.clamp_(-vfmt.FT_FLOAT_CLAMP, vfmt.FT_FLOAT_CLAMP)
            self.ft_bias.clamp_(-vfmt.FT_FLOAT_CLAMP, vfmt.FT_FLOAT_CLAMP)
            self.out_weights.clamp_(-vfmt.OUT_W_FLOAT_CLAMP, vfmt.OUT_W_FLOAT_CLAMP)
            self.out_bias.clamp_(-vfmt.OUT_B_FLOAT_CLAMP, vfmt.OUT_B_FLOAT_CLAMP)

        def forward(
            self,
            stm_flat: torch.Tensor,
            opp_flat: torch.Tensor,
            bag_offsets: torch.Tensor,
        ) -> torch.Tensor:
            acc_us = self.ft(stm_flat, bag_offsets) + self.ft_bias
            acc_them = self.ft(opp_flat, bag_offsets) + self.ft_bias
            h_us = torch.clamp(acc_us, 0.0, 1.0).square()
            h_them = torch.clamp(acc_them, 0.0, 1.0).square()
            out = (
                (h_us * self.out_weights[0]).sum(dim=-1)
                + (h_them * self.out_weights[1]).sum(dim=-1)
                + self.out_bias
            )
            return out

    model = VijoNnueV1().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.epochs),
        eta_min=args.lr * 0.05,
    )

    start_epoch = 0
    best_val_loss = float("inf")
    best_state: dict[str, np.ndarray] | None = None

    if args.resume and Path(args.resume).is_file():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        model.clamp_weights_()

    stm_all = unpacked["stm_feats"]
    opp_all = unpacked["opp_feats"]
    offsets_all = unpacked["offsets"]
    counts_all = unpacked["counts"]

    def make_batch(batch_indices: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b_counts = counts_all[batch_indices]
        b_offsets_src = offsets_all[batch_indices]
        total_len = int(np.sum(b_counts))
        bag_offsets = np.cumsum(b_counts, dtype=np.int64) - b_counts.astype(np.int64)
        # Fast slice gather using repeated offsets
        src_pos = np.repeat(b_offsets_src, b_counts) + (
            np.arange(total_len, dtype=np.int64) - np.repeat(bag_offsets, b_counts)
        )
        stm_t = torch.from_numpy(stm_all[src_pos].astype(np.int64)).to(device, non_blocking=True)
        opp_t = torch.from_numpy(opp_all[src_pos].astype(np.int64)).to(device, non_blocking=True)
        off_t = torch.from_numpy(bag_offsets).to(device, non_blocking=True)
        tgt_t = torch.from_numpy(targets[batch_indices]).to(device, non_blocking=True)
        return stm_t, opp_t, off_t, tgt_t

    @torch.no_grad()
    def eval_split(indices: np.ndarray) -> float:
        model.eval()
        loss_sum = 0.0
        n_total = 0
        bs = max(256, args.batch_size * 2)
        for i in range(0, len(indices), bs):
            b_idx = indices[i : i + bs]
            stm_t, opp_t, off_t, tgt_t = make_batch(b_idx)
            logits = model(stm_t, opp_t, off_t)
            loss = F.binary_cross_entropy_with_logits(logits, tgt_t, reduction="sum")
            loss_sum += float(loss.item())
            n_total += len(b_idx)
        return loss_sum / max(1, n_total)

    def snapshot_float_weights() -> dict[str, np.ndarray]:
        return {
            "ft_weights": model.ft.weight.detach().cpu().numpy().copy(),
            "ft_biases": model.ft_bias.detach().cpu().numpy().copy(),
            "out_weights": model.out_weights.detach().cpu().numpy().copy(),
            "out_bias": float(model.out_bias.detach().cpu().item()),
        }

    initial_val_loss = eval_split(val_idx)
    if not math.isfinite(best_val_loss):
        best_val_loss = initial_val_loss
        best_state = snapshot_float_weights()

    rng = np.random.default_rng(args.seed + 101)
    history: list[dict[str, float]] = []

    for epoch in range(start_epoch + 1, start_epoch + args.epochs + 1):
        model.train()
        perm = rng.permutation(train_idx)
        train_loss_sum = 0.0
        train_count = 0

        for i in range(0, len(perm), args.batch_size):
            b_idx = perm[i : i + args.batch_size]
            stm_t, opp_t, off_t, tgt_t = make_batch(b_idx)
            optimizer.zero_grad(set_to_none=True)
            logits = model(stm_t, opp_t, off_t)
            loss = F.binary_cross_entropy_with_logits(logits, tgt_t)
            loss.backward()
            optimizer.step()
            model.clamp_weights_()

            train_loss_sum += float(loss.item()) * len(b_idx)
            train_count += len(b_idx)

        scheduler.step()
        train_loss = train_loss_sum / max(1, train_count)
        val_loss = eval_split(val_idx)
        lr_now = float(optimizer.param_groups[0]["lr"])

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = snapshot_float_weights()

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "lr": round(lr_now, 8),
            }
        )
        print(
            f"[train_nnue_v1] epoch={epoch}/{start_epoch + args.epochs} "
            f"train_loss={train_loss:.6f} val_loss={val_loss:.6f} "
            f"best_val={best_val_loss:.6f} lr={lr_now:.6g}",
            flush=True,
        )

        if args.checkpoint:
            ckpt_path = Path(args.checkpoint)
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_ckpt = ckpt_path.with_name(f"{ckpt_path.name}.{os.getpid()}.tmp")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "best_val_loss": best_val_loss,
                    "wdl_lambda": args.wdl_lambda,
                },
                tmp_ckpt,
            )
            os.replace(tmp_ckpt, ckpt_path)

    if best_state is None:
        best_state = snapshot_float_weights()

    return {
        "backend": "pytorch-cuda" if device_str == "cuda" else "pytorch-cpu-smoke",
        "device": device_str,
        "gpu_name": gpu_name,
        "torch_version": str(torch.__version__),
        "initial_val_loss": initial_val_loss,
        "best_val_loss": best_val_loss,
        "final_val_loss": history[-1]["val_loss"] if history else initial_val_loss,
        "history": history,
        "best_state": best_state,
    }


def _train_numpy_cpu_smoke(
    unpacked: dict[str, np.ndarray],
    targets: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Exact NumPy fallback ONLY for --allow-cpu-smoke when PyTorch is not installed."""
    rng = np.random.default_rng(args.seed)

    # Extra row INPUT_SIZE acts as zero-padding row for fast vectorized (B, 32) gathers
    ft_w = np.zeros((vfmt.INPUT_SIZE + 1, vfmt.HIDDEN_SIZE), dtype=np.float32)
    ft_w[: vfmt.INPUT_SIZE] = rng.normal(
        0.0, 1.0 / math.sqrt(32.0), size=(vfmt.INPUT_SIZE, vfmt.HIDDEN_SIZE)
    ).astype(np.float32)
    ft_b = np.full((vfmt.HIDDEN_SIZE,), 0.05, dtype=np.float32)
    out_w = rng.normal(
        0.0, 1.0 / math.sqrt(vfmt.HIDDEN_SIZE), size=(2, vfmt.HIDDEN_SIZE)
    ).astype(np.float32)
    out_b = np.zeros((1,), dtype=np.float32)

    def clamp_weights() -> None:
        np.clip(ft_w[: vfmt.INPUT_SIZE], -vfmt.FT_FLOAT_CLAMP, vfmt.FT_FLOAT_CLAMP, out=ft_w[: vfmt.INPUT_SIZE])
        ft_w[vfmt.INPUT_SIZE].fill(0.0)
        np.clip(ft_b, -vfmt.FT_FLOAT_CLAMP, vfmt.FT_FLOAT_CLAMP, out=ft_b)
        np.clip(out_w, -vfmt.OUT_W_FLOAT_CLAMP, vfmt.OUT_W_FLOAT_CLAMP, out=out_w)
        np.clip(out_b, -vfmt.OUT_B_FLOAT_CLAMP, vfmt.OUT_B_FLOAT_CLAMP, out=out_b)

    clamp_weights()

    stm_all = unpacked["stm_feats"]
    opp_all = unpacked["opp_feats"]
    offsets_all = unpacked["offsets"]
    counts_all = unpacked["counts"]

    # Pre-pad all smoke samples once (<= 20,000 samples -> ~5 MB RAM)
    all_idx = np.arange(len(counts_all), dtype=np.int64)
    stm_pad_all, opp_pad_all = _csr_to_padded(stm_all, opp_all, offsets_all, counts_all, all_idx)

    def forward_batch(b_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s_ids = stm_pad_all[b_idx]  # (B, 32)
        o_ids = opp_pad_all[b_idx]  # (B, 32)
        acc_us = ft_w[s_ids].sum(axis=1) + ft_b  # (B, H)
        acc_them = ft_w[o_ids].sum(axis=1) + ft_b  # (B, H)
        c_us = np.clip(acc_us, 0.0, 1.0)
        c_them = np.clip(acc_them, 0.0, 1.0)
        h_us = c_us * c_us
        h_them = c_them * c_them
        logits = (h_us @ out_w[0]) + (h_them @ out_w[1]) + out_b[0]
        return logits, acc_us, acc_them, c_us, c_them

    def eval_split(indices: np.ndarray) -> float:
        loss_sum = 0.0
        bs = max(256, args.batch_size * 2)
        for i in range(0, len(indices), bs):
            b_idx = indices[i : i + bs]
            logits, *_ = forward_batch(b_idx)
            loss_sum += _bce_with_logits_np(logits, targets[b_idx]) * len(b_idx)
        return loss_sum / max(1, len(indices))

    def snapshot() -> dict[str, Any]:
        return {
            "ft_weights": ft_w[: vfmt.INPUT_SIZE].copy(),
            "ft_biases": ft_b.copy(),
            "out_weights": out_w.copy(),
            "out_bias": float(out_b[0]),
        }

    # AdamW state
    m_ftw = np.zeros((vfmt.INPUT_SIZE, vfmt.HIDDEN_SIZE), dtype=np.float32)
    v_ftw = np.zeros_like(m_ftw)
    m_ftb = np.zeros_like(ft_b)
    v_ftb = np.zeros_like(ft_b)
    m_ow = np.zeros_like(out_w)
    v_ow = np.zeros_like(out_w)
    m_ob = np.zeros_like(out_b)
    v_ob = np.zeros_like(out_b)

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    def adamw_step(param: np.ndarray, grad: np.ndarray, m: np.ndarray, v: np.ndarray, lr: float, wd: float) -> None:
        m[:] = beta1 * m + (1.0 - beta1) * grad
        v[:] = beta2 * v + (1.0 - beta2) * (grad * grad)
        m_hat = m / (1.0 - beta1**step)
        v_hat = v / (1.0 - beta2**step)
        param[:] = param * (1.0 - lr * wd) - lr * m_hat / (np.sqrt(v_hat) + eps)

    initial_val_loss = eval_split(val_idx)
    best_val_loss = initial_val_loss
    best_state = snapshot()
    history: list[dict[str, float]] = []

    eta_min = args.lr * 0.05
    t_max = max(1, args.epochs)

    for epoch in range(1, args.epochs + 1):
        lr_now = eta_min + 0.5 * (args.lr - eta_min) * (1.0 + math.cos(math.pi * (epoch - 1) / t_max))
        perm = rng.permutation(train_idx)
        train_loss_sum = 0.0
        train_count = 0

        for i in range(0, len(perm), args.batch_size):
            b_idx = perm[i : i + args.batch_size]
            bs = len(b_idx)
            logits, acc_us, acc_them, c_us, c_them = forward_batch(b_idx)
            tgt = targets[b_idx]
            loss_val = _bce_with_logits_np(logits, tgt)
            train_loss_sum += loss_val * bs
            train_count += bs

            # Backprop through BCEWithLogits + SCReLU
            d_logits = (_sigmoid_np(logits) - tgt).astype(np.float32) / float(bs)  # (B,)
            d_ow0 = (d_logits[:, None] * (c_us * c_us)).sum(axis=0)
            d_ow1 = (d_logits[:, None] * (c_them * c_them)).sum(axis=0)
            d_ob = np.array([d_logits.sum()], dtype=np.float32)

            mask_us = ((acc_us > 0.0) & (acc_us < 1.0)).astype(np.float32)
            mask_them = ((acc_them > 0.0) & (acc_them < 1.0)).astype(np.float32)
            d_acc_us = (d_logits[:, None] * (2.0 * c_us * mask_us)) * out_w[0][None, :]
            d_acc_them = (d_logits[:, None] * (2.0 * c_them * mask_them)) * out_w[1][None, :]

            d_ftb = (d_acc_us + d_acc_them).sum(axis=0)
            d_ftw_full = np.zeros((vfmt.INPUT_SIZE + 1, vfmt.HIDDEN_SIZE), dtype=np.float32)
            s_ids = stm_pad_all[b_idx]
            o_ids = opp_pad_all[b_idx]
            # Scatter-add across active features
            np.add.at(d_ftw_full, s_ids, d_acc_us[:, None, :])
            np.add.at(d_ftw_full, o_ids, d_acc_them[:, None, :])
            d_ftw = d_ftw_full[: vfmt.INPUT_SIZE]

            step += 1
            adamw_step(ft_w[: vfmt.INPUT_SIZE], d_ftw, m_ftw, v_ftw, lr_now, args.weight_decay)
            adamw_step(ft_b, d_ftb, m_ftb, v_ftb, lr_now, args.weight_decay)
            adamw_step(out_w, np.stack([d_ow0, d_ow1], axis=0), m_ow, v_ow, lr_now, args.weight_decay)
            adamw_step(out_b, d_ob, m_ob, v_ob, lr_now, args.weight_decay)
            clamp_weights()

        train_loss = train_loss_sum / max(1, train_count)
        val_loss = eval_split(val_idx)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = snapshot()

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "lr": round(lr_now, 8),
            }
        )
        print(
            f"[train_nnue_v1] epoch={epoch}/{args.epochs} "
            f"train_loss={train_loss:.6f} val_loss={val_loss:.6f} "
            f"best_val={best_val_loss:.6f} lr={lr_now:.6g}",
            flush=True,
        )

    return {
        "backend": "numpy-cpu-smoke",
        "device": "cpu",
        "gpu_name": "",
        "torch_version": "",
        "initial_val_loss": initial_val_loss,
        "best_val_loss": best_val_loss,
        "final_val_loss": history[-1]["val_loss"] if history else initial_val_loss,
        "history": history,
        "best_state": best_state,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train and quantize uci-vijo-neo .vnnue v1 (768->512)x2->1 SCReLU NNUE"
    )
    p.add_argument(
        "--data",
        nargs="+",
        required=True,
        help="One or more 32-byte VijoTrainSample .bin shard files or directories",
    )
    p.add_argument("--out", type=Path, required=True, help="Output .vnnue file path")
    p.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Output JSON manifest path (default: <out>.manifest.json)",
    )
    p.add_argument("--epochs", type=int, default=20, help="Training epochs (default: 20)")
    p.add_argument("--batch-size", type=int, default=16384, help="Batch size (default: 16384)")
    p.add_argument("--lr", type=float, default=1e-3, help="Initial AdamW learning rate (default: 1e-3)")
    p.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay (default: 1e-4)")
    p.add_argument(
        "--wdl-lambda",
        type=float,
        default=0.75,
        help="Weight on search-score WDL vs (1-lambda) game outcome WDL (default: 0.75)",
    )
    p.add_argument("--val-split", type=float, default=0.1, help="Held-out validation fraction (default: 0.1)")
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    p.add_argument("--max-samples", type=int, default=0, help="Optional cap on loaded samples (0=all)")
    p.add_argument("--checkpoint", type=Path, default=None, help="Path to save PyTorch resume checkpoint")
    p.add_argument("--resume", type=Path, default=None, help="Path to resume from PyTorch checkpoint")
    p.add_argument(
        "--baseline-val-loss",
        type=float,
        default=None,
        help="Optional baseline val loss to beat for promotion gate",
    )
    p.add_argument(
        "--allow-cpu-smoke",
        action="store_true",
        help=f"Allow CPU execution ONLY for tiny smoke verification (<= {MAX_CPU_SMOKE_SAMPLES} samples)",
    )
    p.add_argument("--json", action="store_true", help="Print final training summary as JSON")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.time()

    if not (0.0 <= args.wdl_lambda <= 1.0):
        print("Error: --wdl-lambda must be in [0.0, 1.0]", file=sys.stderr)
        return 2
    if not (0.01 <= args.val_split <= 0.5):
        print("Error: --val-split must be in [0.01, 0.5]", file=sys.stderr)
        return 2

    torch_available = False
    cuda_available = False
    try:
        import torch  # noqa: F401

        torch_available = True
        cuda_available = bool(torch.cuda.is_available())
    except ImportError:
        torch_available = False
        cuda_available = False

    if not cuda_available and not args.allow_cpu_smoke:
        print(
            "Error: CUDA GPU is required for NNUE v1 training. Refusing CPU training by default.\n"
            "Use Colab Pro+ L4 GPU via: python3 tools/train_vijo_neo_nnue_colab.py ...\n"
            f"For tiny local smoke checks (<= {MAX_CPU_SMOKE_SAMPLES} samples), pass --allow-cpu-smoke.",
            file=sys.stderr,
        )
        return 2

    records = vfmt.load_samples_raw(args.data, max_samples=args.max_samples)
    num_samples = len(records)

    if not cuda_available and num_samples > MAX_CPU_SMOKE_SAMPLES:
        print(
            f"Error: --allow-cpu-smoke refuses datasets > {MAX_CPU_SMOKE_SAMPLES} samples "
            f"(got {num_samples}). Dispatch to Colab Pro+ GPU via tools/train_vijo_neo_nnue_colab.py.",
            file=sys.stderr,
        )
        return 2

    if num_samples < 20:
        print(f"Error: need at least 20 samples for train/val split, got {num_samples}", file=sys.stderr)
        return 2

    unpacked = vfmt.unpack_samples_csr(records)
    targets = _compute_targets(unpacked["score_stm"], unpacked["wdl_stm"], args.wdl_lambda)

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(num_samples)
    val_count = max(10, int(round(num_samples * args.val_split)))
    val_count = min(val_count, num_samples - 10)
    val_idx = perm[:val_count]
    train_idx = perm[val_count:]

    print(
        f"[train_nnue_v1] samples={num_samples} train={len(train_idx)} val={len(val_idx)} "
        f"epochs={args.epochs} batch_size={args.batch_size} lr={args.lr} "
        f"wdl_lambda={args.wdl_lambda} cuda={cuda_available} torch={torch_available}",
        flush=True,
    )

    if cuda_available:
        train_res = _train_pytorch(unpacked, targets, train_idx, val_idx, args, "cuda")
    elif torch_available:
        train_res = _train_pytorch(unpacked, targets, train_idx, val_idx, args, "cpu")
    else:
        train_res = _train_numpy_cpu_smoke(unpacked, targets, train_idx, val_idx, args)

    initial_val = float(train_res["initial_val_loss"])
    best_val = float(train_res["best_val_loss"])
    improved_vs_init = best_val < initial_val
    improved_vs_baseline = (
        True if args.baseline_val_loss is None else (best_val < float(args.baseline_val_loss))
    )
    kept = improved_vs_init and improved_vs_baseline

    best_state = train_res["best_state"]
    quantized = vfmt.quantize_float_weights(
        best_state["ft_weights"],
        best_state["ft_biases"],
        best_state["out_weights"],
        best_state["out_bias"],
    )
    quant_val_loss = _eval_quantized_val_loss(quantized, unpacked, val_idx, targets)

    write_info = vfmt.write_vnnue_v1(args.out, quantized)
    elapsed = round(time.time() - t0, 3)

    summary: dict[str, Any] = {
        "ok": True,
        "kept": kept,
        "backend": train_res["backend"],
        "device": train_res["device"],
        "gpu_name": train_res["gpu_name"],
        "torch_version": train_res["torch_version"],
        "samples": num_samples,
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "wdl_lambda": float(args.wdl_lambda),
        "val_loss_before": round(initial_val, 6),
        "val_loss_after": round(best_val, 6),
        "val_loss_before_raw": initial_val,
        "val_loss_after_raw": best_val,
        "val_loss_delta": round(best_val - initial_val, 6),
        "quantized_val_loss": round(quant_val_loss, 6),
        "baseline_val_loss": args.baseline_val_loss,
        "out_path": write_info["path"],
        "file_size": write_info["file_size"],
        "sha256": write_info["sha256"],
        "elapsed_seconds": elapsed,
        "history": train_res["history"],
    }

    manifest_path = vfmt.write_manifest(
        args.out,
        manifest_path=args.manifest,
        extra={
            "training": {
                k: v
                for k, v in summary.items()
                if k not in ("out_path", "file_size", "sha256", "history")
            }
        },
    )
    summary["manifest_path"] = str(manifest_path)

    print(
        f"[train_nnue_v1] DONE out={args.out} size={write_info['file_size']} "
        f"sha256={write_info['sha256'][:16]} val_loss={initial_val:.6f}->{best_val:.6f} "
        f"quant_val={quant_val_loss:.6f} kept={kept} elapsed={elapsed:.2f}s",
        flush=True,
    )
    if args.json:
        print(json.dumps(summary, indent=2), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
