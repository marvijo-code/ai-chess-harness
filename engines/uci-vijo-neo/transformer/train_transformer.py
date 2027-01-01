#!/usr/bin/env python3
"""PyTorch CUDA mixed-precision trainer for uci-vijo-neo 64-Square Chess Transformer.

Multi-task objective:
  loss = policy_weight * CE(policy_logits, policy_target)
       + wdl_weight    * CE(wdl_logits, wdl_target)
       + mlh_weight    * Huber(mlh_pred, moves_left)

CPU Safety Guard:
  Refuses CPU training by default so real training runs on Google Colab Pro+ L4/A100 GPU
  (tools/train_vijo_neo_transformer_colab.py). Pass --allow-cpu-smoke ONLY for tiny
  smoke verification (<= 4,000 samples).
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
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import dataset as vds  # noqa: E402
import format as vtf_fmt  # noqa: E402
from model import VijoChessTransformer, export_to_vtf  # noqa: E402

MAX_CPU_SMOKE_SAMPLES = 4_000


def _compute_batch_targets(
    batch: np.ndarray,
    wdl_cp_blend: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens_np = vds.samples_to_tokens_batch(batch)
    tokens = torch.from_numpy(tokens_np).to(device, non_blocking=True)

    best_pol = torch.from_numpy(batch["best_policy"].astype(np.int64)).to(device, non_blocking=True)
    wdl_cls = torch.from_numpy(batch["wdl_class"].astype(np.int64)).to(device, non_blocking=True)
    mlh_tgt = torch.from_numpy(batch["moves_left"].astype(np.float32)).to(device, non_blocking=True)

    # Build soft WDL targets blending game outcome with search_cp when available
    wdl_onehot = F.one_hot(wdl_cls, num_classes=3).float()
    cp_np = batch["search_cp"].astype(np.float32)
    has_cp = cp_np != float(vds.SEARCH_CP_UNSET)
    if wdl_cp_blend > 0.0 and np.any(has_cp):
        cp_t = torch.from_numpy(cp_np).to(device, non_blocking=True)
        has_cp_t = torch.from_numpy(has_cp).to(device, non_blocking=True)
        # Convert cp to smooth 3-class WDL: win/draw/loss probabilities
        win_p = torch.sigmoid((cp_t - 100.0) / 140.0)
        loss_p = torch.sigmoid((-cp_t - 100.0) / 140.0)
        draw_p = torch.clamp(1.0 - win_p - loss_p, min=0.02)
        cp_wdl = torch.stack([loss_p, draw_p, win_p], dim=-1)
        cp_wdl = cp_wdl / cp_wdl.sum(dim=-1, keepdim=True)
        blend = float(wdl_cp_blend)
        wdl_soft = torch.where(has_cp_t.unsqueeze(-1), (1.0 - blend) * wdl_onehot + blend * cp_wdl, wdl_onehot)
    else:
        wdl_soft = wdl_onehot

    # Soft policy top-K indices/probs (optional)
    return tokens, best_pol, wdl_soft, mlh_tgt, wdl_cls


def _policy_loss(
    policy_logits: torch.Tensor,
    best_pol: torch.Tensor,
    batch: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    tk_idx = batch["top_k_idx"]
    tk_prob = batch["top_k_prob"]
    has_tk = np.any(tk_idx[:, 0] != vds.TOP_K_UNUSED)
    if not has_tk:
        return F.cross_entropy(policy_logits.float(), best_pol)

    log_probs = F.log_softmax(policy_logits.float(), dim=-1)
    hard_loss = F.nll_loss(log_probs, best_pol, reduction="none")

    mask = tk_idx[:, 0] != vds.TOP_K_UNUSED
    if not np.any(mask):
        return hard_loss.mean()

    idx_t = torch.from_numpy(np.where(tk_idx == vds.TOP_K_UNUSED, 0, tk_idx).astype(np.int64)).to(device)
    prob_t = torch.from_numpy(tk_prob.astype(np.float32)).to(device)
    prob_sum = prob_t.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    prob_t = prob_t / prob_sum
    gathered = torch.gather(log_probs, dim=-1, index=idx_t)
    soft_loss = -(prob_t * gathered).sum(dim=-1)
    mask_t = torch.from_numpy(mask).to(device)
    combined = torch.where(mask_t, 0.5 * hard_loss + 0.5 * soft_loss, hard_loss)
    return combined.mean()


@torch.no_grad()
def evaluate_model(
    model: VijoChessTransformer,
    samples: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    wdl_cp_blend: float,
    policy_weight: float,
    wdl_weight: float,
    mlh_weight: float,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_pol = 0.0
    total_wdl = 0.0
    total_mlh = 0.0
    correct_top1 = 0
    total_n = 0

    for start in range(0, len(indices), batch_size):
        sl = indices[start : start + batch_size]
        batch = samples[sl]
        bsz = len(batch)
        tokens, best_pol, wdl_soft, mlh_tgt, _ = _compute_batch_targets(batch, wdl_cp_blend, device)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
            out = model(tokens)
            p_loss = _policy_loss(out["policy_logits"], best_pol, batch, device)
            w_logp = F.log_softmax(out["wdl_logits"].float(), dim=-1)
            w_loss = -(wdl_soft * w_logp).sum(dim=-1).mean()
            m_loss = F.smooth_l1_loss(out["mlh"].float(), mlh_tgt, beta=5.0)
            loss = policy_weight * p_loss + wdl_weight * w_loss + mlh_weight * m_loss

        preds = torch.argmax(out["policy_logits"], dim=-1)
        correct_top1 += int((preds == best_pol).sum().item())
        total_loss += float(loss.item()) * bsz
        total_pol += float(p_loss.item()) * bsz
        total_wdl += float(w_loss.item()) * bsz
        total_mlh += float(m_loss.item()) * bsz
        total_n += bsz

    denom = max(1, total_n)
    return {
        "loss": round(total_loss / denom, 6),
        "policy_loss": round(total_pol / denom, 6),
        "wdl_loss": round(total_wdl / denom, 6),
        "mlh_loss": round(total_mlh / denom, 6),
        "policy_top1": round(correct_top1 / denom, 5),
        "samples": total_n,
    }


def train(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    cuda_ok = bool(torch.cuda.is_available())
    if not cuda_ok and not args.allow_cpu_smoke:
        raise RuntimeError(
            "Refusing CPU training by default. Run on Colab Pro+ L4/A100 GPU via "
            "tools/train_vijo_neo_transformer_colab.py, or pass --allow-cpu-smoke for tiny <= 4,000-sample smoke checks."
        )

    if not (0.0 <= float(args.wdl_cp_blend) <= 1.0):
        raise ValueError(f"--wdl-cp-blend must be in [0.0, 1.0], got {args.wdl_cp_blend}")

    samples = vds.load_vds_shards([Path(p) for p in args.data], max_samples=args.max_samples)
    if len(samples) < 16:
        raise RuntimeError(f"Need at least 16 training samples, got {len(samples)}")
    if not cuda_ok and len(samples) > MAX_CPU_SMOKE_SAMPLES:
        raise RuntimeError(
            f"CPU smoke guard: got {len(samples)} samples, max allowed on CPU is {MAX_CPU_SMOKE_SAMPLES}."
        )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if cuda_ok:
        torch.cuda.manual_seed_all(args.seed)
        device = torch.device("cuda")
        gpu_name = str(torch.cuda.get_device_name(0))
        use_amp = not args.no_amp
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        torch.set_num_threads(min(2, os.cpu_count() or 1))
        device = torch.device("cpu")
        gpu_name = ""
        use_amp = False
        amp_dtype = torch.float32

    cfg = vtf_fmt.VtfConfig.from_preset(args.preset)
    model = VijoChessTransformer(cfg).to(device)
    resumed_from = ""
    resumed_optimizer = False
    resumed_opt_state: dict[str, Any] | None = None
    if args.resume is not None and Path(args.resume).is_file():
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        if isinstance(ckpt, dict):
            state = ckpt.get("model_state_dict", ckpt)
            opt_candidate = ckpt.get("optimizer_state_dict")
            if isinstance(opt_candidate, dict):
                resumed_opt_state = opt_candidate
        else:
            state = ckpt
        if isinstance(state, dict):
            cleaned_state: dict[str, Any] = {}
            for k, v in state.items():
                nk = k
                for prefix in ("_orig_mod.", "module."):
                    if nk.startswith(prefix):
                        nk = nk[len(prefix) :]
                cleaned_state[nk] = v
            state = cleaned_state
        model.load_state_dict(state)
        resumed_from = str(args.resume)

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(samples))
    val_n = max(8, min(len(samples) // 5, int(round(len(samples) * args.val_split))))
    val_idx = perm[:val_n]
    train_idx = perm[val_n:]
    train_has_cp = samples[train_idx]["search_cp"] != vds.SEARCH_CP_UNSET
    search_cp_samples = int(np.count_nonzero(train_has_cp))
    search_cp_fraction = round(search_cp_samples / max(1, len(train_idx)), 5)

    val_before = evaluate_model(
        model,
        samples,
        val_idx,
        args.batch_size,
        args.wdl_cp_blend,
        args.policy_weight,
        args.wdl_weight,
        args.mlh_weight,
        device,
        use_amp,
        amp_dtype,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if resumed_opt_state is not None:
        try:
            optimizer.load_state_dict(resumed_opt_state)
            for pg in optimizer.param_groups:
                pg["lr"] = float(args.lr)
                pg["initial_lr"] = float(args.lr)
                pg["weight_decay"] = float(args.weight_decay)
            resumed_optimizer = True
        except Exception:
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            resumed_optimizer = False
    steps_per_epoch = max(1, math.ceil(len(train_idx) / args.batch_size))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(steps_per_epoch, max(1, int(total_steps * 0.05)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(cuda_ok and use_amp and amp_dtype == torch.float16))

    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_perm = rng.permutation(train_idx)
        ep_loss = 0.0
        ep_n = 0
        for start in range(0, len(ep_perm), args.batch_size):
            sl = ep_perm[start : start + args.batch_size]
            batch = samples[sl]
            bsz = len(batch)
            tokens, best_pol, wdl_soft, mlh_tgt, _ = _compute_batch_targets(batch, args.wdl_cp_blend, device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
                out = model(tokens)
                p_loss = _policy_loss(out["policy_logits"], best_pol, batch, device)
                w_logp = F.log_softmax(out["wdl_logits"].float(), dim=-1)
                w_loss = -(wdl_soft * w_logp).sum(dim=-1).mean()
                m_loss = F.smooth_l1_loss(out["mlh"].float(), mlh_tgt, beta=5.0)
                loss = args.policy_weight * p_loss + args.wdl_weight * w_loss + args.mlh_weight * m_loss

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            ep_loss += float(loss.item()) * bsz
            ep_n += bsz

        val_metrics = evaluate_model(
            model,
            samples,
            val_idx,
            args.batch_size,
            args.wdl_cp_blend,
            args.policy_weight,
            args.wdl_weight,
            args.mlh_weight,
            device,
            use_amp,
            amp_dtype,
        )
        ep_row = {
            "epoch": epoch,
            "train_loss": round(ep_loss / max(1, ep_n), 6),
            "val_loss": val_metrics["loss"],
            "val_policy_top1": val_metrics["policy_top1"],
            "val_wdl_loss": val_metrics["wdl_loss"],
            "val_mlh_loss": val_metrics["mlh_loss"],
            "lr": round(float(scheduler.get_last_lr()[0]), 8),
        }
        history.append(ep_row)
        if not args.json:
            print(
                f"[epoch {epoch}/{args.epochs}] train_loss={ep_row['train_loss']:.4f} "
                f"val_loss={ep_row['val_loss']:.4f} top1={ep_row['val_policy_top1']:.3f} "
                f"wdl={ep_row['val_wdl_loss']:.4f} mlh={ep_row['val_mlh_loss']:.3f}",
                flush=True,
            )
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    val_after = evaluate_model(
        model,
        samples,
        val_idx,
        args.batch_size,
        args.wdl_cp_blend,
        args.policy_weight,
        args.wdl_weight,
        args.mlh_weight,
        device,
        use_amp,
        amp_dtype,
    )

    gate_ok = val_after["loss"] < val_before["loss"]
    if args.baseline_val_loss is not None:
        gate_ok = gate_ok and (val_after["loss"] < float(args.baseline_val_loss))

    if args.checkpoint is not None:
        ckpt_p = Path(args.checkpoint)
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": cfg.to_dict(),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_after": val_after,
            },
            ckpt_p,
        )

    export_info: dict[str, Any] | None = None
    if args.out is not None and (gate_ok or args.force_export):
        out_p = Path(args.out)
        manifest_p = Path(args.manifest) if args.manifest else out_p.with_suffix(out_p.suffix + ".manifest.json")
        export_info = export_to_vtf(
            model,
            out_p,
            manifest_path=manifest_p,
            extra_meta={
                "training": {
                    "device": device.type,
                    "gpu_name": gpu_name,
                    "samples_total": len(samples),
                    "train_samples": len(train_idx),
                    "val_samples": len(val_idx),
                    "search_cp_samples": search_cp_samples,
                    "search_cp_fraction": search_cp_fraction,
                    "wdl_cp_blend": float(args.wdl_cp_blend),
                    "epochs": args.epochs,
                    "val_loss_before": val_before["loss"],
                    "val_loss_after": val_after["loss"],
                    "val_policy_top1": val_after["policy_top1"],
                    "val_wdl_loss": val_after["wdl_loss"],
                    "val_mlh_loss": val_after["mlh_loss"],
                }
            },
        )

    return {
        "ok": True,
        "gate_passed": gate_ok,
        "device": device.type,
        "gpu_name": gpu_name,
        "preset": cfg.preset_name(),
        "parameters": model.count_parameters(),
        "samples_total": len(samples),
        "train_samples": len(train_idx),
        "search_cp_samples": search_cp_samples,
        "search_cp_fraction": search_cp_fraction,
        "wdl_cp_blend": float(args.wdl_cp_blend),
        "resumed_from": resumed_from,
        "resumed_optimizer": resumed_optimizer,
        "val_before": val_before,
        "val_after": val_after,
        "val_loss_before": val_before["loss"],
        "val_loss_after": val_after["loss"],
        "val_policy_top1": val_after["policy_top1"],
        "history": history,
        "vtf": export_info,
        "sha256": export_info["sha256"] if export_info else "",
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train uci-vijo-neo 64-Square Chess Transformer")
    p.add_argument("--data", nargs="+", required=True, help="One or more .vds training shards")
    p.add_argument("--preset", type=str, default="base", choices=sorted(vtf_fmt.PRESETS.keys()))
    p.add_argument("--out", type=Path, required=True, help="Output quantized .vtf file")
    p.add_argument("--manifest", type=Path, default=None, help="Output manifest JSON path")
    p.add_argument("--checkpoint", type=Path, default=None, help="Optional PyTorch .pt checkpoint output")
    p.add_argument("--resume", type=Path, default=None, help="Optional PyTorch .pt checkpoint to resume")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--policy-weight", type=float, default=1.0)
    p.add_argument("--wdl-weight", type=float, default=1.0)
    p.add_argument("--mlh-weight", type=float, default=0.02)
    p.add_argument("--wdl-cp-blend", type=float, default=0.35)
    p.add_argument("--val-split", type=float, default=0.1)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--baseline-val-loss", type=float, default=None)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--force-export", action="store_true")
    p.add_argument("--allow-cpu-smoke", action="store_true", help="Allow tiny <= 4,000-sample CPU smoke runs")
    p.add_argument("--json", action="store_true", help="Print only final JSON summary")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    res = train(args)
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
