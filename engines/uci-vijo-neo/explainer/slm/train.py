#!/usr/bin/env python3
"""PyTorch trainer for the from-scratch Wave 4b uci-vijo-neo Chess Explainer SLM.

Trains a compact Decoder-Only Transformer (RMSNorm, RoPE, SwiGLU, GQA, tied
embeddings) on EXPLAIN_FACTS -> English pairs with prompt-token loss masking,
evaluates blind factual fidelity with validate_fidelity.py, and exports
per-row INT8 .vslm v1 weights.

NOTE: Full production training (~15.74M params, >= 50k examples) runs on Colab Pro+
L4/A100 GPU via tools/train_vijo_neo_explainer_colab.py. On CPU, use --preset tiny
--max-steps 2 for smoke/parity tests only.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from export_int8 import export_torch_model_to_vslm
from model import SLMConfig, VijoExplainerSLM
from tokenizer import ChessBPETokenizer, EOS_ID, PAD_ID
from validate_fidelity import validate_explanation


class ExplainerDataset(Dataset[tuple[list[int], int]]):
    def __init__(self, rows: list[dict[str, Any]], tok: ChessBPETokenizer, max_seq_len: int) -> None:
        self.samples: list[tuple[list[int], int]] = []
        for row in rows:
            prompt = str(row["prompt"])
            explanation = str(row["explanation"])
            ids, prompt_len = tok.encode_pair(prompt, explanation)
            if len(ids) > max_seq_len:
                ids = ids[:max_seq_len]
                if prompt_len >= len(ids) - 1:
                    continue
            self.samples.append((ids, prompt_len))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        return self.samples[idx]


def collate_batch(batch: list[tuple[list[int], int]]) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(ids) for ids, _ in batch)
    inp = torch.full((len(batch), max_len - 1), PAD_ID, dtype=torch.long)
    tgt = torch.full((len(batch), max_len - 1), -100, dtype=torch.long)

    for i, (ids, prompt_len) in enumerate(batch):
        seq_len = len(ids) - 1
        inp[i, :seq_len] = torch.tensor(ids[:-1], dtype=torch.long)
        # Mask prompt tokens; compute loss strictly on explanation tokens + <eos>.
        start_target = max(0, prompt_len - 1)
        tgt[i, start_target:seq_len] = torch.tensor(ids[start_target + 1 :], dtype=torch.long)

    return inp, tgt


@torch.no_grad()
def evaluate_loss(model: VijoExplainerSLM, loader: DataLoader, device: torch.device, amp_dtype: torch.dtype | None) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for inp, tgt in loader:
        inp = inp.to(device, non_blocking=True)
        tgt = tgt.to(device, non_blocking=True)
        if amp_dtype is not None:
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
                logits, _ = model(inp)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), tgt.view(-1), ignore_index=-100, reduction="sum")
        else:
            logits, _ = model(inp)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), tgt.view(-1), ignore_index=-100, reduction="sum")
        valid = int((tgt != -100).sum().item())
        total_loss += float(loss.item())
        total_tokens += valid
    return total_loss / max(1, total_tokens)


@torch.no_grad()
def evaluate_blind_fidelity(
    model: VijoExplainerSLM,
    tok: ChessBPETokenizer,
    val_rows: list[dict[str, Any]],
    limit: int = 200,
) -> dict[str, Any]:
    model.eval()
    subset = val_rows[:limit]
    passed = 0
    samples: list[dict[str, Any]] = []
    for idx, row in enumerate(subset):
        prompt_ids = tok.encode_prompt(str(row["prompt"]))
        gen_ids = model.generate_greedy(prompt_ids, max_new_tokens=45, eos_id=EOS_ID)
        pred = tok.decode(gen_ids, skip_special=True).strip()
        ok, reasons = validate_explanation(row["facts"], pred)
        if ok:
            passed += 1
        if idx < 5:
            samples.append(
                {
                    "prompt": row["prompt"],
                    "pred": pred,
                    "target": row["explanation"],
                    "valid": ok,
                    "reasons": reasons,
                }
            )
    total = len(subset)
    return {
        "total": total,
        "passed": passed,
        "pass_rate": (passed / total) if total > 0 else 0.0,
        "meets_98_gate": total > 0 and (passed / total) >= 0.98,
        "samples": samples,
    }


def train_slm(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    rows: list[dict[str, Any]] = []
    with args.corpus.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if len(rows) < 4:
        raise ValueError(f"Corpus too small: {len(rows)} rows")

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    val_n = max(1, min(len(rows) // 10, max(200, int(len(rows) * args.val_split))))
    if val_n >= len(rows):
        val_n = max(1, len(rows) // 5)
    val_rows = rows[:val_n]
    train_rows = rows[val_n:]

    tok = ChessBPETokenizer.load(args.vtok)
    cfg = SLMConfig.preset(args.preset, vocab_size=tok.vocab_size)
    if args.max_seq_len is not None:
        cfg.max_seq_len = int(args.max_seq_len)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if args.require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA required (--require-cuda) but torch.cuda.is_available() is False")

    amp_dtype: torch.dtype | None = None
    use_scaler = False
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
        else:
            amp_dtype = torch.float16
            use_scaler = True

    train_ds = ExplainerDataset(train_rows, tok, cfg.max_seq_len)
    val_ds = ExplainerDataset(val_rows, tok, cfg.max_seq_len)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        drop_last=False,
    )

    model = VijoExplainerSLM(cfg).to(device)
    param_count = model.param_count()

    if args.resume is not None and args.resume.is_file():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    steps_per_epoch = max(1, len(train_loader))
    total_steps = args.max_steps if args.max_steps > 0 else (args.epochs * steps_per_epoch)
    warmup_steps = min(max(1, total_steps // 15), 200)

    def lr_for_step(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return args.lr * (0.1 + 0.9 * cosine)

    val_loss_before = evaluate_loss(model, val_loader, device, amp_dtype)
    best_val_loss = val_loss_before
    global_step = 0
    last_train_loss = val_loss_before

    for epoch in range(args.epochs):
        model.train()
        for inp, tgt in train_loader:
            if args.max_steps > 0 and global_step >= args.max_steps:
                break
            cur_lr = lr_for_step(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            inp = inp.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if amp_dtype is not None:
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
                    logits, _ = model(inp)
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), tgt.view(-1), ignore_index=-100)
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
            else:
                logits, _ = model(inp)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), tgt.view(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            last_train_loss = float(loss.item())
            global_step += 1

        val_loss_now = evaluate_loss(model, val_loader, device, amp_dtype)
        if val_loss_now <= best_val_loss:
            best_val_loss = val_loss_now
            if args.checkpoint is not None:
                args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "config": cfg.to_dict(),
                        "model_state_dict": model.state_dict(),
                        "val_loss": val_loss_now,
                        "step": global_step,
                    },
                    args.checkpoint,
                )
        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    if args.checkpoint is not None and not args.checkpoint.is_file():
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": cfg.to_dict(),
                "model_state_dict": model.state_dict(),
                "val_loss": best_val_loss,
                "step": global_step,
            },
            args.checkpoint,
        )

    export_info = export_torch_model_to_vslm(model, args.out_vslm, vtok_path=args.vtok)
    blind_eval: dict[str, Any] | None = None
    if args.blind_eval_limit > 0:
        blind_eval = evaluate_blind_fidelity(model, tok, val_rows, limit=args.blind_eval_limit)

    return {
        "ok": True,
        "preset": args.preset,
        "device": str(device),
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else "float32",
        "param_count": param_count,
        "train_examples": len(train_ds),
        "val_examples": len(val_ds),
        "steps": global_step,
        "train_loss_last": round(last_train_loss, 5),
        "val_loss_before": round(val_loss_before, 5),
        "val_loss_after": round(best_val_loss, 5),
        "vslm": export_info,
        "blind_eval": blind_eval,
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train Wave 4b uci-vijo-neo tiny Chess Explainer SLM")
    p.add_argument("--corpus", type=Path, required=True, help="Grounded corpus JSONL from build_corpus.py")
    p.add_argument("--vtok", type=Path, required=True, help="Trained .vtok binary tokenizer")
    p.add_argument("--out-vslm", type=Path, required=True, help="Output INT8 .vslm file path")
    p.add_argument("--checkpoint", type=Path, default=None, help="Optional PyTorch .pt checkpoint path")
    p.add_argument("--resume", type=Path, default=None, help="Optional .pt checkpoint to resume from")
    p.add_argument("--preset", type=str, default="prod", choices=["tiny", "prod", "large"])
    p.add_argument("--max-seq-len", type=int, default=None)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--max-steps", type=int, default=0, help="Hard step cap (e.g. 2 for CPU smoke test)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--val-split", type=float, default=0.05)
    p.add_argument("--blind-eval-limit", type=int, default=200, help="Blind validation positions to decode & check")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--require-cuda", action="store_true", help="Fail immediately if CUDA GPU is absent")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    report = train_slm(args)
    print(json.dumps(report, indent=2))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
