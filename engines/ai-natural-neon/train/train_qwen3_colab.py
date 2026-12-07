"""Resume-safe LoRA SFT and optional DPO trainer for Qwen/Qwen3-4B on Colab Pro+ GPU.

Refuses to train on CPU unless --allow-cpu-dryrun is explicitly passed so
heavy model fine-tuning never runs on a local laptop CPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _find_latest_checkpoint(output_dir: Path) -> str | None:
    if not output_dir.is_dir():
        return None
    checkpoints = []
    for child in output_dir.iterdir():
        if child.is_dir() and child.name.startswith("checkpoint-"):
            try:
                step = int(child.name.split("-", 1)[1])
            except ValueError:
                continue
            checkpoints.append((step, child))
    if not checkpoints:
        return None
    checkpoints.sort(key=lambda item: item[0])
    return str(checkpoints[-1][1])


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    if not rows:
        raise ValueError(f"Dataset file is empty: {path}")
    return rows


def run_sft(args: argparse.Namespace, torch_mod) -> Path:
    from datasets import Dataset
    from peft import LoraConfig, TaskType
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    rows = _load_jsonl(args.sft_data)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def format_row(row: dict) -> dict[str, str]:
        text = tokenizer.apply_chat_template(
            row["messages"],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=True,
        )
        return {"text": text}

    dataset = Dataset.from_list([format_row(r) for r in rows])

    use_bf16 = torch_mod.cuda.is_available() and torch_mod.cuda.is_bf16_supported()
    dtype = torch_mod.bfloat16 if use_bf16 else (torch_mod.float16 if torch_mod.cuda.is_available() else torch_mod.float32)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="auto" if torch_mod.cuda.is_available() else None,
        trust_remote_code=True,
    )
    model.config.use_cache = False

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    sft_dir = args.output_dir / "sft"
    sft_dir.mkdir(parents=True, exist_ok=True)
    resume_ckpt = _find_latest_checkpoint(sft_dir) if args.resume else None

    sft_config = SFTConfig(
        output_dir=str(sft_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        logging_steps=5,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        bf16=use_bf16,
        fp16=torch_mod.cuda.is_available() and not use_bf16,
        gradient_checkpointing=torch_mod.cuda.is_available(),
        max_length=args.max_seq_len,
        dataset_text_field="text",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )
    trainer.train(resume_from_checkpoint=resume_ckpt)

    adapter_dir = args.output_dir / "sft_adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"[sft] Saved LoRA adapter to {adapter_dir}")
    return adapter_dir


def run_dpo(args: argparse.Namespace, torch_mod, base_adapter_dir: Path | None) -> Path:
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, TaskType
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    rows = _load_jsonl(args.dpo_data)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def format_pair(row: dict) -> dict[str, str]:
        prompt_text = tokenizer.apply_chat_template(
            row["prompt"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        chosen_msg = row["chosen"][0]["content"]
        rejected_msg = row["rejected"][0]["content"]
        return {
            "prompt": prompt_text,
            "chosen": chosen_msg,
            "rejected": rejected_msg,
        }

    dataset = Dataset.from_list([format_pair(r) for r in rows])

    use_bf16 = torch_mod.cuda.is_available() and torch_mod.cuda.is_bf16_supported()
    dtype = torch_mod.bfloat16 if use_bf16 else (torch_mod.float16 if torch_mod.cuda.is_available() else torch_mod.float32)

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="auto" if torch_mod.cuda.is_available() else None,
        trust_remote_code=True,
    )
    base_model.config.use_cache = False

    if base_adapter_dir is not None and base_adapter_dir.is_dir():
        model = PeftModel.from_pretrained(base_model, str(base_adapter_dir), is_trainable=True)
        peft_cfg = None
    else:
        model = base_model
        peft_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )

    dpo_dir = args.output_dir / "dpo"
    dpo_dir.mkdir(parents=True, exist_ok=True)
    resume_ckpt = _find_latest_checkpoint(dpo_dir) if args.resume else None

    dpo_config = DPOConfig(
        output_dir=str(dpo_dir),
        per_device_train_batch_size=max(1, args.batch_size // 2),
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.dpo_lr,
        num_train_epochs=args.dpo_epochs,
        max_steps=args.max_steps,
        logging_steps=5,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        bf16=use_bf16,
        fp16=torch_mod.cuda.is_available() and not use_bf16,
        beta=0.1,
        max_length=args.max_seq_len,
        report_to="none",
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_cfg,
    )
    trainer.train(resume_from_checkpoint=resume_ckpt)

    final_dir = args.output_dir / "final_adapter"
    trainer.model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"[dpo] Saved preference-tuned LoRA adapter to {final_dir}")
    return final_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fine-tune Qwen/Qwen3-4B (Thinking) with LoRA SFT and optional DPO on Colab Pro+ GPU."
    )
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--sft-data", type=Path, default=None)
    parser.add_argument("--dpo-data", type=Path, default=None)
    parser.add_argument("--dpo", action="store_true", help="Run DPO stage using --dpo-data.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/content/drive/MyDrive/ai-natural-neon/qwen3-4b-lora"),
    )
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--dpo-epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--dpo-lr", type=float, default=5e-5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint in output-dir.")
    parser.add_argument(
        "--allow-cpu-dryrun",
        action="store_true",
        help="Explicitly allow CPU execution for dry-run checks (never use for real training).",
    )
    args = parser.parse_args(argv)

    import torch

    if not torch.cuda.is_available() and not args.allow_cpu_dryrun:
        print(
            "ERROR: No CUDA GPU detected. CPU training is disabled by policy. "
            "Run on Google Colab Pro+ GPU (L4/A100) or pass --allow-cpu-dryrun for a dry-run.",
            file=sys.stderr,
        )
        return 2

    if args.sft_data is None and not args.dpo:
        parser.error("--sft-data is required unless running --dpo standalone with --dpo-data.")

    adapter_dir: Path | None = None
    if args.sft_data is not None:
        adapter_dir = run_sft(args, torch)

    if args.dpo:
        if args.dpo_data is None:
            parser.error("--dpo requires --dpo-data.")
        run_dpo(args, torch, adapter_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
