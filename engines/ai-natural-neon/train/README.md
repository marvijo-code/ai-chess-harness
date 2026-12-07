# Qwen3-4B (Thinking) Coaching SFT Pipeline

Pure human-style chess reasoning fine-tuning for `ai_natural_neon`.
Uses Marvin's live coaching games (`games.jsonl`) and optional move corrections (`coaching_corrections.jsonl`).
Never trains on laptop CPU. Run training on Google Colab Pro+ GPU (`R0/hr` L4/A100).

## 1. Prepare SFT and DPO Datasets

```bash
python engines/ai-natural-neon/train/prepare_sft_dataset.py \
  --games out/ai-natural-neon-orch/human-coaching/games.jsonl \
  --corrections out/ai-natural-neon-orch/human-coaching/coaching_corrections.jsonl \
  --playbook engines/ai-natural-neon/COACHING_PLAYBOOK.md \
  --sft-out out/ai-natural-neon-orch/train/sft_train.jsonl \
  --dpo-out out/ai-natural-neon-orch/train/dpo_train.jsonl
```

Every target move is validated as legal in its FEN using `python-chess`.
Malformed or illegal rows are skipped with a warning.

## 2. Train LoRA on Colab Pro+ L4/A100 (`R0/hr`)

Install dependencies in Colab (`pip install torch transformers peft trl datasets accelerate python-chess`) and run:

```bash
python engines/ai-natural-neon/train/train_qwen3_colab.py \
  --model Qwen/Qwen3-4B \
  --sft-data /content/sft_train.jsonl \
  --dpo --dpo-data /content/dpo_train.jsonl \
  --output-dir /content/drive/MyDrive/ai-natural-neon/qwen3-4b-lora \
  --epochs 3 --lr 2e-4 --lora-r 16 --resume
```

Drop `--dpo --dpo-data ...` if you only have `sft_train.jsonl` so far.

## 3. Serve and Connect to Live Human Coaching

Start the OpenAI-compatible server on the GPU host:

```bash
python engines/ai-natural-neon/train/serve_qwen3_http.py \
  --model Qwen/Qwen3-4B \
  --lora-dir /content/drive/MyDrive/ai-natural-neon/qwen3-4b-lora/final_adapter \
  --host 0.0.0.0 --port 8088
```

Connect `run_human_vs_llm_match.py` via `--backend http`:

```bash
python tools/run_human_vs_llm_match.py \
  --backend http \
  --model Qwen/Qwen3-4B \
  --http-url http://<gpu-host>:8088/v1/chat/completions
```
