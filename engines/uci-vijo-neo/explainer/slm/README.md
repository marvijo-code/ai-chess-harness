# uci-vijo-neo Wave 4b Tiny Chess Explainer SLM

From-scratch, zero-LLM, CPU-fast (< 50M param) chess move explainer translating
`EXPLAIN_FACTS` v1 JSON payloads into crisp 1-2 sentence plain-ASCII English
explanations with strict factual grounding.

## Components

1. **Grounded Corpus Generator & Fidelity Validator (`build_corpus.py`, `validate_fidelity.py`, `cpp/extract_facts_cli.cpp`)**
   - `extract_facts_cli` links directly against `engines/uci-vijo-neo/src/explain_facts.cpp`
     to extract real `EXPLAIN_FACTS` v1 JSONL from FENs, PGN games, or fast HCE self-play.
   - `build_corpus.py` generates diverse 1-2 sentence explanations (`<= 45` words) covering
     all 11 canonical tactical tags, all 9 canonical positional tags, openings, endgames,
     mate threats, and runner-up comparisons.
   - `validate_fidelity.py` verifies every mentioned square (`a1`-`h8`), SAN move, tactical/positional
     claim, and cp/mate number against `EXPLAIN_FACTS`, falling back to `plain_template` on any mismatch.

2. **Compact Chess-Domain BPE Tokenizer (`tokenizer.py`)**
   - Pure-Python byte-level BPE trainer (`vocab_size <= 4096`) with special tokens
     `<pad>`, `<bos>`, `<eos>`, `<facts>`, `<explain>`.
   - Deterministic binary `.vtok` v1 format readable directly by C++ with zero external dependencies.

3. **Decoder-Only Transformer + Per-Row INT8 Exporter (`model.py`, `train.py`, `export_int8.py`)**
   - Pre-norm Decoder-Only Transformer: RMSNorm, half-split RoPE, SwiGLU, GQA, tied embeddings.
   - Default production preset (`prod`): `d_model=384, n_layers=9, n_heads=6, n_kv_heads=2, d_ff=1024, vocab=4096`
     -> **15,735,936 params (~15.74M)**, INT8 `.vslm` size **~15.9 MB** (`<= 22 MB`).
   - Tiny smoke preset (`tiny`): `d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=192`.
   - Full GPU training (`>= 50,000` grounded examples, CUDA mixed precision, blind 200-position
     fidelity gate) runs on Colab Pro+ L4/A100 via `tools/train_vijo_neo_explainer_colab.py`.

4. **Pure C++20 INT8 AVX2 KV-Cache Runtime (`cpp/`)**
   - Zero Python/PyTorch/external dependencies.
   - 4-row-tiled AVX2+FMA INT8xFP32 matvec + 4-token batched prefill with clean scalar fallback.
   - Post-decode factual-consistency guard falling back to `plain_template` on any unsupported
     square, SAN move, or motif claim.
   - Emits `info string COMMENT <plain ASCII>` and `info string THINKING_B64 <base64>`.

## Quick Build & Verification

```bash
nice -n 19 make -C engines/uci-vijo-neo/explainer/slm/cpp -j2
```
