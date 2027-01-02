# uci-vijo-neo Intuition-First 64-Square Chess Transformer + Hybrid Tactical Search

Native C++20 INT8 AVX2 chess transformer (pre-repacked 6x16 AVX2 FMA GEMM, contiguous per-head attention, vectorized SiLU/softmax) with Smolgen dynamic 64x64 attention bias, SwiGLU FFN, bilinear from-to + underpromotion policy head, WDL value head, Moves-Left head (MLH), Hybrid Transformer-Guided Tactical Search (`SearchMode=hybrid` default when `.vtf` weights are loaded, `SearchMode=puct` preserved), `3+0` clock discipline, and `EXPLAIN_FACTS`/`COMMENT` output.

## Build (CPU-polite)

```bash
nice -n 19 make -C engines/uci-vijo-neo/transformer -j2
```

Binary output: `engines/uci-vijo-neo/transformer/bin/uci-vijo-neo-tf` (`< 400 KB`, zero Python/ONNX runtime dependencies).

## Presets (stored in `.vtf` header `VIJOTF01`)

| Preset | d_model | Layers | Heads | d_ff | smolgen_dim | Params | INT8 `.vtf` size |
|---|---:|---:|---:|---:|---:|---:|---:|
| `micro` | 128 | 4 | 4 | 384 | 32 | ~1.05M | ~1.1 MB |
| `base` | 256 | 6 | 8 | 768 | 32 | ~5.4M | ~5.5 MB |
| `strong` | 384 | 8 | 8 | 1024 | 48 | ~14.8M | ~15.0 MB |

## Training on Colab Pro+ L4/A100 GPU

```bash
python3 tools/train_vijo_neo_transformer_colab.py \
  --preset base \
  --pgns path/to/lichess_elite.pgn.zst \
  --gpu-type "L4 GPU"
```

Use `--pack-only /tmp/bundle.tar` to inspect the self-contained bundle offline.

## Local Smoke Verification

```bash
python3 engines/uci-vijo-neo/transformer/dataset.py --smoke-generate 512 --out /tmp/smoke.vds
python3 engines/uci-vijo-neo/transformer/train_transformer.py --data /tmp/smoke.vds --preset micro --epochs 2 --batch-size 64 --out /tmp/smoke.vtf --allow-cpu-smoke
python3 engines/uci-vijo-neo/transformer/verify_tf_parity.py --model /tmp/smoke.vtf
```
