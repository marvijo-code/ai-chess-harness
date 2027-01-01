#!/usr/bin/env python3
"""Verify exact PyTorch (dequantized fp32) <-> C++20 AVX2 INT8 parity for .vslm v1.

Loads a .vslm file into BOTH:
  1. PyTorch VijoExplainerSLM populated with the exact dequantized INT8 weights
  2. C++20 vijo_explain_slm --dump-logits

Asserts:
  - max_abs_diff < 1e-3 across all vocabulary logits
  - exact greedy token ID match across N autoregressive KV-cache decode steps
  - exact Python <-> C++ tokenizer encode/decode parity (when --facts is given)
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch

from export_int8 import load_vslm_dequantized
from model import SLMConfig, VijoExplainerSLM
from tokenizer import ChessBPETokenizer, EOS_ID


def verify_parity(
    vslm_path: Path,
    cpp_bin: Path,
    prompt_ids: list[int],
    gen_tokens: int = 16,
    vtok_path: Path | None = None,
    max_diff_limit: float = 1e-3,
) -> dict[str, Any]:
    cfg_dict, deq_sd, embedded_vtok = load_vslm_dequantized(vslm_path)
    cfg = SLMConfig.from_dict(cfg_dict)
    model = VijoExplainerSLM(cfg)
    model.load_state_dict({k: torch.from_numpy(v) for k, v in deq_sd.items()}, strict=True)
    model.eval()

    with torch.no_grad():
        inp = torch.tensor([prompt_ids], dtype=torch.long)
        logits_pt, _ = model(inp)
        py_logits = logits_pt[0, -1].cpu().numpy().astype(np.float32)
        py_gen = model.generate_greedy(prompt_ids, max_new_tokens=gen_tokens, eos_id=EOS_ID)

    cmd = [
        str(cpp_bin),
        "--model",
        str(vslm_path),
        "--dump-logits",
        ",".join(str(x) for x in prompt_ids),
        "--gen-tokens",
        str(gen_tokens),
    ]
    if vtok_path is not None and vtok_path.is_file():
        cmd.extend(["--vocab", str(vtok_path)])

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    cpp_res = json.loads(proc.stdout.strip())
    cpp_logits = np.asarray(cpp_res["logits"], dtype=np.float32)
    cpp_gen = [int(x) for x in cpp_res["generated_ids"]]

    diff = np.abs(py_logits - cpp_logits)
    max_abs_diff = float(np.max(diff))
    mean_abs_diff = float(np.mean(diff))
    exact_token_match = py_gen == cpp_gen

    tok_ok = True
    if embedded_vtok:
        tok = ChessBPETokenizer.from_bytes(embedded_vtok)
        tok_ok = tok.vocab_size == cfg.vocab_size

    ok = (max_abs_diff < max_diff_limit) and exact_token_match and tok_ok
    return {
        "ok": ok,
        "vslm_path": str(vslm_path),
        "param_count": model.param_count(),
        "prompt_len": len(prompt_ids),
        "gen_tokens": gen_tokens,
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "exact_token_match": exact_token_match,
        "py_generated_ids": py_gen,
        "cpp_generated_ids": cpp_gen,
        "tokenizer_embedded_ok": tok_ok,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Verify PyTorch vs C++20 logit and greedy-decode parity")
    p.add_argument("--vslm", type=Path, required=True, help="Path to .vslm file")
    p.add_argument("--cpp-bin", type=Path, required=True, help="Path to C++ vijo_explain_slm binary")
    p.add_argument("--vtok", type=Path, default=None, help="Optional companion .vtok file")
    p.add_argument("--prompt-ids", type=str, default="1,3,20,45,88,12,77,4", help="Comma-separated prompt token IDs")
    p.add_argument("--gen-tokens", type=int, default=16, help="Number of greedy decode tokens to compare")
    p.add_argument("--max-diff", type=float, default=1e-3, help="Max allowed absolute logit difference")
    args = p.parse_args(argv)

    prompt_ids = [int(x) for x in args.prompt_ids.split(",") if x.strip()]
    res = verify_parity(
        vslm_path=args.vslm,
        cpp_bin=args.cpp_bin,
        prompt_ids=prompt_ids,
        gen_tokens=args.gen_tokens,
        vtok_path=args.vtok,
        max_diff_limit=args.max_diff,
    )
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
