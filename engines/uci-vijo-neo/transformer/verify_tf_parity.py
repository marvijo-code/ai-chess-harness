#!/usr/bin/env python3
"""Verify exact Python INT8 <-> C++ native AVX2 Transformer parity across 20 real positions.

Checks:
  - Every legal move policy logit (including queen & N/B/R underpromotions)
  - Raw WDL logits [Loss, Draw, Win]
  - Softmax WDL probabilities
  - Moves-Left Head (MLH) scalar prediction
Asserts max absolute error < threshold (default 1e-3).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import format as vtf_fmt  # noqa: E402

PARITY_FENS: list[str] = [
    # 1. Startpos (White)
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    # 2. Sicilian after 1.e4 (Black to move + EP square)
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    # 3. Kiwipete (White, full castling)
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    # 4. Kiwipete flipped / Black to move
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 1 1",
    # 5. En passant capture legal (White)
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    # 6. En passant capture legal (Black)
    "rnbqkbnr/ppp1pppp/8/8/3pP3/5N2/PPPP1PPP/RNBQKB1R b KQkq e3 0 3",
    # 7. White promotion (push + capture + underpromotion)
    "2r1k3/1P6/8/8/8/8/8/4K3 w - - 0 1",
    # 8. Black promotion (push + capture + underpromotion)
    "4k3/8/8/8/8/8/6p1/5R1K b - - 0 1",
    # 9. Partial castling KQ vs k
    "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQk - 4 8",
    # 10. Partial castling q only, Black to move
    "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R b q - 15 12",
    # 11. White in check
    "rnb1kbnr/pppp1ppp/8/4p3/5PPq/8/PPPPP2P/RNBQKBNR w KQkq - 1 3",
    # 12. Black in check
    "rnbqkbnr/ppppp2p/5p2/6pQ/4P3/8/PPPP1PPP/RNB1KBNR b KQkq - 1 3",
    # 13. Middlegame tactical position (White)
    "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 24",
    # 14. Middlegame tactical position (Black)
    "3r2k1/p2r1p1p/1p2p1p1/q4n2/3P4/PQ5P/1P1RNPP1/3R2K1 b - - 12 28",
    # 15. Pawn endgame with high rule50 halfmove clock (White)
    "8/5pk1/3p1np1/2pP3p/2P1P2P/5PP1/6K1/8 w - - 42 55",
    # 16. Rook endgame (Black, near 50-move rule)
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 78 60",
    # 17. Asymmetric complex promotion & castling
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    # 18. Ruy Lopez closed structure (Black)
    "r1bq1rk1/2p1bppp/p1np1n2/1p2p3/4P3/1BP2N2/PP1P1PPP/RNBQR1K1 b - - 0 9",
    # 19. Queen vs Rook endgame (White)
    "6k1/5ppp/8/8/8/2Q5/5PPP/3r2K1 w - - 2 45",
    # 20. Minimal king + pawn promotion race (Black)
    "8/2P5/1K6/8/8/6k1/5p2/8 b - - 0 50",
]
assert len(PARITY_FENS) == 20


def _build_random_vtf(preset: str, out_path: Path, seed: int = 123) -> Path:
    """Create a deterministic quantized .vtf model (works with or without PyTorch)."""
    cfg = vtf_fmt.VtfConfig.from_preset(preset)
    rng = np.random.default_rng(seed)

    def rql(out_d: int, in_d: int, bias: bool) -> vtf_fmt.QuantLinear:
        scale = 1.0 / np.sqrt(float(in_d))
        w = rng.normal(0.0, scale, size=(out_d, in_d)).astype(np.float32)
        b = rng.normal(0.0, 0.05, size=(out_d,)).astype(np.float32) if bias else None
        return vtf_fmt.quantize_linear(w, b)

    blocks: list[vtf_fmt.QuantBlock] = []
    for _ in range(cfg.n_layers):
        blocks.append(
            vtf_fmt.QuantBlock(
                norm1_w=rng.uniform(0.8, 1.2, size=(cfg.d_model,)).astype(np.float32),
                qkv=rql(3 * cfg.d_model, cfg.d_model, False),
                smol1=rql(cfg.smolgen_dim, cfg.d_model, False),
                smol2=rql(cfg.n_heads * cfg.smolgen_dim, cfg.smolgen_dim, False),
                attn_out=rql(cfg.d_model, cfg.d_model, False),
                norm2_w=rng.uniform(0.8, 1.2, size=(cfg.d_model,)).astype(np.float32),
                ffn_gate=rql(cfg.d_ff, cfg.d_model, False),
                ffn_up=rql(cfg.d_ff, cfg.d_model, False),
                ffn_down=rql(cfg.d_model, cfg.d_ff, False),
            )
        )

    weights = vtf_fmt.VtfModelWeights(
        config=cfg,
        in_proj=rql(cfg.d_model, cfg.in_features, True),
        pos_emb=rng.normal(0.0, 0.05, size=(64, cfg.d_model)).astype(np.float32),
        smol_basis=rql(4096, cfg.smolgen_dim, False),
        blocks=blocks,
        final_norm_w=rng.uniform(0.8, 1.2, size=(cfg.d_model,)).astype(np.float32),
        pol_q=rql(cfg.d_pol, cfg.d_model, True),
        pol_k=rql(cfg.d_pol, cfg.d_model, True),
        pol_promo=rql(3, cfg.d_model, True),
        val_pool=rql(1, cfg.d_model, True),
        val_fc1=rql(cfg.d_val, cfg.d_model, True),
        val_fc2=rql(3, cfg.d_val, True),
        mlh_fc1=rql(cfg.d_mlh, cfg.d_model, True),
        mlh_fc2=rql(1, cfg.d_mlh, True),
    )
    vtf_fmt.save_vtf(weights, out_path)
    return out_path


def run_parity(
    binary: Path,
    model_path: Path | None,
    preset: str = "micro",
    tol: float = 1e-3,
    fens: list[str] | None = None,
) -> dict[str, Any]:
    target_fens = fens or PARITY_FENS
    if not binary.is_file():
        raise FileNotFoundError(f"C++ engine binary missing: {binary}")

    with tempfile.TemporaryDirectory(prefix="vtf-parity-") as tmp_raw:
        tmp_dir = Path(tmp_raw)
        if model_path is None:
            actual_model = _build_random_vtf(preset, tmp_dir / f"parity_{preset}.vtf")
        else:
            actual_model = model_path

        fen_file = tmp_dir / "fens.txt"
        fen_file.write_text("\n".join(target_fens) + "\n", encoding="utf-8")

        proc = subprocess.run(
            [str(binary), "tfcheck", str(actual_model), str(fen_file)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"C++ tfcheck failed rc={proc.returncode}\nstdout={proc.stdout[-600:]}\nstderr={proc.stderr[-600:]}"
            )

        cpp_rows = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
        if len(cpp_rows) != len(target_fens):
            raise RuntimeError(f"Expected {len(target_fens)} tfcheck rows, got {len(cpp_rows)}")

        weights = vtf_fmt.load_vtf(actual_model)

        max_pol_diff = 0.0
        max_wdl_logit_diff = 0.0
        max_wdl_prob_diff = 0.0
        max_mlh_diff = 0.0
        total_moves = 0
        simd_backend = ""
        worst_case = ""

        for idx, (fen, row) in enumerate(zip(target_fens, cpp_rows)):
            if not row.get("ok"):
                raise RuntimeError(f"C++ tfcheck row {idx} failed: {row}")
            simd_backend = str(row.get("simd", ""))
            tokens, stm_black = vtf_fmt.fen_to_tokens(fen)
            py_out = vtf_fmt.forward_vtf_numpy(weights, tokens)

            cpp_wdl_l = np.array(row["wdl_logits"], dtype=np.float64)
            cpp_wdl_p = np.array(row["wdl_probs"], dtype=np.float64)
            py_wdl_l = py_out["wdl_logits"].astype(np.float64)
            py_wdl_p = py_out["wdl_probs"].astype(np.float64)

            d_wl = float(np.max(np.abs(cpp_wdl_l - py_wdl_l)))
            d_wp = float(np.max(np.abs(cpp_wdl_p - py_wdl_p)))
            d_mlh = abs(float(row["mlh"]) - float(py_out["mlh"]))
            max_wdl_logit_diff = max(max_wdl_logit_diff, d_wl)
            max_wdl_prob_diff = max(max_wdl_prob_diff, d_wp)
            max_mlh_diff = max(max_mlh_diff, d_mlh)

            for mv_uci, cpp_logit in row["moves"]:
                py_logit = vtf_fmt.move_logit_from_heads(
                    py_out["from_to_logits"],
                    py_out["promo_bias"],
                    mv_uci,
                    stm_black,
                )
                d_pol = abs(float(cpp_logit) - float(py_logit))
                if d_pol > max_pol_diff:
                    max_pol_diff = d_pol
                    worst_case = f"pos#{idx} move={mv_uci} py={py_logit:.6f} cpp={cpp_logit:.6f}"
                total_moves += 1

        max_overall = max(max_pol_diff, max_wdl_logit_diff, max_wdl_prob_diff, max_mlh_diff)
        passed = bool(max_overall < tol)

        return {
            "ok": passed,
            "passed": passed,
            "tolerance": tol,
            "positions_checked": len(target_fens),
            "moves_checked": total_moves,
            "preset": weights.config.preset_name(),
            "model_bytes": actual_model.stat().st_size,
            "simd": simd_backend,
            "max_policy_diff": round(max_pol_diff, 8),
            "max_wdl_logit_diff": round(max_wdl_logit_diff, 8),
            "max_wdl_prob_diff": round(max_wdl_prob_diff, 8),
            "max_mlh_diff": round(max_mlh_diff, 8),
            "max_abs_diff": round(max_overall, 8),
            "worst_policy_case": worst_case,
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify Python <-> C++ INT8 Transformer parity")
    p.add_argument(
        "--binary",
        type=Path,
        default=THIS_DIR / "bin" / "uci-vijo-neo-tf",
        help="Path to native uci-vijo-neo-tf binary",
    )
    p.add_argument("--model", type=Path, default=None, help="Optional .vtf model path (generates micro if omitted)")
    p.add_argument("--preset", type=str, default="micro", choices=sorted(vtf_fmt.PRESETS.keys()))
    p.add_argument("--tol", type=float, default=1e-3, help="Maximum allowed absolute difference")
    p.add_argument("--json", action="store_true", help="JSON output")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rep = run_parity(binary=args.binary, model_path=args.model, preset=args.preset, tol=args.tol)
    print(json.dumps(rep, indent=2))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
