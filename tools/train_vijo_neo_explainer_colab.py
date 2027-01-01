#!/usr/bin/env python3
"""Google Colab Pro+ L4/A100 GPU launcher for uci-vijo-neo Wave 4b Chess Explainer SLM.

Packages engines/uci-vijo-neo/{src,explainer/slm} plus optional local PGN/FEN/facts
files into a self-contained tar bundle, then dispatches it to Colab Pro+ GPU
(L4 default, A100/T4 supported) via render_colab_pro.py.

On Colab Pro+ GPU:
  1. Verifies real CUDA GPU availability (refuses CPU fallback).
  2. Compiles C++20 extract_facts_cli and vijo_explain_slm natively.
  3. Generates >= 50,000 grounded EXPLAIN_FACTS -> English examples via build_corpus.py.
  4. Trains the compact BPE tokenizer (vocab_size <= 4096) to .vtok.
  5. Trains the ~15.74M param Decoder-Only Transformer with CUDA mixed precision.
  6. Runs blind 200-position factual fidelity evaluation (>= 98% gate) and exports
     per-row INT8 .vslm weights (<= 22 MB).
  7. Verifies C++ runtime loads the exported .vslm and passes fidelity & speed checks.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = REPO_ROOT / "engines" / "uci-vijo-neo"
SLM_DIR = ENGINE_DIR / "explainer" / "slm"
DEFAULT_OUT_DIR = ENGINE_DIR / "nets"
MAX_VSLM_BYTES = 22 * 1024 * 1024
_NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _default_colab_runner() -> Path:
    env_runner = os.environ.get("COLAB_RUNNER", "").strip()
    if env_runner:
        return Path(env_runner)
    candidates = [
        Path.home() / "dev" / "ai-tools" / "agent-skills" / "yt-create-vid" / "scripts" / "render_colab_pro.py",
        Path.home() / "dev" / "ai-tools" / "scripts" / "render_colab_pro.py",
        Path(r"C:\dev\ai-tools\agent-skills\yt-create-vid\scripts\render_colab_pro.py"),
        Path(r"C:\dev\ai-tools\scripts\render_colab_pro.py"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0] if sys.platform != "win32" else candidates[2]


DEFAULT_COLAB_RUNNER = _default_colab_runner()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _colab_render_job_source() -> str:
    """Return the self-contained render_job.py executed inside Colab Pro+ GPU."""
    return r'''#!/usr/bin/env python3
"""Colab Pro+ GPU corpus generation + Wave 4b Explainer SLM training + INT8 export."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/content/work")
OUT = Path("/content/out")
OUT.mkdir(parents=True, exist_ok=True)


def run_step(cmd: list[str], cwd: Path | None = None) -> tuple[int, str]:
    print("[vijo-slm-colab] Running:", " ".join(cmd), flush=True)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    out_txt = proc.stdout or ""
    if out_txt.strip():
        for line in out_txt.strip().splitlines()[-30:]:
            print("  ", line, flush=True)
    return proc.returncode, out_txt


def parse_json_tail(raw: str) -> dict:
    txt = raw.strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start >= 0 and end > start:
        return json.loads(txt[start : end + 1])
    raise ValueError(f"Could not parse JSON output: {txt[-500:]}")


def main() -> int:
    t0 = time.time()
    import torch

    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = str(torch.cuda.get_device_name(0)) if cuda_ok else ""
    cpu_count = os.cpu_count() or 2
    print(
        f"[vijo-slm-colab] torch={torch.__version__} cuda={cuda_ok} gpu={gpu_name!r} cpus={cpu_count}",
        flush=True,
    )
    if not cuda_ok:
        summary = {
            "ok": False,
            "error": "cuda_unavailable_on_colab_runtime",
            "cuda_available": False,
            "gpu_name": "",
        }
        (OUT / "colab_slm_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return 2

    cfg_path = WORK / "job_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}

    slm_dir = WORK / "engines" / "uci-vijo-neo" / "explainer" / "slm"
    cpp_dir = slm_dir / "cpp"
    data_dir = WORK / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    summary: dict = {
        "ok": True,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cuda_available": True,
        "gpu_name": gpu_name,
        "torch_version": str(torch.__version__),
        "cpu_count": cpu_count,
    }

    # 1. Build C++20 extract_facts_cli and vijo_explain_slm natively on Colab VM.
    build_jobs = max(1, min(cpu_count, 8))
    rc, raw = run_step(["make", "-C", str(cpp_dir), f"-j{build_jobs}"])
    if rc != 0:
        summary["ok"] = False
        summary["error"] = f"cpp_build_failed_rc_{rc}"
        summary["cpp_build_tail"] = raw[-800:]
        (OUT / "colab_slm_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return 1

    # 2. Generate >= 50,000 grounded EXPLAIN_FACTS -> English examples.
    corpus_path = data_dir / "explainer_corpus.jsonl"
    corpus_cmd = [
        sys.executable,
        str(slm_dir / "build_corpus.py"),
        "--out",
        str(corpus_path),
        "--count",
        str(int(cfg.get("corpus_count", 50000))),
        "--extract-cli",
        str(cpp_dir / "bin" / "extract_facts_cli"),
        "--selfplay-fraction",
        str(float(cfg.get("selfplay_fraction", 0.65))),
        "--seed",
        str(int(cfg.get("seed", 42))),
    ]
    for flag, key in (("--facts-jsonl", "bundled_facts_jsonl"), ("--pgn", "bundled_pgn"), ("--fens", "bundled_fens")):
        rel = cfg.get(key)
        if rel and (WORK / rel).is_file():
            corpus_cmd.extend([flag, str(WORK / rel)])

    rc, raw = run_step(corpus_cmd, cwd=slm_dir)
    if rc != 0 or not corpus_path.is_file():
        summary["ok"] = False
        summary["error"] = f"corpus_build_failed_rc_{rc}"
        summary["corpus_tail"] = raw[-800:]
        (OUT / "colab_slm_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return 1
    summary["corpus"] = parse_json_tail(raw)

    # 3. Train compact chess-domain BPE tokenizer (vocab_size <= 4096).
    model_name = str(cfg.get("model_name", "vijo-neo-explainer-v1.vslm"))
    vtok_out = OUT / f"{Path(model_name).stem}.vtok"
    tok_cmd = [
        sys.executable,
        str(slm_dir / "tokenizer.py"),
        "--corpus",
        str(corpus_path),
        "--out",
        str(vtok_out),
        "--vocab-size",
        str(int(cfg.get("vocab_size", 4096))),
    ]
    rc, raw = run_step(tok_cmd, cwd=slm_dir)
    if rc != 0 or not vtok_out.is_file():
        summary["ok"] = False
        summary["error"] = f"tokenizer_failed_rc_{rc}"
        summary["tokenizer_tail"] = raw[-800:]
        (OUT / "colab_slm_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return 1
    summary["tokenizer"] = parse_json_tail(raw)

    # 4. Train Decoder-Only Transformer on CUDA GPU + blind 200-position fidelity eval + INT8 export.
    vslm_out = OUT / model_name
    ckpt_out = OUT / f"{Path(model_name).stem}.pt"
    train_cmd = [
        sys.executable,
        str(slm_dir / "train.py"),
        "--corpus",
        str(corpus_path),
        "--vtok",
        str(vtok_out),
        "--out-vslm",
        str(vslm_out),
        "--checkpoint",
        str(ckpt_out),
        "--preset",
        str(cfg.get("preset", "prod")),
        "--epochs",
        str(int(cfg.get("epochs", 8))),
        "--batch-size",
        str(int(cfg.get("batch_size", 128))),
        "--lr",
        str(float(cfg.get("lr", 6e-4))),
        "--weight-decay",
        str(float(cfg.get("weight_decay", 0.05))),
        "--blind-eval-limit",
        str(int(cfg.get("blind_eval_limit", 200))),
        "--device",
        "cuda",
        "--require-cuda",
        "--seed",
        str(int(cfg.get("seed", 42))),
    ]
    resume_rel = cfg.get("bundled_resume_checkpoint")
    if resume_rel and (WORK / resume_rel).is_file():
        train_cmd.extend(["--resume", str(WORK / resume_rel)])

    rc, raw = run_step(train_cmd, cwd=slm_dir)
    if rc != 0 or not vslm_out.is_file():
        summary["ok"] = False
        summary["error"] = f"training_failed_rc_{rc}"
        summary["training_tail"] = raw[-800:]
        (OUT / "colab_slm_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return 1
    summary["training"] = parse_json_tail(raw)

    # 5. Smoke-verify C++ AVX2 runtime loads exported .vslm and emits COMMENT + THINKING_B64.
    sample_facts = (
        '{"version":1,"move_uci":"e1g1","move_san":"O-O","score_cp":48,"mate_in":null,'
        '"pv_san":["O-O","O-O","Re1"],"tactical_tags":[],"positional_tags":["castling","king_safety_improve"],'
        '"key_squares":["e1","g1"],"runner_up":{"move_san":"d3","margin_cp":26},'
        '"plain_template":"O-O castles for king safety (+26 cp over d3)."}'
    )
    rc, raw = run_step(
        [str(cpp_dir / "bin" / "vijo_explain_slm"), "--model", str(vslm_out), "--facts", sample_facts],
        cwd=slm_dir,
    )
    summary["cpp_smoke_ok"] = (rc == 0) and ("info string COMMENT " in raw) and ("info string THINKING_B64 " in raw)
    summary["cpp_smoke_output"] = raw.strip()

    summary["model_name"] = model_name
    summary["elapsed_seconds"] = round(time.time() - t0, 2)
    (OUT / "colab_slm_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[vijo-slm-colab] Summary written:", json.dumps(summary, indent=2), flush=True)
    return 0 if (summary["ok"] and summary["cpp_smoke_ok"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def pack_colab_bundle(
    tar_path: Path,
    engine_dir: Path = ENGINE_DIR,
    facts_jsonl: Path | None = None,
    pgn_path: Path | None = None,
    fens_path: Path | None = None,
    resume_checkpoint: Path | None = None,
    job_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pack uci-vijo-neo src + explainer/slm sources and optional inputs into tar_path."""
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    src_dir = engine_dir / "src"
    slm_dir = engine_dir / "explainer" / "slm"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Engine src directory missing: {src_dir}")
    if not slm_dir.is_dir():
        raise FileNotFoundError(f"SLM directory missing: {slm_dir}")

    cfg = dict(job_config or {})
    included: list[str] = []

    with tempfile.TemporaryDirectory(prefix="vijo-slm-colab-stage-") as stage_raw:
        stage = Path(stage_raw)
        job_py = stage / "render_job.py"
        job_py.write_text(_colab_render_job_source(), encoding="utf-8")

        optional_inputs = [
            ("bundled_facts_jsonl", facts_jsonl),
            ("bundled_pgn", pgn_path),
            ("bundled_fens", fens_path),
            ("bundled_resume_checkpoint", resume_checkpoint),
        ]
        for key, path in optional_inputs:
            if path is not None and path.is_file():
                cfg[key] = f"inputs/{path.name}"

        cfg_json = stage / "job_config.json"
        cfg_json.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

        with tarfile.open(tar_path, "w") as tf:
            tf.add(job_py, arcname="render_job.py")
            included.append("render_job.py")
            tf.add(cfg_json, arcname="job_config.json")
            included.append("job_config.json")

            for p in sorted(src_dir.iterdir()):
                if p.is_file() and p.suffix in (".cpp", ".hpp"):
                    arc = f"engines/uci-vijo-neo/src/{p.name}"
                    tf.add(p, arcname=arc)
                    included.append(arc)

            for fname in (
                "build_corpus.py",
                "validate_fidelity.py",
                "tokenizer.py",
                "model.py",
                "train.py",
                "export_int8.py",
            ):
                p = slm_dir / fname
                if p.is_file():
                    arc = f"engines/uci-vijo-neo/explainer/slm/{fname}"
                    tf.add(p, arcname=arc)
                    included.append(arc)

            cpp_dir = slm_dir / "cpp"
            if cpp_dir.is_dir():
                for p in sorted(cpp_dir.iterdir()):
                    if p.is_file() and (p.name == "Makefile" or p.suffix in (".cpp", ".hpp")):
                        arc = f"engines/uci-vijo-neo/explainer/slm/cpp/{p.name}"
                        tf.add(p, arcname=arc)
                        included.append(arc)

            for _, path in optional_inputs:
                if path is not None and path.is_file():
                    arc = f"inputs/{path.name}"
                    tf.add(path, arcname=arc)
                    included.append(arc)

    return {
        "tar_path": str(tar_path),
        "bytes": tar_path.stat().st_size,
        "files": len(included),
        "included": included,
    }


def evaluate_and_promote(
    summary: dict[str, Any],
    colab_out_dir: Path,
    dest_dir: Path,
    model_name: str,
    min_fidelity: float = 0.98,
    force_promote: bool = False,
) -> dict[str, Any]:
    """Enforce CUDA + size <= 22 MB + blind fidelity >= 98% + C++ smoke gate before promotion."""
    if not summary.get("cuda_available"):
        return {"promoted": False, "reason": "cuda_unavailable_on_colab"}
    if not summary.get("cpp_smoke_ok"):
        return {"promoted": False, "reason": "cpp_smoke_failed"}

    training = summary.get("training") or {}
    if not training.get("ok"):
        return {"promoted": False, "reason": "training_failed", "training": training}

    blind = training.get("blind_eval") or {}
    pass_rate = float(blind.get("pass_rate", 0.0))
    if not force_promote and pass_rate < min_fidelity:
        return {
            "promoted": False,
            "reason": f"blind_fidelity_below_gate:{pass_rate:.4f}<{min_fidelity:.4f}",
            "blind_eval": blind,
        }

    new_vslm = colab_out_dir / model_name
    if not new_vslm.is_file():
        return {"promoted": False, "reason": f"missing_output_vslm:{model_name}"}
    vslm_size = new_vslm.stat().st_size
    if vslm_size > MAX_VSLM_BYTES:
        return {"promoted": False, "reason": f"vslm_too_large:{vslm_size}>{MAX_VSLM_BYTES}"}

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_vslm = dest_dir / model_name
    _atomic_copy(new_vslm, dest_vslm)

    stem = Path(model_name).stem
    for ext in (".vtok", ".pt"):
        src_extra = colab_out_dir / f"{stem}{ext}"
        if src_extra.is_file():
            _atomic_copy(src_extra, dest_dir / f"{stem}{ext}")

    report_path = dest_dir / f"{stem}.colab_report.json"
    _atomic_write_text(report_path, json.dumps(summary, indent=2) + "\n")

    return {
        "promoted": True,
        "vslm_path": str(dest_vslm),
        "report_path": str(report_path),
        "file_bytes": vslm_size,
        "blind_fidelity_pass_rate": pass_rate,
        "gpu_name": summary.get("gpu_name", ""),
    }


def run_colab_explainer_cycle(args: argparse.Namespace) -> dict[str, Any]:
    job_config = {
        "corpus_count": max(50000, int(args.corpus_count)) if not args.allow_small_corpus else int(args.corpus_count),
        "selfplay_fraction": float(args.selfplay_fraction),
        "vocab_size": int(args.vocab_size),
        "preset": str(args.preset),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "blind_eval_limit": int(args.blind_eval_limit),
        "seed": int(args.seed),
        "model_name": str(args.model_name),
    }

    if args.pack_only is not None:
        info = pack_colab_bundle(
            tar_path=args.pack_only,
            engine_dir=args.engine_dir,
            facts_jsonl=args.facts_jsonl,
            pgn_path=args.pgn,
            fens_path=args.fens,
            resume_checkpoint=args.resume_checkpoint,
            job_config=job_config,
        )
        return {"ok": True, "mode": "pack_only", "bundle": info}

    if not args.colab_runner.is_file():
        return {
            "ok": False,
            "error": f"colab_runner_missing: {args.colab_runner}",
            "hint": "Set --colab-runner or COLAB_RUNNER, or pass --pack-only <path.tar> to build the bundle offline.",
        }

    slug = f"vijo-neo-explainer-{time.strftime('%Y%m%d-%H%M%S')}"
    with tempfile.TemporaryDirectory(prefix="vijo-slm-colab-run-") as run_raw:
        run_dir = Path(run_raw)
        tar_path = run_dir / "bundle.tar"
        out_dir = run_dir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        bundle_info = pack_colab_bundle(
            tar_path=tar_path,
            engine_dir=args.engine_dir,
            facts_jsonl=args.facts_jsonl,
            pgn_path=args.pgn,
            fens_path=args.fens,
            resume_checkpoint=args.resume_checkpoint,
            job_config=job_config,
        )

        cmd = [
            sys.executable,
            str(args.colab_runner),
            "--bundle",
            str(tar_path),
            "--slug",
            slug,
            "--out-dir",
            str(out_dir),
            "--gpu-type",
            args.gpu_type,
            "--fallback-gpu",
            args.fallback_gpu,
            "--timeout-min",
            str(max(10, int(args.timeout_min))),
        ]
        print(
            f"[vijo-slm-colab] Dispatching Wave 4b Explainer SLM bundle ({bundle_info['bytes']:,} bytes, "
            f"{bundle_info['files']} files) to Colab Pro+ ({args.gpu_type}, fallback {args.fallback_gpu})...",
            flush=True,
        )
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=max(600, int(args.timeout_min) * 60 + 180),
            creationflags=_NO_WIN,
        )

        summary_path = out_dir / "colab_slm_summary.json"
        if not summary_path.is_file():
            return {
                "ok": False,
                "error": f"colab_summary_missing_rc_{proc.returncode}",
                "stdout_tail": (proc.stdout or "")[-800:],
                "stderr_tail": (proc.stderr or "")[-800:],
                "bundle_bytes": bundle_info["bytes"],
            }

        summary = _read_json(summary_path)
        promo = evaluate_and_promote(
            summary=summary,
            colab_out_dir=out_dir,
            dest_dir=args.out_dir,
            model_name=args.model_name,
            min_fidelity=args.min_fidelity,
            force_promote=args.force_promote,
        )
        return {
            "ok": bool(summary.get("ok")) and bool(promo.get("promoted")),
            "bundle_bytes": bundle_info["bytes"],
            "gpu_name": summary.get("gpu_name", ""),
            "elapsed_seconds": summary.get("elapsed_seconds"),
            "promotion": promo,
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Launch uci-vijo-neo Wave 4b Chess Explainer SLM training on Colab Pro+ L4/A100 GPU"
    )
    p.add_argument("--engine-dir", type=Path, default=ENGINE_DIR, help="Path to engines/uci-vijo-neo")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Destination dir for promoted .vslm + .vtok")
    p.add_argument("--model-name", type=str, default="vijo-neo-explainer-v1.vslm", help="Output .vslm filename")
    p.add_argument("--facts-jsonl", type=Path, default=None, help="Optional pre-extracted EXPLAIN_FACTS JSONL")
    p.add_argument("--pgn", type=Path, default=None, help="Optional PGN corpus to bundle for extract_facts_cli")
    p.add_argument("--fens", type=Path, default=None, help="Optional FEN list to bundle for extract_facts_cli")
    p.add_argument("--resume-checkpoint", type=Path, default=None, help="Optional PyTorch .pt checkpoint to resume")

    # Corpus & tokenizer
    p.add_argument("--corpus-count", type=int, default=60000, help="Grounded training examples (>= 50000 default)")
    p.add_argument("--allow-small-corpus", action="store_true", help="Allow corpus-count < 50000 for testing")
    p.add_argument("--selfplay-fraction", type=float, default=0.65, help="Fraction from C++ extract_facts_cli selfplay")
    p.add_argument("--vocab-size", type=int, default=4096, help="BPE vocabulary size (<= 4096)")

    # Model & training hyperparameters
    p.add_argument("--preset", type=str, default="prod", choices=["prod", "large", "tiny"])
    p.add_argument("--epochs", type=int, default=8, help="Training epochs on GPU (default: 8)")
    p.add_argument("--batch-size", type=int, default=128, help="GPU batch size (default: 128)")
    p.add_argument("--lr", type=float, default=6e-4, help="Peak AdamW learning rate (default: 6e-4)")
    p.add_argument("--weight-decay", type=float, default=0.05, help="AdamW weight decay (default: 0.05)")
    p.add_argument("--blind-eval-limit", type=int, default=200, help="Blind fidelity eval size (default: 200)")
    p.add_argument("--min-fidelity", type=float, default=0.98, help="Minimum blind fidelity pass gate (default: 0.98)")
    p.add_argument("--seed", type=int, default=42, help="RNG seed")
    p.add_argument("--force-promote", action="store_true", help="Promote valid .vslm even below fidelity gate")

    # Colab runner options
    p.add_argument("--colab-runner", type=Path, default=DEFAULT_COLAB_RUNNER, help="Path to render_colab_pro.py")
    p.add_argument("--gpu-type", type=str, default="L4 GPU", help="Primary Colab GPU runtime (default: L4 GPU)")
    p.add_argument("--fallback-gpu", type=str, default="A100 GPU", help="Fallback Colab GPU runtime (default: A100 GPU)")
    p.add_argument("--timeout-min", type=int, default=45, help="Colab execution timeout in minutes (default: 45)")
    p.add_argument("--pack-only", type=Path, default=None, help="Build Colab .tar bundle locally without dispatching")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_colab_explainer_cycle(args)
    print(json.dumps(report, indent=2))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
