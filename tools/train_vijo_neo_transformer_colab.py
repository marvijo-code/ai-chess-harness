#!/usr/bin/env python3
"""Google Colab Pro+ L4/A100 GPU launcher for uci-vijo-neo 64-Square Chess Transformer.

Packages engines/uci-vijo-neo/{src,transformer} plus optional local .vds shards,
master .pgn/.pgn.zst archives, and optional prior .pt checkpoint into a self-contained
tar bundle, then dispatches to Colab Pro+ GPU via render_colab_pro.py.

On Colab Pro+:
  1. Verifies real CUDA GPU availability (refuses CPU fallback).
  2. Compiles native C++20 INT8 AVX2 bin/uci-vijo-neo-tf.
  3. Builds .vds shards from bundled PGNs if provided (or uses bundled .vds shards).
  4. Trains the 64-Square Smolgen/SwiGLU Chess Transformer with bf16/fp16 mixed precision.
  5. Exports quantized per-row INT8 .vtf + runs verify_tf_parity.py (< 1e-3 across 20 FENs).

On the host:
  Enforces CUDA + parity (< 1e-3) + improved val loss before atomically updating --out-dir.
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
DEFAULT_OUT_DIR = ENGINE_DIR / "nets"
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
    """Return the self-contained render_job.py executed on Colab Pro+ GPU."""
    return r'''#!/usr/bin/env python3
"""Colab Pro+ L4/A100 GPU training + INT8 export + C++ parity check for uci-vijo-neo Transformer."""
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
    print("[vijo-tf-colab] Running:", " ".join(cmd), flush=True)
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
        f"[vijo-tf-colab] torch={torch.__version__} cuda={cuda_ok} gpu={gpu_name!r} cpus={cpu_count}",
        flush=True,
    )
    if not cuda_ok:
        summary = {
            "ok": False,
            "error": "cuda_unavailable_on_colab_runtime",
            "cuda_available": False,
            "gpu_name": "",
        }
        (OUT / "colab_tf_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return 2

    cfg_path = WORK / "job_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}

    tf_dir = WORK / "engines" / "uci-vijo-neo" / "transformer"
    shards_dir = WORK / "shards"
    pgn_dir = WORK / "pgns"
    shards_dir.mkdir(parents=True, exist_ok=True)

    summary: dict = {
        "ok": True,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cuda_available": True,
        "gpu_name": gpu_name,
        "torch_version": str(torch.__version__),
        "cpu_count": cpu_count,
        "dataset": None,
        "training": None,
        "parity": None,
    }

    # Build native C++20 INT8 binary for parity check
    build_jobs = max(1, min(cpu_count, 8))
    rc, raw = run_step(["make", "-C", str(tf_dir), f"-j{build_jobs}"])
    if rc != 0:
        summary["ok"] = False
        summary["error"] = f"cpp_build_failed_rc_{rc}"
        summary["build_tail"] = raw[-800:]
        (OUT / "colab_tf_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return 1

    # Convert bundled PGNs to .vds shard if present
    pgn_files = sorted(
        p for p in pgn_dir.glob("*") if p.is_file() and (p.suffix in (".pgn", ".zst"))
    ) if pgn_dir.is_dir() else []
    if pgn_files:
        # Ensure python-chess is installed on Colab if parsing PGNs
        try:
            import chess  # noqa: F401
        except ImportError:
            run_step([sys.executable, "-m", "pip", "install", "-q", "python-chess", "zstandard"])
        built_shard = shards_dir / "pgn_master.vds"
        ds_cmd = [
            sys.executable,
            str(tf_dir / "dataset.py"),
            "--pgn",
            *[str(p) for p in pgn_files],
            "--out",
            str(built_shard),
            "--max-samples",
            str(int(cfg.get("max_samples", 500_000))),
            "--min-elo",
            str(int(cfg.get("min_elo", 2200))),
            "--min-mover-elo",
            str(int(cfg.get("min_mover_elo", 0))),
            "--max-blunder-cp",
            str(int(cfg.get("max_blunder_cp", 150))),
            "--min-ply",
            str(int(cfg.get("min_ply", 8))),
            "--sample-every",
            str(int(cfg.get("sample_every", 1))),
            "--seed",
            str(int(cfg.get("seed", 42))),
        ]
        if not bool(cfg.get("parse_pgn_evals", True)):
            ds_cmd.append("--no-parse-pgn-evals")
        rc, raw = run_step(ds_cmd, cwd=tf_dir)
        if rc != 0 or not built_shard.is_file():
            summary["ok"] = False
            summary["error"] = f"dataset_build_failed_rc_{rc}"
            summary["dataset"] = {"ok": False, "output_tail": raw[-800:]}
            (OUT / "colab_tf_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            return 1
        summary["dataset"] = parse_json_tail(raw)

    shard_files = sorted(str(p) for p in shards_dir.glob("*.vds") if p.is_file() and p.stat().st_size > 16)
    if not shard_files:
        summary["ok"] = False
        summary["error"] = "no_vds_shards_available"
        (OUT / "colab_tf_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return 1

    model_name = str(cfg.get("model_name", "vijo-neo-tf.vtf"))
    vtf_out = OUT / model_name
    manifest_out = OUT / f"{model_name}.manifest.json"
    ckpt_out = OUT / f"{Path(model_name).stem}.pt"

    train_cmd = [
        sys.executable,
        str(tf_dir / "train_transformer.py"),
        "--data",
        *shard_files,
        "--preset",
        str(cfg.get("preset", "base")),
        "--out",
        str(vtf_out),
        "--manifest",
        str(manifest_out),
        "--checkpoint",
        str(ckpt_out),
        "--epochs",
        str(int(cfg.get("epochs", 15))),
        "--batch-size",
        str(int(cfg.get("batch_size", 512))),
        "--lr",
        str(float(cfg.get("lr", 6e-4))),
        "--weight-decay",
        str(float(cfg.get("weight_decay", 1e-2))),
        "--policy-weight",
        str(float(cfg.get("policy_weight", 1.0))),
        "--wdl-weight",
        str(float(cfg.get("wdl_weight", 1.0))),
        "--mlh-weight",
        str(float(cfg.get("mlh_weight", 0.02))),
        "--wdl-cp-blend",
        str(float(cfg.get("wdl_cp_blend", 0.35))),
        "--val-split",
        str(float(cfg.get("val_split", 0.05))),
        "--seed",
        str(int(cfg.get("seed", 42))),
        "--json",
    ]
    if cfg.get("baseline_val_loss") is not None:
        train_cmd.extend(["--baseline-val-loss", str(float(cfg["baseline_val_loss"]))])
    resume_rel = cfg.get("bundled_resume_checkpoint")
    if resume_rel and (WORK / resume_rel).is_file():
        train_cmd.extend(["--resume", str(WORK / resume_rel)])

    rc, raw = run_step(train_cmd, cwd=tf_dir)
    if rc != 0 or not vtf_out.is_file():
        summary["ok"] = False
        summary["error"] = f"training_failed_rc_{rc}"
        summary["training"] = {"ok": False, "output_tail": raw[-800:]}
        (OUT / "colab_tf_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return 1

    summary["training"] = parse_json_tail(raw)

    parity_cmd = [
        sys.executable,
        str(tf_dir / "verify_tf_parity.py"),
        "--binary",
        str(tf_dir / "bin" / "uci-vijo-neo-tf"),
        "--model",
        str(vtf_out),
        "--tol",
        "1e-3",
        "--json",
    ]
    rc, raw = run_step(parity_cmd, cwd=tf_dir)
    if rc != 0:
        summary["ok"] = False
        summary["error"] = f"parity_failed_rc_{rc}"
        summary["parity"] = {"ok": False, "output_tail": raw[-800:]}
    else:
        parity_res = parse_json_tail(raw)
        summary["parity"] = parity_res
        if not parity_res.get("passed"):
            summary["ok"] = False
            summary["error"] = "parity_threshold_exceeded"

    summary["model_name"] = model_name
    summary["elapsed_seconds"] = round(time.time() - t0, 2)
    (OUT / "colab_tf_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[vijo-tf-colab] Summary:", json.dumps(summary, indent=2), flush=True)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def pack_colab_bundle(
    tar_path: Path,
    engine_dir: Path = ENGINE_DIR,
    shards: list[Path] | None = None,
    pgns: list[Path] | None = None,
    resume_checkpoint: Path | None = None,
    job_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pack uci-vijo-neo C++ + Transformer code and optional shards/PGNs into tar_path."""
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    src_dir = engine_dir / "src"
    tf_dir = engine_dir / "transformer"
    tf_src_dir = tf_dir / "src"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Engine src directory missing: {src_dir}")
    if not tf_dir.is_dir() or not tf_src_dir.is_dir():
        raise FileNotFoundError(f"Transformer directory missing: {tf_dir}")

    cfg = dict(job_config or {})
    included: list[str] = []

    with tempfile.TemporaryDirectory(prefix="vijo-tf-colab-stage-") as stage_raw:
        stage = Path(stage_raw)
        job_py = stage / "render_job.py"
        job_py.write_text(_colab_render_job_source(), encoding="utf-8")

        if resume_checkpoint is not None and resume_checkpoint.is_file():
            cfg["bundled_resume_checkpoint"] = f"inputs/{resume_checkpoint.name}"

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

            for fname in ("Makefile", "format.py", "model.py", "dataset.py", "train_transformer.py", "verify_tf_parity.py"):
                p = tf_dir / fname
                if p.is_file():
                    arc = f"engines/uci-vijo-neo/transformer/{fname}"
                    tf.add(p, arcname=arc)
                    included.append(arc)

            for p in sorted(tf_src_dir.iterdir()):
                if p.is_file() and p.suffix in (".cpp", ".hpp"):
                    arc = f"engines/uci-vijo-neo/transformer/src/{p.name}"
                    tf.add(p, arcname=arc)
                    included.append(arc)

            for idx, shard in enumerate(shards or []):
                if shard.is_file() and shard.stat().st_size > 16:
                    arc = f"shards/local_{idx:03d}_{shard.name}"
                    tf.add(shard, arcname=arc)
                    included.append(arc)

            for idx, pgn in enumerate(pgns or []):
                if pgn.is_file() and pgn.stat().st_size > 0:
                    arc = f"pgns/master_{idx:03d}_{pgn.name}"
                    tf.add(pgn, arcname=arc)
                    included.append(arc)

            if resume_checkpoint is not None and resume_checkpoint.is_file():
                arc = f"inputs/{resume_checkpoint.name}"
                tf.add(resume_checkpoint, arcname=arc)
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
    force_promote: bool = False,
) -> dict[str, Any]:
    """Enforce CUDA + parity (< 1e-3) + val loss improvement gate before promoting .vtf."""
    if not summary.get("cuda_available"):
        return {"promoted": False, "reason": "cuda_unavailable_on_colab"}

    training = summary.get("training") or {}
    parity = summary.get("parity") or {}

    if not training.get("ok"):
        return {"promoted": False, "reason": "training_failed", "training": training}
    if not parity.get("passed"):
        return {"promoted": False, "reason": "parity_check_failed", "parity": parity}

    new_vtf = colab_out_dir / model_name
    new_manifest = colab_out_dir / f"{model_name}.manifest.json"
    if not new_vtf.is_file():
        return {"promoted": False, "reason": f"missing_output_vtf:{model_name}"}

    val_before = float(training.get("val_loss_before", 999.0))
    val_after = float(training.get("val_loss_after", 999.0))
    if not force_promote and not (val_after < val_before):
        return {
            "promoted": False,
            "reason": "val_loss_not_improved_vs_init",
            "val_loss_before": val_before,
            "val_loss_after": val_after,
        }

    existing_manifest_path = dest_dir / f"{model_name}.manifest.json"
    prev_val: float | None = None
    if existing_manifest_path.is_file():
        prev_m = _read_json(existing_manifest_path)
        prev_t = prev_m.get("training") if isinstance(prev_m.get("training"), dict) else {}
        if prev_t.get("val_loss_after") is not None:
            prev_val = float(prev_t["val_loss_after"])

    if not force_promote and prev_val is not None and not (val_after < prev_val):
        return {
            "promoted": False,
            "reason": "val_loss_not_improved_vs_previous_model",
            "previous_val_loss": prev_val,
            "new_val_loss": val_after,
        }

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_vtf = dest_dir / model_name
    _atomic_copy(new_vtf, dest_vtf)
    if new_manifest.is_file():
        _atomic_copy(new_manifest, dest_dir / f"{model_name}.manifest.json")

    ckpt_name = f"{Path(model_name).stem}.pt"
    new_ckpt = colab_out_dir / ckpt_name
    if new_ckpt.is_file():
        _atomic_copy(new_ckpt, dest_dir / ckpt_name)

    report_path = dest_dir / f"{Path(model_name).stem}.colab_report.json"
    _atomic_write_text(report_path, json.dumps(summary, indent=2) + "\n")

    return {
        "promoted": True,
        "model_path": str(dest_vtf),
        "manifest_path": str(dest_dir / f"{model_name}.manifest.json"),
        "report_path": str(report_path),
        "file_bytes": dest_vtf.stat().st_size,
        "sha256": training.get("sha256", ""),
        "gpu_name": summary.get("gpu_name", ""),
        "val_loss_before": val_before,
        "val_loss_after": val_after,
        "val_policy_top1": training.get("val_policy_top1"),
        "parity_max_abs_diff": parity.get("max_abs_diff"),
    }


def run_colab_transformer_cycle(args: argparse.Namespace) -> dict[str, Any]:
    shard_paths = [Path(s) for s in (args.shards or [])]
    pgn_paths = [Path(p) for p in (args.pgns or [])]
    if args.pack_only is None and not shard_paths and not pgn_paths:
        return {
            "ok": False,
            "error": "Provide at least one --shards (.vds) or --pgns (.pgn/.pgn.zst) input (or use --pack-only)",
        }

    job_config = {
        "preset": str(args.preset),
        "model_name": str(args.model_name),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "policy_weight": float(args.policy_weight),
        "wdl_weight": float(args.wdl_weight),
        "mlh_weight": float(args.mlh_weight),
        "wdl_cp_blend": float(args.wdl_cp_blend),
        "val_split": float(args.val_split),
        "max_samples": int(args.max_samples),
        "min_elo": int(args.min_elo),
        "min_mover_elo": int(args.min_mover_elo),
        "max_blunder_cp": int(args.max_blunder_cp),
        "parse_pgn_evals": not bool(args.no_parse_pgn_evals),
        "min_ply": int(args.min_ply),
        "sample_every": int(args.sample_every),
        "seed": int(args.seed),
        "baseline_val_loss": args.baseline_val_loss,
    }

    if args.pack_only is not None:
        info = pack_colab_bundle(
            tar_path=args.pack_only,
            engine_dir=args.engine_dir,
            shards=shard_paths,
            pgns=pgn_paths,
            resume_checkpoint=args.resume_checkpoint,
            job_config=job_config,
        )
        return {"ok": True, "mode": "pack_only", "bundle": info}

    if not args.colab_runner.is_file():
        return {
            "ok": False,
            "error": f"colab_runner_missing: {args.colab_runner}",
            "hint": "Set --colab-runner or COLAB_RUNNER, or pass --pack-only <path.tar>.",
        }

    slug = f"vijo-neo-tf-{args.preset}-{time.strftime('%Y%m%d-%H%M%S')}"
    with tempfile.TemporaryDirectory(prefix="vijo-tf-colab-run-") as run_raw:
        run_dir = Path(run_raw)
        tar_path = run_dir / "bundle.tar"
        out_dir = run_dir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        bundle_info = pack_colab_bundle(
            tar_path=tar_path,
            engine_dir=args.engine_dir,
            shards=shard_paths,
            pgns=pgn_paths,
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
            str(max(5, int(args.timeout_min))),
        ]
        print(
            f"[vijo-tf-colab] Dispatching Transformer ({args.preset}) bundle "
            f"({bundle_info['bytes']:,} bytes, {bundle_info['files']} files) to Colab Pro+ "
            f"({args.gpu_type}, fallback {args.fallback_gpu})...",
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

        summary_path = out_dir / "colab_tf_summary.json"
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
            force_promote=args.force_promote,
        )
        return {
            "ok": bool(summary.get("ok")),
            "bundle_bytes": bundle_info["bytes"],
            "gpu_name": summary.get("gpu_name", ""),
            "elapsed_seconds": summary.get("elapsed_seconds"),
            "promotion": promo,
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Launch uci-vijo-neo 64-Square Chess Transformer CUDA training on Colab Pro+ L4/A100 GPU"
    )
    p.add_argument("--engine-dir", type=Path, default=ENGINE_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--preset", type=str, default="base", choices=["micro", "base", "strong"])
    p.add_argument("--model-name", type=str, default="vijo-neo-tf.vtf")
    p.add_argument("--shards", nargs="*", default=[], help="Pre-built .vds training shards to bundle")
    p.add_argument("--pgns", nargs="*", default=[], help="Master .pgn or .pgn.zst files to convert on Colab")
    p.add_argument("--resume-checkpoint", type=Path, default=None)

    p.add_argument("--max-samples", type=int, default=500_000)
    p.add_argument("--min-elo", type=int, default=2200)
    p.add_argument("--min-mover-elo", type=int, default=0)
    p.add_argument("--max-blunder-cp", type=int, default=150)
    p.add_argument("--no-parse-pgn-evals", action="store_true")
    p.add_argument("--min-ply", type=int, default=8)
    p.add_argument("--sample-every", type=int, default=1)

    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--policy-weight", type=float, default=1.0)
    p.add_argument("--wdl-weight", type=float, default=1.0)
    p.add_argument("--mlh-weight", type=float, default=0.02)
    p.add_argument("--wdl-cp-blend", type=float, default=0.35)
    p.add_argument("--val-split", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--baseline-val-loss", type=float, default=None)
    p.add_argument("--force-promote", action="store_true")

    p.add_argument("--colab-runner", type=Path, default=DEFAULT_COLAB_RUNNER)
    p.add_argument("--gpu-type", type=str, default="L4 GPU")
    p.add_argument("--fallback-gpu", type=str, default="T4 GPU")
    p.add_argument("--timeout-min", type=int, default=60)
    p.add_argument("--pack-only", type=Path, default=None, help="Build Colab .tar bundle locally without dispatching")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_colab_transformer_cycle(args)
    print(json.dumps(report, indent=2))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
