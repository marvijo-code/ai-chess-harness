#!/usr/bin/env python3
"""Google Colab Pro+ GPU LoRA SFT and optional DPO launcher for ai_natural_neon.

Prepares Qwen3-4B (Thinking) SFT/DPO datasets locally via
engines/ai-natural-neon/train/prepare_sft_dataset.py, packs a tar bundle with
train_qwen3_colab.py and a self-contained render_job.py, dispatches to Colab Pro+
GPU (L4 GPU with T4 GPU fallback) via render_colab_pro.py, and extracts the
trained LoRA adapter atomically to --output-dir.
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
ENGINE_DIR = REPO_ROOT / "engines" / "ai-natural-neon"
TRAIN_DIR = ENGINE_DIR / "train"
PREPARE_SCRIPT = TRAIN_DIR / "prepare_sft_dataset.py"
COLAB_TRAINER_SCRIPT = TRAIN_DIR / "train_qwen3_colab.py"

DEFAULT_GAMES_PATH = REPO_ROOT / "out" / "ai-natural-neon-orch" / "human-coaching" / "games.jsonl"
DEFAULT_CORRECTIONS_PATH = REPO_ROOT / "out" / "ai-natural-neon-orch" / "human-coaching" / "coaching_corrections.jsonl"
DEFAULT_PLAYBOOK_PATH = ENGINE_DIR / "COACHING_PLAYBOOK.md"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "out" / "ai-natural-neon-orch" / "train" / "qwen3-4b-lora"
DEFAULT_COLAB_RUNNER = Path(r"C:\dev\ai-tools\agent-skills\yt-create-vid\scripts\render_colab_pro.py")
ALT_COLAB_RUNNER = Path(r"C:\dev\ai-tools\scripts\render_colab_pro.py")

_NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _resolve_colab_runner(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    env_runner = os.environ.get("COLAB_RUNNER", "").strip()
    if env_runner:
        return Path(env_runner)
    candidates = [
        Path.home() / "dev" / "ai-tools" / "agent-skills" / "yt-create-vid" / "scripts" / "render_colab_pro.py",
        Path.home() / "dev" / "ai-tools" / "scripts" / "render_colab_pro.py",
        DEFAULT_COLAB_RUNNER,
        ALT_COLAB_RUNNER,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0] if sys.platform != "win32" else DEFAULT_COLAB_RUNNER


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    path.write_text(text, encoding="utf-8", newline="\n")
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        pass


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    shutil.copy2(src, tmp)
    for _ in range(20):
        try:
            os.replace(tmp, dst)
            return
        except PermissionError:
            time.sleep(0.05)
    shutil.copy2(src, dst)
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        pass


def _count_jsonl_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    count = 0
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.strip():
                count += 1
    return count


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def prepare_local_datasets(
    *,
    games_path: Path,
    corrections_path: Path,
    playbook_path: Path,
    sft_out: Path,
    dpo_out: Path,
) -> dict[str, Any]:
    """Run prepare_sft_dataset.py locally and return parsed dataset statistics."""
    if not PREPARE_SCRIPT.is_file():
        raise FileNotFoundError(f"Dataset preparation script not found: {PREPARE_SCRIPT}")

    cmd = [
        sys.executable,
        str(PREPARE_SCRIPT),
        "--games",
        str(games_path),
        "--playbook",
        str(playbook_path),
        "--sft-out",
        str(sft_out),
        "--dpo-out",
        str(dpo_out),
    ]
    if corrections_path.is_file():
        cmd.extend(["--corrections", str(corrections_path)])

    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        creationflags=_NO_WIN,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"prepare_sft_dataset.py failed (rc={proc.returncode}): "
            f"{(proc.stderr or proc.stdout or '').strip()[-600:]}"
        )

    raw = (proc.stdout or "").strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        return json.loads(raw[start : end + 1])

    return {
        "sft_out": str(sft_out),
        "dpo_out": str(dpo_out),
        "sft_rows": _count_jsonl_lines(sft_out),
        "dpo_pairs": _count_jsonl_lines(dpo_out),
    }


def _colab_render_job_source() -> str:
    """Return the self-contained render_job.py executed inside Colab Pro+ GPU."""
    return r'''#!/usr/bin/env python3
"""Colab Pro+ GPU LoRA SFT/DPO job for ai_natural_neon (Qwen3-4B)."""
from __future__ import annotations

import importlib
import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORK = Path("/content/work")
OUT = Path("/content/out")
OUT.mkdir(parents=True, exist_ok=True)


def run_step(cmd: list[str], cwd: Path | None = None) -> tuple[int, str]:
    print("[colab-neon] Running:", " ".join(cmd), flush=True)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdin=subprocess.DEVNULL,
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


def ensure_packages() -> None:
    required = [
        ("peft", "peft"),
        ("trl", "trl"),
        ("datasets", "datasets"),
        ("accelerate", "accelerate"),
        ("transformers", "transformers"),
        ("chess", "python-chess"),
    ]
    missing: list[str] = []
    for mod_name, pkg_name in required:
        try:
            importlib.import_module(mod_name)
        except ImportError:
            missing.append(pkg_name)
    if missing:
        rc, out = run_step([sys.executable, "-m", "pip", "install", "-q", *missing])
        if rc != 0:
            raise RuntimeError(f"Failed to install packages {missing} (rc={rc}): {out[-400:]}")


def main() -> int:
    t0 = time.time()
    import torch

    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = str(torch.cuda.get_device_name(0)) if cuda_ok else ""
    print(f"[colab-neon] torch={torch.__version__} cuda={cuda_ok} gpu={gpu_name!r}", flush=True)
    if not cuda_ok:
        summary = {
            "ok": False,
            "error": "cuda_unavailable_on_colab_runtime",
            "cuda_available": False,
            "gpu_name": "",
            "torch_version": str(torch.__version__),
        }
        (OUT / "colab_neon_sft_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        return 2

    ensure_packages()

    cfg_path = WORK / "job_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    model_id = str(cfg.get("model", "Qwen/Qwen3-4B"))
    epochs = float(cfg.get("epochs", 3.0))
    lr = float(cfg.get("lr", 2e-4))
    lora_r = int(cfg.get("lora_r", 16))
    max_steps = int(cfg.get("max_steps", -1))
    use_dpo = bool(cfg.get("dpo", False))
    resume = bool(cfg.get("resume", False))

    train_out_dir = WORK / "lora_out"
    train_out_dir.mkdir(parents=True, exist_ok=True)

    resume_src = WORK / "resume_adapter"
    if resume and resume_src.is_dir():
        for sub in ("sft_adapter", "final_adapter", "sft", "dpo"):
            src_sub = resume_src / sub
            if src_sub.is_dir():
                shutil.copytree(src_sub, train_out_dir / sub, dirs_exist_ok=True)

    sft_data = WORK / "sft_train.jsonl"
    dpo_data = WORK / "dpo_train.jsonl"
    dpo_enabled = use_dpo and dpo_data.is_file() and dpo_data.stat().st_size > 0

    cmd = [
        sys.executable,
        str(WORK / "train_qwen3_colab.py"),
        "--model",
        model_id,
        "--sft-data",
        str(sft_data),
        "--epochs",
        str(epochs),
        "--lr",
        str(lr),
        "--lora-r",
        str(lora_r),
        "--max-steps",
        str(max_steps),
        "--output-dir",
        str(train_out_dir),
    ]
    if dpo_enabled:
        cmd.extend(["--dpo", "--dpo-data", str(dpo_data)])
    if resume:
        cmd.append("--resume")

    rc, raw_out = run_step(cmd, cwd=WORK)
    if rc != 0:
        summary = {
            "ok": False,
            "error": f"train_qwen3_colab_rc_{rc}",
            "cuda_available": True,
            "gpu_name": gpu_name,
            "torch_version": str(torch.__version__),
            "model": model_id,
            "dpo_ran": dpo_enabled,
            "output_tail": raw_out[-800:],
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        (OUT / "colab_neon_sft_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        return rc

    archived_dirs: list[str] = []
    archive_path = OUT / "neon_lora_adapter.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tf:
        sft_adapter = train_out_dir / "sft_adapter"
        if sft_adapter.is_dir():
            tf.add(sft_adapter, arcname="sft_adapter")
            archived_dirs.append("sft_adapter")
        final_adapter = train_out_dir / "final_adapter"
        if dpo_enabled and final_adapter.is_dir():
            tf.add(final_adapter, arcname="final_adapter")
            archived_dirs.append("final_adapter")

    summary = {
        "ok": bool(archived_dirs),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cuda_available": True,
        "gpu_name": gpu_name,
        "torch_version": str(torch.__version__),
        "model": model_id,
        "epochs": epochs,
        "lr": lr,
        "lora_r": lora_r,
        "max_steps": max_steps,
        "dpo_ran": dpo_enabled,
        "resume": resume,
        "archived_dirs": archived_dirs,
        "archive_bytes": archive_path.stat().st_size if archive_path.is_file() else 0,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (OUT / "colab_neon_sft_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("[colab-neon] Summary written:", json.dumps(summary, indent=2), flush=True)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def pack_colab_bundle(
    *,
    tar_path: Path,
    sft_data: Path | None,
    dpo_data: Path | None,
    output_dir: Path,
    model: str,
    epochs: float,
    lr: float,
    lora_r: int,
    max_steps: int,
    dpo: bool,
    resume: bool,
) -> dict[str, Any]:
    """Pack render_job.py, train_qwen3_colab.py, datasets, and optional resume adapters."""
    if not COLAB_TRAINER_SCRIPT.is_file():
        raise FileNotFoundError(f"Trainer script not found: {COLAB_TRAINER_SCRIPT}")

    tar_path.parent.mkdir(parents=True, exist_ok=True)
    included: list[str] = []

    with tempfile.TemporaryDirectory(prefix="neon-colab-stage-") as stage_raw:
        stage = Path(stage_raw)
        job_py = stage / "render_job.py"
        job_py.write_text(_colab_render_job_source(), encoding="utf-8", newline="\n")

        cfg = {
            "model": model,
            "epochs": float(epochs),
            "lr": float(lr),
            "lora_r": int(lora_r),
            "max_steps": int(max_steps),
            "dpo": bool(dpo),
            "resume": bool(resume),
        }
        cfg_json = stage / "job_config.json"
        cfg_json.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8", newline="\n")

        with tarfile.open(tar_path, "w") as tf:
            tf.add(job_py, arcname="render_job.py")
            included.append("render_job.py")
            tf.add(cfg_json, arcname="job_config.json")
            included.append("job_config.json")
            tf.add(COLAB_TRAINER_SCRIPT, arcname="train_qwen3_colab.py")
            included.append("train_qwen3_colab.py")

            if sft_data is not None and sft_data.is_file() and sft_data.stat().st_size > 0:
                tf.add(sft_data, arcname="sft_train.jsonl")
                included.append("sft_train.jsonl")

            if dpo_data is not None and dpo_data.is_file() and dpo_data.stat().st_size > 0:
                tf.add(dpo_data, arcname="dpo_train.jsonl")
                included.append("dpo_train.jsonl")

            if resume and output_dir.is_dir():
                for sub_name in ("sft_adapter", "final_adapter", "sft", "dpo"):
                    sub_path = output_dir / sub_name
                    if sub_path.is_dir():
                        arc_name = f"resume_adapter/{sub_name}"
                        tf.add(sub_path, arcname=arc_name)
                        included.append(arc_name)

    return {
        "tar_path": str(tar_path),
        "bytes": tar_path.stat().st_size,
        "included_files": included,
    }


def extract_adapter_tar_atomic(archive_path: Path, output_dir: Path) -> list[str]:
    """Safely extract neon_lora_adapter.tar.gz and copy files atomically into output_dir."""
    if not archive_path.is_file():
        raise FileNotFoundError(f"Returned adapter archive not found: {archive_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    extracted_paths: list[str] = []

    with tempfile.TemporaryDirectory(prefix="neon-adapter-extract-") as tmp_raw:
        tmp_dir = Path(tmp_raw)
        with tarfile.open(archive_path, "r:gz") as tf:
            for member in tf.getmembers():
                member_path = Path(member.name)
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise ValueError(f"Unsafe tar member path: {member.name!r}")
                if member.issym() or member.islnk():
                    raise ValueError(f"Refusing symlink/hardlink in adapter tar: {member.name!r}")
            tf.extractall(tmp_dir)

        for src_file in sorted(tmp_dir.rglob("*")):
            if not src_file.is_file():
                continue
            rel = src_file.relative_to(tmp_dir)
            dst_file = output_dir / rel
            _atomic_copy(src_file, dst_file)
            extracted_paths.append(rel.as_posix())

    return extracted_paths


def run_colab_sft(args: argparse.Namespace) -> dict[str, Any]:
    colab_runner = _resolve_colab_runner(args.colab_runner)
    if not args.dry_run and not colab_runner.is_file():
        return {"ok": False, "error": f"colab_runner_missing: {colab_runner}"}

    games_exists = args.games.is_file()
    corrections_exists = args.corrections.is_file()

    with tempfile.TemporaryDirectory(prefix="neon-colab-run-") as run_raw:
        run_dir = Path(run_raw)
        sft_out = run_dir / "sft_train.jsonl"
        dpo_out = run_dir / "dpo_train.jsonl"

        dataset_stats: dict[str, Any] | None = None
        if not args.dry_run or games_exists or corrections_exists:
            dataset_stats = prepare_local_datasets(
                games_path=args.games,
                corrections_path=args.corrections,
                playbook_path=args.playbook,
                sft_out=sft_out,
                dpo_out=dpo_out,
            )
            sft_rows = int(dataset_stats.get("sft_rows", 0))
            if sft_rows < args.min_rows:
                return {
                    "ok": False,
                    "error": f"insufficient_sft_rows: {sft_rows} < min_rows ({args.min_rows})",
                    "dataset_stats": dataset_stats,
                }
        else:
            dataset_stats = {
                "sft_rows": 0,
                "dpo_pairs": 0,
                "skipped_games": 0,
                "skipped_corrections": 0,
                "note": "dry-run with missing games.jsonl; validated bundle packing only",
            }

        tar_path = run_dir / "bundle.tar"
        bundle_info = pack_colab_bundle(
            tar_path=tar_path,
            sft_data=sft_out if sft_out.is_file() else None,
            dpo_data=dpo_out if dpo_out.is_file() else None,
            output_dir=args.output_dir,
            model=args.model,
            epochs=args.epochs,
            lr=args.lr,
            lora_r=args.lora_r,
            max_steps=args.max_steps,
            dpo=args.dpo,
            resume=args.resume,
        )

        if args.dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "colab_runner": str(colab_runner),
                "dataset_stats": dataset_stats,
                "bundle_bytes": bundle_info["bytes"],
                "included_files": bundle_info["included_files"],
                "output_dir": str(args.output_dir),
            }

        out_dir = run_dir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        slug = f"neon-qwen3-sft-{time.strftime('%Y%m%d-%H%M%S')}"
        cmd = [
            sys.executable,
            str(colab_runner),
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
            f"[colab-neon] Dispatching LoRA SFT bundle ({bundle_info['bytes']:,} bytes) "
            f"to Colab Pro+ ({args.gpu_type}, fallback {args.fallback_gpu})...",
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

        summary_path = out_dir / "colab_neon_sft_summary.json"
        if not summary_path.is_file():
            return {
                "ok": False,
                "error": f"colab_summary_missing_rc_{proc.returncode}",
                "stdout_tail": (proc.stdout or "")[-800:],
                "stderr_tail": (proc.stderr or "")[-800:],
                "dataset_stats": dataset_stats,
                "bundle_bytes": bundle_info["bytes"],
            }

        colab_summary = _read_json(summary_path)
        if not colab_summary.get("cuda_available"):
            return {
                "ok": False,
                "error": colab_summary.get("error", "cuda_unavailable_on_colab"),
                "colab_summary": colab_summary,
                "dataset_stats": dataset_stats,
            }
        if not colab_summary.get("ok"):
            return {
                "ok": False,
                "error": colab_summary.get("error", "colab_training_failed"),
                "colab_summary": colab_summary,
                "dataset_stats": dataset_stats,
            }

        extracted_files = extract_adapter_tar_atomic(
            out_dir / "neon_lora_adapter.tar.gz",
            args.output_dir,
        )
        report = {
            "ok": True,
            "timestamp": colab_summary.get("timestamp") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "gpu_name": colab_summary.get("gpu_name", ""),
            "torch_version": colab_summary.get("torch_version", ""),
            "model": args.model,
            "elapsed_seconds": colab_summary.get("elapsed_seconds"),
            "bundle_bytes": bundle_info["bytes"],
            "dataset_stats": dataset_stats,
            "colab_summary": colab_summary,
            "output_dir": str(args.output_dir),
            "extracted_files": extracted_files,
        }
        _atomic_write_text(
            args.output_dir / "last_colab_sft.json",
            json.dumps(report, indent=2) + "\n",
        )
        return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offload ai_natural_neon Qwen3-4B LoRA SFT/DPO training to Google Colab Pro+ GPU"
    )
    parser.add_argument("--games", type=Path, default=DEFAULT_GAMES_PATH)
    parser.add_argument("--corrections", type=Path, default=DEFAULT_CORRECTIONS_PATH)
    parser.add_argument("--playbook", type=Path, default=DEFAULT_PLAYBOOK_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--colab-runner", type=Path, default=None)
    parser.add_argument("--min-rows", type=int, default=20)
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--dpo", action="store_true", help="Run DPO stage when coaching corrections exist")
    parser.add_argument("--resume", action="store_true", help="Include existing local adapter/checkpoints to resume")
    parser.add_argument("--gpu-type", default="L4 GPU")
    parser.add_argument("--fallback-gpu", default="T4 GPU")
    parser.add_argument("--timeout-min", type=int, default=25)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepare dataset (if present) and validate Colab bundle creation without dispatching",
    )
    args = parser.parse_args(argv)

    report = run_colab_sft(args)
    print(json.dumps(report, indent=2))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
