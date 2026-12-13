"""Google Colab Pro+ GPU training orchestrator for uci_carlsen_mind and uci_natural_theory.

Never runs PyTorch training on the local laptop CPU. Instead:
1. Optionally pulls fresh Magnus Carlsen games via tools/carlsen_mind/fetch_carlsen_corpus.py
   (--resume-lichess) so the Carlsen import corpus keeps growing monotonically.
2. Packs trainers, current weights, full played replay buffers, and the gzipped
   Carlsen corpus into a compact tar bundle.
3. Dispatches the bundle to Google Colab Pro+ GPU (L4 GPU with T4 GPU fallback)
   via render_colab_pro.py (background CDP tab on automation Chrome + cloudflared).
4. Enforces a strict promotion gate on the returned artifacts: live weights.json /
   weights.pt are overwritten ONLY when Colab ran on real CUDA GPU, achieved
   strictly lower loss, and kept game counts monotonic (equal or more games).
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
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
CARLSEN_DIR = REPO_ROOT / "engines" / "uci-carlsen-mind"
THEORY_DIR = REPO_ROOT / "engines" / "uci-natural-theory"
DEFAULT_CORPUS_PATH = REPO_ROOT / "out" / "carlsen-mind" / "corpus" / "carlsen_all.jsonl"
DEFAULT_FETCH_SCRIPT = REPO_ROOT / "tools" / "carlsen_mind" / "fetch_carlsen_corpus.py"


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
TRACKED_TRAINING_STATE_PATH = CARLSEN_DIR / "training_state.json"

_NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    path.write_text(text, encoding="utf-8")
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        pass


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.tmp")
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


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fetch_more_carlsen_games(
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    fetch_script: Path = DEFAULT_FETCH_SCRIPT,
    lichess_seconds_per_user: int = 20,
    lichess_max_games: int = 1200,
) -> dict[str, Any]:
    """Import additional Carlsen games via fetch_carlsen_corpus.py --resume-lichess.

    Never passes --skip-otb so cached OTB games are preserved alongside newly
    fetched Lichess games. Verifies corpus size never shrinks.
    """
    out_dir = corpus_path.parent
    before_count = _count_jsonl_lines(corpus_path)
    if not fetch_script.is_file():
        return {
            "fetched": False,
            "reason": f"fetch_script_missing: {fetch_script}",
            "before_games": before_count,
            "after_games": before_count,
            "added_games": 0,
        }

    backup_path = corpus_path.with_suffix(".jsonl.pre-import.bak")
    if corpus_path.is_file():
        shutil.copy2(corpus_path, backup_path)

    cmd = [
        sys.executable,
        str(fetch_script),
        "--out-dir",
        str(out_dir),
        "--resume-lichess",
        "--lichess-seconds-per-user",
        str(max(10, min(60, int(lichess_seconds_per_user)))),
    ]
    if lichess_max_games > 0:
        cmd.extend(["--lichess-max-games", str(int(lichess_max_games))])

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=240,
            creationflags=_NO_WIN,
        )
    except Exception as exc:
        if backup_path.is_file() and _count_jsonl_lines(corpus_path) < before_count:
            _atomic_copy(backup_path, corpus_path)
        return {
            "fetched": False,
            "reason": f"fetch_error: {type(exc).__name__}: {exc}",
            "before_games": before_count,
            "after_games": _count_jsonl_lines(corpus_path),
            "added_games": 0,
        }

    after_count = _count_jsonl_lines(corpus_path)
    if proc.returncode != 0 or after_count < before_count:
        if backup_path.is_file() and after_count < before_count:
            _atomic_copy(backup_path, corpus_path)
            after_count = before_count
        return {
            "fetched": False,
            "reason": f"fetch_failed_rc_{proc.returncode}",
            "stderr_tail": (proc.stderr or "")[-400:],
            "before_games": before_count,
            "after_games": after_count,
            "added_games": 0,
        }

    try:
        backup_path.unlink(missing_ok=True)
    except OSError:
        pass

    return {
        "fetched": True,
        "before_games": before_count,
        "after_games": after_count,
        "added_games": after_count - before_count,
    }


def _colab_render_job_source() -> str:
    """Return the self-contained render_job.py executed inside Colab Pro+ GPU."""
    return r'''#!/usr/bin/env python3
"""Colab Pro+ GPU chess weight training job for uci_carlsen_mind and uci_natural_theory."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/content/work")
OUT = Path("/content/out")
OUT.mkdir(parents=True, exist_ok=True)


def run_step(cmd: list[str], cwd: Path | None = None) -> tuple[int, str]:
    print("[colab-train] Running:", " ".join(cmd), flush=True)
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
        tail = out_txt.strip().splitlines()[-20:]
        for line in tail:
            print("  ", line, flush=True)
    return proc.returncode, out_txt


def parse_json_output(raw: str) -> dict:
    txt = raw.strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start >= 0 and end > start:
        return json.loads(txt[start : end + 1])
    raise ValueError(f"Could not parse JSON from trainer output: {txt[-400:]}")


def ensure_python_chess() -> None:
    try:
        import chess  # noqa: F401
        return
    except ImportError:
        pass
    rc, _ = run_step([sys.executable, "-m", "pip", "install", "-q", "python-chess"])
    if rc != 0:
        raise RuntimeError(f"Failed to install python-chess (rc={rc})")


def main() -> int:
    t0 = time.time()
    import torch

    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = str(torch.cuda.get_device_name(0)) if cuda_ok else ""
    print(f"[colab-train] torch={torch.__version__} cuda={cuda_ok} gpu={gpu_name!r}", flush=True)
    if not cuda_ok:
        summary = {
            "ok": False,
            "error": "cuda_unavailable_on_colab_runtime",
            "cuda_available": False,
            "gpu_name": "",
        }
        (OUT / "colab_train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return 2

    ensure_python_chess()

    cfg_path = WORK / "job_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    targets = list(cfg.get("targets", ["carlsen", "theory"]))
    epochs = int(cfg.get("epochs", 450))
    positions_per_game = int(cfg.get("positions_per_game", 10))
    max_carlsen_games = int(cfg.get("max_carlsen_games", 0))
    replay_weight = float(cfg.get("replay_weight", 0.5))

    summary: dict = {
        "ok": True,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cuda_available": True,
        "gpu_name": gpu_name,
        "torch_version": str(torch.__version__),
        "targets": targets,
        "carlsen": None,
        "theory": None,
    }

    if "carlsen" in targets:
        c_dir = WORK / "engines" / "uci-carlsen-mind"
        corpus_gz = WORK / "corpus" / "carlsen_all.jsonl.gz"
        c_log = c_dir / "colab_new_log.jsonl"
        c_pt = c_dir / "weights.pt"
        c_cmd = [
            sys.executable,
            str(c_dir / "torch_trainer.py"),
            "--joint-train",
            "--weights",
            str(c_dir / "weights.json"),
            "--pt",
            str(c_pt),
            "--replay",
            str(c_dir / "replay_buffer.jsonl"),
            "--log",
            str(c_log),
            "--stats",
            str(c_dir / "principles_stats.json"),
            "--corpus",
            str(corpus_gz),
            "--max-games",
            str(max_carlsen_games),
            "--positions-per-game",
            str(positions_per_game),
            "--epochs",
            str(epochs),
            "--replay-weight",
            str(replay_weight),
        ]
        rc, raw = run_step(c_cmd, cwd=WORK)
        if rc != 0:
            summary["ok"] = False
            summary["carlsen"] = {"trained": False, "kept": False, "error": f"rc={rc}", "output_tail": raw[-600:]}
        else:
            c_res = parse_json_output(raw)
            summary["carlsen"] = c_res
            if c_res.get("kept"):
                shutil.copy2(c_dir / "weights.json", OUT / "carlsen_weights.json")
                if c_pt.is_file():
                    shutil.copy2(c_pt, OUT / "carlsen_weights.pt")
                if c_log.is_file():
                    shutil.copy2(c_log, OUT / "carlsen_training_log_new.jsonl")

    if "theory" in targets:
        t_dir = WORK / "engines" / "uci-natural-theory"
        t_log = t_dir / "colab_new_log.jsonl"
        t_pt = t_dir / "weights.pt"
        t_cmd = [
            sys.executable,
            str(t_dir / "torch_trainer.py"),
            "--train",
            "--weights",
            str(t_dir / "weights.json"),
            "--pt",
            str(t_pt),
            "--replay",
            str(t_dir / "replay_buffer.jsonl"),
            "--log",
            str(t_log),
            "--max-games",
            "0",
            "--epochs",
            str(epochs),
        ]
        rc, raw = run_step(t_cmd, cwd=WORK)
        if rc != 0:
            summary["ok"] = False
            summary["theory"] = {"trained": False, "kept": False, "error": f"rc={rc}", "output_tail": raw[-600:]}
        else:
            t_res = parse_json_output(raw)
            summary["theory"] = t_res
            if t_res.get("kept"):
                shutil.copy2(t_dir / "weights.json", OUT / "theory_weights.json")
                if t_pt.is_file():
                    shutil.copy2(t_pt, OUT / "theory_weights.pt")
                if t_log.is_file():
                    shutil.copy2(t_log, OUT / "theory_training_log_new.jsonl")

    summary["elapsed_seconds"] = round(time.time() - t0, 2)
    (OUT / "colab_train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[colab-train] Summary written:", json.dumps(summary, indent=2), flush=True)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def pack_colab_training_bundle(
    tar_path: Path,
    carlsen_dir: Path = CARLSEN_DIR,
    theory_dir: Path = THEORY_DIR,
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    targets: list[str] | None = None,
    epochs: int = 450,
    positions_per_game: int = 10,
    max_carlsen_games: int = 0,
    replay_weight: float = 0.5,
) -> dict[str, Any]:
    """Pack trainers, weights, replay buffers, and gzipped Carlsen corpus into tar_path."""
    selected_targets = targets if targets is not None else ["carlsen", "theory"]
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    included: list[str] = []

    with tempfile.TemporaryDirectory(prefix="chess-colab-stage-") as stage_raw:
        stage = Path(stage_raw)
        job_py = stage / "render_job.py"
        job_py.write_text(_colab_render_job_source(), encoding="utf-8")

        cfg = {
            "targets": selected_targets,
            "epochs": int(epochs),
            "positions_per_game": int(positions_per_game),
            "max_carlsen_games": int(max_carlsen_games),
            "replay_weight": float(replay_weight),
        }
        cfg_json = stage / "job_config.json"
        cfg_json.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

        gz_corpus: Path | None = None
        if "carlsen" in selected_targets and corpus_path.is_file():
            gz_corpus = stage / "carlsen_all.jsonl.gz"
            with corpus_path.open("rb") as f_in, gzip.open(gz_corpus, "wb", compresslevel=6) as f_out:
                shutil.copyfileobj(f_in, f_out)

        with tarfile.open(tar_path, "w") as tf:
            tf.add(job_py, arcname="render_job.py")
            included.append("render_job.py")
            tf.add(cfg_json, arcname="job_config.json")
            included.append("job_config.json")

            if "carlsen" in selected_targets:
                for fname in (
                    "carlsen_features.py",
                    "torch_trainer.py",
                    "weights.json",
                    "principles_stats.json",
                    "VERSION",
                    "replay_buffer.jsonl",
                ):
                    src = carlsen_dir / fname
                    if src.is_file():
                        arc = f"engines/uci-carlsen-mind/{fname}"
                        tf.add(src, arcname=arc)
                        included.append(arc)
                if gz_corpus is not None and gz_corpus.is_file():
                    tf.add(gz_corpus, arcname="corpus/carlsen_all.jsonl.gz")
                    included.append("corpus/carlsen_all.jsonl.gz")

            if "theory" in selected_targets:
                for fname in (
                    "theory_features.py",
                    "torch_trainer.py",
                    "weights.json",
                    "replay_buffer.jsonl",
                ):
                    src = theory_dir / fname
                    if src.is_file():
                        arc = f"engines/uci-natural-theory/{fname}"
                        tf.add(src, arcname=arc)
                        included.append(arc)

    return {
        "tar_path": str(tar_path),
        "bytes": tar_path.stat().st_size,
        "included_files": included,
    }


def _evaluate_and_promote_carlsen(
    c_res: dict[str, Any],
    out_dir: Path,
    carlsen_dir: Path,
) -> dict[str, Any]:
    prev = _read_json(carlsen_dir / "weights.json")
    prev_games = int(prev.get("games_trained", 0))
    prev_pretrain = int(prev.get("pretrain_games", 0))
    prev_total = prev_games + prev_pretrain

    if not isinstance(c_res, dict) or not c_res.get("trained"):
        return {"promoted": False, "reason": c_res.get("reason", "not_trained") if isinstance(c_res, dict) else "missing_result"}
    if c_res.get("device") != "cuda":
        return {"promoted": False, "reason": f"non_cuda_device:{c_res.get('device')}"}
    if not c_res.get("kept"):
        return {"promoted": False, "reason": str(c_res.get("reason", "not_kept_on_colab")), "colab": c_res}

    new_games = int(c_res.get("games_trained", 0))
    new_pretrain = int(c_res.get("pretrain_games", 0))
    new_total = new_games + new_pretrain
    loss_before = float(c_res.get("loss_before", 999.0))
    loss_after = float(c_res.get("loss_after", 999.0))
    loss_before_raw = float(
        c_res["loss_before_raw"] if c_res.get("loss_before_raw") is not None else loss_before
    )
    loss_after_raw = float(
        c_res["loss_after_raw"] if c_res.get("loss_after_raw") is not None else loss_after
    )
    joint_before = float(c_res.get("joint_loss_before", loss_before))
    joint_after = float(c_res.get("joint_loss_after", loss_after))
    joint_before_raw = float(
        c_res["joint_loss_before_raw"]
        if c_res.get("joint_loss_before_raw") is not None
        else (c_res["joint_loss_before"] if c_res.get("joint_loss_before") is not None else loss_before_raw)
    )
    joint_after_raw = float(
        c_res["joint_loss_after_raw"]
        if c_res.get("joint_loss_after_raw") is not None
        else (c_res["joint_loss_after"] if c_res.get("joint_loss_after") is not None else loss_after_raw)
    )

    if not (loss_after_raw < loss_before_raw and joint_after_raw < joint_before_raw):
        return {
            "promoted": False,
            "reason": "host_gate_loss_not_improved",
            "loss_before": loss_before,
            "loss_after": loss_after,
            "loss_before_raw": loss_before_raw,
            "loss_after_raw": loss_after_raw,
            "joint_loss_before": joint_before,
            "joint_loss_after": joint_after,
            "joint_loss_before_raw": joint_before_raw,
            "joint_loss_after_raw": joint_after_raw,
        }
    if new_games < prev_games or new_total < prev_total:
        return {
            "promoted": False,
            "reason": "host_gate_games_count_decreased",
            "prev_games_trained": prev_games,
            "new_games_trained": new_games,
            "prev_total_games": prev_total,
            "new_total_games": new_total,
        }

    new_weights = out_dir / "carlsen_weights.json"
    if not new_weights.is_file():
        return {"promoted": False, "reason": "missing_carlsen_weights_json"}

    # Preserve any newer wisdom_changelog entries added locally while Colab trained
    new_payload = _read_json(new_weights)
    if prev.get("wisdom_changelog") and len(prev["wisdom_changelog"]) > len(new_payload.get("wisdom_changelog", [])):
        new_payload["wisdom_changelog"] = prev["wisdom_changelog"]
        _atomic_write_text(new_weights, json.dumps(new_payload, indent=2) + "\n")

    _atomic_copy(new_weights, carlsen_dir / "weights.json")
    new_pt = out_dir / "carlsen_weights.pt"
    if new_pt.is_file():
        _atomic_copy(new_pt, carlsen_dir / "weights.pt")
    new_log = out_dir / "carlsen_training_log_new.jsonl"
    if new_log.is_file():
        lines = [ln for ln in new_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            with (carlsen_dir / "training_log.jsonl").open("a", encoding="utf-8") as fh:
                for ln in lines:
                    fh.write(ln + "\n")

    return {
        "promoted": True,
        "device": c_res.get("device"),
        "gpu_name": c_res.get("gpu_name"),
        "prev_games_trained": prev_games,
        "games_trained": new_games,
        "prev_pretrain_games": prev_pretrain,
        "pretrain_games": new_pretrain,
        "total_games": new_total,
        "loss_before": loss_before,
        "loss_after": loss_after,
        "loss_before_raw": loss_before_raw,
        "loss_after_raw": loss_after_raw,
        "loss_delta": round(loss_after_raw - loss_before_raw, 6),
        "joint_loss_before": joint_before,
        "joint_loss_after": joint_after,
        "joint_loss_before_raw": joint_before_raw,
        "joint_loss_after_raw": joint_after_raw,
        "joint_loss_delta": round(joint_after_raw - joint_before_raw, 6),
        "carlsen_loss_before": c_res.get("carlsen_loss_before"),
        "carlsen_loss_after": c_res.get("carlsen_loss_after"),
        "positions": c_res.get("positions"),
        "epochs": c_res.get("epochs"),
    }


def _evaluate_and_promote_theory(
    t_res: dict[str, Any],
    out_dir: Path,
    theory_dir: Path,
) -> dict[str, Any]:
    prev = _read_json(theory_dir / "weights.json")
    prev_games = int(prev.get("games_trained", 0))

    if not isinstance(t_res, dict) or not t_res.get("trained"):
        return {"promoted": False, "reason": t_res.get("reason", "not_trained") if isinstance(t_res, dict) else "missing_result"}
    if t_res.get("device") != "cuda":
        return {"promoted": False, "reason": f"non_cuda_device:{t_res.get('device')}"}
    if not t_res.get("kept"):
        return {"promoted": False, "reason": str(t_res.get("reason", "not_kept_on_colab")), "colab": t_res}

    new_games = int(t_res.get("games_trained", 0))
    loss_before = float(t_res.get("loss_before", 999.0))
    loss_after = float(t_res.get("loss_after", 999.0))
    loss_before_raw = float(
        t_res["loss_before_raw"] if t_res.get("loss_before_raw") is not None else loss_before
    )
    loss_after_raw = float(
        t_res["loss_after_raw"] if t_res.get("loss_after_raw") is not None else loss_after
    )
    if not (loss_after_raw < loss_before_raw):
        return {
            "promoted": False,
            "reason": "host_gate_loss_not_improved",
            "loss_before": loss_before,
            "loss_after": loss_after,
            "loss_before_raw": loss_before_raw,
            "loss_after_raw": loss_after_raw,
        }
    if new_games < prev_games:
        return {"promoted": False, "reason": "host_gate_games_count_decreased", "prev_games_trained": prev_games, "new_games_trained": new_games}

    new_weights = out_dir / "theory_weights.json"
    if not new_weights.is_file():
        return {"promoted": False, "reason": "missing_theory_weights_json"}

    _atomic_copy(new_weights, theory_dir / "weights.json")
    new_pt = out_dir / "theory_weights.pt"
    if new_pt.is_file():
        _atomic_copy(new_pt, theory_dir / "weights.pt")
    new_log = out_dir / "theory_training_log_new.jsonl"
    if new_log.is_file():
        lines = [ln for ln in new_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            with (theory_dir / "training_log.jsonl").open("a", encoding="utf-8") as fh:
                for ln in lines:
                    fh.write(ln + "\n")

    return {
        "promoted": True,
        "device": t_res.get("device"),
        "gpu_name": t_res.get("gpu_name"),
        "prev_games_trained": prev_games,
        "games_trained": new_games,
        "loss_before": loss_before,
        "loss_after": loss_after,
        "loss_before_raw": loss_before_raw,
        "loss_after_raw": loss_after_raw,
        "loss_delta": round(loss_after_raw - loss_before_raw, 6),
        "positions": t_res.get("positions"),
        "epochs": t_res.get("epochs"),
    }


def _update_tracked_state_colab(
    state_path: Path,
    colab_report: dict[str, Any],
) -> None:
    if not state_path.is_file():
        return
    try:
        payload = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(payload, dict):
        return
    payload["colab_training"] = colab_report
    payload["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _atomic_write_text(state_path, json.dumps(payload, indent=2) + "\n")


def run_colab_training_cycle(
    carlsen_dir: Path = CARLSEN_DIR,
    theory_dir: Path = THEORY_DIR,
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    colab_runner: Path = DEFAULT_COLAB_RUNNER,
    targets: list[str] | None = None,
    gpu_type: str = "L4 GPU",
    fallback_gpu: str = "T4 GPU",
    epochs: int = 450,
    positions_per_game: int = 10,
    max_carlsen_games: int = 0,
    replay_weight: float = 0.5,
    timeout_min: int = 20,
    fetch_more_carlsen: bool = False,
    lichess_seconds_per_user: int = 20,
    auto_push: bool = False,
    tracked_state_path: Path | None = TRACKED_TRAINING_STATE_PATH,
) -> dict[str, Any]:
    """Run one full Google Colab Pro+ GPU training cycle and promote weights only if improved."""
    selected_targets = targets if targets is not None else ["carlsen", "theory"]
    if not colab_runner.is_file():
        return {"ok": False, "error": f"colab_runner_missing: {colab_runner}"}

    import_info: dict[str, Any] | None = None
    if fetch_more_carlsen and "carlsen" in selected_targets:
        import_info = fetch_more_carlsen_games(
            corpus_path=corpus_path,
            lichess_seconds_per_user=lichess_seconds_per_user,
        )

    slug = f"chess-gpu-train-{time.strftime('%Y%m%d-%H%M%S')}"
    with tempfile.TemporaryDirectory(prefix="chess-colab-run-") as run_raw:
        run_dir = Path(run_raw)
        tar_path = run_dir / "bundle.tar"
        out_dir = run_dir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        bundle_info = pack_colab_training_bundle(
            tar_path=tar_path,
            carlsen_dir=carlsen_dir,
            theory_dir=theory_dir,
            corpus_path=corpus_path,
            targets=selected_targets,
            epochs=epochs,
            positions_per_game=positions_per_game,
            max_carlsen_games=max_carlsen_games,
            replay_weight=replay_weight,
        )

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
            gpu_type,
            "--fallback-gpu",
            fallback_gpu,
            "--timeout-min",
            str(max(5, int(timeout_min))),
        ]
        print(
            f"[colab] Dispatching GPU training bundle ({bundle_info['bytes']:,} bytes) "
            f"to Colab Pro+ ({gpu_type}, fallback {fallback_gpu})...",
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
            timeout=max(600, int(timeout_min) * 60 + 180),
            creationflags=_NO_WIN,
        )

        summary_path = out_dir / "colab_train_summary.json"
        if not summary_path.is_file():
            return {
                "ok": False,
                "error": f"colab_summary_missing_rc_{proc.returncode}",
                "stdout_tail": (proc.stdout or "")[-800:],
                "stderr_tail": (proc.stderr or "")[-800:],
                "import_info": import_info,
                "bundle_bytes": bundle_info["bytes"],
            }

        summary = _read_json(summary_path)
        if not summary.get("cuda_available"):
            return {
                "ok": False,
                "error": summary.get("error", "cuda_unavailable_on_colab"),
                "summary": summary,
                "import_info": import_info,
            }

        carlsen_promo = (
            _evaluate_and_promote_carlsen(summary.get("carlsen") or {}, out_dir, carlsen_dir)
            if "carlsen" in selected_targets
            else {"promoted": False, "reason": "skipped"}
        )
        theory_promo = (
            _evaluate_and_promote_theory(summary.get("theory") or {}, out_dir, theory_dir)
            if "theory" in selected_targets
            else {"promoted": False, "reason": "skipped"}
        )

        report = {
            "ok": bool(summary.get("ok")),
            "timestamp": summary.get("timestamp") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "gpu_name": summary.get("gpu_name", ""),
            "torch_version": summary.get("torch_version", ""),
            "elapsed_seconds": summary.get("elapsed_seconds"),
            "bundle_bytes": bundle_info["bytes"],
            "corpus_games_available": _count_jsonl_lines(corpus_path),
            "import_info": import_info,
            "carlsen": carlsen_promo,
            "theory": theory_promo,
        }

        if tracked_state_path is not None:
            _update_tracked_state_colab(tracked_state_path, report)

        if auto_push and (carlsen_promo.get("promoted") or theory_promo.get("promoted")):
            bumper = _load_module("carlsen_bump_version_colab", carlsen_dir / "bump_version.py")
            parts: list[str] = [f"Colab Pro+ {report['gpu_name']} GPU training:"]
            if carlsen_promo.get("promoted"):
                parts.append(
                    f"carlsen replay {carlsen_promo['loss_before']}->{carlsen_promo['loss_after']}, "
                    f"joint {carlsen_promo['joint_loss_before']}->{carlsen_promo['joint_loss_after']} "
                    f"({carlsen_promo['pretrain_games']} Carlsen + {carlsen_promo['games_trained']} played games)"
                )
            if theory_promo.get("promoted"):
                parts.append(
                    f"theory {theory_promo['loss_before']}->{theory_promo['loss_after']} "
                    f"({theory_promo['games_trained']} played games)"
                )
            extra_files: list[Path] = []
            if theory_promo.get("promoted"):
                extra_files.extend([theory_dir / "weights.json", theory_dir / "training_log.jsonl"])
            report["version_bump"] = bumper.bump_version(
                bump_kind="minor",
                reason="; ".join(parts),
                push=True,
                engine_dir=carlsen_dir,
                extra_commit_files=extra_files or None,
            )

        return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offload uci_carlsen_mind and uci_natural_theory PyTorch training to Google Colab Pro+ GPU"
    )
    parser.add_argument(
        "--targets",
        type=str,
        default="carlsen,theory",
        help="Comma-separated engines to train on Colab GPU (carlsen,theory)",
    )
    parser.add_argument("--carlsen-dir", type=Path, default=CARLSEN_DIR)
    parser.add_argument("--theory-dir", type=Path, default=THEORY_DIR)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    parser.add_argument("--colab-runner", type=Path, default=DEFAULT_COLAB_RUNNER)
    parser.add_argument("--gpu-type", type=str, default="L4 GPU")
    parser.add_argument("--fallback-gpu", type=str, default="T4 GPU")
    parser.add_argument("--epochs", type=int, default=450)
    parser.add_argument("--positions-per-game", type=int, default=10)
    parser.add_argument("--max-carlsen-games", type=int, default=0, help="0 = all imported Carlsen games")
    parser.add_argument("--replay-weight", type=float, default=0.5)
    parser.add_argument("--timeout-min", type=int, default=20)
    parser.add_argument(
        "--fetch-more-carlsen",
        action="store_true",
        help="Pull additional Carlsen games via fetch_carlsen_corpus.py --resume-lichess before training",
    )
    parser.add_argument("--lichess-seconds-per-user", type=int, default=20)
    parser.add_argument("--auto-push", action="store_true", help="Bump version and push if Colab improved loss")
    args = parser.parse_args(argv)

    targets = [t.strip().lower() for t in args.targets.split(",") if t.strip()]
    report = run_colab_training_cycle(
        carlsen_dir=args.carlsen_dir,
        theory_dir=args.theory_dir,
        corpus_path=args.corpus,
        colab_runner=args.colab_runner,
        targets=targets,
        gpu_type=args.gpu_type,
        fallback_gpu=args.fallback_gpu,
        epochs=args.epochs,
        positions_per_game=args.positions_per_game,
        max_carlsen_games=args.max_carlsen_games,
        replay_weight=args.replay_weight,
        timeout_min=args.timeout_min,
        fetch_more_carlsen=args.fetch_more_carlsen,
        lichess_seconds_per_user=args.lichess_seconds_per_user,
        auto_push=args.auto_push,
    )
    print(json.dumps(report, indent=2))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
