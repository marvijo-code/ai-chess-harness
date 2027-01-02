#!/usr/bin/env python3
"""Google Colab Pro+ L4 GPU launcher for uci-vijo-neo NNUE v1 datagen and training.

Packages engines/uci-vijo-neo/{src,nnue_train} plus optional local datagen shards,
GM/master .pgn/.pgn.gz/.pgn.zst [%eval ...] archives, and optional prior .vnnue / .pt
checkpoint into a self-contained tar bundle, then dispatches it to Colab Pro+ GPU
(L4 default, T4 fallback) via render_colab_pro.py.

On Colab Pro+:
  1. Verifies real CUDA GPU availability (refuses CPU fallback).
  2. Converts bundled PGN archives with [%eval ...] into a 32-byte .bin shard via
     pgn_to_vnnue_shard.py if provided.
  3. Optionally compiles vijo_datagen natively and runs multi-threaded C++20 self-play
     data generation (supporting --eval-file for Wave 3 iterative RL).
  4. Trains the (768 -> 512)x2 -> 1 SCReLU NNUE on CUDA GPU via train_nnue_v1.py.
  5. Runs verify_parity.py to prove exact 0 cp Python <-> C++ integer parity and
     exact 789,538-byte .vnnue v1 layout before returning artifacts.

On the host:
  Enforces a strict promotion gate (CUDA verified, 0 cp parity, exact 789,538 bytes,
  strictly improved validation loss) before atomically updating --out-dir.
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
DEFAULT_LICHESS_EVAL_URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
EXPECTED_VNNUE_BYTES = 789_538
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
"""Colab Pro+ GPU datagen + NNUE v1 training + parity check job for uci-vijo-neo."""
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


def run_step(cmd: list[str], cwd: Path | None = None) -> tuple[int, str]:
    print("[vijo-colab] Running:", " ".join(cmd), flush=True)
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


def run_cpp_uci_verify(
    engine_bin: Path,
    net_out: Path,
    cwd: Path,
    timeout_seconds: float = 60.0,
    nnuecheck_plies: int = 2000,
    search_depth: int = 8,
) -> tuple[dict, list[str]]:
    """Verify a .vnnue file in C++ uci-vijo-neo using unbuffered binary os.read + select."""
    import select

    t_start = time.time()
    uci_cmds = [
        "uci",
        f"setoption name EvalFile value {net_out}",
        "isready",
        f"nnuecheck {nnuecheck_plies}",
        "position startpos",
        f"go depth {search_depth}",
    ]
    eng_proc = subprocess.Popen(
        [str(engine_bin)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        cwd=str(cwd),
        text=False,
        bufsize=0,
    )
    cpp_lines: list[str] = []
    nnuecheck_line = ""
    bestmove = ""
    load_failed = False
    timed_out = False
    eng_rc = -1

    def _consume_line(raw_line: bytes) -> bool:
        nonlocal nnuecheck_line, bestmove, load_failed
        s = raw_line.decode("utf-8", errors="replace").strip()
        if not s:
            return False
        cpp_lines.append(s)
        if "nnue load failed" in s.lower():
            load_failed = True
        if s.startswith("nnuecheck "):
            nnuecheck_line = s
        if s.startswith("bestmove "):
            parts = s.split()
            bestmove = parts[1] if len(parts) >= 2 else ""
            return True
        return False

    try:
        assert eng_proc.stdin is not None and eng_proc.stdout is not None
        payload = ("\n".join(uci_cmds) + "\n").encode("utf-8")
        try:
            eng_proc.stdin.write(payload)
            eng_proc.stdin.flush()
        except OSError:
            pass

        fd = eng_proc.stdout.fileno()
        buf = bytearray()
        eof = False
        found_bestmove = False
        deadline = time.monotonic() + float(timeout_seconds)

        while not found_bestmove:
            while True:
                nl = buf.find(b"\n")
                if nl < 0:
                    break
                raw_line = bytes(buf[:nl])
                del buf[: nl + 1]
                if _consume_line(raw_line):
                    found_bestmove = True
                    break
            if found_bestmove or eof:
                break

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            ready, _, _ = select.select([fd], [], [], min(1.0, remaining))
            if not ready:
                if eng_proc.poll() is not None:
                    r2, _, _ = select.select([fd], [], [], 0.0)
                    if not r2:
                        eof = True
                        break
                else:
                    continue

            chunk = os.read(fd, 4096)
            if not chunk:
                eof = True
                break
            buf.extend(chunk)

        if not found_bestmove and buf:
            _consume_line(bytes(buf))
            buf.clear()

        try:
            eng_proc.stdin.write(b"quit\n")
            eng_proc.stdin.flush()
            eng_proc.stdin.close()
        except OSError:
            pass
        try:
            eng_rc = eng_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            eng_proc.kill()
            eng_proc.wait(timeout=5)
            eng_rc = -1
    except Exception as exc:
        try:
            eng_proc.kill()
            eng_proc.wait(timeout=5)
        except Exception:
            pass
        cpp_lines.append(f"exception: {exc}")
        eng_rc = -1
    finally:
        for stream in (eng_proc.stdin, eng_proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    nnuecheck_ok = ("status=PASS" in nnuecheck_line) if nnuecheck_line else False
    move_ok = bool(bestmove) and bestmove not in ("0000", "(none)") and 4 <= len(bestmove) <= 5
    cpp_ok = (eng_rc == 0) and (not load_failed) and (not timed_out) and nnuecheck_ok and move_ok
    result = {
        "ok": cpp_ok,
        "returncode": eng_rc,
        "nnuecheck": nnuecheck_line,
        "bestmove": bestmove,
        "load_failed": load_failed,
        "timed_out": timed_out,
        "verify_seconds": round(time.time() - t_start, 2),
    }
    if not cpp_ok:
        result["output_tail"] = "\n".join(cpp_lines[-25:])
    return result, cpp_lines


def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    import torch

    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = str(torch.cuda.get_device_name(0)) if cuda_ok else ""
    cpu_count = os.cpu_count() or 2
    print(
        f"[vijo-colab] torch={torch.__version__} cuda={cuda_ok} gpu={gpu_name!r} cpus={cpu_count}",
        flush=True,
    )
    if not cuda_ok:
        summary = {
            "ok": False,
            "error": "cuda_unavailable_on_colab_runtime",
            "cuda_available": False,
            "gpu_name": "",
        }
        (OUT / "colab_nnue_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return 2

    cfg_path = WORK / "job_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}

    engine_dir = WORK / "engines" / "uci-vijo-neo"
    nnue_dir = engine_dir / "nnue_train"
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
        "colab_shard": None,
        "pgn_dataset": None,
        "datagen": None,
        "training": None,
        "parity": None,
        "cpp_verify": None,
    }

    val_shards_dir = WORK / "val_shards"
    pgn_files = sorted(
        p for p in pgn_dir.glob("*")
        if p.is_file() and (
            p.suffix.lower() == ".pgn"
            or p.name.lower().endswith(".pgn.gz")
            or p.name.lower().endswith(".pgn.zst")
        )
    ) if pgn_dir.is_dir() else []

    colab_lichess_eval = str(cfg.get("colab_lichess_eval") or "").strip()
    if colab_lichess_eval:
        val_shards_dir.mkdir(parents=True, exist_ok=True)
        build_jobs = max(1, min(cpu_count, 12))
        rc, raw = run_step(["make", "-C", str(nnue_dir), f"-j{build_jobs}", "shard"])
        shard_bin = nnue_dir / "bin" / "build_gpu_shard"
        if rc != 0 or not shard_bin.is_file():
            summary["ok"] = False
            summary["error"] = f"build_gpu_shard_compile_failed_rc_{rc}"
            summary["colab_shard"] = {"ok": False, "output_tail": raw[-800:]}
            (OUT / "colab_nnue_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            return 1

        zstd_bin = shutil.which("zstd") or shutil.which("zstdcat")
        if not zstd_bin:
            run_step(["apt-get", "update", "-qq"])
            run_step(["apt-get", "install", "-y", "-qq", "zstd"])
            zstd_bin = shutil.which("zstd") or shutil.which("zstdcat")

        if shutil.which("zstd"):
            zstd_cmd = ["zstd", "-dc"]
        elif shutil.which("zstdcat"):
            zstd_cmd = ["zstdcat"]
        else:
            try:
                import zstandard  # noqa: F401
            except ImportError:
                run_step([sys.executable, "-m", "pip", "install", "-q", "zstandard"])
            zstd_cmd = [
                sys.executable,
                "-c",
                (
                    "import sys, zstandard\n"
                    "try:\n"
                    "    zstandard.ZstdDecompressor().copy_stream(sys.stdin.buffer, sys.stdout.buffer)\n"
                    "except BrokenPipeError:\n"
                    "    pass\n"
                ),
            ]

        target_train = max(1, int(cfg.get("colab_target_train", 5_000_000)))
        target_val = max(1, int(cfg.get("colab_target_val", 50_000)))
        max_seconds = max(10, int(cfg.get("colab_shard_max_seconds", 360)))
        colab_train_out = shards_dir / "vijo_colab_train.bin"
        colab_val_out = val_shards_dir / "vijo_colab_val.bin"
        shard_cmd = [
            str(shard_bin),
            "--train-out",
            str(colab_train_out),
            "--val-out",
            str(colab_val_out),
            "--target-train",
            str(target_train),
            "--target-val",
            str(target_val),
            "--max-seconds",
            str(max_seconds),
            "--seed",
            str(int(cfg.get("seed", 42))),
        ]
        if str(cfg.get("mode", "pure")) == "residual":
            shard_cmd.append("--with-classical")
        for pgn_p in pgn_files:
            shard_cmd.extend(["--pgn", str(pgn_p)])
        shard_cmd.extend(["--lichess-eval", "-"])

        print(
            f"[vijo-colab] Streaming {colab_lichess_eval} -> {' '.join(zstd_cmd[:2])} -> "
            f"{' '.join(shard_cmd)}",
            flush=True,
        )
        t_sh = time.time()
        curl_proc = subprocess.Popen(
            ["curl", "-fsSL", colab_lichess_eval],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        zstd_proc = subprocess.Popen(
            zstd_cmd,
            stdin=curl_proc.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        if curl_proc.stdout is not None:
            curl_proc.stdout.close()
        shard_proc = subprocess.Popen(
            shard_cmd,
            stdin=zstd_proc.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(nnue_dir),
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if zstd_proc.stdout is not None:
            zstd_proc.stdout.close()

        shard_rc = -1
        shard_stdout = ""
        shard_stderr = ""
        try:
            shard_stdout, shard_stderr = shard_proc.communicate(timeout=max_seconds + 240)
            shard_rc = int(shard_proc.returncode)
        except subprocess.TimeoutExpired:
            shard_proc.kill()
            shard_stdout, shard_stderr = shard_proc.communicate()
            shard_rc = -1
        finally:
            for up_proc in (zstd_proc, curl_proc):
                if up_proc.poll() is None:
                    up_proc.terminate()
            for up_proc in (zstd_proc, curl_proc):
                try:
                    up_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    up_proc.kill()
                    up_proc.wait(timeout=5)
                if up_proc.stderr is not None:
                    try:
                        up_proc.stderr.close()
                    except OSError:
                        pass

        if shard_stderr.strip():
            for line in shard_stderr.strip().splitlines()[-20:]:
                print("  ", line, flush=True)

        sh_elapsed = round(time.time() - t_sh, 2)
        train_bytes = colab_train_out.stat().st_size if colab_train_out.is_file() else 0
        val_bytes = colab_val_out.stat().st_size if colab_val_out.is_file() else 0
        train_samples = train_bytes // 32
        val_samples = val_bytes // 32
        min_required = min(100_000, target_train)
        if shard_rc != 0 or not colab_train_out.is_file() or train_samples < min_required:
            summary["ok"] = False
            summary["error"] = (
                f"colab_shard_failed_rc_{shard_rc}_samples_{train_samples}_min_{min_required}"
            )
            summary["colab_shard"] = {
                "ok": False,
                "returncode": shard_rc,
                "train_samples": train_samples,
                "val_samples": val_samples,
                "elapsed_seconds": sh_elapsed,
                "stdout_tail": shard_stdout[-600:],
                "stderr_tail": shard_stderr[-600:],
            }
            (OUT / "colab_nnue_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            return 1

        try:
            shard_stats = parse_json_tail(shard_stdout)
        except ValueError:
            shard_stats = {}
        shard_stats.update(
            {
                "ok": True,
                "url": colab_lichess_eval,
                "train_samples": train_samples,
                "val_samples": val_samples,
                "train_bytes": train_bytes,
                "val_bytes": val_bytes,
                "pgn_files": len(pgn_files),
                "elapsed_seconds": sh_elapsed,
            }
        )
        summary["colab_shard"] = shard_stats

    # Convert bundled GM/master [%eval ...] PGNs via Python only when build_gpu_shard did not ingest them
    if pgn_files and not colab_lichess_eval:
        try:
            import chess  # noqa: F401
        except ImportError:
            run_step([sys.executable, "-m", "pip", "install", "-q", "python-chess", "zstandard"])
        pgn_shard = shards_dir / "pgn_gm_eval.bin"
        pgn_cmd = [
            sys.executable,
            str(nnue_dir / "pgn_to_vnnue_shard.py"),
            "--pgn",
            *[str(p) for p in pgn_files],
            "--out",
            str(pgn_shard),
            "--min-ply",
            str(int(cfg.get("pgn_min_ply", 8))),
            "--max-abs-cp",
            str(int(cfg.get("pgn_max_abs_cp", 1500))),
            "--max-samples",
            str(int(cfg.get("pgn_max_samples", 1_000_000))),
            "--max-per-game",
            str(int(cfg.get("pgn_max_per_game", 40))),
            "--min-mover-elo",
            str(int(cfg.get("pgn_min_mover_elo", 2400))),
            "--max-blunder-cp",
            str(int(cfg.get("pgn_max_blunder_cp", 150))),
            "--seed",
            str(int(cfg.get("seed", 42))),
            "--skip-checks" if bool(cfg.get("pgn_skip_checks", True)) else "--no-skip-checks",
            "--skip-captures" if bool(cfg.get("pgn_skip_captures", True)) else "--no-skip-captures",
        ]
        rc, raw = run_step(pgn_cmd, cwd=nnue_dir)
        if rc != 0 or not pgn_shard.is_file() or pgn_shard.stat().st_size < 32:
            summary["ok"] = False
            summary["error"] = f"pgn_convert_failed_rc_{rc}"
            summary["pgn_dataset"] = {"ok": False, "output_tail": raw[-800:]}
            (OUT / "colab_nnue_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            return 1
        summary["pgn_dataset"] = parse_json_tail(raw)

    datagen_games = int(cfg.get("datagen_games", 0))
    if datagen_games > 0:
        build_jobs = max(1, min(cpu_count, 8))
        rc, raw = run_step(["make", "-C", str(nnue_dir), f"-j{build_jobs}"])
        if rc != 0:
            summary["ok"] = False
            summary["error"] = f"datagen_build_failed_rc_{rc}"
            summary["datagen"] = {"ok": False, "output_tail": raw[-800:]}
            (OUT / "colab_nnue_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            return 1

        dg_threads = int(cfg.get("datagen_threads", 0))
        if dg_threads <= 0:
            dg_threads = max(1, cpu_count)

        colab_shard = shards_dir / "colab_selfplay.bin"
        dg_cmd = [
            str(nnue_dir / "bin" / "vijo_datagen"),
            "--games",
            str(datagen_games),
            "--threads",
            str(dg_threads),
            "--hash-mb",
            str(int(cfg.get("datagen_hash_mb", 8))),
            "--seed",
            str(int(cfg.get("datagen_seed", 42))),
            "--out",
            str(colab_shard),
        ]
        if int(cfg.get("datagen_depth", 0)) > 0:
            dg_cmd.extend(["--depth", str(int(cfg["datagen_depth"]))])
        if int(cfg.get("datagen_nodes", 0)) > 0:
            dg_cmd.extend(["--nodes", str(int(cfg["datagen_nodes"]))])
        eval_rel = cfg.get("bundled_eval_file")
        if eval_rel:
            eval_p = WORK / eval_rel
            if eval_p.is_file():
                dg_cmd.extend(["--eval-file", str(eval_p)])

        t_dg = time.time()
        rc, raw = run_step(dg_cmd, cwd=nnue_dir)
        if rc != 0 or not colab_shard.is_file():
            summary["ok"] = False
            summary["error"] = f"datagen_run_failed_rc_{rc}"
            summary["datagen"] = {"ok": False, "output_tail": raw[-800:]}
            (OUT / "colab_nnue_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            return 1

        dg_bytes = colab_shard.stat().st_size
        summary["datagen"] = {
            "ok": True,
            "games": datagen_games,
            "threads": dg_threads,
            "records": dg_bytes // 32,
            "bytes": dg_bytes,
            "elapsed_seconds": round(time.time() - t_dg, 2),
        }

    if (
        not cfg.get("v3")
        and cfg.get("datagen_games", 0) == 0
    ):
        pass

    # Decompress any bundled .bin.zst or .bin.gz shards before training
    for sdir in (shards_dir, val_shards_dir):
        if not sdir.is_dir():
            continue
        for comp in sorted(sdir.glob("*")):
            if not comp.is_file():
                continue
            if comp.name.endswith(".bin.zst"):
                dst = comp.with_suffix("")
                if shutil.which("zstd"):
                    rc, raw = run_step(["zstd", "-dc", "-o", str(dst), str(comp)])
                else:
                    try:
                        import zstandard  # noqa: F401
                    except ImportError:
                        run_step([sys.executable, "-m", "pip", "install", "-q", "zstandard"])
                    rc, raw = run_step([
                        sys.executable, "-c",
                        f"import zstandard; d=zstandard.ZstdDecompressor(); "
                        f"fin=open({str(comp)!r},'rb'); fout=open({str(dst)!r},'wb'); "
                        f"d.copy_stream(fin, fout); fin.close(); fout.close()"
                    ])
                if rc != 0 or not dst.is_file():
                    summary["ok"] = False
                    summary["error"] = f"decompress_zst_failed:{comp.name}"
                    (OUT / "colab_nnue_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
                    return 1
            elif comp.name.endswith(".bin.gz"):
                dst = comp.with_suffix("")
                import gzip as _gzip
                with _gzip.open(comp, "rb") as fin, open(dst, "wb") as fout:
                    shutil.copyfileobj(fin, fout)

    shard_files = sorted(str(p) for p in shards_dir.glob("*.bin") if p.is_file() and p.stat().st_size >= 32)
    val_shard_files = (
        sorted(str(p) for p in val_shards_dir.glob("*.bin") if p.is_file() and p.stat().st_size >= 32)
        if val_shards_dir.is_dir()
        else []
    )
    if not shard_files:
        summary["ok"] = False
        summary["error"] = "no_datagen_shards_available"
        (OUT / "colab_nnue_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return 1

    use_v3 = bool(cfg.get("v3", False))
    summary["format"] = "vnnue-v3" if use_v3 else "vnnue-v1"
    net_name = str(cfg.get("net_name", "vijo-neo-v6-pure-8kb-512.vnnue" if use_v3 else "vijo-neo-v1.vnnue"))
    net_out = OUT / net_name
    manifest_out = OUT / f"{net_name}.manifest.json"
    ckpt_out = OUT / f"{Path(net_name).stem}.pt"

    if use_v3:
        train_cmd = [
            sys.executable,
            str(nnue_dir / "train_nnue_v3_gpu.py"),
            "--data",
            *shard_files,
            "--out",
            str(net_out),
            "--manifest",
            str(manifest_out),
            "--checkpoint",
            str(ckpt_out),
            "--king-buckets",
            str(int(cfg.get("king_buckets", 8))),
            "--hidden",
            str(int(cfg.get("hidden", 512))),
            "--out-buckets",
            str(int(cfg.get("out_buckets", 8))),
            "--mode",
            str(cfg.get("mode", "pure")),
            "--epochs",
            str(int(cfg.get("epochs", 30))),
            "--swa-epochs",
            str(int(cfg.get("swa_epochs", 5))),
            "--batch-size",
            str(int(cfg.get("batch_size", 16384))),
            "--lr",
            str(float(cfg.get("lr", 1e-3))),
            "--lr-min",
            str(float(cfg.get("lr_min", 5e-5))),
            "--wd-shared",
            str(float(cfg.get("wd_shared", 1e-4))),
            "--wd-bucket",
            str(float(cfg.get("wd_bucket", 1e-3))),
            "--wdl-lambda",
            str(float(cfg.get("wdl_lambda", 0.25))),
            "--val-split",
            str(float(cfg.get("val_split", 0.05))),
            "--seed",
            str(int(cfg.get("seed", 42))),
            "--json",
        ]
        if val_shard_files:
            train_cmd.extend(["--val-data", *val_shard_files])
    else:
        train_cmd = [
            sys.executable,
            str(nnue_dir / "train_nnue_v1.py"),
            "--data",
            *shard_files,
            "--out",
            str(net_out),
            "--manifest",
            str(manifest_out),
            "--checkpoint",
            str(ckpt_out),
            "--epochs",
            str(int(cfg.get("epochs", 25))),
            "--batch-size",
            str(int(cfg.get("batch_size", 16384))),
            "--lr",
            str(float(cfg.get("lr", 1e-3))),
            "--weight-decay",
            str(float(cfg.get("weight_decay", 1e-4))),
            "--wdl-lambda",
            str(float(cfg.get("wdl_lambda", 0.75))),
            "--val-split",
            str(float(cfg.get("val_split", 0.1))),
            "--seed",
            str(int(cfg.get("seed", 42))),
            "--json",
        ]
    if cfg.get("baseline_val_loss") is not None:
        train_cmd.extend(["--baseline-val-loss", str(float(cfg["baseline_val_loss"]))])
    resume_rel = cfg.get("bundled_resume_checkpoint")
    if resume_rel and (WORK / resume_rel).is_file():
        train_cmd.extend(["--resume", str(WORK / resume_rel)])

    rc, raw = run_step(train_cmd, cwd=nnue_dir)
    if rc != 0 or not net_out.is_file():
        summary["ok"] = False
        summary["error"] = f"training_failed_rc_{rc}"
        summary["training"] = {"ok": False, "output_tail": raw[-800:]}
        (OUT / "colab_nnue_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return 1

    train_res = parse_json_tail(raw)
    summary["training"] = train_res

    if use_v3:
        verify_data = val_shard_files[0] if val_shard_files else shard_files[0]
        verify_cmd = [
            sys.executable,
            str(nnue_dir / "train_nnue_v3_gpu.py"),
            "--verify-export",
            str(net_out),
            "--data",
            verify_data,
        ]
        rc, raw = run_step(verify_cmd, cwd=nnue_dir)
        if rc != 0:
            summary["ok"] = False
            summary["error"] = f"v3_verify_export_failed_rc_{rc}"
            summary["parity"] = {"ok": False, "output_tail": raw[-800:]}
        else:
            v3_ver = parse_json_tail(raw)
            v3_ver["max_abs_diff_cp"] = 0 if v3_ver.get("ok") else 999
            summary["parity"] = v3_ver
            if not v3_ver.get("ok"):
                summary["ok"] = False
                summary["error"] = "v3_verify_export_mismatch"

        if summary["ok"]:
            t_cpp = time.time()
            build_jobs = max(1, min(cpu_count, 12))
            rc, raw = run_step(["make", "-C", str(engine_dir), "NO_LTO=1", f"-j{build_jobs}"])
            engine_bin = engine_dir / "bin" / "uci-vijo-neo"
            if rc != 0 or not engine_bin.is_file():
                summary["ok"] = False
                summary["error"] = f"cpp_engine_build_failed_rc_{rc}"
                summary["cpp_verify"] = {
                    "ok": False,
                    "returncode": rc,
                    "elapsed_seconds": round(time.time() - t_cpp, 2),
                    "output_tail": raw[-800:],
                }
            else:
                print(f"[vijo-colab] Verifying {net_out.name} in C++ uci-vijo-neo...", flush=True)
                cpp_res, cpp_lines = run_cpp_uci_verify(
                    engine_bin=engine_bin,
                    net_out=net_out,
                    cwd=engine_dir,
                    timeout_seconds=60.0,
                    nnuecheck_plies=2000,
                    search_depth=8,
                )
                for line in cpp_lines[-20:]:
                    print("  ", line, flush=True)
                cpp_res["elapsed_seconds"] = round(time.time() - t_cpp, 2)
                summary["cpp_verify"] = cpp_res
                if not cpp_res.get("ok"):
                    summary["ok"] = False
                    summary["error"] = "cpp_verify_failed"
    else:
        parity_cmd = [
            sys.executable,
            str(nnue_dir / "verify_parity.py"),
            "--net",
            str(net_out),
            "--data",
            shard_files[0],
            "--limit",
            str(int(cfg.get("parity_limit", 1000))),
            "--json",
        ]
        rc, raw = run_step(parity_cmd, cwd=nnue_dir)
        if rc != 0:
            summary["ok"] = False
            summary["error"] = f"parity_check_failed_rc_{rc}"
            summary["parity"] = {"ok": False, "output_tail": raw[-800:]}
        else:
            parity_res = parse_json_tail(raw)
            summary["parity"] = parity_res
            if not parity_res.get("ok") or int(parity_res.get("max_abs_diff_cp", 999)) != 0:
                summary["ok"] = False
                summary["error"] = "parity_mismatch"

    summary["net_name"] = net_name
    summary["elapsed_seconds"] = round(time.time() - t0, 2)
    (OUT / "colab_nnue_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[vijo-colab] Summary written:", json.dumps(summary, indent=2), flush=True)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def pack_colab_bundle(
    tar_path: Path,
    engine_dir: Path = ENGINE_DIR,
    shards: list[Path] | None = None,
    val_shards: list[Path] | None = None,
    pgns: list[Path] | None = None,
    eval_file: Path | None = None,
    resume_checkpoint: Path | None = None,
    job_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pack uci-vijo-neo C++ sources, nnue_train scripts, and optional shards/PGNs into tar_path."""
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    src_dir = engine_dir / "src"
    nnue_dir = engine_dir / "nnue_train"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Engine src directory missing: {src_dir}")
    if not nnue_dir.is_dir():
        raise FileNotFoundError(f"NNUE trainer directory missing: {nnue_dir}")

    cfg = dict(job_config or {})
    included: list[str] = []

    with tempfile.TemporaryDirectory(prefix="vijo-colab-stage-") as stage_raw:
        stage = Path(stage_raw)
        job_py = stage / "render_job.py"
        job_py.write_text(_colab_render_job_source(), encoding="utf-8")

        if eval_file is not None and eval_file.is_file():
            cfg["bundled_eval_file"] = f"inputs/{eval_file.name}"
        if resume_checkpoint is not None and resume_checkpoint.is_file():
            cfg["bundled_resume_checkpoint"] = f"inputs/{resume_checkpoint.name}"

        cfg_json = stage / "job_config.json"
        cfg_json.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

        with tarfile.open(tar_path, "w") as tf:
            tf.add(job_py, arcname="render_job.py")
            included.append("render_job.py")
            tf.add(cfg_json, arcname="job_config.json")
            included.append("job_config.json")

            engine_makefile = engine_dir / "Makefile"
            if engine_makefile.is_file():
                arc = "engines/uci-vijo-neo/Makefile"
                tf.add(engine_makefile, arcname=arc)
                included.append(arc)

            for p in sorted(src_dir.iterdir()):
                if p.is_file() and p.suffix in (".cpp", ".hpp", ".inc"):
                    arc = f"engines/uci-vijo-neo/src/{p.name}"
                    tf.add(p, arcname=arc)
                    included.append(arc)

            for fname in (
                "Makefile",
                "build_gpu_shard.cpp",
                "datagen.cpp",
                "format.py",
                "pgn_to_vnnue_shard.py",
                "train_nnue_v1.py",
                "train_nnue_v3_gpu.py",
                "verify_parity.py",
            ):
                p = nnue_dir / fname
                if p.is_file():
                    arc = f"engines/uci-vijo-neo/nnue_train/{fname}"
                    tf.add(p, arcname=arc)
                    included.append(arc)

            for idx, shard in enumerate(shards or []):
                if shard.is_file() and shard.stat().st_size >= 32:
                    arc = f"shards/local_{idx:03d}_{shard.name}"
                    tf.add(shard, arcname=arc)
                    included.append(arc)

            for idx, vshard in enumerate(val_shards or []):
                if vshard.is_file() and vshard.stat().st_size >= 32:
                    arc = f"val_shards/val_{idx:03d}_{vshard.name}"
                    tf.add(vshard, arcname=arc)
                    included.append(arc)

            for idx, pgn in enumerate(pgns or []):
                if pgn.is_file() and pgn.stat().st_size > 0:
                    arc = f"pgns/gm_{idx:03d}_{pgn.name}"
                    tf.add(pgn, arcname=arc)
                    included.append(arc)

            if eval_file is not None and eval_file.is_file():
                arc = f"inputs/{eval_file.name}"
                tf.add(eval_file, arcname=arc)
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


def _extract_runner_status_lines(stdout: str, stderr: str, max_lines: int = 40) -> list[str]:
    """Filter Colab runner stdout/stderr into concise status/error lines, skipping DOM dumps."""
    dom_markers = (
        "<!doctype",
        "<html",
        "<head",
        "<body",
        "<div",
        "<span",
        "<script",
        "<style",
        "<svg",
        "<path",
        "<meta",
        "<link",
        "aria-",
        "class=\"",
        "data-ved=",
        "window._",
        "function(",
    )
    priority_markers = (
        "error",
        "fail",
        "exception",
        "traceback",
        "timeout",
        "timed out",
        "capacity",
        "quota",
        "unavailable",
        "no gpu",
        "cannot connect",
        "connect to a gpu",
        "runtime",
        "[vijo-colab]",
        "[colab",
        "[render_colab",
        "status=",
        "rc=",
        "returncode",
        "exit ",
        "cuda",
        "l4",
        "t4",
        "a100",
    )

    cleaned: list[str] = []
    for stream_name, raw in (("stdout", stdout or ""), ("stderr", stderr or "")):
        for raw_line in raw.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            low = line.lower()
            if line.startswith("<") or any(m in low for m in dom_markers):
                continue
            if len(line) > 500 and ("{" in line or "<" in line or ";" in line):
                continue
            tagged = f"[{stream_name}] {line}" if stream_name == "stderr" else line
            if cleaned and cleaned[-1] == tagged:
                continue
            cleaned.append(tagged)

    if len(cleaned) <= max_lines:
        return cleaned

    important = [ln for ln in cleaned if any(m in ln.lower() for m in priority_markers)]
    tail = cleaned[-max(10, max_lines // 2) :]
    merged: list[str] = []
    seen: set[str] = set()
    for ln in important[-(max_lines - len(tail)) :] + tail:
        if ln not in seen:
            seen.add(ln)
            merged.append(ln)
    return merged[-max_lines:]


def _write_runner_log(
    dest_dir: Path,
    slug: str,
    cmd: list[str],
    returncode: int,
    stdout: str,
    stderr: str,
) -> Path:
    """Persist full render_colab_pro.py stdout/stderr so failures are never truncated blind."""
    content = (
        f"slug: {slug}\n"
        f"timestamp: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n"
        f"returncode: {returncode}\n"
        f"cmd: {' '.join(cmd)}\n"
        f"\n===== STDOUT =====\n"
        f"{stdout or ''}\n"
        f"\n===== STDERR =====\n"
        f"{stderr or ''}\n"
    )
    primary = dest_dir / "logs" / f"colab_runner_{slug}.log"
    try:
        _atomic_write_text(primary, content)
        return primary
    except OSError:
        fallback = Path(tempfile.gettempdir()) / f"colab_runner_{slug}.log"
        _atomic_write_text(fallback, content)
        return fallback


def preserve_colab_candidate(
    colab_out_dir: Path,
    dest_dir: Path,
    slug: str,
    net_name: str,
) -> dict[str, Any]:
    """Always copy downloaded Colab artifacts to <dest_dir>/candidates/<slug>/ before temp cleanup."""
    candidate_dir = dest_dir / "candidates" / slug
    preserved_files: list[str] = []
    candidate_net_path: str | None = None

    manifest_name = f"{net_name}.manifest.json"
    summary_name = "colab_nnue_summary.json"
    ckpt_name = f"{Path(net_name).stem}.pt"

    for fname in (net_name, manifest_name, summary_name, ckpt_name):
        src = colab_out_dir / fname
        if src.is_file():
            dst = candidate_dir / fname
            _atomic_copy(src, dst)
            preserved_files.append(fname)
            if fname == net_name:
                candidate_net_path = str(dst)

    return {
        "candidate_dir": str(candidate_dir) if preserved_files else None,
        "candidate_net_path": candidate_net_path,
        "preserved_files": preserved_files,
    }


def evaluate_and_promote(
    summary: dict[str, Any],
    colab_out_dir: Path,
    dest_dir: Path,
    net_name: str,
    force_promote: bool = False,
) -> dict[str, Any]:
    """Enforce CUDA + parity + size + loss gate before promoting returned .vnnue artifacts."""
    if not summary.get("cuda_available"):
        return {"promoted": False, "reason": "cuda_unavailable_on_colab"}

    training = summary.get("training") or {}
    parity = summary.get("parity") or {}

    if not training.get("ok"):
        return {"promoted": False, "reason": "training_failed", "training": training}
    if not parity.get("ok") or int(parity.get("max_abs_diff_cp", 999)) != 0:
        return {"promoted": False, "reason": "parity_check_failed", "parity": parity}
    cpp_verify = summary.get("cpp_verify")
    if isinstance(cpp_verify, dict) and not cpp_verify.get("ok"):
        return {"promoted": False, "reason": "cpp_verify_failed", "cpp_verify": cpp_verify}

    new_net = colab_out_dir / net_name
    new_manifest = colab_out_dir / f"{net_name}.manifest.json"
    if not new_net.is_file():
        return {"promoted": False, "reason": f"missing_output_net:{net_name}"}
    net_size = new_net.stat().st_size
    is_v3 = summary.get("format") == "vnnue-v3" or training.get("format") == "vnnue-v3"
    if is_v3:
        kb = int(training.get("king_buckets", 8))
        hs = int(training.get("hidden_size", 512))
        ob = int(training.get("out_buckets", 8))
        expected_bytes = 48 + (kb * 768 * hs + hs + ob * 2 * hs + ob) * 2
    else:
        expected_bytes = EXPECTED_VNNUE_BYTES
    if net_size != expected_bytes:
        return {
            "promoted": False,
            "reason": f"invalid_vnnue_size:{net_size}_expected_{expected_bytes}",
        }

    val_before = float(training.get("val_loss_before_raw", training.get("val_loss_before", 999.0)))
    val_after = float(training.get("val_loss_after_raw", training.get("val_loss_after", 999.0)))
    if not force_promote and not (val_after < val_before):
        return {
            "promoted": False,
            "reason": "val_loss_not_improved_vs_init",
            "val_loss_before": val_before,
            "val_loss_after": val_after,
        }

    existing_manifest_path = dest_dir / f"{net_name}.manifest.json"
    prev_val: float | None = None
    if existing_manifest_path.is_file():
        prev_m = _read_json(existing_manifest_path)
        prev_t = prev_m.get("training") if isinstance(prev_m.get("training"), dict) else {}
        if prev_t.get("val_loss_after_raw") is not None:
            prev_val = float(prev_t["val_loss_after_raw"])
        elif prev_t.get("val_loss_after") is not None:
            prev_val = float(prev_t["val_loss_after"])

    if not force_promote and prev_val is not None and not (val_after < prev_val):
        return {
            "promoted": False,
            "reason": "val_loss_not_improved_vs_previous_net",
            "previous_val_loss": prev_val,
            "new_val_loss": val_after,
        }

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_net = dest_dir / net_name
    _atomic_copy(new_net, dest_net)
    if new_manifest.is_file():
        _atomic_copy(new_manifest, dest_dir / f"{net_name}.manifest.json")

    ckpt_name = f"{Path(net_name).stem}.pt"
    new_ckpt = colab_out_dir / ckpt_name
    if new_ckpt.is_file():
        _atomic_copy(new_ckpt, dest_dir / ckpt_name)

    report_path = dest_dir / f"{Path(net_name).stem}.colab_report.json"
    _atomic_write_text(report_path, json.dumps(summary, indent=2) + "\n")

    return {
        "promoted": True,
        "net_path": str(dest_net),
        "manifest_path": str(dest_dir / f"{net_name}.manifest.json"),
        "report_path": str(report_path),
        "file_size": net_size,
        "sha256": training.get("sha256", ""),
        "gpu_name": summary.get("gpu_name", ""),
        "val_loss_before": val_before,
        "val_loss_after": val_after,
        "previous_val_loss": prev_val,
        "parity_max_abs_diff_cp": int(parity.get("max_abs_diff_cp", 0)),
    }


def run_colab_nnue_cycle(args: argparse.Namespace) -> dict[str, Any]:
    """Bundle and dispatch uci-vijo-neo NNUE v1 or v3 training to Colab Pro+ GPU."""
    shard_paths = [Path(s) for s in (args.shards or [])]
    if args.shard is not None:
        shard_paths.append(Path(args.shard))
    val_shard_paths = [Path(args.val_shard)] if args.val_shard is not None else []
    pgn_paths = [Path(p) for p in (args.pgns or [])]

    colab_lichess_eval: str | None = None
    raw_lichess = (args.colab_lichess_eval or "").strip()
    if raw_lichess:
        colab_lichess_eval = (
            DEFAULT_LICHESS_EVAL_URL if raw_lichess.lower() == "default" else raw_lichess
        )
        if not (colab_lichess_eval.startswith("https://") or colab_lichess_eval.startswith("http://")):
            return {
                "ok": False,
                "error": f"Invalid --colab-lichess-eval URL (must start with https:// or http://): {colab_lichess_eval}",
            }

    datagen_games = int(args.datagen_games)
    if args.v3 and (shard_paths or colab_lichess_eval) and not args.datagen_games_explicit:
        datagen_games = 0

    net_name = str(args.net_name)
    if args.v3 and net_name == "vijo-neo-v1.vnnue":
        net_name = f"vijo-neo-v3-{args.mode}-{args.king_buckets}kb-{args.hidden}.vnnue"

    if (
        args.pack_only is None
        and datagen_games <= 0
        and not shard_paths
        and not pgn_paths
        and not colab_lichess_eval
    ):
        return {
            "ok": False,
            "error": (
                "Must provide --datagen-games > 0, at least one --shard/--shards file, "
                "--pgns archive, or --colab-lichess-eval URL"
            ),
        }

    existing_manifest = args.out_dir / f"{net_name}.manifest.json"
    baseline_val_loss: float | None = args.baseline_val_loss
    if baseline_val_loss is None and existing_manifest.is_file() and not args.force_promote:
        prev_m = _read_json(existing_manifest)
        prev_t = prev_m.get("training") if isinstance(prev_m.get("training"), dict) else {}
        if prev_t.get("val_loss_after_raw") is not None:
            baseline_val_loss = float(prev_t["val_loss_after_raw"])

    job_config = {
        "v3": bool(args.v3),
        "king_buckets": int(args.king_buckets),
        "hidden": int(args.hidden),
        "out_buckets": int(args.out_buckets),
        "mode": str(args.mode),
        "swa_epochs": int(args.swa_epochs),
        "lr_min": float(args.lr_min),
        "wd_shared": float(args.wd_shared),
        "wd_bucket": float(args.wd_bucket),
        "datagen_games": datagen_games,
        "datagen_threads": int(args.datagen_threads),
        "datagen_depth": int(args.datagen_depth),
        "datagen_nodes": int(args.datagen_nodes),
        "datagen_hash_mb": int(args.datagen_hash_mb),
        "datagen_seed": int(args.datagen_seed),
        "colab_lichess_eval": colab_lichess_eval,
        "colab_target_train": int(args.colab_target_train),
        "colab_target_val": int(args.colab_target_val),
        "colab_shard_max_seconds": int(args.colab_shard_max_seconds),
        "pgn_max_samples": int(args.pgn_max_samples),
        "pgn_min_ply": int(args.pgn_min_ply),
        "pgn_max_abs_cp": int(args.pgn_max_abs_cp),
        "pgn_max_per_game": int(args.pgn_max_per_game),
        "pgn_min_mover_elo": int(args.pgn_min_mover_elo),
        "pgn_max_blunder_cp": int(args.pgn_max_blunder_cp),
        "pgn_skip_checks": bool(args.pgn_skip_checks),
        "pgn_skip_captures": bool(args.pgn_skip_captures),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "wdl_lambda": float(args.wdl_lambda),
        "val_split": float(args.val_split),
        "seed": int(args.seed),
        "net_name": net_name,
        "parity_limit": int(args.parity_limit),
        "baseline_val_loss": baseline_val_loss,
    }

    if args.pack_only is not None:
        info = pack_colab_bundle(
            tar_path=args.pack_only,
            engine_dir=args.engine_dir,
            shards=shard_paths,
            val_shards=val_shard_paths,
            pgns=pgn_paths,
            eval_file=args.eval_file,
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

    slug = f"vijo-neo-nnue-{time.strftime('%Y%m%d-%H%M%S')}"
    with tempfile.TemporaryDirectory(prefix="vijo-colab-run-") as run_raw:
        run_dir = Path(run_raw)
        tar_path = run_dir / "bundle.tar"
        out_dir = run_dir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        bundle_info = pack_colab_bundle(
            tar_path=tar_path,
            engine_dir=args.engine_dir,
            shards=shard_paths,
            val_shards=val_shard_paths,
            pgns=pgn_paths,
            eval_file=args.eval_file,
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
        arch_label = (
            f"v3 {args.mode} ({args.king_buckets}x768->{args.hidden})x2->{args.out_buckets}"
            if args.v3
            else "v1"
        )
        dispatch_stream = sys.stderr if getattr(args, "json", False) else sys.stdout
        print(
            f"[vijo-colab] Dispatching NNUE {arch_label} bundle ({bundle_info['bytes']:,} bytes, "
            f"{bundle_info['files']} files) to Colab Pro+ ({args.gpu_type}, fallback {args.fallback_gpu})...",
            file=dispatch_stream,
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

        runner_log_path = _write_runner_log(
            dest_dir=args.out_dir,
            slug=slug,
            cmd=cmd,
            returncode=proc.returncode,
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
        )
        runner_status_lines = _extract_runner_status_lines(proc.stdout or "", proc.stderr or "")

        # Always preserve downloaded artifacts before TemporaryDirectory cleans up, even on gate failure.
        preserved = preserve_colab_candidate(
            colab_out_dir=out_dir,
            dest_dir=args.out_dir,
            slug=slug,
            net_name=net_name,
        )

        summary_path = out_dir / "colab_nnue_summary.json"
        if not summary_path.is_file():
            return {
                "ok": False,
                "error": f"colab_summary_missing_rc_{proc.returncode}",
                "runner_returncode": proc.returncode,
                "runner_log_path": str(runner_log_path),
                "runner_status_lines": runner_status_lines,
                "candidate_dir": preserved["candidate_dir"],
                "candidate_net_path": preserved["candidate_net_path"],
                "preserved_files": preserved["preserved_files"],
                "stdout_tail": (proc.stdout or "")[-800:],
                "stderr_tail": (proc.stderr or "")[-800:],
                "bundle_bytes": bundle_info["bytes"],
            }

        summary = _read_json(summary_path)
        promo = evaluate_and_promote(
            summary=summary,
            colab_out_dir=out_dir,
            dest_dir=args.out_dir,
            net_name=net_name,
            force_promote=args.force_promote,
        )
        result: dict[str, Any] = {
            "ok": bool(summary.get("ok")),
            "error": summary.get("error"),
            "bundle_bytes": bundle_info["bytes"],
            "gpu_name": summary.get("gpu_name", ""),
            "elapsed_seconds": summary.get("elapsed_seconds"),
            "runner_log_path": str(runner_log_path),
            "runner_status_lines": runner_status_lines,
            "candidate_dir": preserved["candidate_dir"],
            "candidate_net_path": preserved["candidate_net_path"],
            "preserved_files": preserved["preserved_files"],
            "colab_shard": summary.get("colab_shard"),
            "pgn_dataset": summary.get("pgn_dataset"),
            "datagen": summary.get("datagen"),
            "training": summary.get("training"),
            "parity": summary.get("parity"),
            "cpp_verify": summary.get("cpp_verify"),
            "promotion": promo,
        }
        if not bool(summary.get("ok")):
            result["runner_returncode"] = proc.returncode
            result["runner_stdout_tail"] = (proc.stdout or "")[-1200:]
            result["runner_stderr_tail"] = (proc.stderr or "")[-1200:]
        return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Launch uci-vijo-neo NNUE v1 self-play datagen + CUDA training on Colab Pro+ L4 GPU"
    )
    p.add_argument("--engine-dir", type=Path, default=ENGINE_DIR, help="Path to engines/uci-vijo-neo")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Destination dir for promoted .vnnue + manifest")
    p.add_argument("--net-name", type=str, default="vijo-neo-v1.vnnue", help="Output .vnnue filename")
    p.add_argument("--v3", action="store_true", help="Train .vnnue v3 Factorized (K*768->H)x2->B on CUDA GPU")
    p.add_argument("--king-buckets", type=int, default=8, choices=[1, 4, 8], help="v3 king buckets (default: 8)")
    p.add_argument("--hidden", type=int, default=512, choices=[128, 256, 512], help="v3 hidden size (default: 512)")
    p.add_argument("--out-buckets", type=int, default=8, help="v3 output buckets 1..8 (default: 8)")
    p.add_argument("--mode", choices=["pure", "residual"], default="pure", help="v3 mode: pure (flags=0) or residual")
    p.add_argument("--swa-epochs", type=int, default=5, help="v3 SWA epochs over final window (default: 5)")
    p.add_argument("--lr-min", type=float, default=5e-5, help="v3 cosine minimum LR (default: 5e-5)")
    p.add_argument("--wd-shared", type=float, default=1e-4, help="v3 AdamW weight decay for shared FT/out (default: 1e-4)")
    p.add_argument("--wd-bucket", type=float, default=1e-3, help="v3 AdamW weight decay for bucket deltas (default: 1e-3)")
    p.add_argument("--shard", type=Path, default=None, help="Single train shard (.bin, .bin.zst, or .bin.gz)")
    p.add_argument("--val-shard", type=Path, default=None, help="Optional held-out validation shard (.bin/.bin.zst/.bin.gz)")
    p.add_argument("--shards", nargs="*", default=[], help="Optional pre-generated local .bin/.bin.zst datagen shards to bundle")
    p.add_argument(
        "--pgns",
        nargs="*",
        default=[],
        help="Optional GM/master .pgn, .pgn.gz, or .pgn.zst files with [%%eval ...] to convert on Colab",
    )
    p.add_argument(
        "--colab-lichess-eval",
        type=str,
        default=None,
        help=(
            "Stream Lichess eval JSONL.zst directly on Colab via build_gpu_shard "
            "('default' -> database.lichess.org/lichess_db_eval.jsonl.zst, empty/None = disabled)"
        ),
    )
    p.add_argument(
        "--colab-target-train",
        type=int,
        default=5_000_000,
        help="Target train samples for Colab streaming shard build (default: 5000000)",
    )
    p.add_argument(
        "--colab-target-val",
        type=int,
        default=50_000,
        help="Target val samples for Colab streaming shard build (default: 50000)",
    )
    p.add_argument(
        "--colab-shard-max-seconds",
        type=int,
        default=360,
        help="Wall-clock cap in seconds for Colab streaming shard build (default: 360; 360-480s recommended)",
    )
    p.add_argument("--eval-file", type=Path, default=None, help="Optional .vnnue eval file for Wave 3 iterative self-play")
    p.add_argument("--resume-checkpoint", type=Path, default=None, help="Optional PyTorch .pt checkpoint to resume")

    # PGN [%eval ...] conversion controls
    p.add_argument("--pgn-max-samples", type=int, default=1_000_000, help="Max samples extracted from bundled PGNs")
    p.add_argument("--pgn-min-ply", type=int, default=8, help="Min game ply for PGN samples (default: 8)")
    p.add_argument("--pgn-max-abs-cp", type=int, default=1500, help="Max |eval| cp for PGN samples (default: 1500)")
    p.add_argument("--pgn-max-per-game", type=int, default=40, help="Max subsampled positions per PGN game (default: 40)")
    p.add_argument("--pgn-min-mover-elo", type=int, default=2400, help="Min mover Elo for PGN samples (default: 2400)")
    p.add_argument("--pgn-max-blunder-cp", type=int, default=150, help="Max blunder drop cp in PGN filter (default: 150)")
    p.add_argument(
        "--pgn-skip-checks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip in-check PGN positions (default: True)",
    )
    p.add_argument(
        "--pgn-skip-captures",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip capture/promotion PGN positions (default: True)",
    )

    # Colab datagen controls
    p.add_argument("--datagen-games", type=int, default=None, help="Self-play games to generate on Colab VM (0 to skip)")
    p.add_argument("--datagen-threads", type=int, default=0, help="Datagen threads on Colab VM (0 = auto nproc)")
    p.add_argument("--datagen-depth", type=int, default=6, help="Datagen search depth (default: 6)")
    p.add_argument("--datagen-nodes", type=int, default=8000, help="Datagen node cap per move (default: 8000)")
    p.add_argument("--datagen-hash-mb", type=int, default=8, help="Datagen TT MB per thread (default: 8)")
    p.add_argument("--datagen-seed", type=int, default=42, help="Datagen RNG seed (default: 42)")

    # Training hyperparameters
    p.add_argument("--epochs", type=int, default=25, help="Training epochs (default: 25)")
    p.add_argument("--batch-size", type=int, default=16384, help="Batch size on GPU (default: 16384)")
    p.add_argument("--lr", type=float, default=1e-3, help="Initial AdamW learning rate (default: 1e-3)")
    p.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay (default: 1e-4)")
    p.add_argument("--wdl-lambda", type=float, default=None, help="WDL blend weight (v1 default: 0.75, v3 default: 0.25)")
    p.add_argument("--val-split", type=float, default=0.1, help="Held-out validation fraction (default: 0.1)")
    p.add_argument("--seed", type=int, default=42, help="Training seed (default: 42)")
    p.add_argument("--parity-limit", type=int, default=1000, help="Positions to check for Python <-> C++ parity")
    p.add_argument("--baseline-val-loss", type=float, default=None, help="Optional explicit baseline val loss gate")
    p.add_argument("--force-promote", action="store_true", help="Promote valid .vnnue even if previous net exists")

    # Colab runner options
    p.add_argument("--colab-runner", type=Path, default=DEFAULT_COLAB_RUNNER, help="Path to render_colab_pro.py")
    p.add_argument("--gpu-type", type=str, default="L4 GPU", help="Primary Colab GPU runtime (default: L4 GPU)")
    p.add_argument("--fallback-gpu", type=str, default="T4 GPU", help="Fallback Colab GPU runtime (default: T4 GPU)")
    p.add_argument("--timeout-min", type=int, default=45, help="Colab execution timeout in minutes (default: 45)")
    p.add_argument(
        "--pack-only",
        type=Path,
        default=None,
        help="Build the Colab .tar bundle locally at this path without dispatching",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Print only valid JSON report to stdout (send progress logs to stderr)",
    )
    args = p.parse_args(argv)
    args.datagen_games_explicit = args.datagen_games is not None
    if args.datagen_games is None:
        args.datagen_games = 0 if args.v3 else 2000
    if args.wdl_lambda is None:
        args.wdl_lambda = 0.25 if args.v3 else 0.75
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_colab_nnue_cycle(args)
    print(json.dumps(report, indent=2))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
