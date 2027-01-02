#!/usr/bin/env python3
"""Fast CPU C++17 OpenMP + AVX2 NNUE v3 trainer wrapper for uci-vijo-neo.

Auto-compiles tools/vijo_nnue_train_cpp.cpp (cached by source SHA-256), streams
one or more .tsv.zst / .tsv.gz / .tsv / .bin / .vcache / .pgn* inputs into the
C++ trainer under nice -n 10 (default --threads 3), verifies the exported
.vnnue with uci-vijo-neo `nnuecheck 10000` (unbuffered binary os.read + select),
preserves candidate artifacts cleanly, and emits a JSON summary.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import select
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = REPO_ROOT / "engines" / "uci-vijo-neo"
DEFAULT_OUT_DIR = ENGINE_DIR / "nets"
CPP_SOURCE = Path(__file__).resolve().parent / "vijo_nnue_train_cpp.cpp"
DEFAULT_BUILD_CACHE = Path(tempfile.gettempdir()) / "vijo_nnue_train_cpp_cache"
_NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)

HEADER_V3_BYTES = 48
INPUT_SIZE = 768
QA = 255
QB = 64


def expected_vnnue_v3_bytes(king_buckets: int, hidden_size: int, out_buckets: int) -> int:
    payload_i16 = (
        king_buckets * INPUT_SIZE * hidden_size
        + hidden_size
        + out_buckets * 2 * hidden_size
        + out_buckets
    )
    return HEADER_V3_BYTES + payload_i16 * 2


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


def _log(msg: str, json_mode: bool) -> None:
    stream = sys.stderr if json_mode else sys.stdout
    print(msg, file=stream, flush=True)


def compile_cpp_trainer(
    src_path: Path = CPP_SOURCE,
    cache_dir: Path = DEFAULT_BUILD_CACHE,
    cxx: str = "g++",
    extra_flags: list[str] | None = None,
    force_rebuild: bool = False,
    json_mode: bool = False,
    engine_dir: Path = ENGINE_DIR,
    link_engine_eval: bool = True,
) -> Path:
    """Compile vijo_nnue_train_cpp.cpp into a source-hash-cached binary.

    When link_engine_eval is True, links engines/uci-vijo-neo/src/{bitboard,zobrist,
    position,movegen,eval}.cpp directly under -DVIJO_TRAINER_LINK_ENGINE_EVAL so
    --mode residual computes uci-vijo-neo's exact classical eval with 0 cp drift.
    """
    if not src_path.is_file():
        raise FileNotFoundError(f"C++ trainer source missing: {src_path}")

    engine_src_dir = engine_dir / "src"
    engine_cpp_names = ["bitboard.cpp", "zobrist.cpp", "position.cpp", "movegen.cpp", "eval.cpp"]
    engine_srcs: list[Path] = []
    engine_hash_files: list[Path] = []
    if link_engine_eval:
        engine_srcs = [engine_src_dir / name for name in engine_cpp_names]
        missing = [str(p) for p in engine_srcs if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Engine classical eval sources missing: {', '.join(missing)}")
        engine_hash_files = sorted(
            [*engine_srcs, *engine_src_dir.glob("*.hpp"), engine_src_dir / "eval_weights.inc"],
            key=lambda p: p.name,
        )
        engine_hash_files = [p for p in engine_hash_files if p.is_file()]

    std_flag = "-std=c++20" if link_engine_eval else "-std=c++17"
    flags = ["-O3", "-march=native", "-fopenmp", std_flag, "-Wall", "-Wextra", "-Werror"]
    if link_engine_eval:
        flags.extend(["-DVIJO_TRAINER_LINK_ENGINE_EVAL", f"-I{engine_src_dir}"])
    if extra_flags:
        flags.extend(extra_flags)

    h = hashlib.sha256()
    h.update(src_path.read_bytes())
    h.update(b"\0")
    for ep in engine_hash_files:
        h.update(ep.name.encode("utf-8"))
        h.update(b"\0")
        h.update(ep.read_bytes())
        h.update(b"\0")
    h.update(cxx.encode("utf-8"))
    h.update(b"\0")
    h.update(" ".join(flags).encode("utf-8"))
    key = h.hexdigest()[:16]

    cache_dir.mkdir(parents=True, exist_ok=True)
    ext = ".exe" if sys.platform == "win32" else ""
    bin_path = cache_dir / f"vijo_nnue_train_cpp_{key}{ext}"
    if bin_path.is_file() and not force_rebuild:
        return bin_path

    tmp_bin = cache_dir / f"vijo_nnue_train_cpp_{key}.{os.getpid()}.tmp{ext}"
    cmd = [cxx, *flags, str(src_path), *(str(p) for p in engine_srcs), "-o", str(tmp_bin)]
    _log(f"[vijo-nnue-cpu] Compiling C++ trainer: {' '.join(cmd)}", json_mode)
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_NO_WIN,
    )
    if proc.returncode != 0 or not tmp_bin.is_file():
        try:
            tmp_bin.unlink(missing_ok=True)
        except OSError:
            pass
        raise RuntimeError(
            f"C++ trainer compile failed (rc={proc.returncode}):\n{(proc.stdout or '')[-1500:]}"
        )
    os.replace(tmp_bin, bin_path)
    return bin_path


def ensure_uci_engine_binary(
    engine_dir: Path,
    explicit_bin: Path | None = None,
    build_jobs: int = 3,
    json_mode: bool = False,
) -> Path:
    """Locate or compile engines/uci-vijo-neo/bin/uci-vijo-neo."""
    if explicit_bin is not None:
        if explicit_bin.is_file():
            return explicit_bin
        raise FileNotFoundError(f"Explicit --engine-bin not found: {explicit_bin}")

    ext = ".exe" if sys.platform == "win32" else ""
    candidates = [
        engine_dir / "bin" / f"uci-vijo-neo{ext}",
        REPO_ROOT / "engines" / "uci-vijo-neo" / "bin" / f"uci-vijo-neo{ext}",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand

    _log(f"[vijo-nnue-cpu] Building uci-vijo-neo (NO_LTO=1 -j{build_jobs})...", json_mode)
    proc = subprocess.run(
        ["make", "-C", str(engine_dir), "NO_LTO=1", f"-j{max(1, build_jobs)}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_NO_WIN,
    )
    built = engine_dir / "bin" / f"uci-vijo-neo{ext}"
    if proc.returncode != 0 or not built.is_file():
        raise RuntimeError(
            f"uci-vijo-neo build failed (rc={proc.returncode}):\n{(proc.stdout or '')[-1200:]}"
        )
    return built


def run_cpp_uci_verify(
    engine_bin: Path,
    net_out: Path,
    cwd: Path,
    timeout_seconds: float = 90.0,
    nnuecheck_plies: int = 10000,
    search_depth: int = 8,
) -> tuple[dict[str, Any], list[str]]:
    """Verify a .vnnue file in C++ uci-vijo-neo using unbuffered binary os.read + select."""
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
        creationflags=_NO_WIN,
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

    def _parse_int_field(line: str, key: str, default: int = -1) -> int:
        m = re.search(rf"\b{re.escape(key)}=(-?\d+)", line)
        return int(m.group(1)) if m else default

    max_acc_diff = _parse_int_field(nnuecheck_line, "max_acc_diff", -1)
    max_cp_diff = _parse_int_field(nnuecheck_line, "max_cp_diff", -1)
    plies_checked = _parse_int_field(nnuecheck_line, "plies", 0)
    nnuecheck_ok = (
        ("status=PASS" in nnuecheck_line)
        and (max_acc_diff == 0)
        and (max_cp_diff == 0)
        and (plies_checked >= nnuecheck_plies)
    )
    move_ok = bool(bestmove) and bestmove not in ("0000", "(none)") and 4 <= len(bestmove) <= 5
    cpp_ok = (eng_rc == 0) and (not load_failed) and (not timed_out) and nnuecheck_ok and move_ok
    result: dict[str, Any] = {
        "ok": cpp_ok,
        "returncode": eng_rc,
        "nnuecheck": nnuecheck_line,
        "plies_checked": plies_checked,
        "max_acc_diff": max_acc_diff,
        "max_cp_diff": max_cp_diff,
        "bestmove": bestmove,
        "load_failed": load_failed,
        "timed_out": timed_out,
        "verify_seconds": round(time.time() - t_start, 2),
    }
    if not cpp_ok:
        result["output_tail"] = "\n".join(cpp_lines[-25:])
    return result, cpp_lines


def _is_pgn_file(path: Path) -> bool:
    low = path.name.lower()
    return low.endswith(".pgn") or low.endswith(".pgn.gz") or low.endswith(".pgn.zst")


def _is_compressed_tsv(path: Path) -> bool:
    low = path.name.lower()
    return (
        low.endswith(".tsv.zst")
        or low.endswith(".tsv.gz")
        or low.endswith(".epd.zst")
        or low.endswith(".epd.gz")
        or low.endswith(".txt.zst")
        or low.endswith(".txt.gz")
    )


def _decompress_to_file(src: Path, dst: Path) -> None:
    low = src.name.lower()
    if low.endswith(".zst"):
        zstd_cmd = ["zstdcat", str(src)] if shutil.which("zstdcat") else (
            ["zstd", "-dc", str(src)] if shutil.which("zstd") else None
        )
        if zstd_cmd:
            with open(dst, "wb") as fout:
                proc = subprocess.run(zstd_cmd, stdout=fout, stderr=subprocess.PIPE, creationflags=_NO_WIN)
            if proc.returncode != 0:
                raise RuntimeError(f"zstd decompress failed for {src}: {proc.stderr.decode(errors='replace')}")
            return
        import zstandard

        with open(src, "rb") as fin, open(dst, "wb") as fout:
            zstandard.ZstdDecompressor().copy_stream(fin, fout)
    elif low.endswith(".gz"):
        with gzip.open(src, "rb") as fin, open(dst, "wb") as fout:
            shutil.copyfileobj(fin, fout)
    else:
        raise ValueError(f"Unsupported compressed suffix: {src}")


def _convert_pgns_to_bin(
    pgn_files: list[Path],
    work_dir: Path,
    engine_dir: Path,
    max_positions: int,
    max_abs_cp: int,
    min_ply: int,
    min_elo: int,
    seed: int,
    json_mode: bool,
) -> list[Path]:
    """Convert .pgn/.pgn.gz/.pgn.zst files to 32-byte .bin shards via build_gpu_shard (or fallback)."""
    nnue_dir = engine_dir / "nnue_train"
    shard_bin = nnue_dir / "bin" / "build_gpu_shard"
    if not shard_bin.is_file() and (nnue_dir / "Makefile").is_file() and (nnue_dir / "build_gpu_shard.cpp").is_file():
        _log("[vijo-nnue-cpu] Building build_gpu_shard for fast PGN extraction...", json_mode)
        proc = subprocess.run(
            ["make", "-C", str(nnue_dir), "-j3", "shard"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_NO_WIN,
        )
        if proc.returncode != 0:
            _log(f"[vijo-nnue-cpu] build_gpu_shard build failed, using Python fallback", json_mode)

    train_bin = work_dir / "pgn_train.bin"
    val_bin = work_dir / "pgn_val.bin"
    target_total = max_positions if max_positions > 0 else 2_000_000
    target_val = max(1000, min(50_000, target_total // 20))
    target_train = max(1000, target_total - target_val)

    if shard_bin.is_file():
        cmd = [
            str(shard_bin),
            "--train-out",
            str(train_bin),
            "--val-out",
            str(val_bin),
            "--target-train",
            str(target_train),
            "--target-val",
            str(target_val),
            "--pgn-max-samples",
            str(target_total),
            "--pgn-min-ply",
            str(min_ply),
            "--pgn-min-elo",
            str(min_elo),
            "--max-abs-cp",
            str(max_abs_cp if max_abs_cp > 0 else 2000),
            "--seed",
            str(seed),
        ]
        for p in pgn_files:
            cmd.extend(["--pgn", str(p)])
        _log(f"[vijo-nnue-cpu] Extracting {len(pgn_files)} PGN(s) via build_gpu_shard...", json_mode)
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_NO_WIN,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"build_gpu_shard failed (rc={proc.returncode}): {(proc.stderr or proc.stdout or '')[-1000:]}"
            )
        out_bins = [p for p in (train_bin, val_bin) if p.is_file() and p.stat().st_size >= 32]
        if not out_bins:
            raise RuntimeError("build_gpu_shard produced 0 positions from PGN inputs")
        return out_bins

    # Python fallback via pgn_to_vnnue_shard.py
    py_conv = nnue_dir / "pgn_to_vnnue_shard.py"
    if not py_conv.is_file():
        raise FileNotFoundError(f"PGN converter missing: {py_conv}")
    cmd = [
        sys.executable,
        str(py_conv),
        "--pgn",
        *[str(p) for p in pgn_files],
        "--out",
        str(train_bin),
        "--max-samples",
        str(target_total),
        "--min-ply",
        str(min_ply),
        "--min-mover-elo",
        str(min_elo),
        "--max-abs-cp",
        str(max_abs_cp if max_abs_cp > 0 else 2000),
        "--seed",
        str(seed),
    ]
    _log(f"[vijo-nnue-cpu] Extracting {len(pgn_files)} PGN(s) via pgn_to_vnnue_shard.py...", json_mode)
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_NO_WIN,
    )
    if proc.returncode != 0 or not train_bin.is_file() or train_bin.stat().st_size < 32:
        raise RuntimeError(f"pgn_to_vnnue_shard.py failed (rc={proc.returncode}): {(proc.stdout or '')[-1000:]}")
    return [train_bin]


def _stream_compressed_tsvs_to_pipe(files: list[Path], dst_pipe: Any, errors: list[str]) -> None:
    """Stream one or more .tsv.zst / .tsv.gz files sequentially into C++ trainer stdin."""
    try:
        for src in files:
            low = src.name.lower()
            if low.endswith(".zst"):
                zstd_cmd = ["zstdcat", str(src)] if shutil.which("zstdcat") else (
                    ["zstd", "-dc", str(src)] if shutil.which("zstd") else None
                )
                if zstd_cmd:
                    sub = subprocess.Popen(
                        zstd_cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        creationflags=_NO_WIN,
                    )
                    assert sub.stdout is not None
                    try:
                        while True:
                            chunk = sub.stdout.read(262144)
                            if not chunk:
                                break
                            dst_pipe.write(chunk)
                    except BrokenPipeError:
                        sub.terminate()
                        sub.wait(timeout=5)
                        return
                    finally:
                        sub.stdout.close()
                    rc = sub.wait()
                    err_txt = sub.stderr.read().decode("utf-8", errors="replace") if sub.stderr else ""
                    if sub.stderr:
                        sub.stderr.close()
                    if rc != 0:
                        errors.append(f"zstdcat rc={rc} on {src}: {err_txt.strip()}")
                        return
                else:
                    import zstandard

                    try:
                        with open(src, "rb") as fin:
                            zstandard.ZstdDecompressor().copy_stream(fin, dst_pipe)
                    except BrokenPipeError:
                        return
            elif low.endswith(".gz"):
                gzip_cmd = ["gzip", "-dc", str(src)] if shutil.which("gzip") else None
                if gzip_cmd:
                    sub = subprocess.Popen(
                        gzip_cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        creationflags=_NO_WIN,
                    )
                    assert sub.stdout is not None
                    try:
                        while True:
                            chunk = sub.stdout.read(262144)
                            if not chunk:
                                break
                            dst_pipe.write(chunk)
                    except BrokenPipeError:
                        sub.terminate()
                        sub.wait(timeout=5)
                        return
                    finally:
                        sub.stdout.close()
                    rc = sub.wait()
                    err_txt = sub.stderr.read().decode("utf-8", errors="replace") if sub.stderr else ""
                    if sub.stderr:
                        sub.stderr.close()
                    if rc != 0:
                        errors.append(f"gzip rc={rc} on {src}: {err_txt.strip()}")
                        return
                else:
                    try:
                        with gzip.open(src, "rb") as fin:
                            while True:
                                chunk = fin.read(262144)
                                if not chunk:
                                    break
                                dst_pipe.write(chunk)
                    except BrokenPipeError:
                        return
            # Ensure newline boundary between concatenated TSV files
            try:
                dst_pipe.write(b"\n")
            except BrokenPipeError:
                return
    except Exception as exc:
        errors.append(f"stream_error: {exc}")
    finally:
        try:
            dst_pipe.flush()
        except OSError:
            pass
        try:
            dst_pipe.close()
        except OSError:
            pass


def write_v3_manifest(
    net_path: Path,
    train_summary: dict[str, Any],
    cpp_verify: dict[str, Any] | None,
    manifest_path: Path,
) -> Path:
    manifest = {
        "format": "vnnue-v3",
        "magic": "VNNUE03",
        "version": 3,
        "input_size": INPUT_SIZE,
        "king_buckets": int(train_summary.get("king_buckets", 8)),
        "mirrored": bool(train_summary.get("mirrored", True)),
        "hidden_size": int(train_summary.get("hidden_size", 512)),
        "out_buckets": int(train_summary.get("out_buckets", 8)),
        "qa": QA,
        "qb": QB,
        "eval_scale": int(train_summary.get("eval_scale", 400)),
        "flags": int(train_summary.get("flags", 0)),
        "mode": str(train_summary.get("mode", "pure")),
        "wide_residual": bool(train_summary.get("wide_residual", False)),
        "residual_clamp": int(train_summary.get("residual_clamp", 0)),
        "classical_positions": int(train_summary.get("classical_positions", 0)),
        "file_size": int(train_summary.get("net_bytes", 0)),
        "sha256": str(train_summary.get("sha256", "")),
        "net_name": net_path.name,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "trainer": "vijo_nnue_train_cpp",
        "training": {
            "ok": bool(train_summary.get("ok", False)),
            "positions": int(train_summary.get("positions", 0)),
            "train_n": int(train_summary.get("train_n", 0)),
            "val_n": int(train_summary.get("val_n", 0)),
            "epochs": int(train_summary.get("epochs", 0)),
            "swa_epochs": int(train_summary.get("swa_epochs", 0)),
            "swa_used": bool(train_summary.get("swa_used", False)),
            "threads": int(train_summary.get("threads", 3)),
            "simd_backend": str(train_summary.get("simd_backend", "")),
            "elapsed_s": float(train_summary.get("elapsed_s", 0.0)),
            "pos_per_sec": float(train_summary.get("pos_per_sec", 0.0)),
            "train_loss": float(train_summary.get("train_loss", 0.0)),
            "val_loss_before_raw": float(train_summary.get("val_loss_before", 0.0)),
            "val_loss_after_raw": float(train_summary.get("val_loss", 0.0)),
            "val_rmse_cp": float(train_summary.get("val_rmse_cp", 0.0)),
            "val_loss_quant": float(train_summary.get("val_loss_quant", 0.0)),
            "val_rmse_cp_quant": float(train_summary.get("val_rmse_cp_quant", 0.0)),
        },
        "cpp_verify": cpp_verify,
    }
    _atomic_write_text(manifest_path, json.dumps(manifest, indent=2) + "\n")
    return manifest_path


def preserve_candidate(
    work_out_dir: Path,
    dest_dir: Path,
    slug: str,
    net_name: str,
) -> dict[str, Any]:
    """Always preserve trained candidate artifacts into <dest_dir>/candidates/<slug>/."""
    cand_dir = dest_dir / "candidates" / slug
    preserved: list[str] = []
    cand_net: str | None = None
    for fname in (net_name, f"{net_name}.manifest.json", "cpu_nnue_summary.json"):
        src = work_out_dir / fname
        if src.is_file():
            dst = cand_dir / fname
            _atomic_copy(src, dst)
            preserved.append(fname)
            if fname == net_name:
                cand_net = str(dst)
    return {
        "candidate_dir": str(cand_dir) if preserved else None,
        "candidate_net_path": cand_net,
        "preserved_files": preserved,
    }


def evaluate_and_promote(
    train_summary: dict[str, Any],
    cpp_verify: dict[str, Any] | None,
    work_out_dir: Path,
    dest_dir: Path,
    net_name: str,
    force_promote: bool = False,
) -> dict[str, Any]:
    """Enforce size + nnuecheck parity + val-loss gates before promoting to dest_dir."""
    if not train_summary.get("ok"):
        return {"promoted": False, "reason": "training_failed"}
    if cpp_verify is not None and not cpp_verify.get("ok"):
        return {"promoted": False, "reason": "cpp_verify_failed", "cpp_verify": cpp_verify}

    new_net = work_out_dir / net_name
    new_manifest = work_out_dir / f"{net_name}.manifest.json"
    if not new_net.is_file():
        return {"promoted": False, "reason": f"missing_output_net:{net_name}"}

    exp_bytes = expected_vnnue_v3_bytes(
        int(train_summary.get("king_buckets", 8)),
        int(train_summary.get("hidden_size", 512)),
        int(train_summary.get("out_buckets", 8)),
    )
    actual_bytes = new_net.stat().st_size
    if actual_bytes != exp_bytes:
        return {"promoted": False, "reason": f"invalid_vnnue_size:{actual_bytes}_expected_{exp_bytes}"}

    val_before = float(train_summary.get("val_loss_before", 999.0))
    val_after = float(train_summary.get("val_loss", 999.0))
    if not force_promote and not (val_after < val_before):
        return {
            "promoted": False,
            "reason": "val_loss_not_improved_vs_init",
            "val_loss_before": val_before,
            "val_loss_after": val_after,
        }

    existing_manifest = dest_dir / f"{net_name}.manifest.json"
    prev_val: float | None = None
    if existing_manifest.is_file():
        prev_m = _read_json(existing_manifest)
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

    return {
        "promoted": True,
        "net_path": str(dest_net),
        "manifest_path": str(dest_dir / f"{net_name}.manifest.json"),
        "file_size": actual_bytes,
        "sha256": str(train_summary.get("sha256", "")),
        "val_loss_before": val_before,
        "val_loss_after": val_after,
        "previous_val_loss": prev_val,
    }


def run_cpu_training(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    json_mode = bool(args.json)

    all_inputs: list[Path] = []
    for raw in list(args.inputs or []) + list(args.pos_inputs or []):
        p = Path(raw)
        if str(raw) != "-" and not p.is_file():
            return {"ok": False, "error": f"input_not_found:{raw}"}
        all_inputs.append(p)

    if not all_inputs and args.load_cache is None:
        return {"ok": False, "error": "no_inputs_provided"}
    if args.load_cache is not None and not args.load_cache.is_file():
        return {"ok": False, "error": f"load_cache_not_found:{args.load_cache}"}

    trainer_bin = compile_cpp_trainer(
        src_path=args.cpp_source,
        cache_dir=args.build_cache,
        cxx=args.cxx,
        force_rebuild=args.rebuild,
        json_mode=json_mode,
        engine_dir=args.engine_dir,
        link_engine_eval=True,
    )

    slug = args.slug or f"vijo-neo-cpu-{time.strftime('%Y%m%d-%H%M%S')}"
    net_name = str(args.net_name) if args.net_name else (
        "vijo-neo-v6-8kb-res.vnnue" if args.mode == "residual" else "vijo-neo-v6-gpu.vnnue"
    )

    with tempfile.TemporaryDirectory(prefix="vijo-nnue-cpu-") as tmp_raw:
        tmp_dir = Path(tmp_raw)
        work_out = tmp_dir / "out"
        work_out.mkdir(parents=True, exist_ok=True)
        net_out = Path(args.out).resolve() if args.out is not None else (work_out / net_name)
        net_out.parent.mkdir(parents=True, exist_ok=True)

        direct_inputs: list[str] = []
        stream_tsvs: list[Path] = []
        pgn_files: list[Path] = []
        stdin_passthrough = False

        for idx, p in enumerate(all_inputs):
            if str(p) == "-":
                stdin_passthrough = True
            elif _is_pgn_file(p):
                pgn_files.append(p)
            elif _is_compressed_tsv(p):
                stream_tsvs.append(p)
            elif p.name.lower().endswith(".bin.zst") or p.name.lower().endswith(".bin.gz"):
                dec = tmp_dir / f"shard_{idx:03d}.bin"
                _decompress_to_file(p, dec)
                direct_inputs.append(str(dec))
            else:
                direct_inputs.append(str(p.resolve()))

        if pgn_files:
            pgn_bins = _convert_pgns_to_bin(
                pgn_files=pgn_files,
                work_dir=tmp_dir,
                engine_dir=args.engine_dir,
                max_positions=int(args.max_positions),
                max_abs_cp=int(args.max_abs_cp),
                min_ply=int(args.pgn_min_ply),
                min_elo=int(args.pgn_min_elo),
                seed=int(args.seed),
                json_mode=json_mode,
            )
            direct_inputs.extend(str(b) for b in pgn_bins)

        cmd: list[str] = []
        if sys.platform != "win32" and args.nice > 0 and shutil.which("nice"):
            cmd.extend(["nice", "-n", str(int(args.nice))])
        cmd.extend([
            str(trainer_bin),
            "--out", str(net_out),
            "--king-buckets", str(int(args.king_buckets)),
            "--hidden", str(int(args.hidden)),
            "--out-buckets", str(int(args.out_buckets)),
            "--mode", str(args.mode),
            "--mirrored" if args.mirrored else "--no-mirrored",
            "--factorized" if args.factorized else "--no-factorized",
            "--pov", str(args.pov),
            "--epochs", str(int(args.epochs)),
            "--swa-epochs", str(int(args.swa_epochs)),
            "--batch-size", str(int(args.batch_size)),
            "--threads", str(int(args.threads)),
            "--lr", str(float(args.lr)),
            "--lr-min", str(float(args.lr_min)),
            "--weight-decay", str(float(args.weight_decay)),
            "--eval-scale", str(float(args.eval_scale)),
            "--wdl-lambda", str(float(args.wdl_lambda)),
            "--val-split", str(float(args.val_split)),
            "--max-abs-cp", str(int(args.max_abs_cp)),
            "--max-positions", str(int(args.max_positions)),
            "--seed", str(int(args.seed)),
        ])
        if args.residual_clamp is not None:
            cmd.extend(["--residual-clamp", str(int(args.residual_clamp))])
        if args.wd_bucket is not None:
            cmd.extend(["--wd-bucket", str(float(args.wd_bucket))])
        if args.load_cache is not None:
            cmd.extend(["--load-cache", str(args.load_cache.resolve())])
        if args.save_cache is not None:
            args.save_cache.parent.mkdir(parents=True, exist_ok=True)
            cmd.extend(["--save-cache", str(args.save_cache.resolve())])
        for di in direct_inputs:
            cmd.extend(["--input", di])
        for vp in (args.val_inputs or []):
            cmd.extend(["--val-input", str(Path(vp).resolve())])
        if stream_tsvs or stdin_passthrough:
            cmd.extend(["--input", "-"])

        _log(f"[vijo-nnue-cpu] Launching: {' '.join(cmd)}", json_mode)

        stream_errors: list[str] = []
        stderr_lines: list[str] = []

        if stream_tsvs:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=_NO_WIN,
            )
            assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
            feeder = threading.Thread(
                target=_stream_compressed_tsvs_to_pipe,
                args=(stream_tsvs, proc.stdin, stream_errors),
                daemon=True,
            )
            feeder.start()

            def _drain_stderr() -> None:
                assert proc.stderr is not None
                for raw_ln in proc.stderr:
                    ln = raw_ln.decode("utf-8", errors="replace").rstrip("\r\n")
                    stderr_lines.append(ln)
                    _log(ln, json_mode)

            err_t = threading.Thread(target=_drain_stderr, daemon=True)
            err_t.start()
            stdout_bytes = proc.stdout.read()
            proc.stdout.close()
            feeder.join(timeout=30)
            err_t.join(timeout=30)
            rc = proc.wait()
            stdout_txt = stdout_bytes.decode("utf-8", errors="replace")
        else:
            proc = subprocess.Popen(
                cmd,
                stdin=None if stdin_passthrough else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=_NO_WIN,
            )
            assert proc.stdout is not None and proc.stderr is not None

            def _drain_stderr_direct() -> None:
                assert proc.stderr is not None
                for raw_ln in proc.stderr:
                    ln = raw_ln.decode("utf-8", errors="replace").rstrip("\r\n")
                    stderr_lines.append(ln)
                    _log(ln, json_mode)

            err_t = threading.Thread(target=_drain_stderr_direct, daemon=True)
            err_t.start()
            stdout_bytes = proc.stdout.read()
            proc.stdout.close()
            err_t.join(timeout=30)
            rc = proc.wait()
            stdout_txt = stdout_bytes.decode("utf-8", errors="replace")

        if rc != 0 or stream_errors:
            return {
                "ok": False,
                "error": f"cpp_trainer_failed_rc_{rc}",
                "stream_errors": stream_errors,
                "stderr_tail": "\n".join(stderr_lines[-25:]),
                "stdout_tail": stdout_txt[-1000:],
            }

        try:
            train_summary = json.loads(stdout_txt)
        except ValueError as exc:
            return {
                "ok": False,
                "error": f"invalid_trainer_json:{exc}",
                "stdout_tail": stdout_txt[-1000:],
                "stderr_tail": "\n".join(stderr_lines[-25:]),
            }

        # Copy exported net into work_out for uniform candidate preservation if --out was custom
        work_net = work_out / net_name
        if net_out.resolve() != work_net.resolve():
            _atomic_copy(net_out, work_net)

        cpp_verify: dict[str, Any] | None = None
        if not args.skip_uci_verify:
            engine_bin = ensure_uci_engine_binary(
                engine_dir=args.engine_dir,
                explicit_bin=args.engine_bin,
                build_jobs=max(1, int(args.threads)),
                json_mode=json_mode,
            )
            _log(
                f"[vijo-nnue-cpu] Running uci-vijo-neo nnuecheck {args.nnuecheck_plies} on {net_out.name}...",
                json_mode,
            )
            cpp_verify, cpp_lines = run_cpp_uci_verify(
                engine_bin=engine_bin,
                net_out=net_out,
                cwd=args.engine_dir,
                timeout_seconds=float(args.verify_timeout),
                nnuecheck_plies=int(args.nnuecheck_plies),
                search_depth=int(args.verify_depth),
            )
            for ln in cpp_lines[-8:]:
                _log(f"  [uci] {ln}", json_mode)

        manifest_path = work_out / f"{net_name}.manifest.json"
        write_v3_manifest(
            net_path=net_out,
            train_summary=train_summary,
            cpp_verify=cpp_verify,
            manifest_path=manifest_path,
        )

        ok = bool(train_summary.get("ok")) and (cpp_verify is None or bool(cpp_verify.get("ok")))
        exp_bytes = expected_vnnue_v3_bytes(
            int(train_summary.get("king_buckets", args.king_buckets)),
            int(train_summary.get("hidden_size", args.hidden)),
            int(train_summary.get("out_buckets", args.out_buckets)),
        )
        size_ok = int(train_summary.get("net_bytes", 0)) == exp_bytes
        ok = ok and size_ok

        summary_doc: dict[str, Any] = {
            "ok": ok,
            "slug": slug,
            "trainer_bin": str(trainer_bin),
            "expected_net_bytes": exp_bytes,
            "size_ok": size_ok,
            "training": train_summary,
            "cpp_verify": cpp_verify,
            "wall_seconds": round(time.time() - t0, 3),
        }
        _atomic_write_text(work_out / "cpu_nnue_summary.json", json.dumps(summary_doc, indent=2) + "\n")

        preserved: dict[str, Any] = {"candidate_dir": None, "candidate_net_path": None, "preserved_files": []}
        if not args.no_preserve_candidate:
            preserved = preserve_candidate(
                work_out_dir=work_out,
                dest_dir=args.out_dir,
                slug=slug,
                net_name=net_name,
            )

        promotion: dict[str, Any] = {"promoted": False, "reason": "promote_not_requested"}
        if args.promote:
            promotion = evaluate_and_promote(
                train_summary=train_summary,
                cpp_verify=cpp_verify,
                work_out_dir=work_out,
                dest_dir=args.out_dir,
                net_name=net_name,
                force_promote=args.force_promote,
            )

        summary_doc["candidate_dir"] = preserved["candidate_dir"]
        summary_doc["candidate_net_path"] = preserved["candidate_net_path"]
        summary_doc["preserved_files"] = preserved["preserved_files"]
        summary_doc["promotion"] = promotion
        if not ok:
            if not size_ok:
                summary_doc["error"] = f"size_mismatch:{train_summary.get('net_bytes')}_expected_{exp_bytes}"
            elif cpp_verify is not None and not cpp_verify.get("ok"):
                summary_doc["error"] = "cpp_verify_failed"
            else:
                summary_doc["error"] = "training_failed"
        return summary_doc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fast C++17 OpenMP + AVX2 CPU trainer wrapper for uci-vijo-neo .vnnue v3 networks"
    )
    p.add_argument("pos_inputs", nargs="*", help="Input .tsv.zst / .tsv.gz / .tsv / .bin / .vcache / .pgn* files")
    p.add_argument("--input", "--inputs", dest="inputs", nargs="+", default=[], help="Input training files (or '-')")
    p.add_argument("--val-input", dest="val_inputs", nargs="+", default=[], help="Optional held-out validation files")
    p.add_argument("--load-cache", type=Path, default=None, help="Load pre-parsed VIJOCAC1 binary cache")
    p.add_argument("--save-cache", type=Path, default=None, help="Save parsed records to VIJOCAC1 binary cache")

    p.add_argument("--out", type=Path, default=None, help="Explicit output .vnnue path (default: temp + candidate dir)")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Destination dir for candidates/ and promoted nets")
    p.add_argument(
        "--net-name",
        type=str,
        default=None,
        help="Net filename (default: vijo-neo-v6-8kb-res.vnnue in residual mode, vijo-neo-v6-gpu.vnnue in pure mode)",
    )
    p.add_argument("--slug", type=str, default=None, help="Candidate preservation folder slug")
    p.add_argument("--no-preserve-candidate", action="store_true", help="Skip copying candidate artifacts into <out-dir>/candidates/")
    p.add_argument("--promote", action="store_true", help="Atomically promote to <out-dir>/<net-name> when all gates pass")
    p.add_argument("--force-promote", action="store_true", help="Promote even if previous net has lower val loss")

    p.add_argument("--king-buckets", type=int, default=8, choices=[1, 4, 8], help="King buckets (default: 8)")
    p.add_argument("--hidden", type=int, default=512, choices=[128, 256, 512], help="Hidden size (default: 512)")
    p.add_argument("--out-buckets", type=int, default=8, help="Output buckets 1..8 (default: 8)")
    p.add_argument("--mode", choices=["pure", "residual"], default="pure", help="Training/export mode (default: pure -> flags=0)")
    p.add_argument("--residual-clamp", type=int, default=None, help="Residual clamp cp (default: auto 500 for H>=512, 140 for H<=256 in residual mode)")
    p.add_argument("--mirrored", action=argparse.BooleanOptionalAction, default=True, help="Horizontal king mirroring (default: True)")
    p.add_argument("--factorized", action=argparse.BooleanOptionalAction, default=True, help="Factorized shared+bucket FT (default: True)")
    p.add_argument("--pov", choices=["white", "stm"], default="white", help="TSV cp/wdl POV (default: white)")

    p.add_argument("--epochs", type=int, default=25, help="Training epochs (default: 25)")
    p.add_argument("--swa-epochs", type=int, default=5, help="SWA window over final epochs (default: 5)")
    p.add_argument("--batch-size", type=int, default=16384, help="Mini-batch size (default: 16384)")
    p.add_argument("--threads", type=int, default=3, help="OpenMP threads (default: 3)")
    p.add_argument("--nice", type=int, default=10, help="POSIX nice priority for C++ trainer (default: 10)")
    p.add_argument("--lr", type=float, default=1e-3, help="Initial AdamW LR (default: 0.001)")
    p.add_argument("--lr-min", type=float, default=1e-5, help="Cosine min LR (default: 1e-5)")
    p.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay (default: 1e-4)")
    p.add_argument("--wd-bucket", type=float, default=None, help="AdamW bucket weight decay when factorized")
    p.add_argument("--eval-scale", type=float, default=400.0, help="Sigmoid / export eval scale cp (default: 400.0)")
    p.add_argument("--wdl-lambda", type=float, default=0.0, help="WDL blend weight when WDL column present (default: 0.0)")
    p.add_argument("--val-split", type=float, default=0.05, help="Held-out validation fraction (default: 0.05)")
    p.add_argument("--max-abs-cp", type=int, default=0, help="Drop TSV/PGN rows with |cp| > N (0 = keep all)")
    p.add_argument("--max-positions", type=int, default=0, help="Cap total loaded positions (0 = unlimited)")
    p.add_argument("--pgn-min-ply", type=int, default=6, help="Min ply when extracting PGN inputs (default: 6)")
    p.add_argument("--pgn-min-elo", type=int, default=2400, help="Min Elo when extracting PGN inputs (default: 2400)")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")

    p.add_argument("--engine-dir", type=Path, default=ENGINE_DIR, help="Path to engines/uci-vijo-neo")
    p.add_argument("--engine-bin", type=Path, default=None, help="Explicit path to uci-vijo-neo binary")
    p.add_argument("--nnuecheck-plies", type=int, default=10000, help="uci-vijo-neo nnuecheck plies (default: 10000)")
    p.add_argument("--verify-depth", type=int, default=8, help="uci-vijo-neo smoke search depth (default: 8)")
    p.add_argument("--verify-timeout", type=float, default=90.0, help="uci-vijo-neo verify timeout seconds (default: 90)")
    p.add_argument("--skip-uci-verify", action="store_true", help="Skip uci-vijo-neo nnuecheck verification")

    p.add_argument("--cpp-source", type=Path, default=CPP_SOURCE, help="Path to vijo_nnue_train_cpp.cpp")
    p.add_argument("--build-cache", type=Path, default=DEFAULT_BUILD_CACHE, help="Directory for cached C++ binaries")
    p.add_argument("--cxx", type=str, default="g++", help="C++ compiler (default: g++)")
    p.add_argument("--rebuild", action="store_true", help="Force recompile C++ trainer binary")
    p.add_argument("--json", action="store_true", help="Emit clean JSON summary to stdout (logs to stderr)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_cpu_training(args)
    print(json.dumps(report, indent=2))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
