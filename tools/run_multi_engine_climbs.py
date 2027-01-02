#!/usr/bin/env python3
"""Polite rotating multi-engine Stockfish 19 climb coordinator.

Rotates real Stockfish 19 climb turns across:
  1. carlsen_and_theory (uci_carlsen_mind + uci_natural_theory, no Queen, no Playbook)
  2. ai_natural_neon (free opencode route + post-game reflection)
  3. uci_vijo_op (runs tools/run_vijo_op_ladder.py whenever a new untested build hash exists)

Shares the live relay slot politely with uci-vijo-neo:
  - single-instance flock lock
  - best-effort nice 19
  - waits until relay slot is free or abandoned before starting each turn
  - yields between turns so another engine can take the slot
  - backs off quota-limited (exit 3) and errored slots without blocking other engines
  - opens a managed fallback SSH local forward when the primary relay tunnel is unreachable
  - terminates active child process groups cleanly on SIGTERM / SIGINT
"""

from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent

SLOTS = ("carlsen_and_theory", "ai_natural_neon", "uci_vijo_op")
DEFAULT_LOCK_FILE = Path.home() / ".cache" / "chess-climbs.lock"
DEFAULT_OUT_DIR = ROOT / "out" / "multi-engine-climbs"
DEFAULT_CARLSEN_OUT_DIR = ROOT / "out" / "uci-carlsen-mind-tournament"
DEFAULT_NEON_CLIMB_DIR = ROOT / "out" / "ai-natural-neon-climb"
DEFAULT_VIJO_OP_ENGINE = Path("/home/marvijo/vijo-op/bin/uci-vijo-op")
DEFAULT_VIJO_OP_LEDGER = ROOT / "engines" / "uci-vijo-op" / "ladder" / "ledger.jsonl"
DEFAULT_STOCKFISH = Path("/home/marvijo/sf19/stockfish/stockfish-linux-x86-64-universal")
DEFAULT_TOKEN_FILE = Path.home() / ".aichess-ingest-token"
DEFAULT_RELAY_URL = "http://127.0.0.1:18781"
DEFAULT_PUBLIC_API = "https://marvijo.com/api/aichess"


def iso_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def log(msg: str) -> None:
    print(f"[{iso_now()}] [multi-climb] {msg}", flush=True)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _load_status(path: Path) -> dict[str, Any]:
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("next_index", 0)
                data.setdefault("last_turn", None)
                data.setdefault("cooldowns", {})
                data.setdefault("turns_completed", 0)
                data.setdefault("carlsen_turns", 0)
                data.setdefault("updated_at", iso_now())
                return data
        except Exception as exc:
            log(f"could not read status file {path} ({exc}); starting fresh")
    return {
        "next_index": 0,
        "last_turn": None,
        "cooldowns": {},
        "turns_completed": 0,
        "carlsen_turns": 0,
        "updated_at": iso_now(),
    }


def _save_status(path: Path, status: dict[str, Any]) -> None:
    status["updated_at"] = iso_now()
    atomic_write_json(path, status)


class RelayTunnel:
    """Checks the primary relay URL and opens a managed fallback SSH forward if needed."""

    def __init__(self, primary_url: str, ssh_host: str, fallback_port: int, public_api: str) -> None:
        self.primary_url = primary_url.rstrip("/")
        self.ssh_host = ssh_host.strip()
        self.fallback_port = int(fallback_port)
        self.public_api = public_api.rstrip("/")
        self._local_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._ssh_proc: subprocess.Popen[bytes] | None = None

    def get_json(self, url: str, timeout: float = 6.0) -> dict[str, Any] | None:
        req = urllib.request.Request(
            url,
            method="GET",
            headers={"Accept": "application/json", "User-Agent": "multi-engine-climbs/1.0"},
        )
        host = (urllib.parse.urlparse(url).hostname or "").lower()
        try:
            opener = self._local_opener.open if host in ("127.0.0.1", "localhost", "::1") else urllib.request.urlopen
            with opener(req, timeout=timeout) as resp:
                raw = resp.read()
                if raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                data = json.loads(raw.decode("utf-8"))
                return data if isinstance(data, dict) else None
        except Exception:
            return None

    def _fallback_url(self) -> str:
        return f"http://127.0.0.1:{self.fallback_port}"

    def _stop_ssh(self) -> None:
        proc = self._ssh_proc
        self._ssh_proc = None
        if proc is None or proc.poll() is not None:
            return
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=5)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass

    def ensure_relay_url(self, stop_event: threading.Event) -> str | None:
        if self.get_json(f"{self.primary_url}/healthz", timeout=5.0) is not None:
            if self._ssh_proc is not None:
                log("primary relay reachable again; closing fallback SSH forward")
                self._stop_ssh()
            return self.primary_url

        if not self.ssh_host:
            return None

        fb_url = self._fallback_url()
        if self.get_json(f"{fb_url}/healthz", timeout=4.0) is not None:
            return fb_url

        self._stop_ssh()
        log(f"primary relay {self.primary_url} unreachable; opening SSH forward {fb_url} -> {self.ssh_host}:127.0.0.1:8781")
        cmd = [
            "ssh",
            "-N",
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=8",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=3",
            "-L", f"127.0.0.1:{self.fallback_port}:127.0.0.1:8781",
            self.ssh_host,
        ]
        try:
            self._ssh_proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except Exception as exc:
            log(f"failed to start SSH forward: {exc}")
            return None

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not stop_event.is_set():
            if self._ssh_proc.poll() is not None:
                log(f"SSH forward exited early with code {self._ssh_proc.returncode}")
                self._ssh_proc = None
                return None
            if self.get_json(f"{fb_url}/healthz", timeout=2.0) is not None:
                log(f"fallback SSH forward ready at {fb_url}")
                return fb_url
            stop_event.wait(0.5)
        self._stop_ssh()
        return None

    def probe_slot(self, relay_url: str, grace_seconds: float) -> tuple[bool, str | None]:
        """Return (is_free, active_holder_id)."""
        health = self.get_json(f"{relay_url}/healthz", timeout=5.0)
        if health is None:
            return False, None
        holder = health.get("tournament_id")
        age = health.get("state_age_s")
        if not holder or age is None or float(age) >= grace_seconds:
            return True, str(holder) if holder else None
        if bool(health.get("finished")) or bool(health.get("abandoned")):
            return True, str(holder)
        st = self.get_json(f"{self.public_api}/api/tournament", timeout=5.0)
        if isinstance(st, dict) and st.get("id") == holder:
            if bool(st.get("finished")) or bool(st.get("abandoned")):
                return True, str(holder)
        return False, str(holder)

    def close(self) -> None:
        self._stop_ssh()


def sha256_prefix(path: Path, length: int = 12) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


def inspect_vijo_op_target(engine_path: Path, ledger_path: Path) -> tuple[bool, Path | None, int | None, str]:
    """Return (eligible, resolved_binary, depth, reason)."""
    if not engine_path.exists():
        return False, None, None, f"engine missing: {engine_path}"
    try:
        resolved = engine_path.resolve(strict=True)
    except OSError as exc:
        return False, None, None, f"cannot resolve {engine_path}: {exc}"
    if not resolved.is_file() or not os.access(resolved, os.X_OK):
        return False, resolved, None, f"engine not executable: {resolved}"

    sha12 = sha256_prefix(resolved, 12)
    passed_depths: set[int] = set()
    decided_for_build: set[int] = set()

    if ledger_path.is_file():
        for raw_line in ledger_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict) or rec.get("type") != "rung":
                continue
            depth_val = rec.get("depth")
            if not isinstance(depth_val, int) or depth_val < 1:
                continue
            if rec.get("status") == "passed":
                passed_depths.add(depth_val)
            rec_hash = str(rec.get("build") or rec.get("sha12") or "")
            if rec_hash == sha12:
                decided_for_build.add(depth_val)

    next_depth = 1
    while next_depth in passed_depths:
        next_depth += 1

    if next_depth in decided_for_build:
        return False, resolved, next_depth, f"build {sha12} already decided at depth {next_depth}"
    return True, resolved, next_depth, f"build {sha12} untested at depth {next_depth}"


def build_slot_command(
    slot: str,
    args: argparse.Namespace,
    effective_relay_url: str,
    *,
    carlsen_turns: int = 0,
    vijo_op_resolved: Path | None = None,
    vijo_op_depth: int | None = None,
) -> list[str]:
    if slot == "carlsen_and_theory":
        every = max(1, int(args.colab_train_every_cycles))
        run_colab = args.train_backend == "colab" and ((int(carlsen_turns) + 1) % every == 0)
        effective_train_backend = "colab" if run_colab else "none"
        effective_train_every = "1" if run_colab else str(every)
        return [
            sys.executable,
            str(TOOLS_DIR / "run_carlsen_mind_forever.py"),
            "--max-tournaments", "1",
            "--no-playbook",
            "--games-per-pair", str(args.games_per_pair),
            "--movetime-ms", str(args.movetime_ms),
            "--max-plies", "220",
            "--parallel-games", "1",
            "--eval-depth", "0",
            "--train-backend", effective_train_backend,
            "--colab-train-every-cycles", effective_train_every,
            "--out-dir", str(args.carlsen_out_dir),
            "--relay-ingest", effective_relay_url,
            "--token-file", str(args.token_file),
            "--respect-active-tournament",
            "--active-grace-seconds", str(args.grace_seconds),
        ]

    if slot == "ai_natural_neon":
        return [
            sys.executable,
            str(TOOLS_DIR / "run_ai_natural_neon_climb.py"),
            "--start-depth", str(args.neon_start_depth),
            "--target-depth", str(args.neon_target_depth),
            "--max-matches", "1",
            "--movetime-ms", str(args.neon_movetime_ms),
            "--max-plies", "200",
            "--backend", args.neon_backend,
            "--model", args.neon_model,
            "--effort", args.neon_effort,
            "--quota-cooldown-seconds", "0",
            "--sf-path", str(args.stockfish),
            "--live-dir", str(args.out_dir / "neon-live"),
            "--matches-dir", str(args.out_dir / "neon-matches"),
            "--climb-dir", str(args.neon_climb_dir),
            "--memory-repo", str(args.out_dir / "neon-memory"),
            "--relay-url", effective_relay_url,
            "--ingest-token-file", str(args.token_file),
            "--respect-active-tournament",
            "--active-grace-seconds", str(args.grace_seconds),
        ]

    if slot == "uci_vijo_op":
        if vijo_op_resolved is None or vijo_op_depth is None:
            raise ValueError("uci_vijo_op requires resolved binary path and target depth")
        # Intentionally omit --out-dir: run_vijo_op_ladder.py reserves --out-dir for offline tests only.
        return [
            sys.executable,
            str(TOOLS_DIR / "run_vijo_op_ladder.py"),
            "--engine", str(vijo_op_resolved),
            "--stockfish", str(args.stockfish),
            "--start-depth", str(vijo_op_depth),
            "--max-depth", str(vijo_op_depth),
            "--concurrency", "1",
            "--deadline-minutes", str(args.vijo_op_deadline_minutes),
            "--relay-url", effective_relay_url,
            "--ssh-host", args.ssh_host,
        ]

    raise ValueError(f"unknown slot: {slot}")


def terminate_process_group(proc: subprocess.Popen[Any], grace_s: float = 10.0) -> None:
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except OSError:
        return
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.2)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        pass
    try:
        proc.wait(timeout=3)
    except Exception:
        pass


def wait_for_free_slot(
    tunnel: RelayTunnel,
    grace_seconds: float,
    stop_event: threading.Event,
) -> tuple[str | None, str | None]:
    """Wait until relay is reachable and the live slot is free. Returns (relay_url, last_holder)."""
    last_logged_holder: str | None = None
    while not stop_event.is_set():
        relay_url = tunnel.ensure_relay_url(stop_event)
        if relay_url is None:
            log("relay unreachable; retrying in 10s")
            stop_event.wait(10.0)
            continue
        is_free, holder = tunnel.probe_slot(relay_url, grace_seconds)
        if is_free:
            return relay_url, holder
        if holder != last_logged_holder:
            log(f"waiting for live slot held by {holder}")
            last_logged_holder = holder
        stop_event.wait(4.0)
    return None, last_logged_holder


def yield_between_turns(
    tunnel: RelayTunnel,
    relay_url: str,
    yield_seconds: float,
    grace_seconds: float,
    previous_holder: str | None,
    stop_event: threading.Event,
) -> None:
    if yield_seconds <= 0:
        return
    log(f"yielding live slot for up to {int(yield_seconds)}s")
    deadline = time.monotonic() + yield_seconds
    while time.monotonic() < deadline and not stop_event.is_set():
        is_free, holder = tunnel.probe_slot(relay_url, grace_seconds)
        if not is_free and holder and holder != previous_holder:
            log(f"yield ended early: {holder} claimed the live slot")
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        stop_event.wait(min(5.0, remaining))


def _cooldown_remaining(status: dict[str, Any], slot: str) -> float:
    cooldowns = status.get("cooldowns")
    if not isinstance(cooldowns, dict):
        return 0.0
    until_ts = cooldowns.get(slot)
    if not isinstance(until_ts, (int, float)):
        return 0.0
    return max(0.0, float(until_ts) - time.time())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lock-file", type=Path, default=DEFAULT_LOCK_FILE)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--carlsen-out-dir", type=Path, default=DEFAULT_CARLSEN_OUT_DIR)
    p.add_argument("--neon-climb-dir", type=Path, default=DEFAULT_NEON_CLIMB_DIR)
    p.add_argument("--relay-url", default=DEFAULT_RELAY_URL)
    p.add_argument("--public-api", default=DEFAULT_PUBLIC_API)
    p.add_argument("--token-file", type=Path, default=DEFAULT_TOKEN_FILE)
    p.add_argument("--ssh-host", default="marvijo-free-vps", help="Fallback SSH host (empty to disable)")
    p.add_argument("--fallback-port", type=int, default=18784)
    p.add_argument("--grace-seconds", type=float, default=300.0)
    p.add_argument("--yield-seconds", type=float, default=90.0)
    p.add_argument("--quota-backoff-seconds", type=float, default=1800.0)
    p.add_argument("--error-backoff-seconds", type=float, default=60.0)
    p.add_argument("--stockfish", type=Path, default=DEFAULT_STOCKFISH)

    p.add_argument("--games-per-pair", type=int, default=2)
    p.add_argument("--movetime-ms", type=int, default=1000)
    p.add_argument("--train-backend", choices=["none", "colab"], default="none")
    p.add_argument("--colab-train-every-cycles", type=int, default=3)

    p.add_argument("--neon-start-depth", type=int, default=7)
    p.add_argument("--neon-target-depth", type=int, default=9)
    p.add_argument("--neon-movetime-ms", type=int, default=60000)
    p.add_argument("--neon-backend", default="opencode")
    p.add_argument("--neon-model", default="opencode/deepseek-v4.1-flash-free")
    p.add_argument("--neon-effort", default="low")

    p.add_argument("--vijo-op-engine", type=Path, default=DEFAULT_VIJO_OP_ENGINE)
    p.add_argument("--vijo-op-ledger", type=Path, default=DEFAULT_VIJO_OP_LEDGER)
    p.add_argument("--vijo-op-deadline-minutes", type=float, default=45.0)

    p.add_argument("--once", action="store_true", help="Run at most 1 eligible turn and exit")
    p.add_argument("--only", choices=list(SLOTS), default=None, help="Restrict rotation to a single slot")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        os.nice(19)
    except OSError:
        pass

    args.lock_file.parent.mkdir(parents=True, exist_ok=True)
    lock_fh = args.lock_file.open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log(f"another coordinator is already running ({args.lock_file})")
        return 0

    stop_event = threading.Event()
    active_proc: list[subprocess.Popen[Any] | None] = [None]

    def _on_signal(signum: int, _frame: Any) -> None:
        stop_event.set()
        proc = active_proc[0]
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except OSError:
                pass
        log(f"signal {signum} received; shutting down cleanly")

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _on_signal)
        except Exception:
            pass

    status_path = args.out_dir / "status.json"
    status = _load_status(status_path)
    tunnel = RelayTunnel(args.relay_url, args.ssh_host, args.fallback_port, args.public_api)
    rotation = (args.only,) if args.only else SLOTS

    try:
        while not stop_event.is_set():
            ran_turn = False
            n_slots = len(rotation)
            start_idx = int(status.get("next_index", 0)) % n_slots

            for offset in range(n_slots):
                if stop_event.is_set():
                    break
                idx = (start_idx + offset) % n_slots
                slot = rotation[idx]

                cd_rem = _cooldown_remaining(status, slot)
                if cd_rem > 0:
                    log(f"skipping {slot}: cooldown {int(cd_rem)}s remaining")
                    continue

                vijo_resolved: Path | None = None
                vijo_depth: int | None = None
                if slot == "uci_vijo_op":
                    eligible, vijo_resolved, vijo_depth, reason = inspect_vijo_op_target(
                        args.vijo_op_engine, args.vijo_op_ledger
                    )
                    if not eligible:
                        log(f"skipping uci_vijo_op: {reason}")
                        continue
                    log(f"uci_vijo_op eligible: {reason}")

                relay_url, prev_holder = wait_for_free_slot(tunnel, args.grace_seconds, stop_event)
                if stop_event.is_set() or relay_url is None:
                    break

                # Re-check uci_vijo_op eligibility right before launch in case another run updated the ledger.
                if slot == "uci_vijo_op":
                    eligible, vijo_resolved, vijo_depth, reason = inspect_vijo_op_target(
                        args.vijo_op_engine, args.vijo_op_ledger
                    )
                    if not eligible:
                        log(f"skipping uci_vijo_op after slot wait: {reason}")
                        continue

                cmd = build_slot_command(
                    slot,
                    args,
                    relay_url,
                    carlsen_turns=int(status.get("carlsen_turns", 0)),
                    vijo_op_resolved=vijo_resolved,
                    vijo_op_depth=vijo_depth,
                )
                log(f"starting turn slot={slot} relay={relay_url}")
                started_at = iso_now()
                proc = subprocess.Popen(cmd, cwd=str(ROOT), start_new_session=True)
                active_proc[0] = proc
                try:
                    while True:
                        try:
                            rc = proc.wait(timeout=0.5)
                            break
                        except subprocess.TimeoutExpired:
                            if stop_event.is_set():
                                terminate_process_group(proc, grace_s=10.0)
                                rc = proc.returncode if proc.returncode is not None else -signal.SIGTERM
                                break
                finally:
                    terminate_process_group(proc, grace_s=10.0)
                    active_proc[0] = None

                finished_at = iso_now()
                status["next_index"] = (idx + 1) % n_slots
                status["turns_completed"] = int(status.get("turns_completed", 0)) + 1
                status["last_turn"] = {
                    "slot": slot,
                    "exit_code": rc,
                    "started_at": started_at,
                    "finished_at": finished_at,
                    "relay_url": relay_url,
                }
                cooldowns = status.setdefault("cooldowns", {})
                if rc == 0:
                    cooldowns.pop(slot, None)
                    if slot == "carlsen_and_theory":
                        status["carlsen_turns"] = int(status.get("carlsen_turns", 0)) + 1
                    log(f"turn completed slot={slot} exit=0")
                elif slot == "ai_natural_neon" and rc == 3:
                    cooldowns[slot] = time.time() + float(args.quota_backoff_seconds)
                    log(
                        f"ai_natural_neon hit quota limit (exit 3); "
                        f"backing off {int(args.quota_backoff_seconds)}s so other engines continue"
                    )
                else:
                    cooldowns[slot] = time.time() + float(args.error_backoff_seconds)
                    log(
                        f"turn failed slot={slot} exit={rc}; "
                        f"backing off {int(args.error_backoff_seconds)}s"
                    )
                _save_status(status_path, status)
                ran_turn = True

                if args.once or stop_event.is_set():
                    return 0

                _, after_holder = tunnel.probe_slot(relay_url, args.grace_seconds)
                if rc != 0 and after_holder == prev_holder:
                    log(f"skipping yield after failed slot={slot} exit={rc} (slot not claimed)")
                    break
                yield_between_turns(
                    tunnel,
                    relay_url,
                    args.yield_seconds,
                    args.grace_seconds,
                    after_holder or prev_holder,
                    stop_event,
                )
                break

            if not ran_turn:
                _save_status(status_path, status)
                if args.once:
                    log("no eligible slots right now (--once); exiting")
                    return 0
                log("no eligible slots right now; sleeping 30s")
                stop_event.wait(30.0)
    finally:
        proc = active_proc[0]
        if proc is not None:
            terminate_process_group(proc, grace_s=10.0)
            active_proc[0] = None
        tunnel.close()
        _save_status(status_path, status)
        try:
            lock_fh.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
