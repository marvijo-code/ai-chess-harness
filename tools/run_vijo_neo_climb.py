#!/usr/bin/env python3
"""Stockfish 19 Depth 1..18 -> Unlimited Ladder Runner for uci-vijo-neo.

Plays uci-vijo-neo against Stockfish 19 across fixed depths (default 1..18)
and optionally full-strength unlimited SF19 at the same time control, streams
live board/clock/eval/standings/ladder/thinking state politely to
marvijo.com/ai-chess, archives every completed match, and persists resume-safe
ladder progress under out/vijo-neo-climb/state.json.
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parent.parent

NEO_NAME = "uci-vijo-neo"
SF_NAME = "Stockfish 19"
UNLIMITED_DEPTH = "unlimited"
TOURNAMENT_PREFIX = "vijo-neo-"

DEFAULT_OUT_DIR = Path("out/vijo-neo-climb")
DEFAULT_RELAY_URL = "http://127.0.0.1:18781"
DEFAULT_PUBLIC_API_URL = "https://marvijo.com/api/aichess"
DEFAULT_TOKEN_FILE = Path.home() / ".aichess-ingest-token"
DEFAULT_START_DEPTH = 1
DEFAULT_MAX_FIXED_DEPTH = 18
DEFAULT_RUNG_GAMES = 3
DEFAULT_BASE_MS = 180_000
DEFAULT_INC_MS = 0
DEFAULT_MAX_PLIES = 300
DEFAULT_EVAL_DEPTH = 0
DEFAULT_NEO_THREADS = 1
DEFAULT_NEO_HASH = 16
DEFAULT_SF_THREADS = 1
DEFAULT_SF_HASH = 64
DEFAULT_INTER_MATCH_WAIT_S = 30.0
DEFAULT_LIVE_SLOT_GRACE_S = 300.0
DEFAULT_LIVE_SLOT_POLL_S = 10.0

_KV_RE = re.compile(r"([A-Za-z0-9_]+)=([^\s;]+)")
_VERSION_RE = re.compile(r"\bv?(\d+\.\d+(?:\.\d+)*)\b")
_LINUX_SF19_FALLBACK = Path("/home/marvijo/sf19/stockfish/stockfish-linux-x86-64-universal")
DEFAULT_NNUE_PRIORITY: tuple[str, ...] = (
    "vijo-neo-v6-gpu.vnnue",
    "vijo-neo-v6-8kb-res.vnnue",
    "vijo-neo-v5-kb-res.vnnue",
    "vijo-neo-v4-res.vnnue",
    "vijo-neo-v3-res.vnnue",
    "vijo-neo-v2.vnnue",
    "vijo-neo-v1.vnnue",
)


def iso_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _clean_no_dashes(text: str) -> str:
    """Replace em/en dashes with ASCII hyphens."""
    return str(text or "").replace("\u2014", "-").replace("\u2013", "-")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    path.write_text(text, encoding="utf-8", newline="\n")


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=1, ensure_ascii=False) + "\n")


def _set_nice_19() -> None:
    """Lower subprocess CPU priority politely on POSIX hosts."""
    if os.name != "nt" and hasattr(os, "nice"):
        try:
            os.nice(19)
        except OSError:
            pass


def _read_linux_rss_mb(pid: int | None) -> float | None:
    """Read current VmRSS in MiB from /proc/<pid>/status on Linux."""
    if os.name == "nt" or not pid or pid <= 0:
        return None
    status_path = Path(f"/proc/{pid}/status")
    try:
        text = status_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    kb = float(parts[1])
                    return round(kb / 1024.0, 2)
                except ValueError:
                    return None
    return None


def _sleep_interruptible(seconds: float, stop_event: threading.Event) -> bool:
    """Sleep in short slices; return True if interrupted by stop_event."""
    remaining = max(0.0, float(seconds))
    deadline = time.monotonic() + remaining
    while not stop_event.is_set():
        left = deadline - time.monotonic()
        if left <= 0:
            return False
        stop_event.wait(timeout=min(0.25, left))
    return True


def _format_depth_token(depth: int | str) -> str:
    return "full" if depth == UNLIMITED_DEPTH else f"d{int(depth)}"


def _format_depth_label(depth: int | str) -> str:
    return "Unlimited" if depth == UNLIMITED_DEPTH else f"Depth {int(depth)}"


def _make_tournament_slug(depth: int | str, attempt: int) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{TOURNAMENT_PREFIX}sf19-{_format_depth_token(depth)}-a{int(attempt)}-{stamp}"


def _build_rung_sequence(start_depth: int, max_fixed_depth: int, include_unlimited: bool) -> list[int | str]:
    rungs: list[int | str] = list(range(int(start_depth), int(max_fixed_depth) + 1))
    if include_unlimited:
        rungs.append(UNLIMITED_DEPTH)
    return rungs


def resolve_engine_cmd(explicit: str | None, *, prefer_tf: bool = False) -> list[str]:
    if explicit:
        return shlex.split(explicit, posix=(os.name != "nt"))
    eng_dir = ROOT / "engines" / "uci-vijo-neo"
    if os.name == "nt":
        candidates = [
            eng_dir / "bin" / "uci-vijo-neo.exe",
            eng_dir / "uci-vijo-neo.cmd",
        ]
        if prefer_tf:
            candidates.insert(0, eng_dir / "transformer" / "bin" / "uci-vijo-neo-tf.exe")
    else:
        candidates = [
            eng_dir / "bin" / "uci-vijo-neo",
            eng_dir / "uci-vijo-neo.sh",
        ]
        if prefer_tf:
            candidates.insert(0, eng_dir / "transformer" / "bin" / "uci-vijo-neo-tf")
    for cand in candidates:
        if cand.is_file():
            return [str(cand)]
    return [str(candidates[0])]


def _is_tf_engine_cmd(neo_cmd: list[str], tf_model: str | None) -> bool:
    if tf_model:
        return True
    for tok in neo_cmd:
        name = Path(tok).name.lower()
        if "uci-vijo-neo-tf" in name or name.endswith("-tf") or name.endswith("-tf.exe"):
            return True
    return False


def build_neo_uci_options(neo_cmd: list[str], args: argparse.Namespace) -> dict[str, str]:
    """Build UCI setoption dictionary for uci-vijo-neo / uci-vijo-neo-tf."""
    opts: dict[str, str] = {}
    tf_model = getattr(args, "tf_model", None)
    tf_max_nodes = getattr(args, "tf_max_nodes", None)
    explainer_model = getattr(args, "explainer_model", None)
    explain_moves = getattr(args, "explain_moves", True)
    is_tf = _is_tf_engine_cmd(neo_cmd, tf_model)

    if is_tf:
        if tf_model:
            opts["ModelFile"] = str(Path(tf_model).expanduser())
        if tf_max_nodes is not None:
            opts["MaxNodes"] = str(int(tf_max_nodes))
        opts["ExplainMoves"] = "true" if explain_moves else "false"
    elif not explain_moves:
        opts["ExplainMoves"] = "false"

    if explainer_model:
        exp_path = Path(explainer_model).expanduser()
        if exp_path.is_file():
            opts["ExplainModelFile"] = str(exp_path)
            if not is_tf and explain_moves:
                opts["ExplainMoves"] = "true"
        else:
            print(
                f"[neo] --explainer-model file not found ({exp_path}); skipping ExplainModelFile",
                flush=True,
            )

    nnue_file = getattr(args, "nnue_file", None)
    if nnue_file:
        nnue_path = Path(nnue_file).expanduser()
        if not nnue_path.is_file():
            print(
                f"[neo] --nnue-file not found ({nnue_path}); passing EvalFile anyway",
                flush=True,
            )
        opts["EvalFile"] = str(nnue_path)
    return opts


def _sha256_prefix(path: Path, length: int = 8) -> str:
    """Return lowercase sha256 hex prefix for path, or empty string on error."""
    h = hashlib.sha256()
    try:
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
    except OSError:
        return ""
    return h.hexdigest()[: max(1, int(length))]


def _extract_engine_version(id_name: str, neo_meta: dict[str, Any] | None = None) -> str:
    """Extract engine version from vijo_neo info string or UCI id name."""
    if isinstance(neo_meta, dict):
        ver = str(neo_meta.get("version") or "").strip()
        if ver:
            return _clean_no_dashes(ver)
    cleaned = _clean_no_dashes(str(id_name or "").strip())
    if not cleaned:
        return ""
    m = _VERSION_RE.search(cleaned)
    if m:
        return m.group(1)
    return cleaned


def _format_neo_net_header(nnue_net: str, nnue_sha256: str) -> str:
    """Format active NNUE net and 8-char sha256 prefix for PGN [NeoNet] header."""
    net = _clean_no_dashes(str(nnue_net or "").strip())
    sha = _clean_no_dashes(str(nnue_sha256 or "").strip())
    if not net:
        return ""
    return f"{net} ({sha})" if sha else net


def resolve_active_nnue(
    eval_file: str | Path | None = None,
    *,
    neo_cmd: list[str] | None = None,
    nets_dir: Path | None = None,
) -> dict[str, str]:
    """Resolve active .vnnue filename + 8-char sha256 prefix matching nnue.cpp priority."""
    empty = {"nnue_net": "", "nnue_sha256": "", "nnue_path": ""}
    if eval_file:
        explicit = Path(eval_file).expanduser()
        if explicit.is_file():
            return {
                "nnue_net": explicit.name,
                "nnue_sha256": _sha256_prefix(explicit, 8),
                "nnue_path": str(explicit),
            }
        return empty

    candidate_dirs: list[Path] = []
    if nets_dir is not None:
        candidate_dirs.append(Path(nets_dir).expanduser())
    else:
        if neo_cmd:
            try:
                exe_dir = Path(neo_cmd[0]).expanduser().parent
            except (TypeError, ValueError):
                exe_dir = None
            if exe_dir is not None and str(exe_dir):
                candidate_dirs.extend(
                    [
                        exe_dir / ".." / "nets",
                        exe_dir / "nets",
                        exe_dir / ".." / "weights",
                        exe_dir / "weights",
                        exe_dir / "engines" / "uci-vijo-neo" / "nets",
                        exe_dir / "engines" / "uci-vijo-neo" / "weights",
                    ]
                )
        for base in (ROOT, Path.cwd()):
            candidate_dirs.extend(
                [
                    base / "engines" / "uci-vijo-neo" / "nets",
                    base / "nets",
                    base / "engines" / "uci-vijo-neo" / "weights",
                    base / "weights",
                ]
            )

    dedup_dirs: list[Path] = []
    seen_dirs: set[str] = set()
    for d in candidate_dirs:
        key = str(d)
        if key not in seen_dirs:
            seen_dirs.add(key)
            dedup_dirs.append(d)

    for name in DEFAULT_NNUE_PRIORITY:
        for d in dedup_dirs:
            cand = d / name
            if cand.is_file():
                return {
                    "nnue_net": cand.name,
                    "nnue_sha256": _sha256_prefix(cand, 8),
                    "nnue_path": str(cand),
                }
    return empty


def resolve_sf_path(explicit: str | None) -> str:
    if explicit:
        return explicit
    cfg = ROOT / "out" / "sf19" / "sf19-path.txt"
    if cfg.is_file():
        raw = cfg.read_text(encoding="utf-8").strip()
        if raw and Path(raw).is_file():
            return raw
    if os.name != "nt" and _LINUX_SF19_FALLBACK.is_file():
        return str(_LINUX_SF19_FALLBACK)
    return "stockfish"


def resolve_relay_token(token_file: Path | None) -> str | None:
    if token_file is not None and token_file.expanduser().is_file():
        val = token_file.expanduser().read_text(encoding="utf-8").strip()
        if val:
            return val
    env_file = os.environ.get("AICHESS_INGEST_TOKEN_FILE", "").strip()
    if env_file and Path(env_file).expanduser().is_file():
        val = Path(env_file).expanduser().read_text(encoding="utf-8").strip()
        if val:
            return val
    env_tok = os.environ.get("AICHESS_INGEST_TOKEN", "").strip()
    if env_tok:
        return env_tok
    return None


def _pid_is_this_runner(pid: int) -> bool:
    if pid <= 0 or pid == os.getpid() or pid == os.getppid():
        return False
    marker = "run_vijo_neo_climb"
    try:
        if os.name == "nt":
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return proc.returncode == 0 and marker in (proc.stdout or "")
        proc_cmd = Path(f"/proc/{pid}/cmdline")
        if proc_cmd.exists():
            cmd = proc_cmd.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace")
            return marker in cmd
        proc = subprocess.run(
            ["ps", "-p", str(pid), "-o", "args="],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.returncode == 0 and marker in (proc.stdout or "")
    except Exception:
        return False


def claim_pid_lock(out_dir: Path) -> Path:
    """Single-instance PID lock under out_dir/climb.pid (refuses to clobber a live sibling runner)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pid_file = out_dir / "climb.pid"
    if pid_file.exists():
        try:
            old_pid = int(pid_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            old_pid = 0
        if _pid_is_this_runner(old_pid):
            raise RuntimeError(f"Another run_vijo_neo_climb instance is already running (pid {old_pid})")
    _atomic_write_text(pid_file, f"{os.getpid()}\n")
    return pid_file


def append_climb_log(out_dir: Path, event: str, **fields: object) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "climb.log"
    parts = [f"[{iso_now()}]", event]
    for key, val in fields.items():
        clean_val = _clean_no_dashes(str(val).replace("\n", " ").strip())
        parts.append(f"{key}={clean_val}")
    with log_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(" ".join(parts) + "\n")
        fh.flush()


class RelayStreamer:
    """Polite relay client for marvijo.com/ai-chess with no forced hijack mode."""

    def __init__(
        self,
        ingest_url: str,
        token: str | None,
        *,
        grace_seconds: float = DEFAULT_LIVE_SLOT_GRACE_S,
    ) -> None:
        self.ingest_url = ingest_url.rstrip("/") if ingest_url else ""
        self.token = token.strip() if token else None
        self.grace_seconds = max(0.0, float(grace_seconds))
        self.last_check_ts = 0.0
        self.blocked_by_other = False
        self.blocked_tournament_id: str | None = None
        self.last_finished_own_slug: str | None = None
        self._lock = threading.Lock()
        self._local_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @property
    def enabled(self) -> bool:
        return bool(self.ingest_url)

    def _open(self, req: urllib.request.Request, timeout: float):
        url = req.full_url
        if "127.0.0.1" in url or "localhost" in url or "::1" in url:
            return self._local_opener.open(req, timeout=timeout)
        return urllib.request.urlopen(req, timeout=timeout)

    def _headers(self, content_type: str = "application/json", gzipped: bool = False) -> dict[str, str]:
        headers = {"Content-Type": content_type}
        if gzipped:
            headers["Content-Encoding"] = "gzip"
        if self.token:
            headers["X-Ingest-Token"] = self.token
        return headers

    def _is_remote_tournament_done(self, tid: str) -> bool:
        candidates: list[str] = [self.ingest_url + "/api/tournament"]
        try:
            parsed = urllib.parse.urlparse(self.ingest_url)
            if parsed.port == 18781 and parsed.hostname:
                candidates.append(f"{parsed.scheme}://{parsed.hostname}:18780/api/tournament")
            elif parsed.port == 8781 and parsed.hostname:
                candidates.append(f"{parsed.scheme}://{parsed.hostname}:8780/api/tournament")
        except Exception:
            pass
        candidates.append(f"{DEFAULT_PUBLIC_API_URL}/api/tournament")

        for url in candidates:
            try:
                req = urllib.request.Request(
                    url,
                    method="GET",
                    headers={"Accept": "application/json", "User-Agent": "vijo-neo-runner/1.0"},
                )
                with self._open(req, timeout=4.0) as resp:
                    raw = resp.read()
                    if raw[:2] == b"\x1f\x8b":
                        raw = gzip.decompress(raw)
                    st = json.loads(raw.decode("utf-8"))
                if not isinstance(st, dict):
                    continue
                if st.get("id") and str(st.get("id")) != str(tid):
                    continue
                return bool(st.get("finished")) or bool(st.get("abandoned"))
            except Exception:
                continue
        return False

    def can_publish(self, own_slug: str, *, force_check: bool = False) -> bool:
        """Allow live state/thinking pushes only when the live slot is ours, done, or stale."""
        if not self.enabled:
            return False
        with self._lock:
            now = time.monotonic()
            if not force_check and (now - self.last_check_ts) < 15.0:
                return not self.blocked_by_other
            self.last_check_ts = now
            try:
                req = urllib.request.Request(self.ingest_url + "/healthz", method="GET")
                with self._open(req, timeout=5.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            except Exception as exc:
                print(f"[relay] /healthz probe failed ({exc}); skipping live push", flush=True)
                self.blocked_by_other = True
                self.blocked_tournament_id = None
                return False

            tid = str(data.get("tournament_id") or "").strip()
            age_raw = data.get("state_age_s")
            try:
                age = float(age_raw) if age_raw is not None else None
            except (TypeError, ValueError):
                age = None

            if not tid or tid == own_slug or (
                self.last_finished_own_slug and tid == self.last_finished_own_slug
            ):
                self.blocked_by_other = False
                self.blocked_tournament_id = None
                return True

            if bool(data.get("finished")) or bool(data.get("abandoned")):
                self.blocked_by_other = False
                self.blocked_tournament_id = None
                return True

            if age is not None and age > self.grace_seconds:
                self.blocked_by_other = False
                self.blocked_tournament_id = None
                return True

            if self._is_remote_tournament_done(tid):
                self.blocked_by_other = False
                self.blocked_tournament_id = None
                return True

            if not self.blocked_by_other or self.blocked_tournament_id != tid:
                age_str = f"{age:.0f}s" if age is not None else "unknown age"
                print(
                    f"[relay] Live slot held by {tid} ({age_str}, grace {int(self.grace_seconds)}s); "
                    "playing politely without overwriting live state.",
                    flush=True,
                )
            self.blocked_by_other = True
            self.blocked_tournament_id = tid
            return False

    def wait_for_slot(
        self,
        own_slug: str,
        *,
        poll_seconds: float,
        stop_event: threading.Event,
    ) -> bool:
        """Wait until the live slot is free or stop_event triggers."""
        while not stop_event.is_set():
            if self.can_publish(own_slug, force_check=True):
                return True
            if _sleep_interruptible(max(1.0, float(poll_seconds)), stop_event):
                return False
        return False

    def push_state(self, state: dict[str, Any], *, retries: int = 2, force_check: bool = False) -> bool:
        own_slug = str(state.get("id") or "")
        if not self.can_publish(own_slug, force_check=force_check):
            return False
        raw_bytes = json.dumps(state, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        body = gzip.compress(raw_bytes, 6)
        for attempt in range(max(1, retries)):
            req = urllib.request.Request(
                self.ingest_url + "/ingest/state",
                data=body,
                headers=self._headers("application/json", gzipped=True),
                method="POST",
            )
            try:
                with self._open(req, timeout=10.0) as resp:
                    if 200 <= resp.status < 300:
                        if bool(state.get("finished")) and own_slug:
                            with self._lock:
                                self.last_finished_own_slug = own_slug
                        return True
            except Exception as exc:
                if attempt + 1 >= retries:
                    print(f"[relay] state push failed: {exc}", flush=True)
            if attempt + 1 < retries:
                time.sleep(0.4)
        return False

    def push_thinking(self, own_slug: str, game_id: str, ply: int, text: str) -> bool:
        clean_text = _clean_no_dashes(text)
        if not clean_text or ply < 1 or ply > 1000:
            return False
        if not self.can_publish(own_slug):
            return False
        payload = {
            "tournament_id": own_slug,
            "game": game_id,
            "ply": int(ply),
            "text": clean_text,
            "from": 0,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.ingest_url + "/ingest/thinking",
            data=body,
            headers=self._headers("application/json", gzipped=False),
            method="POST",
        )
        try:
            with self._open(req, timeout=4.0) as resp:
                return 200 <= resp.status < 300
        except Exception:
            return False

    def push_archive(self, state: dict[str, Any], summary: dict[str, Any], *, retries: int = 3) -> bool:
        """Archive completed match idempotently even if a sibling engine held the live slot."""
        if not self.enabled:
            return False
        tid = str(state.get("id") or "")
        number = state.get("number")
        raw = json.dumps(
            {"summary": summary, "state": state},
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        body = gzip.compress(raw, 6)
        for attempt in range(max(1, retries)):
            req = urllib.request.Request(
                self.ingest_url + "/ingest/archive",
                data=body,
                headers=self._headers("application/json", gzipped=True),
                method="POST",
            )
            try:
                with self._open(req, timeout=15.0) as resp:
                    status = int(resp.status)
                    resp_body = resp.read().decode("utf-8", errors="replace").strip()
                    if 200 <= status < 300:
                        try:
                            info = json.loads(resp_body) if resp_body else {}
                        except ValueError:
                            info = {}
                        if isinstance(info, dict) and info.get("ok") is False:
                            print(
                                f"[relay] archive push rejected for {tid} (number={number}): {resp_body[:300]}",
                                flush=True,
                            )
                        else:
                            archived = info.get("archived") if isinstance(info, dict) else None
                            pruned = info.get("pruned") if isinstance(info, dict) else None
                            print(
                                f"[relay] archived {tid} (number={number}, archived={archived}, pruned={pruned})",
                                flush=True,
                            )
                            return True
                    else:
                        print(
                            f"[relay] archive push HTTP {status} for {tid} (attempt {attempt + 1}/{retries}): {resp_body[:300]}",
                            flush=True,
                        )
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace").strip()
                except Exception:
                    pass
                print(
                    f"[relay] archive push HTTP {exc.code} for {tid} (attempt {attempt + 1}/{retries}): "
                    f"{err_body[:300] or exc.reason}",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[relay] archive push failed for {tid} (attempt {attempt + 1}/{retries}): {exc}",
                    flush=True,
                )
            if attempt + 1 < retries:
                time.sleep(0.8)
        return False

    def probe_max_tournament_number(self) -> int:
        if not self.enabled:
            return 0
        candidates: list[str] = [self.ingest_url + "/api/tournaments"]
        try:
            parsed = urllib.parse.urlparse(self.ingest_url)
            if parsed.port == 18781 and parsed.hostname:
                candidates.append(f"{parsed.scheme}://{parsed.hostname}:18780/api/tournaments")
            elif parsed.port == 8781 and parsed.hostname:
                candidates.append(f"{parsed.scheme}://{parsed.hostname}:8780/api/tournaments")
        except Exception:
            pass
        candidates.append(f"{DEFAULT_PUBLIC_API_URL}/api/tournaments")

        best = 0
        for url in candidates:
            try:
                req = urllib.request.Request(
                    url,
                    method="GET",
                    headers={"Accept": "application/json", "User-Agent": "vijo-neo-runner/1.0"},
                )
                with self._open(req, timeout=4.0) as resp:
                    raw = resp.read()
                    if raw[:2] == b"\x1f\x8b":
                        raw = gzip.decompress(raw)
                    data = json.loads(raw.decode("utf-8"))
                rows = data.get("tournaments") if isinstance(data, dict) else None
                if not isinstance(rows, list):
                    continue
                for row in rows:
                    if isinstance(row, dict) and isinstance(row.get("number"), (int, float)):
                        best = max(best, int(row["number"]))
            except Exception:
                continue
        return best


def _parse_uci_info_line(ln: str, parsed_info: dict[str, Any]) -> int | None:
    parts = ln.split()
    eval_cp: int | None = None
    i = 1
    while i < len(parts):
        tok = parts[i]
        if tok in ("depth", "seldepth", "nodes", "nps", "time", "multipv") and i + 1 < len(parts):
            try:
                parsed_info[tok] = int(parts[i + 1])
            except ValueError:
                pass
            i += 2
        elif tok == "score" and i + 2 < len(parts):
            kind, val = parts[i + 1], parts[i + 2]
            try:
                if kind == "cp":
                    eval_cp = int(val)
                    parsed_info["cp"] = eval_cp
                    parsed_info.pop("mate", None)
                elif kind == "mate":
                    mval = int(val)
                    eval_cp = 10000 if mval > 0 else -10000
                    parsed_info["mate"] = mval
                    parsed_info.pop("cp", None)
            except ValueError:
                pass
            i += 3
        elif tok == "wdl" and i + 3 < len(parts):
            try:
                parsed_info["wdl"] = (int(parts[i + 1]), int(parts[i + 2]), int(parts[i + 3]))
            except ValueError:
                pass
            i += 4
        elif tok == "pv" and i + 1 < len(parts):
            parsed_info["pv"] = parts[i + 1:]
            break
        else:
            i += 1
    return eval_cp


def _parse_vijo_neo_info_string(line: str) -> dict[str, Any]:
    """Parse `info string vijo_neo key=value ...` metadata emitted by uci-vijo-neo."""
    body = line[len("info string vijo_neo "):].strip()
    meta: dict[str, Any] = {}
    for key, val in _KV_RE.findall(body):
        low_key = key.lower()
        if low_key in ("depth", "nodes", "nps", "score_cp", "threads", "hash_mb"):
            try:
                meta[low_key] = int(val)
                continue
            except ValueError:
                pass
        elif low_key == "rss_mb":
            try:
                meta[low_key] = round(float(val), 2)
                continue
            except ValueError:
                pass
        meta[low_key] = _clean_no_dashes(val)
    return meta


class UciClient:
    """Synchronous UCI engine wrapper with nice(19), RSS probing, and telemetry parsing."""

    def __init__(
        self,
        cmd: list[str],
        name: str,
        *,
        is_sf: bool = False,
        threads: int = 1,
        hash_mb: int = 16,
        options: dict[str, str] | None = None,
    ) -> None:
        self.cmd = list(cmd)
        self.name = name
        self.is_sf = is_sf
        self.threads = max(1, min(8, int(threads))) if not is_sf else max(1, int(threads))
        self.hash_mb = max(1, int(hash_mb))
        self.options = dict(options or {})
        self.last_info: dict[str, Any] = {}
        self.engine_id_name = name
        self.engine_version = ""

        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            popen_kwargs["preexec_fn"] = _set_nice_19

        self.proc = subprocess.Popen(self.cmd, **popen_kwargs)
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self._reader_thread = threading.Thread(
            target=self._pump_stdout,
            name=f"uci-reader-{self.name}",
            daemon=True,
        )
        self._reader_thread.start()
        self._handshake()

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    def _pump_stdout(self) -> None:
        if self.proc.stdout is None:
            self._stdout_queue.put(None)
            return
        try:
            for line in self.proc.stdout:
                self._stdout_queue.put(line)
        except Exception:
            pass
        finally:
            self._stdout_queue.put(None)

    def send(self, line: str) -> None:
        if self.proc.stdin is None or self.proc.poll() is not None:
            raise RuntimeError(f"UCI process {self.name} is not running")
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _read_until(self, token: str, timeout: float = 30.0) -> list[str]:
        lines: list[str] = []
        deadline = time.monotonic() + max(0.05, float(timeout))
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"{self.name} timed out waiting for {token}")
            try:
                raw = self._stdout_queue.get(timeout=min(remaining, 0.25))
            except queue.Empty:
                if self.proc.poll() is not None and self._stdout_queue.empty():
                    raise RuntimeError(f"{self.name} exited before {token}")
                continue
            if raw is None:
                raise RuntimeError(f"{self.name} closed stdout before {token}")
            line = raw.rstrip("\r\n")
            lines.append(line)
            if line == token or line.startswith(token + " "):
                return lines

    def _handshake(self) -> None:
        self.send("uci")
        uci_lines = self._read_until("uciok", timeout=20.0)
        for ln in uci_lines:
            if ln.startswith("id name "):
                self.engine_id_name = _clean_no_dashes(ln[len("id name "):].strip())
        self.engine_version = _extract_engine_version(self.engine_id_name)
        self.send(f"setoption name Threads value {self.threads}")
        self.send(f"setoption name Hash value {self.hash_mb}")
        if self.is_sf:
            self.send("setoption name UCI_ShowWDL value true")
        for opt_name, opt_val in self.options.items():
            if opt_val != "":
                self.send(f"setoption name {opt_name} value {opt_val}")
        self.send("isready")
        self._read_until("readyok", timeout=30.0)

    def new_game(self) -> None:
        if not self.is_sf:
            self.send(f"setoption name Threads value {self.threads}")
        self.send("ucinewgame")
        self.send("isready")
        self._read_until("readyok", timeout=20.0)

    def rss_mb(self) -> float | None:
        return _read_linux_rss_mb(self.pid)

    def go(
        self,
        fen: str,
        moves_uci: list[str],
        go_cmd: str,
        timeout: float = 60.0,
    ) -> tuple[str, int | None, dict[str, Any]]:
        if moves_uci:
            self.send(f"position fen {fen} moves {' '.join(moves_uci)}")
        else:
            self.send(f"position fen {fen}")
        self.send(go_cmd)
        lines = self._read_until("bestmove", timeout=timeout)

        bestmove = ""
        eval_cp: int | None = None
        parsed_info: dict[str, Any] = {}
        neo_meta: dict[str, Any] = {}
        comment_text = ""
        thinking_text = ""
        explain_facts: dict[str, Any] | None = None
        notes: list[str] = []

        for ln in lines:
            if ln.startswith("info string THINKING_B64 "):
                raw_b64 = ln[len("info string THINKING_B64 "):].strip()
                try:
                    decoded = base64.b64decode(raw_b64).decode("utf-8", errors="replace").strip()
                    if decoded:
                        thinking_text = _clean_no_dashes(decoded)
                except Exception:
                    pass
            elif ln.startswith("info string COMMENT "):
                comment_text = _clean_no_dashes(ln[len("info string COMMENT "):].strip())
            elif ln.startswith("info string EXPLAIN_FACTS "):
                raw_json = ln[len("info string EXPLAIN_FACTS "):].strip()
                try:
                    parsed_facts = json.loads(raw_json)
                    if isinstance(parsed_facts, dict):
                        explain_facts = parsed_facts
                except Exception:
                    pass
            elif ln.startswith("info string vijo_neo "):
                neo_meta.update(_parse_vijo_neo_info_string(ln))
                notes.append(_clean_no_dashes(ln[len("info string "):].strip()))
            elif ln.startswith("info string "):
                notes.append(_clean_no_dashes(ln[len("info string "):].strip()))
            elif ln.startswith("info "):
                cp_hit = _parse_uci_info_line(ln, parsed_info)
                if cp_hit is not None:
                    eval_cp = cp_hit
            elif ln.startswith("bestmove "):
                tokens = ln.split()
                if len(tokens) >= 2:
                    bestmove = tokens[1]

        if neo_meta:
            parsed_info["vijo_neo"] = neo_meta
            detected_ver = _extract_engine_version("", neo_meta)
            if detected_ver:
                self.engine_version = detected_ver
            if "depth" not in parsed_info and isinstance(neo_meta.get("depth"), int):
                parsed_info["depth"] = neo_meta["depth"]
            if "nodes" not in parsed_info and isinstance(neo_meta.get("nodes"), int):
                parsed_info["nodes"] = neo_meta["nodes"]
            if "nps" not in parsed_info and isinstance(neo_meta.get("nps"), int):
                parsed_info["nps"] = neo_meta["nps"]
            if "cp" not in parsed_info and "mate" not in parsed_info and isinstance(neo_meta.get("score_cp"), int):
                parsed_info["cp"] = neo_meta["score_cp"]
                eval_cp = neo_meta["score_cp"]

        if not comment_text and isinstance(explain_facts, dict):
            plain_tpl = str(explain_facts.get("plain_template") or "").strip()
            if plain_tpl:
                comment_text = _clean_no_dashes(plain_tpl)
        if comment_text:
            parsed_info["comment"] = comment_text
        if thinking_text:
            parsed_info["thinking_text"] = thinking_text
        if explain_facts is not None:
            parsed_info["explain_facts"] = explain_facts
        if notes:
            parsed_info["notes"] = notes[-3:]

        os_rss = self.rss_mb()
        if "rss_mb" in neo_meta and isinstance(neo_meta["rss_mb"], (int, float)):
            parsed_info["rss_mb"] = float(neo_meta["rss_mb"])
        elif os_rss is not None:
            parsed_info["rss_mb"] = os_rss

        self.last_info = parsed_info
        return bestmove, eval_cp, parsed_info

    def close(self, timeout: float = 2.0) -> None:
        try:
            if self.proc.poll() is None:
                try:
                    self.send("quit")
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=max(0.05, float(timeout)))
                    return
                except subprocess.TimeoutExpired:
                    pass
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=1.0)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def _dead_draw_or_gameover(board: chess.Board) -> tuple[bool, str, str]:
    """Strict FIDE game-over detection."""
    if board.is_checkmate():
        return True, ("0-1" if board.turn == chess.WHITE else "1-0"), "checkmate"
    if board.is_stalemate():
        return True, "1/2-1/2", "stalemate"
    if board.is_insufficient_material():
        return True, "1/2-1/2", "insufficient material"
    if board.is_seventyfive_moves():
        return True, "1/2-1/2", "75-move rule"
    if board.is_fivefold_repetition():
        return True, "1/2-1/2", "fivefold repetition"
    if board.is_repetition(3):
        return True, "1/2-1/2", "threefold repetition"
    if board.is_fifty_moves():
        return True, "1/2-1/2", "50-move rule"
    return False, "*", ""


def _handle_flag(
    board: chess.Board,
    side_str: str,
    mover_name: str,
    opp_name: str,
    counters: dict[str, dict[str, int]],
) -> tuple[str, str]:
    """Apply FIDE insufficient-material dead-draw rule on flag."""
    counters[mover_name]["flags"] += 1
    opp_color = not board.turn
    if board.has_insufficient_material(opp_color):
        return (
            "1/2-1/2",
            f"{mover_name} ran out of time, but {opp_name} cannot checkmate: draw (insufficient material)",
        )
    result = "0-1" if side_str == "white" else "1-0"
    return result, f"{mover_name} lost on time"


def _pv_to_san(board: chess.Board, pv_uci: list[str], limit: int = 8) -> str:
    scratch = board.copy(stack=False)
    sans: list[str] = []
    for u in pv_uci[:limit]:
        try:
            mv = chess.Move.from_uci(u)
            if mv not in scratch.legal_moves:
                break
            sans.append(scratch.san(mv))
            scratch.push(mv)
        except ValueError:
            break
    return " ".join(sans) if sans else " ".join(pv_uci[:limit])


def _to_white_pov(
    cp: int | None,
    mate: int | None,
    side_to_move_is_white: bool,
) -> tuple[int | None, int | None]:
    if side_to_move_is_white:
        return cp, mate
    return (
        -cp if cp is not None else None,
        -mate if mate is not None else None,
    )


def _format_eval_str(cp: int | None, mate: int | None) -> str:
    if mate is not None and mate != 0:
        return f"+M{abs(mate)}" if mate > 0 else f"-M{abs(mate)}"
    if cp is None:
        return "n/a"
    return f"{cp / 100.0:+.2f} ({cp:+d} cp)"


def _format_move_telemetry(
    engine_label: str,
    info: dict[str, Any],
    board: chess.Board,
    san: str,
    best_uci: str,
    elapsed_ms: int,
    *,
    threads: int,
    hash_mb: int,
    depth_label: str = "",
    include_explanation: bool = True,
) -> str:
    depth_val = info.get("depth", "?")
    nodes_val = info.get("nodes", 0)
    nps_val = info.get("nps", 0)
    eval_str = _format_eval_str(info.get("cp"), info.get("mate"))
    rss_val = info.get("rss_mb")
    rss_part = f" | rss={rss_val:.1f} MB" if isinstance(rss_val, (int, float)) else ""
    neo_meta = info.get("vijo_neo") if isinstance(info.get("vijo_neo"), dict) else {}
    ver_str = f" v{neo_meta['version']}" if neo_meta.get("version") else ""
    tag_part = f", {depth_label}" if depth_label else ""
    pv_san = _pv_to_san(board, info.get("pv") or [best_uci])

    lines = [
        f"Engine: {engine_label}{ver_str} (Threads={threads}, Hash={hash_mb}{tag_part})",
        f"Search: depth={depth_val} | nodes={nodes_val} | nps={nps_val} | {elapsed_ms} ms{rss_part}",
        f"Eval: {eval_str}",
        f"PV: {pv_san}",
        f"Decision: {san} ({best_uci})",
    ]
    meta_parts: list[str] = []
    if neo_meta.get("mode"):
        meta_parts.append(f"mode={neo_meta['mode']}")
    if neo_meta.get("model"):
        meta_parts.append(f"model={neo_meta['model']}")
    if neo_meta.get("wdl"):
        meta_parts.append(f"wdl={neo_meta['wdl']}")
    if neo_meta.get("top_policy"):
        meta_parts.append(f"top_policy={neo_meta['top_policy']}")
    if meta_parts:
        lines.append("Telemetry: " + " | ".join(meta_parts))
    if include_explanation:
        if info.get("comment"):
            lines.append(f"Note: {info['comment']}")
        if info.get("thinking_text"):
            lines.append("")
            lines.append(str(info["thinking_text"]))
    return _clean_no_dashes("\n".join(lines))


def _format_move_comment_and_thinking(
    engine_label: str,
    info: dict[str, Any],
    board: chess.Board,
    san: str,
    best_uci: str,
    elapsed_ms: int,
    *,
    threads: int,
    hash_mb: int,
    depth_label: str = "",
) -> tuple[str, str]:
    """Return (move_comment, thinking_panel_text) for viewer comment box, PGN, and thinking panel."""
    base_telemetry = _format_move_telemetry(
        engine_label=engine_label,
        info=info,
        board=board,
        san=san,
        best_uci=best_uci,
        elapsed_ms=elapsed_ms,
        threads=threads,
        hash_mb=hash_mb,
        depth_label=depth_label,
        include_explanation=False,
    )
    engine_comment = _clean_no_dashes(str(info.get("comment") or "").strip())
    engine_thinking = _clean_no_dashes(str(info.get("thinking_text") or "").strip())

    if engine_comment:
        move_comment = engine_comment
    else:
        move_comment = _format_move_telemetry(
            engine_label=engine_label,
            info=info,
            board=board,
            san=san,
            best_uci=best_uci,
            elapsed_ms=elapsed_ms,
            threads=threads,
            hash_mb=hash_mb,
            depth_label=depth_label,
            include_explanation=True,
        )

    if engine_thinking:
        thinking_panel_text = _clean_no_dashes(f"{engine_thinking}\n\n{base_telemetry}")
    elif engine_comment:
        thinking_panel_text = _clean_no_dashes(f"{engine_comment}\n\n{base_telemetry}")
    else:
        thinking_panel_text = base_telemetry

    return move_comment, thinking_panel_text


def evaluate_rung_gate(
    wins: int,
    draws: int,
    losses: int,
    rung_games: int = DEFAULT_RUNG_GAMES,
    *,
    require_no_loss: bool = False,
) -> str:
    """Evaluate Best-of-N rung gate."""
    total = max(1, int(rung_games))
    target = total / 2.0
    score = wins + 0.5 * draws
    played = wins + draws + losses
    remaining = max(0, total - played)

    if require_no_loss and losses > 0:
        return "FAILED"
    if score > target:
        return "PASSED"
    if score + remaining <= target:
        return "FAILED"
    if played >= total:
        return "FAILED"
    return "IN_PROGRESS"


def _points_for(result: str) -> tuple[float, float]:
    if result == "1-0":
        return 1.0, 0.0
    if result == "0-1":
        return 0.0, 1.0
    if result == "1/2-1/2":
        return 0.5, 0.5
    return 0.0, 0.0


def build_standings(
    games: dict[str, dict[str, Any]],
    *,
    counters: dict[str, dict[str, int]] | None = None,
) -> list[dict[str, Any]]:
    table: dict[str, dict[str, Any]] = {}
    for name in (NEO_NAME, SF_NAME):
        extra = (counters or {}).get(name, {})
        table[name] = {
            "name": name,
            "points": 0.0,
            "played": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "elo": 1500,
            "elo_delta": 0,
            "forfeits": int(extra.get("forfeits", 0)),
            "flags": int(extra.get("flags", 0)),
            "invalid_attempts": int(extra.get("invalid_attempts", 0)),
        }
    for game in games.values():
        if game.get("status") != "finished":
            continue
        w, b = game["white"], game["black"]
        wpts, bpts = _points_for(game.get("result", "*"))
        for side_name, pts in ((w, wpts), (b, bpts)):
            if side_name not in table:
                continue
            row = table[side_name]
            row["played"] += 1
            row["points"] += pts
            if pts == 1.0:
                row["wins"] += 1
            elif pts == 0.5:
                row["draws"] += 1
            else:
                row["losses"] += 1
    ordered = sorted(table.values(), key=lambda r: (-r["points"], -r["wins"], r["name"]))
    return [{**row, "rank": idx} for idx, row in enumerate(ordered, start=1)]


def _format_pgn_clock(ms: int) -> str:
    total_sec = max(0, int(round(ms / 1000.0)))
    h, rem = divmod(total_sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}"


def _game_to_pgn(
    game_dict: dict[str, Any],
    event: str,
    *,
    base_ms: int,
    inc_ms: int,
    movetime_ms: int,
    neo_version: str = "",
    neo_net: str = "",
) -> str:
    pgn_game = chess.pgn.Game()
    pgn_game.headers["Event"] = _clean_no_dashes(event)
    pgn_game.headers["Site"] = "marvijo.com/ai-chess"
    pgn_game.headers["Date"] = datetime.now(timezone.utc).strftime("%Y.%m.%d")
    pgn_game.headers["Round"] = str(game_dict.get("round", 1))
    pgn_game.headers["White"] = game_dict["white"]
    pgn_game.headers["Black"] = game_dict["black"]
    pgn_game.headers["Result"] = game_dict.get("result", "*")
    if movetime_ms > 0:
        pgn_game.headers["TimeControl"] = f"movetime={movetime_ms}ms"
    else:
        pgn_game.headers["TimeControl"] = f"{base_ms // 1000}+{inc_ms // 1000}"
    if game_dict.get("termination"):
        pgn_game.headers["Termination"] = _clean_no_dashes(str(game_dict["termination"]))
    if game_dict.get("stockfish_depth"):
        pgn_game.headers["StockfishDepth"] = str(game_dict["stockfish_depth"])
    eff_neo_version = _clean_no_dashes(str(neo_version or game_dict.get("neo_version") or "").strip())
    if eff_neo_version:
        pgn_game.headers["NeoVersion"] = eff_neo_version
    eff_neo_net = _clean_no_dashes(str(neo_net or game_dict.get("neo_net") or "").strip())
    if eff_neo_net:
        pgn_game.headers["NeoNet"] = eff_neo_net
    node = pgn_game
    for m in game_dict.get("moves") or []:
        move = chess.Move.from_uci(m["uci"])
        parts: list[str] = []
        if m.get("clock_ms") is not None:
            parts.append(f"[%clk {_format_pgn_clock(int(m['clock_ms']))}]")
        if m.get("comment"):
            pgn_comment = (
                _clean_no_dashes(str(m["comment"]).replace("\n", " | "))
                .replace("{", "(")
                .replace("}", ")")
            )
            parts.append(pgn_comment)
        node = node.add_variation(move, comment=" ".join(parts) if parts else "")
    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=True)
    return pgn_game.accept(exporter)


def _evaluate_position_sf(
    sf: UciClient,
    board: chess.Board,
    eval_depth: int,
) -> tuple[int | None, int | None, str, str, int]:
    """Run shallow SF19 evaluation on board; returns (white_cp, white_mate, best_san, pv_san, depth)."""
    if eval_depth <= 0 or board.is_game_over() or not any(board.legal_moves):
        if board.is_checkmate():
            winner_is_white = board.turn == chess.BLACK
            return (10000 if winner_is_white else -10000), (1 if winner_is_white else -1), "", "", 0
        if board.is_game_over():
            return 0, None, "", "", 0
        return None, None, "", "", 0
    best_uci, eval_cp, info = sf.go(board.fen(), [], f"go depth {eval_depth}", timeout=8.0)
    white_cp, white_mate = _to_white_pov(
        eval_cp,
        info.get("mate"),
        board.turn == chess.WHITE,
    )
    pv_list = info.get("pv") or ([best_uci] if best_uci and best_uci != "(none)" else [])
    pv_san = _pv_to_san(board, pv_list) if pv_list else ""
    best_san = ""
    if best_uci and best_uci != "(none)":
        try:
            mv = chess.Move.from_uci(best_uci)
            if mv in board.legal_moves:
                best_san = board.san(mv)
        except ValueError:
            pass
    return white_cp, white_mate, best_san, pv_san, int(info.get("depth") or eval_depth)


def _reset_sf_after_eval_error(
    sf: UciClient,
    sf_path: str,
    *,
    sf_threads: int,
    sf_hash: int,
) -> UciClient:
    try:
        sf.send("stop")
        sf._read_until("bestmove", timeout=2.0)
        return sf
    except Exception:
        sf.close(timeout=0.5)
        return UciClient(
            [sf_path],
            SF_NAME,
            is_sf=True,
            threads=sf_threads,
            hash_mb=sf_hash,
        )


def _save_rung_state(
    state_path: Path,
    state: dict[str, Any],
    counters: dict[str, dict[str, int]],
) -> None:
    state["standings"] = build_standings(state["games"], counters=counters)
    state["updated_at"] = iso_now()
    state["updated_epoch_ms"] = int(time.time() * 1000)
    atomic_write_json(state_path, state)


def _build_archive_summary(
    state: dict[str, Any],
    *,
    depth: int | str,
    attempt: int,
    wins: int,
    draws: int,
    losses: int,
    gate: str,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "id": state["id"],
        "number": state["number"],
        "title": state["title"],
        "finished": bool(state.get("finished")),
        "abandoned": bool(state.get("abandoned")),
        "champion": state.get("champion"),
        "players": [p["name"] for p in state["players"]],
        "games": len(state["games"]),
        "rounds": len(state["rounds"]),
        "depth": depth,
        "attempt": attempt,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "gate": gate,
        "created_at": state["created_at"],
        "updated_at": state["updated_at"],
        "updated_epoch_ms": state["updated_epoch_ms"],
    }
    if state.get("stop_reason"):
        summary["stop_reason"] = state["stop_reason"]
    return summary


def _go_cmd_for_clock(
    side_str: str,
    clocks: dict[str, int],
    *,
    inc_ms: int,
    movetime_ms: int,
) -> str:
    if movetime_ms > 0:
        return f"go movetime {int(movetime_ms)}"
    wtime = max(1, int(clocks["white"]))
    btime = max(1, int(clocks["black"]))
    inc = max(0, int(inc_ms))
    return f"go wtime {wtime} btime {btime} winc {inc} binc {inc}"


def run_rung(
    *,
    depth: int | str,
    attempt: int,
    match_number: int,
    args: argparse.Namespace,
    neo_cmd: list[str],
    sf_path: str,
    relay: RelayStreamer | None,
    steps_history: list[dict[str, Any]],
    starting_total_games: int,
    stop_event: threading.Event,
) -> dict[str, Any]:
    out_dir: Path = args.out_dir
    live_dir = out_dir / "live"
    games_dir = out_dir / "games"
    live_dir.mkdir(parents=True, exist_ok=True)
    games_dir.mkdir(parents=True, exist_ok=True)

    slug = _make_tournament_slug(depth, attempt)
    state_path = live_dir / f"{slug}-tournament.json"
    depth_label = _format_depth_label(depth)
    title = f"{NEO_NAME} vs {SF_NAME} - {depth_label} (Bo{args.rung_games} Attempt {attempt})"
    wins_needed = (args.rung_games // 2) + 1
    target_label: int | str = UNLIMITED_DEPTH if args.include_unlimited else args.max_fixed_depth

    if relay is not None and args.wait_for_live_slot:
        relay.wait_for_slot(
            slug,
            poll_seconds=args.live_slot_poll_seconds,
            stop_event=stop_event,
        )

    counters: dict[str, dict[str, int]] = {
        NEO_NAME: {"forfeits": 0, "flags": 0, "invalid_attempts": 0},
        SF_NAME: {"forfeits": 0, "flags": 0, "invalid_attempts": 0},
    }

    neo_threads = max(1, min(8, int(getattr(args, "neo_threads", DEFAULT_NEO_THREADS))))
    neo_options = build_neo_uci_options(neo_cmd, args)
    nnue_info = resolve_active_nnue(
        neo_options.get("EvalFile") or getattr(args, "nnue_file", None),
        neo_cmd=neo_cmd,
    )
    nnue_net = nnue_info["nnue_net"]
    nnue_sha256 = nnue_info["nnue_sha256"]
    neo_net_header = _format_neo_net_header(nnue_net, nnue_sha256)
    engine_version = ""
    neo_model_parts = [f"Threads={neo_threads}", f"Hash={args.neo_hash}"]
    if _is_tf_engine_cmd(neo_cmd, getattr(args, "tf_model", None)):
        neo_model_parts.append("TF")
        if neo_options.get("MaxNodes"):
            neo_model_parts.append(f"MaxNodes={neo_options['MaxNodes']}")
        if neo_options.get("ModelFile"):
            neo_model_parts.append(f"Model={Path(neo_options['ModelFile']).name}")
    if neo_options.get("ExplainModelFile"):
        neo_model_parts.append(f"Explainer={Path(neo_options['ExplainModelFile']).name}")
    if neo_options.get("EvalFile"):
        neo_model_parts.append(f"NNUE={Path(neo_options['EvalFile']).name}")
    neo_model_desc = f"{NEO_NAME} ({', '.join(neo_model_parts)})"

    state: dict[str, Any] = {
        "id": slug,
        "number": match_number,
        "title": title,
        "format": "match",
        "players": [
            {
                "name": NEO_NAME,
                "provider": "uci",
                "model": neo_model_desc,
            },
            {
                "name": SF_NAME,
                "provider": "uci",
                "model": f"stockfish-19 (Threads={args.sf_threads}, Hash={args.sf_hash})",
            },
        ],
        "standings": [],
        "ladder": {
            "player": SF_NAME,
            "start_depth": args.start_depth,
            "wins_to_step": wins_needed,
            "series_games": args.rung_games,
            "players": {
                NEO_NAME: {
                    "depth": depth,
                    "streak": 0,
                    "score": 0.0,
                    "series_games": args.rung_games,
                    "target": target_label,
                    "steps": list(steps_history),
                }
            },
        },
        "config": {
            "timeControlMs": args.base_ms,
            "incrementMs": args.inc_ms,
            "movetimeMs": args.movetime_ms,
            "maxAttempts": args.max_attempts_per_depth,
            "requireNoLoss": bool(args.require_no_loss),
            "startElo": 1500,
            "eloK": 32,
            "rounds": args.rung_games,
        },
        "current_round": 1,
        "rounds": [],
        "games": {},
        "games_total": args.rung_games,
        "eval_track": {},
        "analysis": {},
        "analysis_engine": SF_NAME,
        "annotation_engine": SF_NAME,
        "commentary": False,
        "finished": False,
        "abandoned": False,
        "stop_reason": None,
        "winner": None,
        "champion": None,
        "live_url": f"https://marvijo.com/ai-chess?id={slug}",
        "created_at": iso_now(),
        "updated_at": iso_now(),
        "updated_epoch_ms": int(time.time() * 1000),
    }

    neo: UciClient | None = None
    sf: UciClient | None = None
    eval_sf: UciClient | None = None
    eval_depth = max(0, int(args.eval_depth))
    wins = draws = losses = 0
    gate_status = "IN_PROGRESS"
    pgn_chunks: list[str] = []
    total_games = starting_total_games

    try:
        neo = UciClient(
            neo_cmd,
            NEO_NAME,
            is_sf=False,
            threads=neo_threads,
            hash_mb=args.neo_hash,
            options=neo_options,
        )
        sf = UciClient(
            [sf_path],
            SF_NAME,
            is_sf=True,
            threads=args.sf_threads,
            hash_mb=args.sf_hash,
        )
        if eval_depth > 0:
            eval_sf = UciClient(
                [sf_path],
                SF_NAME + " (eval)",
                is_sf=True,
                threads=1,
                hash_mb=16,
            )

        engine_version = neo.engine_version or _extract_engine_version(neo.engine_id_name)
        append_climb_log(
            out_dir,
            "rung_start",
            depth=depth,
            attempt=attempt,
            match_number=match_number,
            rung_games=args.rung_games,
            base_ms=args.base_ms,
            inc_ms=args.inc_ms,
            movetime_ms=args.movetime_ms,
            engine_version=engine_version or "unknown",
            nnue_net=nnue_net or "none",
            nnue_sha256=nnue_sha256 or "none",
            slug=slug,
        )

        for game_idx in range(1, args.rung_games + 1):
            if stop_event.is_set():
                raise KeyboardInterrupt("stop requested")

            total_games += 1
            gid = f"r{game_idx}b1"
            neo_is_white = (game_idx % 2 == 1)
            white_name = NEO_NAME if neo_is_white else SF_NAME
            black_name = SF_NAME if neo_is_white else NEO_NAME

            state["current_round"] = game_idx
            state["rounds"].append(
                {
                    "round": game_idx,
                    "status": "live",
                    "pairings": [{"game_id": gid, "white": white_name, "black": black_name}],
                }
            )
            game_dict: dict[str, Any] = {
                "id": gid,
                "board": 1,
                "round": game_idx,
                "white": white_name,
                "black": black_name,
                "status": "live",
                "result": "*",
                "termination": "",
                "fen": chess.STARTING_FEN,
                "moves": [],
                "clocks": {"white": args.base_ms, "black": args.base_ms},
                "thinking": None,
                "start": iso_now(),
                "stockfish_depth": depth,
            }
            state["games"][gid] = game_dict

            neo.new_game()
            sf.new_game()
            if eval_sf is not None:
                eval_sf.new_game()

            if isinstance(depth, int) and eval_depth > 0:
                init_eval_depth = min(eval_depth, max(1, depth))
            else:
                init_eval_depth = eval_depth

            if eval_sf is not None and init_eval_depth > 0:
                try:
                    cp0, mate0, best0, pv0, d0 = _evaluate_position_sf(eval_sf, chess.Board(), init_eval_depth)
                except Exception as eval_exc:
                    append_climb_log(
                        out_dir,
                        "sf_eval_warning",
                        depth=depth,
                        game_id=gid,
                        ply=0,
                        error=f"{type(eval_exc).__name__}: {eval_exc}",
                    )
                    eval_sf = _reset_sf_after_eval_error(
                        eval_sf, sf_path, sf_threads=1, sf_hash=16
                    )
                    cp0, mate0, best0, pv0, d0 = None, None, "", "", init_eval_depth
                state["eval_track"][gid] = {
                    "depth": d0 or init_eval_depth,
                    "cp": [cp0 if cp0 is not None else 0],
                    "best": [best0 or ""],
                }
                if cp0 is not None or mate0 is not None:
                    ann0: dict[str, Any] = {
                        "depth": d0,
                        "best": best0,
                        "pv": pv0,
                        "engine": SF_NAME,
                    }
                    if mate0 is not None:
                        ann0["mate"] = mate0
                    elif cp0 is not None:
                        ann0["cp"] = cp0
                    state["analysis"][gid] = ann0

            _save_rung_state(state_path, state, counters)
            if relay is not None:
                relay.push_state(state, retries=2, force_check=True)

            append_climb_log(
                out_dir,
                "game_start",
                depth=depth,
                attempt=attempt,
                game_id=gid,
                round=game_idx,
                white=white_name,
                black=black_name,
            )

            board = chess.Board()
            moves_uci: list[str] = []
            clocks = {"white": args.base_ms, "black": args.base_ms}

            for ply in range(1, args.max_plies + 1):
                if stop_event.is_set():
                    raise KeyboardInterrupt("stop requested")

                over, res, term = _dead_draw_or_gameover(board)
                if over:
                    game_dict["result"] = res
                    game_dict["termination"] = term
                    break

                side_str = "white" if board.turn == chess.WHITE else "black"
                is_neo_turn = (board.turn == chess.WHITE and neo_is_white) or (
                    board.turn == chess.BLACK and not neo_is_white
                )
                mover_name = NEO_NAME if is_neo_turn else SF_NAME
                opp_name = SF_NAME if is_neo_turn else NEO_NAME
                engine = neo if is_neo_turn else sf

                if args.movetime_ms <= 0 and clocks[side_str] <= 0:
                    clocks[side_str] = 0
                    game_dict["clocks"] = dict(clocks)
                    game_dict["thinking"] = None
                    game_dict["result"], game_dict["termination"] = _handle_flag(
                        board, side_str, mover_name, opp_name, counters
                    )
                    break

                turn_start = time.monotonic()
                game_dict["thinking"] = {
                    "side": side_str,
                    "since_epoch_ms": int(time.time() * 1000),
                }
                _save_rung_state(state_path, state, counters)
                if relay is not None:
                    relay.push_state(state, retries=1)

                if is_neo_turn or depth == UNLIMITED_DEPTH:
                    go_cmd = _go_cmd_for_clock(
                        side_str, clocks, inc_ms=args.inc_ms, movetime_ms=args.movetime_ms
                    )
                else:
                    go_cmd = f"go depth {int(depth)}"

                if args.movetime_ms > 0:
                    go_timeout_s = max(5.0, (args.movetime_ms / 1000.0) + 10.0)
                else:
                    go_timeout_s = max(1.0, (clocks[side_str] / 1000.0) + 2.0)

                try:
                    best_uci, eval_cp, info = engine.go(
                        chess.STARTING_FEN,
                        moves_uci,
                        go_cmd,
                        timeout=go_timeout_s,
                    )
                except Exception as exc:
                    elapsed_ms = max(1, int((time.monotonic() - turn_start) * 1000))
                    if args.movetime_ms <= 0 and (
                        isinstance(exc, TimeoutError) or elapsed_ms >= clocks[side_str]
                    ):
                        clocks[side_str] = 0
                        game_dict["clocks"] = dict(clocks)
                        game_dict["thinking"] = None
                        game_dict["result"], game_dict["termination"] = _handle_flag(
                            board, side_str, mover_name, opp_name, counters
                        )
                    else:
                        counters[mover_name]["forfeits"] += 1
                        game_dict["thinking"] = None
                        game_dict["result"] = "0-1" if side_str == "white" else "1-0"
                        game_dict["termination"] = _clean_no_dashes(
                            f"{mover_name} engine error: {exc}"
                        )
                    break

                elapsed_ms = max(1, int((time.monotonic() - turn_start) * 1000))
                if args.movetime_ms <= 0 and elapsed_ms >= clocks[side_str]:
                    clocks[side_str] = 0
                    game_dict["clocks"] = dict(clocks)
                    game_dict["thinking"] = None
                    game_dict["result"], game_dict["termination"] = _handle_flag(
                        board, side_str, mover_name, opp_name, counters
                    )
                    break

                try:
                    move = chess.Move.from_uci(best_uci)
                except ValueError:
                    move = chess.Move.null()

                if not best_uci or best_uci == "(none)" or move not in board.legal_moves:
                    counters[mover_name]["forfeits"] += 1
                    counters[mover_name]["invalid_attempts"] += 1
                    game_dict["thinking"] = None
                    game_dict["result"] = "0-1" if side_str == "white" else "1-0"
                    game_dict["termination"] = _clean_no_dashes(
                        f"{mover_name} forfeit: illegal or empty move {best_uci!r}"
                    )
                    break

                if args.movetime_ms <= 0:
                    clocks[side_str] = max(0, clocks[side_str] - elapsed_ms + args.inc_ms)
                game_dict["clocks"] = dict(clocks)
                game_dict["thinking"] = None

                san = board.san(move)
                comment, thinking_panel_text = _format_move_comment_and_thinking(
                    engine_label=mover_name,
                    info=info,
                    board=board,
                    san=san,
                    best_uci=best_uci,
                    elapsed_ms=elapsed_ms,
                    threads=neo_threads if is_neo_turn else args.sf_threads,
                    hash_mb=args.neo_hash if is_neo_turn else args.sf_hash,
                    depth_label="" if is_neo_turn else depth_label,
                )

                white_cp, white_mate = _to_white_pov(
                    eval_cp,
                    info.get("mate"),
                    board.turn == chess.WHITE,
                )
                pv_san = _pv_to_san(board, info.get("pv") or [best_uci])
                best_san = san
                used_depth = int(info.get("depth") or (depth if isinstance(depth, int) else 0))

                board.push(move)
                moves_uci.append(best_uci)

                if is_neo_turn and eval_sf is not None and eval_depth > 0:
                    post_depth = min(eval_depth, max(4, int(depth))) if isinstance(depth, int) else eval_depth
                    try:
                        white_cp, white_mate, best_san, pv_san, used_depth = _evaluate_position_sf(
                            eval_sf, board, post_depth
                        )
                    except Exception as eval_exc:
                        append_climb_log(
                            out_dir,
                            "sf_eval_warning",
                            depth=depth,
                            game_id=gid,
                            ply=ply,
                            error=f"{type(eval_exc).__name__}: {eval_exc}",
                        )
                        eval_sf = _reset_sf_after_eval_error(
                            eval_sf, sf_path, sf_threads=1, sf_hash=16
                        )

                _atomic_write_text(
                    live_dir / f"{slug}-{gid}-ply{ply}.thinking.txt",
                    thinking_panel_text + "\n",
                )
                if relay is not None:
                    relay.push_thinking(slug, gid, ply, thinking_panel_text)

                move_entry: dict[str, Any] = {
                    "ply": ply,
                    "side": side_str,
                    "san": san,
                    "uci": best_uci,
                    "tries": 1,
                    "elapsed_ms": elapsed_ms,
                    "clock_ms": clocks[side_str],
                    "comment": comment,
                    "eval_pov": "white",
                }
                if isinstance(info.get("explain_facts"), dict):
                    move_entry["explain_facts"] = info["explain_facts"]
                if white_cp is not None:
                    move_entry["eval_cp"] = white_cp
                if white_mate is not None and white_mate != 0:
                    move_entry["mate"] = white_mate
                if pv_san:
                    move_entry["sf_pv"] = pv_san
                if isinstance(info.get("rss_mb"), (int, float)):
                    move_entry["rss_mb"] = float(info["rss_mb"])

                game_dict["moves"].append(move_entry)
                game_dict["fen"] = board.fen()

                if eval_depth > 0 or white_cp is not None or white_mate is not None:
                    track = state["eval_track"].setdefault(
                        gid, {"depth": used_depth, "cp": [], "best": []}
                    )
                    track["depth"] = used_depth or track.get("depth") or 0
                    track["cp"].append(white_cp)
                    track["best"].append(best_san)
                    if white_cp is not None or white_mate is not None:
                        ann: dict[str, Any] = {
                            "depth": used_depth,
                            "best": best_san,
                            "pv": pv_san,
                            "engine": SF_NAME if (not is_neo_turn or eval_depth > 0) else NEO_NAME,
                        }
                        if white_mate is not None and white_mate != 0:
                            ann["mate"] = white_mate
                        elif white_cp is not None:
                            ann["cp"] = white_cp
                        state["analysis"][gid] = ann

                _save_rung_state(state_path, state, counters)
                if relay is not None:
                    relay.push_state(state, retries=1)
            else:
                game_dict["thinking"] = None
                game_dict["result"] = "1/2-1/2"
                game_dict["termination"] = "max plies reached"

            if game_dict["result"] == "*":
                over, res, term = _dead_draw_or_gameover(board)
                game_dict["result"] = res if over else "1/2-1/2"
                game_dict["termination"] = term or "adjudicated draw"

            game_dict["thinking"] = None
            game_dict["status"] = "finished"
            game_dict["end"] = iso_now()
            state["rounds"][-1]["status"] = "finished"

            res = game_dict["result"]
            if (res == "1-0" and neo_is_white) or (res == "0-1" and not neo_is_white):
                wins += 1
            elif res == "1/2-1/2":
                draws += 1
            else:
                losses += 1

            neo_score = wins + 0.5 * draws
            state["ladder"]["players"][NEO_NAME]["streak"] = wins
            state["ladder"]["players"][NEO_NAME]["score"] = neo_score
            _save_rung_state(state_path, state, counters)

            engine_version = neo.engine_version or engine_version
            pgn_str = _game_to_pgn(
                game_dict,
                title,
                base_ms=args.base_ms,
                inc_ms=args.inc_ms,
                movetime_ms=args.movetime_ms,
                neo_version=engine_version,
                neo_net=neo_net_header,
            )
            pgn_chunks.append(pgn_str)
            with (games_dir / "all-games.pgn").open("a", encoding="utf-8", newline="\n") as pgn_fh:
                pgn_fh.write(pgn_str + "\n\n")

            gate_status = evaluate_rung_gate(
                wins,
                draws,
                losses,
                rung_games=args.rung_games,
                require_no_loss=bool(args.require_no_loss),
            )

            if relay is not None:
                relay.push_state(state, retries=2)

            append_climb_log(
                out_dir,
                "game_finish",
                depth=depth,
                attempt=attempt,
                game_id=gid,
                result=res,
                termination=game_dict["termination"],
                wins=wins,
                draws=draws,
                losses=losses,
                gate=gate_status,
            )

            if gate_status != "IN_PROGRESS":
                break

        state["finished"] = True
        state["abandoned"] = False
        if gate_status == "PASSED":
            state["winner"] = NEO_NAME
        elif gate_status == "FAILED":
            state["winner"] = SF_NAME
        state["champion"] = state["winner"]
        _save_rung_state(state_path, state, counters)

        match_pgn_path = games_dir / f"{slug}.pgn"
        _atomic_write_text(match_pgn_path, "\n\n".join(pgn_chunks) + "\n")

        if relay is not None:
            relay.push_state(state, retries=2, force_check=True)
            with relay._lock:
                relay.last_finished_own_slug = slug
            relay.push_archive(
                state,
                _build_archive_summary(
                    state,
                    depth=depth,
                    attempt=attempt,
                    wins=wins,
                    draws=draws,
                    losses=losses,
                    gate=gate_status,
                ),
                retries=3,
            )

        engine_version = neo.engine_version or engine_version
        append_climb_log(
            out_dir,
            "rung_finish",
            depth=depth,
            attempt=attempt,
            gate=gate_status,
            wins=wins,
            draws=draws,
            losses=losses,
            engine_version=engine_version or "unknown",
            nnue_net=nnue_net or "none",
            nnue_sha256=nnue_sha256 or "none",
            slug=slug,
        )

        return {
            "slug": slug,
            "depth": depth,
            "attempt": attempt,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "score": wins + 0.5 * draws,
            "gate": gate_status,
            "engine_version": engine_version,
            "nnue_net": nnue_net,
            "nnue_sha256": nnue_sha256,
            "total_games": total_games,
            "state_path": str(state_path),
            "pgn_path": str(match_pgn_path),
            "finished": True,
        }
    except BaseException as exc:
        if not state.get("finished"):
            try:
                stop_reason = _clean_no_dashes(
                    f"Runner stopped: {type(exc).__name__}: {exc}"
                )
                now_iso = iso_now()
                for g in state.get("games", {}).values():
                    if isinstance(g, dict) and g.get("status") in ("live", "running", "pending"):
                        g["thinking"] = None
                        g["status"] = "aborted"
                        if not g.get("result"):
                            g["result"] = "*"
                        if not g.get("termination"):
                            g["termination"] = stop_reason
                        if not g.get("end"):
                            g["end"] = now_iso
                for rnd in state.get("rounds", []):
                    if isinstance(rnd, dict) and rnd.get("status") in ("live", "running", "playing"):
                        rnd["status"] = "aborted"
                state["finished"] = True
                state["abandoned"] = True
                state["stop_reason"] = stop_reason
                _save_rung_state(state_path, state, counters)
                if relay is not None:
                    relay.push_state(state, retries=2, force_check=True)
                append_climb_log(
                    out_dir,
                    "rung_aborted",
                    depth=depth,
                    attempt=attempt,
                    slug=slug,
                    error=stop_reason,
                )
            except Exception:
                pass
        raise
    finally:
        if neo is not None:
            neo.close()
        if sf is not None:
            sf.close()
        if eval_sf is not None:
            eval_sf.close()


def _load_or_init_climb_state(
    args: argparse.Namespace,
    rungs: list[int | str],
) -> tuple[Path, dict[str, Any]]:
    climb_state_path = args.out_dir / "state.json"
    if climb_state_path.is_file():
        data = json.loads(climb_state_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data["base_ms"] = args.base_ms
            data["inc_ms"] = args.inc_ms
            data["movetime_ms"] = args.movetime_ms
            data.setdefault("attempt_by_depth", {})
            data.setdefault("steps", [])
            data.setdefault("history", [])
            data.setdefault("total_games", 0)
            data.setdefault("current_depth", rungs[0])
            return climb_state_path, data
    return climb_state_path, {
        "id": f"{TOURNAMENT_PREFIX}climb",
        "current_depth": rungs[0],
        "start_depth": args.start_depth,
        "max_fixed_depth": args.max_fixed_depth,
        "include_unlimited": bool(args.include_unlimited),
        "rung_games": args.rung_games,
        "base_ms": args.base_ms,
        "inc_ms": args.inc_ms,
        "movetime_ms": args.movetime_ms,
        "match_number": max(0, int(args.tournament_number) - 1),
        "attempt_by_depth": {},
        "total_games": 0,
        "steps": [],
        "history": [],
        "finished": False,
        "updated_at": iso_now(),
    }


def _sync_ladder_summary(
    climb_state: dict[str, Any],
    last_summary: dict[str, Any],
    rungs: list[int | str],
) -> None:
    """Mirror latest match fields onto out-dir/state.json for resume and quick inspection."""
    climb_state["last_tournament_id"] = last_summary["slug"]
    climb_state["last_gate"] = last_summary["gate"]
    climb_state["finished"] = bool(last_summary.get("finished", True))
    climb_state["players"] = [
        {"name": NEO_NAME, "provider": "uci"},
        {"name": SF_NAME, "provider": "uci"},
    ]
    climb_state["games"] = last_summary.get("total_games", climb_state.get("total_games", 0))
    climb_state["ladder"] = {
        "player": SF_NAME,
        "current_depth": climb_state["current_depth"],
        "rungs": rungs,
        "steps": list(climb_state.get("steps", [])),
    }


def run_climb(args: argparse.Namespace) -> int:
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pid_file = claim_pid_lock(out_dir)

    stop_event = threading.Event()
    prev_sigint: Any = None
    prev_sigterm: Any = None

    def _request_stop(_signum: int, _frame: Any) -> None:
        stop_event.set()
        raise KeyboardInterrupt("signal received")

    if threading.current_thread() is threading.main_thread():
        try:
            prev_sigint = signal.signal(signal.SIGINT, _request_stop)
        except (ValueError, OSError):
            prev_sigint = None
        if hasattr(signal, "SIGTERM"):
            try:
                prev_sigterm = signal.signal(signal.SIGTERM, _request_stop)
            except (ValueError, OSError):
                prev_sigterm = None

    try:
        neo_cmd = resolve_engine_cmd(args.engine_cmd, prefer_tf=bool(getattr(args, "tf_model", None)))
        sf_path = resolve_sf_path(args.sf_path)
        relay: RelayStreamer | None = None
        if not args.no_relay and (args.relay_ingest or "").strip():
            token = resolve_relay_token(args.token_file)
            relay = RelayStreamer(
                args.relay_ingest,
                token,
                grace_seconds=args.live_slot_grace_seconds,
            )

        rungs = _build_rung_sequence(
            args.start_depth, args.max_fixed_depth, bool(args.include_unlimited)
        )
        climb_state_path, climb_state = _load_or_init_climb_state(args, rungs)

        cur_depth = climb_state.get("current_depth", rungs[0])
        if cur_depth in rungs:
            rung_idx = rungs.index(cur_depth)
        else:
            rung_idx = 0
            cur_depth = rungs[0]
            climb_state["current_depth"] = cur_depth

        rungs_played = 0
        while rung_idx < len(rungs):
            if stop_event.is_set():
                return 130
            if args.max_rungs > 0 and rungs_played >= args.max_rungs:
                append_climb_log(out_dir, "max_rungs_reached", max_rungs=args.max_rungs)
                return 0

            depth = rungs[rung_idx]
            depth_key = str(depth)
            attempt = int(climb_state["attempt_by_depth"].get(depth_key, 0)) + 1
            if args.max_attempts_per_depth > 0 and attempt > args.max_attempts_per_depth:
                append_climb_log(
                    out_dir,
                    "max_attempts_reached",
                    depth=depth,
                    max_attempts=args.max_attempts_per_depth,
                )
                return 2

            if relay is not None:
                remote_max = relay.probe_max_tournament_number()
                if remote_max > int(climb_state.get("match_number", 0)):
                    climb_state["match_number"] = remote_max

            climb_state["attempt_by_depth"][depth_key] = attempt
            climb_state["match_number"] = int(climb_state.get("match_number", 0)) + 1
            climb_state["current_depth"] = depth
            climb_state["finished"] = False
            climb_state["updated_at"] = iso_now()
            atomic_write_json(climb_state_path, climb_state)

            summary = run_rung(
                depth=depth,
                attempt=attempt,
                match_number=climb_state["match_number"],
                args=args,
                neo_cmd=neo_cmd,
                sf_path=sf_path,
                relay=relay,
                steps_history=climb_state.get("steps", []),
                starting_total_games=int(climb_state.get("total_games", 0)),
                stop_event=stop_event,
            )

            rungs_played += 1
            climb_state["total_games"] = summary["total_games"]
            climb_state.setdefault("history", []).append(summary)

            if summary["gate"] == "PASSED":
                climb_state.setdefault("steps", []).append(
                    {
                        "depth": depth,
                        "attempt": attempt,
                        "wins": summary["wins"],
                        "draws": summary["draws"],
                        "losses": summary["losses"],
                        "score": summary["score"],
                    }
                )
                rung_idx += 1
                if rung_idx < len(rungs):
                    climb_state["current_depth"] = rungs[rung_idx]
                    append_climb_log(
                        out_dir,
                        "depth_advanced",
                        from_depth=depth,
                        to_depth=rungs[rung_idx],
                        attempt=attempt,
                    )
                else:
                    climb_state["current_depth"] = depth
                    append_climb_log(out_dir, "climb_completed", final_depth=depth)

            _sync_ladder_summary(climb_state, summary, rungs)
            climb_state["updated_at"] = iso_now()
            atomic_write_json(climb_state_path, climb_state)

            if args.max_rungs > 0 and rungs_played >= args.max_rungs:
                append_climb_log(out_dir, "max_rungs_reached", max_rungs=args.max_rungs)
                return 0
            if rung_idx >= len(rungs):
                return 0

            if args.inter_match_wait_seconds > 0:
                append_climb_log(
                    out_dir,
                    "inter_match_wait",
                    seconds=args.inter_match_wait_seconds,
                    next_depth=rungs[rung_idx],
                )
                if _sleep_interruptible(args.inter_match_wait_seconds, stop_event):
                    return 130

        return 0
    except KeyboardInterrupt:
        append_climb_log(out_dir, "interrupted")
        return 130
    finally:
        if threading.current_thread() is threading.main_thread():
            if prev_sigint is not None:
                try:
                    signal.signal(signal.SIGINT, prev_sigint)
                except (ValueError, OSError):
                    pass
            if prev_sigterm is not None and hasattr(signal, "SIGTERM"):
                try:
                    signal.signal(signal.SIGTERM, prev_sigterm)
                except (ValueError, OSError):
                    pass
        try:
            if pid_file.exists() and pid_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
                pid_file.unlink(missing_ok=True)
        except OSError:
            pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-cmd", default=None, help="Command line for uci-vijo-neo.")
    parser.add_argument("--sf-path", default=None, help="Path to Stockfish 19 binary.")
    parser.add_argument("--start-depth", type=int, default=DEFAULT_START_DEPTH)
    parser.add_argument("--max-fixed-depth", type=int, default=DEFAULT_MAX_FIXED_DEPTH)
    parser.add_argument(
        "--include-unlimited",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Climb onto full-strength time-controlled SF19 after max-fixed-depth (default True).",
    )
    parser.add_argument("--rung-games", type=int, default=DEFAULT_RUNG_GAMES)
    parser.add_argument(
        "--require-no-loss",
        action="store_true",
        default=False,
        help="Fail the rung immediately on any loss (default False: majority score advances).",
    )
    parser.add_argument(
        "--max-attempts-per-depth",
        type=int,
        default=0,
        help="Max attempts per depth (0 = retry indefinitely).",
    )
    parser.add_argument("--max-rungs", type=int, default=0, help="Stop after N rungs (0 = no cap).")
    parser.add_argument(
        "--base-ms",
        type=int,
        default=DEFAULT_BASE_MS,
        help="Base clock per player in ms (default 180000 = 3 min).",
    )
    parser.add_argument(
        "--inc-ms",
        type=int,
        default=DEFAULT_INC_MS,
        help="Per-move increment in ms (default 0 = 3+0).",
    )
    parser.add_argument(
        "--movetime-ms",
        type=int,
        default=0,
        help="Fixed movetime per move in ms (0 uses base-ms + inc-ms clock mode).",
    )
    parser.add_argument("--max-plies", type=int, default=DEFAULT_MAX_PLIES)
    parser.add_argument(
        "--neo-threads",
        "--threads",
        dest="neo_threads",
        type=int,
        default=DEFAULT_NEO_THREADS,
        help="UCI Threads for uci-vijo-neo / uci-vijo-neo-tf (clamped 1..8, default 1).",
    )
    parser.add_argument("--neo-hash", type=int, default=DEFAULT_NEO_HASH)
    parser.add_argument(
        "--tf-model",
        default=None,
        help="Optional Transformer .vtf model path for uci-vijo-neo-tf (ModelFile UCI option).",
    )
    parser.add_argument(
        "--tf-max-nodes",
        type=int,
        default=None,
        help="Optional MaxNodes UCI option for uci-vijo-neo-tf.",
    )
    parser.add_argument(
        "--explainer-model",
        default=None,
        help="Optional Explainer .vslm model path (ExplainModelFile UCI option).",
    )
    parser.add_argument(
        "--nnue-file",
        default=None,
        help="Optional NNUE .vnnue eval file path (EvalFile UCI option).",
    )
    parser.add_argument(
        "--explain-moves",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable non-LLM move explanations via ExplainMoves UCI option (default True).",
    )
    parser.add_argument("--sf-threads", type=int, default=DEFAULT_SF_THREADS)
    parser.add_argument("--sf-hash", type=int, default=DEFAULT_SF_HASH)
    parser.add_argument(
        "--eval-depth",
        type=int,
        default=DEFAULT_EVAL_DEPTH,
        help="Optional separate SF19 eval process depth after neo moves (0 disables, default 0).",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--relay-ingest", default=DEFAULT_RELAY_URL)
    parser.add_argument("--token-file", type=Path, default=DEFAULT_TOKEN_FILE)
    parser.add_argument("--no-relay", action="store_true", help="Disable relay pushes.")
    parser.add_argument(
        "--inter-match-wait-seconds",
        type=float,
        default=DEFAULT_INTER_MATCH_WAIT_S,
        help="Polite pause between matches so sibling engines can take the live slot (default 30s).",
    )
    parser.add_argument(
        "--live-slot-grace-seconds",
        type=float,
        default=DEFAULT_LIVE_SLOT_GRACE_S,
        help="Do not publish live state while another tournament updated within this window (default 300s).",
    )
    parser.add_argument(
        "--wait-for-live-slot",
        action="store_true",
        default=False,
        help="Wait politely before starting a rung if another engine holds the live slot.",
    )
    parser.add_argument(
        "--live-slot-poll-seconds",
        type=float,
        default=DEFAULT_LIVE_SLOT_POLL_S,
        help="Poll interval while waiting for the live slot (default 10s).",
    )
    parser.add_argument("--tournament-number", type=int, default=1)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.rung_games < 1:
        parser.error("--rung-games must be >= 1")
    if args.start_depth < 1 or args.max_fixed_depth < args.start_depth:
        parser.error("--max-fixed-depth must be >= --start-depth >= 1")
    args.neo_threads = max(1, min(8, int(args.neo_threads)))
    if args.sf_threads < 1:
        parser.error("--sf-threads must be >= 1")
    if args.neo_hash < 1 or args.sf_hash < 1:
        parser.error("--neo-hash and --sf-hash must be >= 1")
    if args.tf_max_nodes is not None and args.tf_max_nodes < 1:
        parser.error("--tf-max-nodes must be >= 1")
    if args.max_plies < 1:
        parser.error("--max-plies must be >= 1")
    if args.inter_match_wait_seconds < 0 or args.live_slot_grace_seconds < 0:
        parser.error("wait and grace durations must be >= 0")
    return run_climb(args)


if __name__ == "__main__":
    raise SystemExit(main())
