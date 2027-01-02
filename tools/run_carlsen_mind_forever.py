"""Continuous self-improving tournament runner for uci_carlsen_mind.

Runs continuous round-robin tournaments pitting uci_carlsen_mind (<VERSION>)
against uci_natural_theory, Playbook-chess, and Stockfish 19 (dynamic per-challenger
depth ladder), runs PyTorch self-improvement after every game for BOTH
uci_carlsen_mind and uci_natural_theory, bumps uci_carlsen_mind VERSION whenever
wisdom improves (with optional --auto-push-version), and streams live state +
archives to marvijo.com/ai-chess via --relay-ingest + --token-file with a
--respect-active-tournament politeness guard on /healthz.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import gzip
import http.client
import importlib.util
import itertools
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_FALLBACK = Path(r"C:\dev\chess-harness-codex")
CARLSEN_DIR = ROOT / "engines" / "uci-carlsen-mind"
THEORY_DIR = ROOT / "engines" / "uci-natural-theory"
TRACKED_TRAINING_STATE_PATH = CARLSEN_DIR / "training_state.json"
TRACKED_TRAINING_HISTORY_PATH = CARLSEN_DIR / "training_history.jsonl"
DEFAULT_OUT_DIR = ROOT / "out" / "uci-carlsen-mind-tournament"
SF_ANALYSIS_NAME = "Stockfish 19"
SF_PLAYER_NAME = "Stockfish 19"
QUEEN_PLAYER_NAME = "Queen (pawn-8 4-bit)"
QUEEN_MODEL_NAME = "princeton-nlp/queen_pawn-8"
DEFAULT_QUEEN_ENDPOINT_FILE = Path("out/ai-natural-neon-orch/queen-colab/endpoint.json")
DEFAULT_QUEEN_TOKEN_FILE = Path("out/ai-natural-neon-orch/queen-colab/.queen_token")
DEFAULT_BASE_TIME_MS = 300_000
DEFAULT_QUEEN_BASE_TIME_MS = 900_000
DEFAULT_QUEEN_INC_MS = 0
DEFAULT_QUEEN_FAST_STOP_AFTER = "best_move"
DEFAULT_QUEEN_DISCONNECT_RETRIES = 4
DEFAULT_QUEEN_DISCONNECT_RETRY_WAIT = 15.0
DEFAULT_QUEEN_ON_DISCONNECT = "drop"
QUEEN_DISCONNECT_EXIT_CODE = 4
LADDER_SERIES_GAMES = 3
LADDER_WINS_TO_STEP = 2
_CARLSEN_VERSION_RE = re.compile(r"^(uci_carlsen_mind)\s+v\d+(?:\.\d+)*$", re.IGNORECASE)
_SF_DEPTH_SUFFIX_RE = re.compile(r"^stockfish\s*19(?:\s*\(d\d+\))?$", re.IGNORECASE)
_HTTP_DISCONNECT_RE = re.compile(
    r"\b(?:http|status|error)\s*(?:code\s*)?(?:402|429|502|503|504|520|521|522|523|524|525|526|530|1033)\b",
    re.IGNORECASE,
)
_QUOTA_OR_SPOT_MARKERS = (
    "out of quota",
    "quota exceeded",
    "insufficient_quota",
    "resource_exhausted",
    "rate limit",
    "rate_limit",
    "too many requests",
    "usage limit",
    "usagelimitexceeded",
    "compute units",
    "cannot connect to gpu",
    "no gpu available",
    "gpu backend",
    "colab spot",
    "spot quota",
    "spot instance",
    "preempted",
    "preemption",
    "out of credits",
    "insufficient credits",
    "billing limit",
    "payment required",
    "http 402",
    "http 429",
    "status 402",
    "status 429",
    "error code: 429",
)
_DISCONNECT_TEXT_MARKERS = (
    "getaddrinfo",
    "connectionrefused",
    "connection refused",
    "connectionreset",
    "connection reset",
    "remotedisconnected",
    "remote end closed",
    "connectionerror",
    "timeouterror",
    "timed out",
    "trycloudflare",
    "ngrok",
    "name or service not known",
    "failed to establish",
    "bad gateway",
    "service unavailable",
    "gateway timeout",
    "temporary failure in name resolution",
    "queen stream ended without done event",
    "colab disconnected",
    "runtime disconnected",
    "tunnel error",
    "winerror 10054",
    "winerror 10060",
    "winerror 10061",
    "winerror 11001",
)


def _commit_and_push_theory_weights(
    repo_root: Path,
    theory_dir: Path,
    cycle_idx: int,
    colab_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Commit and push only uci_natural_theory tracked weight files when promoted standalone."""
    candidates = [
        theory_dir / "weights.json",
        theory_dir / "training_log.jsonl",
    ]
    staged: list[str] = []
    for fpath in candidates:
        if not fpath.is_file():
            continue
        try:
            rel = fpath.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            continue
        if rel not in staged:
            staged.append(rel)
    if not staged:
        return {"pushed": False, "committed": False, "reason": "no_theory_files"}

    no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    def _run_git(git_args: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *git_args],
            cwd=str(repo_root),
            check=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60.0,
            creationflags=no_win,
        )

    def _short_err(proc: subprocess.CompletedProcess[str], fallback: str) -> str:
        raw = (proc.stderr or "").strip() or (proc.stdout or "").strip() or fallback
        return (_clean_no_dashes(raw) or fallback)[:240]

    source_tag = (
        "Colab training"
        if isinstance(colab_report, dict) and colab_report.get("gpu_name")
        else "training"
    )
    msg = _clean_no_dashes(
        f"chore(natural-theory): update weights after Cycle {cycle_idx} {source_tag}"
    )

    committed = False
    try:
        add_proc = _run_git(["add", "--", *staged])
        if add_proc.returncode != 0:
            return {
                "pushed": False,
                "committed": False,
                "files": staged,
                "error": _short_err(add_proc, "git add failed"),
            }

        diff_check = _run_git(["diff", "--cached", "--quiet", "--", *staged])
        if diff_check.returncode == 0:
            return {"pushed": False, "committed": False, "reason": "no_staged_diff", "files": staged}

        commit_proc = _run_git(["commit", "-m", msg, "--", *staged])
        if commit_proc.returncode != 0:
            return {
                "pushed": False,
                "committed": False,
                "files": staged,
                "message": msg,
                "error": _short_err(commit_proc, "git commit failed"),
            }
        committed = True

        push_proc = _run_git(["push"])
        if push_proc.returncode == 0:
            return {"pushed": True, "committed": True, "files": staged, "message": msg}

        first_err = _short_err(push_proc, "git push failed")
        branch_proc = _run_git(["rev-parse", "--abbrev-ref", "HEAD"])
        if branch_proc.returncode == 0 and (branch_proc.stdout or "").strip() == "main":
            fetch_proc = _run_git(["fetch", "origin", "main"])
            if fetch_proc.returncode == 0:
                rebase_proc = _run_git(["rebase", "--autostash", "origin/main"])
                if rebase_proc.returncode != 0:
                    _run_git(["rebase", "--abort"])
                    return {
                        "pushed": False,
                        "committed": True,
                        "rebase_aborted": True,
                        "files": staged,
                        "message": msg,
                        "error": _short_err(rebase_proc, first_err),
                    }
                retry_proc = _run_git(["push"])
                if retry_proc.returncode == 0:
                    return {
                        "pushed": True,
                        "committed": True,
                        "recovered_by_rebase": True,
                        "files": staged,
                        "message": msg,
                    }
                return {
                    "pushed": False,
                    "committed": True,
                    "recovered_by_rebase": True,
                    "files": staged,
                    "message": msg,
                    "error": _short_err(retry_proc, first_err),
                }

        return {
            "pushed": False,
            "committed": True,
            "files": staged,
            "message": msg,
            "error": first_err,
        }
    except Exception as exc:
        err = _clean_no_dashes(f"{type(exc).__name__}: {exc}")[:240]
        return {
            "pushed": False,
            "committed": committed,
            "files": staged,
            "message": msg,
            "error": err or "git operation failed",
        }


def canonical_player_name(name: str) -> str:
    """Normalize versioned engine names and legacy SF depth labels for persistent history."""
    raw = str(name or "").strip()
    if not raw:
        return ""
    if _SF_DEPTH_SUFFIX_RE.match(raw):
        return SF_PLAYER_NAME
    if _CARLSEN_VERSION_RE.match(raw):
        return "uci_carlsen_mind"
    if "queen" in raw.lower() and "pawn-8" in raw.lower():
        low = raw.lower()
        if "fp8" in low or "bf16" in low:
            return raw
        return QUEEN_PLAYER_NAME
    return raw


def is_stockfish_player(name: str) -> bool:
    raw = str(name or "").strip()
    return canonical_player_name(raw) == SF_PLAYER_NAME or "stockfish" in raw.lower()


def is_queen_player(name: str) -> bool:
    raw = str(name or "").strip()
    if not raw:
        return False
    canon = canonical_player_name(raw)
    return canon == QUEEN_PLAYER_NAME or "queen" in canon.lower()


def is_queen_spec(spec: dict[str, Any]) -> bool:
    return (
        str(spec.get("provider") or "").strip().lower() == "queen"
        or str(spec.get("key") or "").strip().lower() == "queen"
        or is_queen_player(str(spec.get("name") or ""))
    )


def _normalize_players_spec(players_spec: list[dict[str, Any]], sf_depth: int = 1) -> list[dict[str, Any]]:
    """Collapse any multiple or depth-labeled Stockfish specs into one dynamic Stockfish 19 player."""
    out: list[dict[str, Any]] = []
    seen_sf = False
    for p in players_spec:
        item = dict(p)
        name = str(item.get("name", ""))
        model = str(item.get("model", ""))
        path = str(item.get("path", ""))
        key = str(item.get("key", ""))
        is_sf = any("stockfish" in s.lower() for s in (name, model, path, key))
        if is_sf:
            if seen_sf:
                continue
            seen_sf = True
            item["key"] = "sf19"
            item["name"] = SF_PLAYER_NAME
            item["provider"] = item.get("provider", "uci")
            item["model"] = "stockfish-19"
            item["depth"] = int(item.get("depth") or sf_depth)
            item["options"] = dict(item.get("options") or {"Threads": "1", "Hash": "64"})
        out.append(item)
    return out


def _default_ladder_entry(depth: int, series_games: int = LADDER_SERIES_GAMES) -> dict[str, Any]:
    return {
        "depth": max(1, int(depth)),
        "score": 0.0,
        "games": 0,
        "series_games": max(1, int(series_games)),
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "streak": 0,
        "steps": [],
    }


def _normalize_ladder_entry(raw: Any, default_depth: int, series_games: int = LADDER_SERIES_GAMES) -> dict[str, Any]:
    base = _default_ladder_entry(default_depth, series_games)
    if not isinstance(raw, dict):
        return base
    try:
        base["depth"] = max(1, int(raw.get("depth", default_depth)))
    except (TypeError, ValueError):
        base["depth"] = max(1, int(default_depth))
    try:
        base["score"] = round(float(raw.get("score", 0.0)), 2)
    except (TypeError, ValueError):
        base["score"] = 0.0
    for field in ("games", "wins", "draws", "losses", "streak"):
        try:
            base[field] = max(0, int(raw.get(field, 0)))
        except (TypeError, ValueError):
            base[field] = 0
    try:
        base["series_games"] = max(1, int(raw.get("series_games", series_games)))
    except (TypeError, ValueError):
        base["series_games"] = max(1, int(series_games))
    steps = raw.get("steps")
    base["steps"] = list(steps) if isinstance(steps, list) else []
    return base


def load_tracked_training_state(
    state_path: Path = TRACKED_TRAINING_STATE_PATH,
    history_path: Path | None = None,
) -> dict[str, Any]:
    """Load the tracked non-gitignored training snapshot, falling back to history JSONL."""
    if state_path.exists():
        try:
            raw = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
        except (OSError, ValueError):
            pass
    hist_p = history_path if history_path is not None else state_path.with_name("training_history.jsonl")
    if hist_p.exists():
        try:
            lines = [ln for ln in hist_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            for ln in reversed(lines):
                try:
                    rec = json.loads(ln)
                    if isinstance(rec, dict):
                        return rec
                except ValueError:
                    continue
        except OSError:
            pass
    return {}


def compact_games_snapshot(state_games: dict[str, Any]) -> list[dict[str, Any]]:
    """Compact replayable game summaries (including SAN moves) for tracked repo files."""
    out: list[dict[str, Any]] = []
    for gid, g in state_games.items():
        if not isinstance(g, dict):
            continue
        moves = g.get("moves") or []
        moves_san = [str(m.get("san")) for m in moves if isinstance(m, dict) and m.get("san")]
        item: dict[str, Any] = {
            "id": str(g.get("id") or gid),
            "round": int(g.get("round") or 0),
            "white": str(g.get("white") or ""),
            "black": str(g.get("black") or ""),
            "status": str(g.get("status") or ""),
            "result": str(g.get("result") or "*"),
            "plies": len(moves_san),
            "termination": str(g.get("termination") or ""),
        }
        if g.get("stockfish_depth") is not None:
            item["stockfish_depth"] = int(g["stockfish_depth"])
        item["moves_san"] = moves_san
        out.append(item)
    return out


def build_tracked_training_state(
    *,
    payload: dict[str, Any],
    cycle_idx: int,
    movetime_ms: int,
    ladder: dict[str, Any],
    history: list[dict[str, Any]],
    state_games: dict[str, Any],
    carlsen_training_prog: list[dict[str, Any]],
    theory_training_prog: list[dict[str, Any]],
) -> dict[str, Any]:
    games_compact = compact_games_snapshot(state_games)
    finished_games = sum(1 for g in games_compact if g.get("status") == "finished")
    return {
        "schema_version": 1,
        "updated_at": str(payload.get("updated_at") or _iso_now()),
        "tournament_id": str(payload.get("id") or ""),
        "number": int(payload.get("number") or 0),
        "cycle": int(cycle_idx),
        "title": str(payload.get("title") or ""),
        "carlsen_version": str(payload.get("carlsen_version") or ""),
        "finished": bool(payload.get("finished")),
        "games_played": finished_games,
        "games_total": int(payload.get("games_total") or len(games_compact)),
        "movetime_ms": int(movetime_ms),
        "champion": payload.get("winner"),
        "runner_up": payload.get("runner_up"),
        "standings": list(payload.get("standings") or []),
        "training_status": dict(payload.get("training_status") or {}),
        "ladder": ladder,
        "tournament_wins": dict(payload.get("tournament_wins") or {}),
        "tournaments_history": list(history),
        "games": games_compact,
        "carlsen_training_progression": list(carlsen_training_prog),
        "theory_training_progression": list(theory_training_prog),
    }


def save_tracked_training_state(path: Path, snapshot: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(snapshot, indent=2) + "\n")


def append_tracked_training_history(path: Path, record: dict[str, Any]) -> None:
    """Append one completed cycle record idempotently by tournament id."""
    rec_id = str(record.get("id") or "")
    lines: list[str] = []
    if path.exists():
        try:
            for ln in path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                if rec_id:
                    try:
                        parsed = json.loads(ln)
                        if isinstance(parsed, dict) and str(parsed.get("id") or "") == rec_id:
                            continue
                    except ValueError:
                        pass
                lines.append(ln)
        except OSError:
            lines = []
    lines.append(json.dumps(record, separators=(",", ":")))
    _atomic_write_text(path, "\n".join(lines) + "\n")


def load_ladder(
    path: Path,
    start_depth: int,
    wins_to_step: int = LADDER_WINS_TO_STEP,
    series_games: int = LADDER_SERIES_GAMES,
    fallback_state_path: Path | None = None,
) -> dict[str, Any]:
    default_d = max(1, int(start_depth))
    sg = max(1, int(series_games))
    ladder: dict[str, Any] = {
        "player": SF_PLAYER_NAME,
        "start_depth": default_d,
        "wins_to_step": max(1, int(wins_to_step)),
        "series_games": sg,
        "players": {},
    }
    raw: Any = None
    reconstructed = False
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = None
    elif fallback_state_path is not None:
        tracked = load_tracked_training_state(fallback_state_path)
        if isinstance(tracked.get("ladder"), dict):
            raw = tracked["ladder"]
            reconstructed = True
    if isinstance(raw, dict):
        raw_players = raw.get("players")
        if isinstance(raw_players, dict):
            for k, v in raw_players.items():
                canon = canonical_player_name(str(k))
                if not canon or is_stockfish_player(canon):
                    continue
                norm = _normalize_ladder_entry(v, default_d, sg)
                existing = ladder["players"].get(canon)
                if existing is None or (norm["depth"], norm["score"], norm["games"]) > (
                    existing["depth"],
                    existing["score"],
                    existing["games"],
                ):
                    ladder["players"][canon] = norm
    if reconstructed and ladder["players"]:
        save_ladder(path, ladder)
    return ladder


def save_ladder(path: Path, ladder: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(ladder, indent=2) + "\n")


def ensure_ladder_entry(ladder: dict[str, Any], challenger_name: str, default_depth: int) -> dict[str, Any]:
    canon = canonical_player_name(challenger_name)
    sg = max(1, int(ladder.get("series_games") or LADDER_SERIES_GAMES))
    players = ladder.setdefault("players", {})
    if canon not in players or not isinstance(players[canon], dict):
        players[canon] = _default_ladder_entry(default_depth, sg)
    else:
        players[canon] = _normalize_ladder_entry(players[canon], default_depth, sg)
    return players[canon]


def prepare_ladder_game(ladder: dict[str, Any], challenger_name: str, default_depth: int) -> dict[str, Any]:
    """Return challenger's ladder entry, carrying unbeaten scores across tournaments.

    Only resets if a legacy entry still has a recorded loss against Stockfish at this depth.
    """
    entry = ensure_ladder_entry(ladder, challenger_name, default_depth)
    if int(entry.get("losses") or 0) > 0:
        entry["score"] = 0.0
        entry["games"] = 0
        entry["wins"] = 0
        entry["draws"] = 0
        entry["losses"] = 0
        entry["streak"] = 0
    return entry


def record_ladder_game(
    ladder: dict[str, Any],
    challenger_name: str,
    challenger_points: float,
    default_depth: int,
    tournament_id: str,
    game_id: str,
) -> tuple[dict[str, Any], bool]:
    """Update challenger's unbeaten Stockfish 19 depth score; a loss resets to 0, >50% promotes."""
    entry = ensure_ladder_entry(ladder, challenger_name, default_depth)
    sg = max(1, int(entry.get("series_games") or ladder.get("series_games") or LADDER_SERIES_GAMES))
    pts = float(challenger_points)
    if pts <= 0.0:
        # Stockfish beat the challenger: reset the score count for this depth.
        entry["score"] = 0.0
        entry["games"] = 0
        entry["wins"] = 0
        entry["draws"] = 0
        entry["losses"] = 0
        entry["streak"] = 0
        return entry, False

    entry["score"] = round(float(entry.get("score") or 0.0) + pts, 2)
    entry["games"] = int(entry.get("games") or 0) + 1
    if pts >= 1.0:
        entry["wins"] = int(entry.get("wins") or 0) + 1
        entry["streak"] = int(entry.get("streak") or 0) + 1
    else:
        entry["draws"] = int(entry.get("draws") or 0) + 1

    promoted = False
    if entry["score"] > sg / 2.0:
        old_depth = int(entry["depth"])
        new_depth = old_depth + 1
        step_rec = {
            "from": old_depth,
            "to": new_depth,
            "tournament": tournament_id,
            "game": game_id,
            "score": entry["score"],
            "games": entry["games"],
            "at": _iso_now(),
        }
        entry["depth"] = new_depth
        entry.setdefault("steps", []).append(step_rec)
        entry["score"] = 0.0
        entry["games"] = 0
        entry["wins"] = 0
        entry["draws"] = 0
        entry["losses"] = 0
        entry["streak"] = 0
        promoted = True
    return entry, promoted


def build_ladder_view(
    ladder: dict[str, Any],
    players_spec: list[dict[str, Any]],
    default_depth: int,
) -> dict[str, Any]:
    """Build state['ladder'] keyed by active display names for the live viewer."""
    sg = max(1, int(ladder.get("series_games") or LADDER_SERIES_GAMES))
    view_players: dict[str, dict[str, Any]] = {}
    for p in players_spec:
        pname = str(p.get("name") or "")
        if not pname or is_stockfish_player(pname):
            continue
        entry = ensure_ladder_entry(ladder, pname, default_depth)
        view_players[pname] = {
            "depth": int(entry["depth"]),
            "score": float(entry["score"]),
            "games": int(entry["games"]),
            "series_games": int(entry.get("series_games") or sg),
            "wins": int(entry["wins"]),
            "draws": int(entry["draws"]),
            "losses": int(entry["losses"]),
            "streak": int(entry["streak"]),
            "steps": list(entry.get("steps") or []),
        }
    return {
        "player": SF_PLAYER_NAME,
        "start_depth": int(ladder.get("start_depth") or default_depth),
        "wins_to_step": int(ladder.get("wins_to_step") or LADDER_WINS_TO_STEP),
        "series_games": sg,
        "players": view_players,
    }


def load_tournaments_history(
    path: Path,
    fallback_state_path: Path | None = None,
) -> list[dict[str, Any]]:
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return [r for r in raw if isinstance(r, dict)]
        except (OSError, ValueError):
            pass
    elif fallback_state_path is not None:
        tracked = load_tracked_training_state(fallback_state_path)
        raw_hist = tracked.get("tournaments_history")
        if isinstance(raw_hist, list):
            restored = [r for r in raw_hist if isinstance(r, dict)]
            if restored:
                save_tournaments_history(path, restored)
                return restored
    return []


def save_tournaments_history(path: Path, history: list[dict[str, Any]]) -> None:
    _atomic_write_text(path, json.dumps(history, indent=2) + "\n")


def compute_tournament_wins(
    history: list[dict[str, Any]],
    current_state_if_finished: dict[str, Any] | None,
    players_spec: list[dict[str, Any]],
) -> dict[str, Any]:
    """Count completed tournament titles and runner-up finishes with canonical player names."""
    counts: dict[str, int] = {}
    runners: dict[str, int] = {}
    for p in players_spec:
        raw_name = p.get("name") if isinstance(p, dict) else p
        canon = canonical_player_name(str(raw_name or ""))
        if canon:
            counts.setdefault(canon, 0)

    rows: list[dict[str, Any]] = [r for r in (history or []) if isinstance(r, dict)]
    if isinstance(current_state_if_finished, dict):
        rows.append(current_state_if_finished)

    seen: set[str] = set()
    for row in rows:
        for raw_p in row.get("players") or []:
            pname = raw_p.get("name") if isinstance(raw_p, dict) else raw_p
            canon_p = canonical_player_name(str(pname or ""))
            if canon_p:
                counts.setdefault(canon_p, 0)
        tid = str(row.get("id") or "")
        if not tid or tid in seen or not row.get("finished") or row.get("abandoned"):
            continue
        champ = canonical_player_name(str(row.get("champion") or row.get("winner") or ""))
        if not champ:
            continue
        seen.add(tid)
        counts[champ] = counts.get(champ, 0) + 1
        runner = canonical_player_name(str(row.get("runner_up") or ""))
        if runner and runner != champ:
            counts.setdefault(runner, 0)
            runners[runner] = runners.get(runner, 0) + 1

    ranked = sorted(
        counts.items(),
        key=lambda item: (-item[1], -runners.get(item[0], 0), item[0].casefold()),
    )
    return {
        "completed": len(seen),
        "players": [
            {"name": name, "wins": wins, "runners_up": runners.get(name, 0)}
            for name, wins in ranked
        ],
    }


def _iso_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _clean_no_dashes(text: str) -> str:
    return (text or "").replace("\u2014", " - ").replace("\u2013", "-")


def _pgn_header_safe(value: Any) -> str:
    """Sanitize a PGN tag value so line breaks never crash python-chess."""
    cleaned = _clean_no_dashes(str(value or ""))
    return re.sub(r"[\r\n\t]+", " ", cleaned).strip()


def _sanitize_slug(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9-]+", "-", raw or "").strip("-")
    return (cleaned or "carlsen-mind-live")[:80]


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0 or pid == os.getpid():
        return False
    if os.name == "nt":
        try:
            import ctypes

            process_query_limited = 0x1000
            still_active = 259
            handle = ctypes.windll.kernel32.OpenProcess(process_query_limited, False, int(pid))
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == still_active
                return True
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _claim_pid_file(pid_file: Path) -> bool:
    """Return True if this process claimed pid_file, False if another live instance owns it."""
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    if pid_file.exists():
        try:
            existing_pid = int(pid_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            existing_pid = 0
        if existing_pid > 0 and _is_pid_alive(existing_pid):
            print(
                f"[pid] Live runner already active (pid={existing_pid}, pid_file={pid_file}). "
                "Refusing to double-launch; exiting cleanly.",
                flush=True,
            )
            return False
    _atomic_write_text(pid_file, f"{os.getpid()}\n")
    return True


def _release_pid_file(pid_file: Path) -> None:
    try:
        if pid_file.exists():
            raw = pid_file.read_text(encoding="utf-8").strip()
            if raw == str(os.getpid()):
                pid_file.unlink(missing_ok=True)
    except OSError:
        pass


def _load_isolated_module(mod_name: str, file_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {mod_name} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    parent_str = str(file_path.parent)
    if parent_str not in sys.path:
        sys.path.insert(0, parent_str)
    spec.loader.exec_module(mod)
    return mod


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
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


def _resolve_repo_path(path: Path) -> Path:
    """Resolve relative paths against worktree ROOT, falling back to MAIN_REPO_FALLBACK."""
    p = Path(path)
    if p.is_absolute():
        return p
    local = ROOT / p
    if local.exists():
        return local
    fallback = MAIN_REPO_FALLBACK / p
    if fallback.exists():
        return fallback
    return local


def resolve_queen_url(explicit_url: str | None, endpoint_file: Path) -> str:
    """Resolve Queen HTTP URL from --queen-url, --queen-endpoint-file JSON, or QUEEN_URL."""
    if explicit_url and explicit_url.strip():
        return explicit_url.strip().rstrip("/")
    resolved = _resolve_repo_path(endpoint_file)
    if resolved.is_file():
        try:
            data = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Failed to read Queen endpoint file {resolved}: {exc}") from exc
        if isinstance(data, dict):
            for key in ("url", "queen_url", "endpoint"):
                val = str(data.get(key) or "").strip()
                if val:
                    return val.rstrip("/")
        raise RuntimeError(f"Queen endpoint file {resolved} has no 'url' field")
    env_url = os.environ.get("QUEEN_URL", "").strip()
    if env_url:
        return env_url.rstrip("/")
    raise RuntimeError(f"Missing Queen endpoint: pass --queen-url or create {resolved}")


def resolve_queen_token(token_file: Path | None) -> str | None:
    """Read optional Queen auth token from file or QUEEN_AUTH_TOKEN without printing it."""
    if token_file is not None:
        resolved = _resolve_repo_path(token_file)
        if resolved.is_file():
            token = resolved.read_text(encoding="utf-8").strip()
            if token:
                return token
    env_token = os.environ.get("QUEEN_AUTH_TOKEN", "").strip()
    return env_token or None


def resolve_queen_display_name(explicit_name: str | None, endpoint_file: Path) -> str:
    """Resolve Queen display name from --queen-name or endpoint.json quantization."""
    if explicit_name and explicit_name.strip():
        return explicit_name.strip()
    resolved = _resolve_repo_path(endpoint_file)
    if resolved.is_file():
        try:
            data = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = None
        if isinstance(data, dict):
            quant = str(data.get("quantization") or "").strip().lower()
            if quant in ("w4a16", "int4", "4bit", "4-bit"):
                return "Queen (pawn-8 4-bit)"
            if quant == "fp8":
                return "Queen (pawn-8 FP8)"
            if quant in ("none", "bf16"):
                return "Queen (pawn-8 BF16)"
    return QUEEN_PLAYER_NAME


def _queen_endpoint_fingerprint(explicit_url: str | None, endpoint_file: Path) -> str:
    """Stable key for the configured Queen endpoint so unchanged dead endpoints skip immediately."""
    if explicit_url and explicit_url.strip():
        return f"url:{explicit_url.strip().rstrip('/')}"
    resolved = _resolve_repo_path(endpoint_file)
    if resolved.is_file():
        try:
            st = resolved.stat()
            url_val = ""
            try:
                data = json.loads(resolved.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    url_val = str(data.get("url") or data.get("queen_url") or data.get("endpoint") or "").strip().rstrip("/")
            except (OSError, json.JSONDecodeError):
                pass
            return f"file:{resolved}:{st.st_mtime_ns}:{st.st_size}:{url_val}"
        except OSError:
            return f"file:{resolved}:err"
    env_url = os.environ.get("QUEEN_URL", "").strip().rstrip("/")
    return f"env:{env_url}"


def _is_quota_or_spot_error(exc_or_text: BaseException | str) -> bool:
    """Return True when an exception or message indicates quota, rate limit, or Colab/Spot exhaustion."""
    if isinstance(exc_or_text, str):
        low = exc_or_text.lower()
        return any(marker in low for marker in _QUOTA_OR_SPOT_MARKERS)
    seen: set[int] = set()
    stack: list[BaseException] = [exc_or_text]
    while stack:
        cur = stack.pop()
        obj_id = id(cur)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        if isinstance(cur, urllib.error.HTTPError):
            if int(getattr(cur, "code", 0) or 0) in (402, 429):
                return True
        text = f"{type(cur).__name__}: {cur}".lower()
        if any(marker in text for marker in _QUOTA_OR_SPOT_MARKERS):
            return True
        reason_obj = getattr(cur, "reason", None)
        if isinstance(reason_obj, BaseException) and id(reason_obj) not in seen:
            stack.append(reason_obj)
        for linked in (getattr(cur, "__cause__", None), getattr(cur, "__context__", None)):
            if isinstance(linked, BaseException) and id(linked) not in seen:
                stack.append(linked)
    return False


def _is_backend_disconnect_error(exc: Exception) -> bool:
    """Return True when exc (or its cause/context chain) indicates a Colab/Spot/quota/tunnel disconnect."""
    if _is_quota_or_spot_error(exc):
        return True
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        cur = stack.pop()
        obj_id = id(cur)
        if obj_id in seen:
            continue
        seen.add(obj_id)

        if isinstance(cur, urllib.error.HTTPError):
            if int(getattr(cur, "code", 0) or 0) in (402, 429, 502, 503, 504, 520, 521, 522, 523, 524, 525, 526, 530):
                return True
        elif isinstance(
            cur,
            (
                urllib.error.URLError,
                socket.gaierror,
                ConnectionError,
                TimeoutError,
                http.client.RemoteDisconnected,
            ),
        ):
            return True

        reason_obj = getattr(cur, "reason", None)
        if isinstance(reason_obj, BaseException) and id(reason_obj) not in seen:
            stack.append(reason_obj)

        for linked in (getattr(cur, "__cause__", None), getattr(cur, "__context__", None)):
            if isinstance(linked, BaseException) and id(linked) not in seen:
                stack.append(linked)

        text = f"{type(cur).__name__}: {cur}".lower()
        if any(marker in text for marker in _DISCONNECT_TEXT_MARKERS):
            return True
        if _HTTP_DISCONNECT_RE.search(text):
            return True
    return False


def _probe_queen_health(
    url: str,
    timeout_s: float = 8.0,
    token: str | None = None,
) -> tuple[bool, str]:
    """Probe `<url>/health` on the Queen HTTP server without proxy interference."""
    base = str(url or "").strip().rstrip("/")
    if not base:
        return False, "empty Queen URL"
    headers = {"User-Agent": "carlsen-mind-runner/1.0"}
    if token:
        headers["X-Queen-Token"] = token
    req = urllib.request.Request(f"{base}/health", headers=headers, method="GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=max(1.0, float(timeout_s))) as resp:
            body = resp.read().decode("utf-8", errors="replace").strip()[:160]
            if 200 <= resp.status < 300:
                return True, _clean_no_dashes(body or "ok")
            return False, _clean_no_dashes(f"HTTP {resp.status}: {body}")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()[:160] if exc.fp else str(exc)
        return False, _clean_no_dashes(f"HTTP {exc.code}: {detail}")
    except Exception as exc:
        return False, _clean_no_dashes(f"{type(exc).__name__}: {exc}")


def _sleep_interruptible(seconds: float) -> None:
    """Sleep in short slices so Ctrl+C / SIGTERM exits promptly."""
    remaining = max(0.0, float(seconds))
    deadline = time.monotonic() + remaining
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            return
        time.sleep(min(0.25, left))


def _summarize_queen_comment(decoded_text: str, san: str) -> str:
    """Extract a concise single-line move comment from Queen's decoded analysis."""
    cleaned = _clean_no_dashes(decoded_text or "").strip()
    if not cleaned:
        return _clean_no_dashes(f"Queen played {san}")
    body_lines: list[str] = []
    for line in cleaned.splitlines():
        s = " ".join(line.split()).strip()
        if not s:
            continue
        upper = s.upper()
        if upper in ("ANALYSIS:", "CRITICAL_LINE:", "BEST_MOVE:", "EVALUATION:"):
            continue
        if upper.startswith("BEST_MOVE:") or upper.startswith("CRITICAL_LINE:") or upper.startswith("PROMISING_MOVES:"):
            break
        if upper.startswith("ANALYSIS:"):
            s = s[len("ANALYSIS:"):].strip()
            if not s:
                continue
        body_lines.append(s)
        if len(" ".join(body_lines)) >= 200:
            break
    summary = " ".join(body_lines).strip()
    if not summary:
        return _clean_no_dashes(f"Queen played {san}")
    if len(summary) > 220:
        summary = summary[:217].rstrip() + "..."
    return _clean_no_dashes(f"Queen ({san}): {summary}")


def _handle_time_flag(
    board: chess.Board,
    side_str: str,
    mover_name: str,
    opp_name: str,
    stats: dict[str, dict[str, Any]],
) -> tuple[str, str]:
    """Apply FIDE insufficient-material dead-draw check on time flag."""
    stats[mover_name]["flags"] += 1
    opp_color = not board.turn
    if board.has_insufficient_material(opp_color):
        return (
            "1/2-1/2",
            _clean_no_dashes(
                f"{mover_name} ran out of time, but {opp_name} cannot checkmate: draw (insufficient material)"
            ),
        )
    result = "0-1" if side_str == "white" else "1-0"
    return result, _clean_no_dashes(f"{mover_name} lost on time")


class QueenDisconnectError(RuntimeError):
    """Raised when Queen remains unreachable after bounded reconnect retries."""


def _load_queen_http_classes() -> tuple[Any, Any, Any]:
    """Import QueenHTTPPlayer, QueenTimeoutError, and ReasoningLLMError from run_human_vs_llm_match."""
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from run_human_vs_llm_match import (  # noqa: PLC0415
        QueenHTTPPlayer,
        QueenTimeoutError,
        ReasoningLLMError,
    )
    return QueenHTTPPlayer, QueenTimeoutError, ReasoningLLMError


def resolve_engine_path(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute() and p.exists():
        return p
    cand1 = ROOT / raw_path
    if cand1.exists():
        return cand1
    cand2 = MAIN_REPO_FALLBACK / raw_path
    if cand2.exists():
        return cand2
    if "stockfish" in raw_path.lower():
        sf_ptr = MAIN_REPO_FALLBACK / "out" / "sf19" / "sf19-path.txt"
        if sf_ptr.exists():
            target = Path(sf_ptr.read_text(encoding="utf-8").strip())
            if target.exists():
                return target
    raise FileNotFoundError(f"Engine binary not found: {raw_path}")


def read_carlsen_version() -> str:
    vp = CARLSEN_DIR / "VERSION"
    if vp.exists():
        raw = vp.read_text(encoding="utf-8").strip()
        if raw:
            return raw
    return "v0.1"


def _default_sf_bin() -> str:
    return (
        "out/sf19/stockfish/stockfish-windows-x86-64-universal.exe"
        if os.name == "nt"
        else "/home/marvijo/sf19/stockfish/stockfish-linux-x86-64-universal"
    )


def default_players(
    carlsen_ver: str,
    sf_depth: int = 1,
    include_sf_d2: bool = False,
    include_playbook: bool = True,
    include_queen: bool = False,
    queen_name: str = QUEEN_PLAYER_NAME,
) -> list[dict[str, Any]]:
    is_win = os.name == "nt"
    carlsen_bin = "engines/uci-carlsen-mind/uci-carlsen-mind.cmd" if is_win else "engines/uci-carlsen-mind/uci-carlsen-mind.sh"
    theory_bin = "engines/uci-natural-theory/uci-natural-theory.cmd" if is_win else "engines/uci-natural-theory/uci-natural-theory.sh"
    playbook_bin = "engines/playbook-chess/playbook-chess.cmd" if is_win else "engines/playbook-chess/playbook_chess_uci.py"
    sf_bin = _default_sf_bin()
    players: list[dict[str, Any]] = []
    if include_queen:
        players.append({
            "key": "queen",
            "name": (queen_name or QUEEN_PLAYER_NAME).strip() or QUEEN_PLAYER_NAME,
            "provider": "queen",
            "model": QUEEN_MODEL_NAME,
        })
    players.extend([
        {
            "key": "carlsen",
            "name": f"uci_carlsen_mind {carlsen_ver}",
            "provider": "uci",
            "model": f"uci_carlsen_mind-{carlsen_ver}",
            "path": carlsen_bin,
            "options": {"Hash": "64", "AutoTrain": "false", "DrawContempt": "24"},
        },
        {
            "key": "theory",
            "name": "uci_natural_theory",
            "provider": "uci",
            "model": "uci_natural_theory",
            "path": theory_bin,
            "options": {"Hash": "64", "AutoTrain": "false", "DrawContempt": "20"},
        },
    ])
    if include_playbook:
        players.append({
            "key": "playbook",
            "name": "Playbook-chess",
            "provider": "uci",
            "model": "playbook-chess",
            "path": playbook_bin,
            "options": {"Hash": "64"},
        })
    players.append({
        "key": "sf19",
        "name": SF_PLAYER_NAME,
        "provider": "uci",
        "model": "stockfish-19",
        "depth": sf_depth,
        "path": sf_bin,
        "options": {"Threads": "1", "Hash": "64"},
    })
    return players


class UciClient:
    def __init__(self, spec: dict[str, Any], thinking_file: Path | None = None) -> None:
        self.spec = spec
        self.key = str(spec.get("key") or spec["name"])
        self.name = str(spec["name"])
        self.path = resolve_engine_path(str(spec["path"]))
        self.depth = spec.get("depth")
        self.thinking_file = thinking_file
        raw_args = spec.get("args")
        self.args = [str(a) for a in raw_args] if isinstance(raw_args, list) else []
        raw_env = spec.get("env")
        self.env_overrides = (
            {str(k): str(v) for k, v in raw_env.items()} if isinstance(raw_env, dict) else {}
        )
        raw_mt = spec.get("movetime_ms")
        self.movetime_ms = int(raw_mt) if raw_mt is not None else None
        raw_bt = spec.get("base_time_ms")
        self.base_time_ms = int(raw_bt) if raw_bt is not None else None
        raw_inc = spec.get("inc_ms")
        self.inc_ms = int(raw_inc) if raw_inc is not None else None
        self.options = dict(spec.get("options") or {})
        if thinking_file is not None and (
            "carlsen" in self.name.lower() or "theory" in self.name.lower()
        ):
            self.options["ThinkingFile"] = str(thinking_file)

        self.proc: subprocess.Popen[str] | None = None
        self._start_process()

    def _start_process(self) -> None:
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        if self.env_overrides:
            env.update(self.env_overrides)
        base_argv = [sys.executable, str(self.path)] if self.path.suffix == ".py" else [str(self.path)]
        argv = [*base_argv, *self.args]
        self.proc = subprocess.Popen(
            argv,
            cwd=str(self.path.parent),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.send("uci")
        self.read_until("uciok", 30.0)
        for k, v in self.options.items():
            self.send(f"setoption name {k} value {v}")
        self.send("isready")
        self.read_until("readyok", 30.0)

    def restart(self) -> None:
        self.close()
        self._start_process()

    def send(self, line: str) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def read_until(self, prefix: str, timeout: float = 30.0) -> list[str]:
        assert self.proc is not None and self.proc.stdout is not None
        deadline = time.monotonic() + timeout
        lines: list[str] = []
        while time.monotonic() < deadline:
            line = self.proc.stdout.readline()
            if line == "":
                raise RuntimeError(f"{self.name} exited unexpectedly; saw {lines[-5:]!r}")
            line = line.rstrip("\r\n")
            lines.append(line)
            if line.startswith(prefix):
                return lines
        raise TimeoutError(f"{self.name} timed out waiting for {prefix!r}")

    def new_game(self) -> None:
        self.send("ucinewgame")
        self.send("isready")
        self.read_until("readyok", 30.0)

    def record_result(self, outcome_token: str) -> None:
        self.send(f"recordresult {outcome_token}")
        self.send("isready")
        self.read_until("readyok", 30.0)

    def go(
        self,
        board: chess.Board,
        movetime_ms: int,
        wtime_ms: int | None = None,
        btime_ms: int | None = None,
    ) -> tuple[chess.Move | None, list[str], int]:
        effective_movetime_ms = (
            max(50, int(self.movetime_ms)) if self.movetime_ms else max(50, int(movetime_ms))
        )
        if board.move_stack and board.root().fen() == chess.STARTING_FEN:
            moves_uci = " ".join(m.uci() for m in board.move_stack)
            self.send(f"position startpos moves {moves_uci}")
        else:
            self.send(f"position fen {board.fen()}")
        if self.depth:
            self.send(f"go depth {int(self.depth)}")
        elif wtime_ms is not None and btime_ms is not None and (
            "carlsen" in self.name.lower() or "theory" in self.name.lower()
        ):
            # Pass real clocks alongside movetime so Bracket B clock_pressure_complexity activates!
            self.send(f"go movetime {effective_movetime_ms} wtime {int(wtime_ms)} btime {int(btime_ms)}")
        else:
            self.send(f"go movetime {effective_movetime_ms}")
        t0 = time.perf_counter()
        lines = self.read_until("bestmove ", max(30.0, effective_movetime_ms / 1000.0 + 30.0))
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        best_line = lines[-1]
        parts = best_line.split()
        uci_str = parts[1] if len(parts) >= 2 else "0000"
        if uci_str == "0000":
            return None, lines, elapsed_ms
        mv = chess.Move.from_uci(uci_str)
        if mv not in board.legal_moves:
            raise RuntimeError(f"{self.name} returned illegal move {uci_str} on {board.fen()}")
        return mv, lines, elapsed_ms

    def go_eval(self, board: chess.Board, depth: int, timeout: float = 4.0) -> tuple[str, list[str]]:
        self.send(f"position fen {board.fen()}")
        self.send(f"go depth {int(depth)}")
        lines = self.read_until("bestmove ", timeout=timeout)
        best_line = lines[-1]
        parts = best_line.split()
        best_uci = parts[1] if len(parts) >= 2 else "(none)"
        return best_uci, lines

    def close(self) -> None:
        proc = getattr(self, "proc", None)
        if proc is None:
            return
        if proc.poll() is None:
            try:
                self.send("quit")
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except Exception:
                    pass
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass


class QueenTournamentClient:
    """Adapter wrapping QueenHTTPPlayer with UciClient-like interface, LC0 history, streaming, and reconnect retries."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        queen_url: str = "",
        endpoint_file: Path = DEFAULT_QUEEN_ENDPOINT_FILE,
        token_file: Path = DEFAULT_QUEEN_TOKEN_FILE,
        fast_stop_after: str = DEFAULT_QUEEN_FAST_STOP_AFTER,
        disconnect_retries: int = DEFAULT_QUEEN_DISCONNECT_RETRIES,
        disconnect_retry_wait: float = DEFAULT_QUEEN_DISCONNECT_RETRY_WAIT,
        thinking_file: Path | None = None,
        dataset_path: Path | None = None,
        max_tokens: int = 900,
    ) -> None:
        self.spec = dict(spec)
        self.key = str(spec.get("key") or "queen")
        self.name = str(spec.get("name") or QUEEN_PLAYER_NAME)
        self.depth = None
        self.thinking_file = thinking_file
        self.dataset_path = dataset_path
        self.queen_url = str(queen_url or "").strip()
        self.endpoint_file = Path(endpoint_file)
        self.token_file = Path(token_file)
        self.fast_stop_after = str(fast_stop_after or DEFAULT_QUEEN_FAST_STOP_AFTER).strip()
        self.disconnect_retries = max(0, int(disconnect_retries))
        self.disconnect_retry_wait = max(0.0, float(disconnect_retry_wait))
        self.max_tokens = max(1, int(max_tokens))

        self.history: list[str] = []
        self.game_counter: int = 0
        self.last_thinking: str = ""
        self.last_comment: str = ""
        self._player: Any = None
        self._queen_cls, self._timeout_cls, self._llm_err_cls = _load_queen_http_classes()

    def new_game(self) -> None:
        self.history = []
        self.last_thinking = ""
        self.last_comment = ""
        self.game_counter += 1

    def record_fen(self, fen: str) -> None:
        if fen:
            self.history.append(fen)

    def _refresh_player(self, timeout_s: float) -> Any:
        url = resolve_queen_url(self.queen_url, self.endpoint_file)
        token = resolve_queen_token(self.token_file)
        bounded_timeout = max(0.05, float(timeout_s))
        if (
            self._player is not None
            and self._player.queen_url == url
            and self._player._token == token
            and self._player.fast_stop_after == (self.fast_stop_after or None)
        ):
            self._player.timeout_seconds = bounded_timeout
            return self._player
        self._player = self._queen_cls(
            queen_url=url,
            queen_token=token,
            timeout_seconds=bounded_timeout,
            max_tokens=self.max_tokens,
            fast_stop=True,
            fast_stop_after=self.fast_stop_after,
            dataset_path=self.dataset_path,
        )
        return self._player

    def preflight_health(
        self,
        *,
        on_retry_status: Callable[[str, int, int, str, float], None] | None = None,
        max_retries: int | None = None,
    ) -> str:
        """Verify Queen /health before starting a tournament cycle, retrying on transient disconnects."""
        last_err = ""
        retries = self.disconnect_retries if max_retries is None else max(0, int(max_retries))
        total_attempts = 1 + retries
        for attempt in range(1, total_attempts + 1):
            try:
                player = self._refresh_player(30.0)
                healthy, health_msg = _probe_queen_health(
                    player.queen_url,
                    timeout_s=10.0,
                    token=player._token,
                )
            except Exception as exc:
                healthy = False
                health_msg = f"{type(exc).__name__}: {exc}"
            if healthy:
                if attempt > 1 and on_retry_status is not None:
                    on_retry_status("resumed", attempt - 1, retries, health_msg, 0.0)
                return health_msg
            last_err = _clean_no_dashes(health_msg)[:220]
            if _is_quota_or_spot_error(last_err):
                break
            if attempt >= total_attempts:
                break
            retry_idx = attempt
            if on_retry_status is not None:
                on_retry_status(
                    "retrying",
                    retry_idx,
                    retries,
                    f"Queen preflight failed: {last_err}",
                    self.disconnect_retry_wait,
                )
            print(
                f"[queen] Preflight health check failed ({last_err}); "
                f"retrying {retry_idx}/{retries} in {self.disconnect_retry_wait:.1f}s",
                flush=True,
            )
            _sleep_interruptible(self.disconnect_retry_wait)
        raise QueenDisconnectError(
            _clean_no_dashes(
                f"{self.name} preflight unreachable after {retries} retries: {last_err}"
            )
        )

    def go(
        self,
        board: chess.Board,
        movetime_ms: int,
        wtime_ms: int | None = None,
        btime_ms: int | None = None,
        *,
        game_id: str | None = None,
        deadline_monotonic: float | None = None,
        on_stream_delta: Callable[[str], None] | None = None,
        on_retry_status: Callable[[str, int, int, str, float], None] | None = None,
    ) -> tuple[chess.Move | None, list[str], int]:
        del movetime_ms, wtime_ms, btime_ms
        if deadline_monotonic is not None:
            remaining_clock_s = float(deadline_monotonic) - time.monotonic()
            if remaining_clock_s <= 0:
                raise self._timeout_cls("Queen clock expired before move request")
        else:
            remaining_clock_s = float(DEFAULT_QUEEN_BASE_TIME_MS) / 1000.0

        retry_idx = 0
        last_disconnect_err: Exception | None = None

        while True:
            thinking_buf = ""
            lock = threading.Lock()
            wake = threading.Event()
            stop = threading.Event()
            latest_box: list[str | None] = [None]

            def _on_delta(delta: str) -> None:
                nonlocal thinking_buf
                cleaned_delta = _clean_no_dashes(delta)
                if not cleaned_delta:
                    return
                thinking_buf += cleaned_delta
                if on_stream_delta is None:
                    return
                with lock:
                    latest_box[0] = thinking_buf
                wake.set()

            if on_stream_delta is not None:
                def _push_worker() -> None:
                    last_push_ts = 0.0
                    while not stop.is_set():
                        wake.wait(timeout=0.5)
                        wake.clear()
                        if stop.is_set():
                            break
                        wait_s = 0.8 - (time.monotonic() - last_push_ts)
                        if wait_s > 0 and stop.wait(timeout=wait_s):
                            break
                        if stop.is_set():
                            break
                        with lock:
                            payload = latest_box[0]
                            latest_box[0] = None
                        if payload is None:
                            continue
                        try:
                            on_stream_delta(payload)
                        except Exception:
                            pass
                        last_push_ts = time.monotonic()

                threading.Thread(
                    target=_push_worker,
                    name="queen-thinking-relay",
                    daemon=True,
                ).start()

            attempt_start = time.monotonic()
            attempt_deadline = attempt_start + max(0.05, remaining_clock_s)
            try:
                try:
                    player = self._refresh_player(remaining_clock_s)
                    decision = player.choose_move(
                        board,
                        game_id=game_id,
                        ply=board.ply() + 1,
                        fen_history=list(self.history),
                        game_idx=self.game_counter,
                        record_dataset=self.dataset_path is not None,
                        on_thinking_delta=_on_delta,
                        fast_stop=True,
                        fast_stop_after=self.fast_stop_after,
                        deadline_monotonic=attempt_deadline,
                    )
                finally:
                    stop.set()
                    wake.set()
            except Exception as exc:
                is_timeout = isinstance(exc, self._timeout_cls)
                if is_timeout and time.monotonic() >= attempt_deadline - 0.15:
                    raise
                if _is_backend_disconnect_error(exc):
                    last_disconnect_err = exc
                    if _is_quota_or_spot_error(exc):
                        raise QueenDisconnectError(
                            _clean_no_dashes(
                                f"{self.name} out of quota or Colab Spot unavailable: {exc}"
                            )
                        ) from exc
                    reconnected = False
                    while retry_idx < self.disconnect_retries:
                        retry_idx += 1
                        err_summary = _clean_no_dashes(
                            f"{type(last_disconnect_err).__name__}: {last_disconnect_err}"
                        )[:220]
                        if on_retry_status is not None:
                            on_retry_status(
                                "retrying",
                                retry_idx,
                                self.disconnect_retries,
                                err_summary,
                                self.disconnect_retry_wait,
                            )
                        print(
                            f"[queen] Transient disconnect ({err_summary}); "
                            f"retrying {retry_idx}/{self.disconnect_retries} in {self.disconnect_retry_wait:.1f}s "
                            "(clock paused)",
                            flush=True,
                        )
                        _sleep_interruptible(self.disconnect_retry_wait)
                        try:
                            player = self._refresh_player(remaining_clock_s)
                            healthy, health_msg = _probe_queen_health(
                                player.queen_url,
                                timeout_s=8.0,
                                token=player._token,
                            )
                        except Exception as ref_exc:
                            last_disconnect_err = ref_exc
                            continue
                        if healthy:
                            if on_retry_status is not None:
                                on_retry_status(
                                    "resumed",
                                    retry_idx,
                                    self.disconnect_retries,
                                    health_msg,
                                    0.0,
                                )
                            print(
                                f"[queen] Reconnected to {player.queen_url} ({health_msg}); resuming move",
                                flush=True,
                            )
                            reconnected = True
                            break
                        last_disconnect_err = RuntimeError(f"Queen health check failed: {health_msg}")
                    if reconnected:
                        continue
                    raise QueenDisconnectError(
                        _clean_no_dashes(
                            f"{self.name} unreachable after {self.disconnect_retries} retries: {last_disconnect_err}"
                        )
                    ) from last_disconnect_err
                raise

            elapsed_ms = max(1, int((time.monotonic() - attempt_start) * 1000))
            mv = decision.move
            if mv not in board.legal_moves:
                raise self._llm_err_cls(f"{self.name} returned illegal move {decision.uci!r}")
            decoded_text = _clean_no_dashes(decision.reasoning or "").strip()
            if not decoded_text:
                decoded_text = _clean_no_dashes(thinking_buf or decision.comment or f"Queen played {decision.san}").strip()
            self.last_thinking = decoded_text
            self.last_comment = _summarize_queen_comment(decoded_text, decision.san)
            if self.thinking_file is not None and decoded_text:
                try:
                    _atomic_write_text(self.thinking_file, decoded_text + "\n")
                except OSError:
                    pass
            return mv, [f"info string COMMENT {self.last_comment}"], elapsed_ms

    def close(self) -> None:
        return None


class RelayStreamer:
    """Polite relay streamer for marvijo.com/ai-chess with /healthz active-tournament guard."""

    def __init__(
        self,
        ingest_url: str,
        token: str | None,
        respect_active: bool = True,
        take_live: bool = False,
        grace_seconds: float = 300.0,
    ) -> None:
        self.ingest_url = ingest_url.rstrip("/") if ingest_url else ""
        self.token = token
        self.respect_active = bool(respect_active) and not bool(take_live)
        self.grace_seconds = float(grace_seconds)
        self.last_check_ts = 0.0
        self.blocked_by_other = False
        self.blocked_tournament_id: str | None = None
        self._lock = threading.Lock()
        self._local_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @property
    def enabled(self) -> bool:
        return bool(self.ingest_url)

    def _open(self, req: urllib.request.Request, timeout: float):
        url = req.full_url
        host = (urllib.parse.urlparse(url).hostname or "").lower()
        if host in ("127.0.0.1", "localhost", "::1"):
            return self._local_opener.open(req, timeout=timeout)
        return urllib.request.urlopen(req, timeout=timeout)

    def _headers(self, content_type: str = "application/json", gzipped: bool = False) -> dict[str, str]:
        h = {"Content-Type": content_type}
        if gzipped:
            h["Content-Encoding"] = "gzip"
        if self.token:
            h["X-Ingest-Token"] = self.token
        return h

    def _is_remote_tournament_done(self, tid: str) -> bool:
        candidates: list[str] = [self.ingest_url + "/api/tournament"]
        try:
            parsed = urllib.parse.urlparse(self.ingest_url)
            if parsed.port == 8781 and parsed.hostname:
                candidates.append(f"{parsed.scheme}://{parsed.hostname}:8780/api/tournament")
        except Exception:
            pass
        candidates.append("https://marvijo.com/api/aichess/api/tournament")
        candidates.append("https://marvijo.com/ai-chess/api/tournament")

        for url in candidates:
            try:
                req = urllib.request.Request(
                    url,
                    method="GET",
                    headers={"Accept": "application/json", "User-Agent": "carlsen-mind-runner/1.0"},
                )
                with self._open(req, timeout=4) as resp:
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

    def can_publish(self, own_slug: str, force_check: bool = False) -> bool:
        if not self.enabled:
            return False
        if not self.respect_active:
            return True
        with self._lock:
            now = time.monotonic()
            if not force_check and (now - self.last_check_ts) < 15.0:
                return not self.blocked_by_other
            self.last_check_ts = now
            try:
                req = urllib.request.Request(self.ingest_url + "/healthz", method="GET")
                with self._open(req, timeout=5) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            except Exception as exc:
                print(f"[relay] /healthz probe failed ({exc}); skipping push for safety", flush=True)
                self.blocked_by_other = True
                return False

            tid = data.get("tournament_id")
            age = data.get("state_age_s")
            if tid and tid != own_slug and age is not None and float(age) < self.grace_seconds:
                if bool(data.get("finished")) or bool(data.get("abandoned")) or self._is_remote_tournament_done(str(tid)):
                    print(
                        f"[relay] Previous tournament {tid} is finished/abandoned "
                        f"(updated {float(age):.0f}s ago); taking relay live immediately.",
                        flush=True,
                    )
                    self.blocked_by_other = False
                    self.blocked_tournament_id = None
                    return True
                if not self.blocked_by_other or self.blocked_tournament_id != tid:
                    print(
                        f"[relay] Polite guard active: {tid} updated {float(age):.0f}s ago "
                        f"(< {int(self.grace_seconds)}s). Skipping relay push (pass --take-live to override).",
                        flush=True,
                    )
                self.blocked_by_other = True
                self.blocked_tournament_id = str(tid)
                return False

            if self.blocked_by_other:
                print("[relay] Active tournament finished/idle; taking relay live now!", flush=True)
            self.blocked_by_other = False
            self.blocked_tournament_id = None
            return True

    def push_state(self, state: dict[str, Any], *, pre_encoded_json: bytes | None = None) -> bool:
        own_slug = str(state.get("id") or "")
        if not self.can_publish(own_slug):
            return False
        raw_bytes = pre_encoded_json if pre_encoded_json is not None else json.dumps(state).encode("utf-8")
        body = gzip.compress(raw_bytes)
        req = urllib.request.Request(
            self.ingest_url + "/ingest/state",
            data=body,
            headers=self._headers("application/json", gzipped=True),
            method="POST",
        )
        try:
            with self._open(req, timeout=10):
                return True
        except Exception as exc:
            print(f"[relay] state push failed: {exc}", flush=True)
            return False

    def push_thinking(self, own_slug: str, game_id: str, ply: int, text: str) -> None:
        if not text or ply < 1 or ply > 1000 or not self.can_publish(own_slug):
            return
        payload = {
            "tournament_id": own_slug,
            "game": game_id,
            "ply": int(ply),
            "text": text,
            "from": 0,
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.ingest_url + "/ingest/thinking",
            data=body,
            headers=self._headers("application/json", gzipped=False),
            method="POST",
        )
        try:
            with self._open(req, timeout=4):
                pass
        except Exception:
            pass

    def probe_max_tournament_number(self) -> int:
        if not self.enabled:
            return 0
        candidates: list[str] = [self.ingest_url + "/api/tournaments"]
        is_local = False
        try:
            parsed = urllib.parse.urlparse(self.ingest_url)
            host = (parsed.hostname or "").lower()
            is_local = host in ("127.0.0.1", "localhost", "::1")
            if parsed.port == 8781 and parsed.hostname:
                candidates.append(f"{parsed.scheme}://{parsed.hostname}:8780/api/tournaments")
        except Exception:
            pass
        candidates.append("https://marvijo.com/api/aichess/api/tournaments")
        if not is_local:
            candidates.append("https://marvijo.com/ai-chess/api/tournaments")

        best = 0
        for url in candidates:
            try:
                req = urllib.request.Request(
                    url,
                    method="GET",
                    headers={"Accept": "application/json", "User-Agent": "carlsen-mind-runner/1.0"},
                )
                with self._open(req, timeout=4) as resp:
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
                return best
            except Exception:
                continue
        return best

    def push_archive(self, state: dict[str, Any], summary: dict[str, Any]) -> bool:
        # /ingest/archive does not touch the live slot, so always persist finished archives.
        if not self.enabled:
            return False
        body = gzip.compress(json.dumps({"summary": summary, "state": state}).encode("utf-8"))
        req = urllib.request.Request(
            self.ingest_url + "/ingest/archive",
            data=body,
            headers=self._headers("application/json", gzipped=True),
            method="POST",
        )
        try:
            with self._open(req, timeout=15):
                return True
        except Exception as exc:
            print(f"[relay] archive push failed: {exc}", flush=True)
            return False


def _extract_comment(lines: list[str]) -> str:
    for line in reversed(lines):
        if line.startswith("info string COMMENT "):
            return _clean_no_dashes(line[len("info string COMMENT "):].strip())
        if line.startswith("info string carlsen "):
            return _clean_no_dashes(line[len("info string "):].strip())
        if line.startswith("info string theory "):
            return _clean_no_dashes(line[len("info string "):].strip())
        if line.startswith("info string Depth "):
            return _clean_no_dashes(line[len("info string "):].strip())
    return ""


def _extract_thinking_b64(lines: list[str]) -> str:
    for line in reversed(lines):
        if line.startswith("info string THINKING_B64 "):
            raw_b64 = line[len("info string THINKING_B64 "):].strip()
            try:
                decoded = base64.b64decode(raw_b64).decode("utf-8", errors="replace").strip()
                if decoded:
                    return _clean_no_dashes(decoded)
            except Exception:
                pass
    return ""


def _parse_uci_info(lines: list[str]) -> dict[str, Any]:
    info: dict[str, Any] = {}
    for line in lines:
        if not line.startswith("info ") or line.startswith("info string "):
            continue
        tokens = line.split()
        if "score" not in tokens:
            continue
        is_bound = "lowerbound" in tokens or "upperbound" in tokens
        parsed: dict[str, Any] = {}
        i = 1
        while i < len(tokens):
            tok = tokens[i]
            if tok == "depth" and i + 1 < len(tokens):
                try:
                    parsed["depth"] = int(tokens[i + 1])
                except ValueError:
                    pass
                i += 2
            elif tok == "nodes" and i + 1 < len(tokens):
                try:
                    parsed["nodes"] = int(tokens[i + 1])
                except ValueError:
                    pass
                i += 2
            elif tok == "nps" and i + 1 < len(tokens):
                try:
                    parsed["nps"] = int(tokens[i + 1])
                except ValueError:
                    pass
                i += 2
            elif tok == "score" and i + 2 < len(tokens):
                kind = tokens[i + 1]
                try:
                    val = int(tokens[i + 2])
                except ValueError:
                    val = None
                if kind == "cp" and val is not None:
                    parsed["cp"] = val
                    parsed["mate"] = None
                elif kind == "mate" and val is not None:
                    parsed["mate"] = val
                    parsed["cp"] = None
                i += 3
            elif tok == "pv":
                parsed["pv"] = tokens[i + 1 :]
                break
            else:
                i += 1
        if parsed and (not is_bound or not info):
            info.update(parsed)
    return info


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


def _pv_to_san(board: chess.Board, pv_uci: list[str], max_moves: int = 8) -> str:
    sim = board.copy(stack=False)
    out: list[str] = []
    for u in pv_uci[:max_moves]:
        try:
            mv = chess.Move.from_uci(u)
        except ValueError:
            break
        if mv not in sim.legal_moves:
            break
        out.append(sim.san(mv))
        sim.push(mv)
    return " ".join(out)


def _format_uci_thinking(
    engine_name: str,
    board_before: chess.Board,
    mv: chess.Move,
    san: str,
    raw_lines: list[str],
    elapsed_ms: int,
) -> str:
    info = _parse_uci_info(raw_lines)
    if not info:
        return _clean_no_dashes(f"Engine: {engine_name}\nDecision: {san} ({mv.uci()}) in {elapsed_ms} ms")
    depth = info.get("depth", 0)
    nodes = info.get("nodes", 0)
    nps = info.get("nps", 0)
    mate = info.get("mate")
    cp = info.get("cp")
    if mate is not None and mate != 0:
        eval_str = f"+M{abs(mate)}" if mate > 0 else f"-M{abs(mate)}"
    else:
        cp_val = int(cp) if cp is not None else 0
        eval_str = f"{cp_val / 100.0:+.2f} pawns ({cp_val:+d} cp)"
    pv_san = _pv_to_san(board_before, info.get("pv") or [mv.uci()])
    return _clean_no_dashes(
        f"Engine: {engine_name}\n"
        f"Search: depth={depth} | nodes={nodes} | nps={nps} | {elapsed_ms} ms\n"
        f"Eval: {eval_str}\n"
        f"PV: {pv_san}\n"
        f"Decision: {san} ({mv.uci()})"
    )


def _build_move_thinking(
    stm_cli: UciClient | QueenTournamentClient,
    board_before: chess.Board,
    mv: chess.Move,
    san: str,
    raw_lines: list[str],
    elapsed_ms: int,
    comment: str,
) -> str:
    if isinstance(stm_cli, QueenTournamentClient):
        if stm_cli.last_thinking:
            return _clean_no_dashes(stm_cli.last_thinking)
        if comment:
            return _clean_no_dashes(comment)
        return _clean_no_dashes(f"Queen played {san} ({mv.uci()}) in {elapsed_ms} ms")
    if stm_cli.thinking_file and stm_cli.thinking_file.exists():
        try:
            tf_text = stm_cli.thinking_file.read_text(encoding="utf-8", errors="replace").strip()
            if tf_text:
                return _clean_no_dashes(tf_text)
        except OSError:
            pass
    b64_text = _extract_thinking_b64(raw_lines)
    if b64_text:
        return b64_text
    if comment:
        return _clean_no_dashes(comment)
    return _format_uci_thinking(stm_cli.name, board_before, mv, san, raw_lines, elapsed_ms)


def _evaluate_position_sf(
    eval_cli: UciClient | None,
    board: chess.Board,
    eval_depth: int,
    timeout: float = 4.0,
) -> tuple[int | None, int | None, str, str, int]:
    """Compute white-POV (eval_cp, mate, best_san, pv_san, depth) safely."""
    if eval_depth <= 0:
        return None, None, "", "", 0
    if board.is_checkmate():
        winner_is_white = board.turn == chess.BLACK
        return (10000 if winner_is_white else -10000), (1 if winner_is_white else -1), "", "", 0
    if board.is_game_over() or not any(board.legal_moves):
        return 0, None, "", "", 0
    if eval_cli is None:
        return None, None, "", "", 0
    try:
        best_uci, lines = eval_cli.go_eval(board, eval_depth, timeout=timeout)
        info = _parse_uci_info(lines)
        white_cp, white_mate = _to_white_pov(
            info.get("cp"),
            info.get("mate"),
            board.turn == chess.WHITE,
        )
        if white_mate is not None and white_mate != 0 and white_cp is None:
            white_cp = 10000 if white_mate > 0 else -10000
        pv_list = info.get("pv") or ([best_uci] if best_uci and best_uci != "(none)" else [])
        pv_san = _pv_to_san(board, pv_list) if pv_list else ""
        best_san = ""
        first_uci = best_uci if best_uci and best_uci != "(none)" else (pv_list[0] if pv_list else "")
        if first_uci:
            try:
                best_mv = chess.Move.from_uci(first_uci)
                if best_mv in board.legal_moves:
                    best_san = board.san(best_mv)
            except ValueError:
                pass
        used_depth = int(info.get("depth") or eval_depth)
        return white_cp, white_mate, best_san, pv_san, used_depth
    except Exception:
        return None, None, "", "", 0


def _build_training_status(
    carlsen_ver: str,
    carlsen_prog: list[dict[str, Any]],
    theory_prog: list[dict[str, Any]],
) -> tuple[dict[str, Any], str]:
    status: dict[str, Any] = {
        "carlsen_version": carlsen_ver,
        "carlsen": None,
        "natural_theory": None,
    }
    note_parts: list[str] = []
    c_trained = [e for e in carlsen_prog if e.get("trained")]
    if c_trained:
        last_c = c_trained[-1]
        status["carlsen"] = {
            "games_trained": len(c_trained),
            "loss_before": last_c.get("loss_before"),
            "loss_after": last_c.get("loss_after"),
            "loss_delta": last_c.get("loss_delta"),
            "match": last_c.get("match"),
        }
        note_parts.append(
            f"Carlsen Mind {carlsen_ver} PyTorch: {last_c.get('loss_before')} -> {last_c.get('loss_after')} "
            f"({len(c_trained)} updates)"
        )
    t_trained = [e for e in theory_prog if e.get("trained")]
    if t_trained:
        last_t = t_trained[-1]
        status["natural_theory"] = {
            "games_trained": len(t_trained),
            "loss_before": last_t.get("loss_before"),
            "loss_after": last_t.get("loss_after"),
            "loss_delta": last_t.get("loss_delta"),
            "match": last_t.get("match"),
        }
        note_parts.append(
            f"Natural Theory PyTorch: {last_t.get('loss_before')} -> {last_t.get('loss_after')} "
            f"({len(t_trained)} updates)"
        )
    notes = " | ".join(note_parts) if note_parts else (
        f"Live PyTorch training active for Carlsen Mind ({carlsen_ver}) & Natural Theory"
    )
    status["summary"] = notes
    return status, notes


def _material_adjudicate(board: chess.Board) -> tuple[str, str]:
    values = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    w_mat = sum(v * chess.popcount(board.pieces_mask(pt, chess.WHITE)) for pt, v in values.items())
    b_mat = sum(v * chess.popcount(board.pieces_mask(pt, chess.BLACK)) for pt, v in values.items())
    diff = w_mat - b_mat
    if diff >= 3:
        return "1-0", f"max plies material adjudication (+{diff} pawns)"
    if diff <= -3:
        return "0-1", f"max plies material adjudication ({diff} pawns)"
    return "1/2-1/2", "max plies draw"


def _elo_update(r_w: float, r_b: float, s_w: float, k: float = 32.0) -> tuple[float, float]:
    exp_w = 1.0 / (1.0 + 10.0 ** ((r_b - r_w) / 400.0))
    delta = k * (s_w - exp_w)
    return r_w + delta, r_b - delta


def _order_round_robin_pairs(players_spec: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Build round-robin pairings, placing Queen (pawn-8) vs uci_carlsen_mind in Game 1 when Queen plays."""
    names = [str(p["name"]) for p in players_spec]
    pairs = list(itertools.combinations(names, 2))
    queen_name = next((n for n in names if is_queen_player(n)), None)
    if not queen_name:
        return pairs
    carlsen_name = next((n for n in names if "carlsen" in n.lower()), None)
    first_pair: tuple[str, str] | None = None
    rest: list[tuple[str, str]] = []
    for a, b in pairs:
        if carlsen_name and {a, b} == {queen_name, carlsen_name} and first_pair is None:
            first_pair = (queen_name, carlsen_name)
        elif not carlsen_name and queen_name in (a, b) and first_pair is None:
            other = b if a == queen_name else a
            first_pair = (queen_name, other)
        else:
            rest.append((a, b))
    return ([first_pair] + rest) if first_pair is not None else pairs


def _build_round_robin_rounds(
    players_spec: list[dict[str, Any]],
    games_per_pair: int,
) -> list[list[tuple[str, str]]]:
    """Build Berger/circle round-robin rounds where every round has strictly disjoint players."""
    names = [str(p["name"]) for p in players_spec]
    n_players = len(names)
    legs = int(games_per_pair)
    if n_players < 2 or legs <= 0:
        return []

    queen_name = next((n for n in names if is_queen_player(n)), None)
    carlsen_name = next((n for n in names if "carlsen" in n.lower()), None)

    slots: list[str | None]
    if queen_name is not None and carlsen_name is not None and queen_name != carlsen_name:
        others = [n for n in names if n not in (queen_name, carlsen_name)]
        if n_players % 2 == 1:
            slots = [queen_name, *others, None, carlsen_name]
        else:
            slots = [queen_name, *others, carlsen_name]
    elif queen_name is not None:
        others = [n for n in names if n != queen_name]
        if n_players % 2 == 1:
            slots = [queen_name, None, *others]
        else:
            slots = [queen_name, *others]
    else:
        slots = list(names)
        if n_players % 2 == 1:
            slots.append(None)

    m = len(slots)
    half = m // 2
    ring = list(slots)
    base_rounds: list[list[tuple[str, str]]] = []
    for _ in range(m - 1):
        round_pairs: list[tuple[str, str]] = []
        for i in range(half):
            a = ring[i]
            b = ring[m - 1 - i]
            if a is not None and b is not None:
                round_pairs.append((a, b))
        if round_pairs:
            base_rounds.append(round_pairs)
        ring = [ring[0], ring[-1], *ring[1:-1]]

    schedule_rounds: list[list[tuple[str, str]]] = []
    for g_idx in range(legs):
        flip = g_idx % 2 == 1
        for round_pairs in base_rounds:
            if flip:
                schedule_rounds.append([(b, a) for a, b in round_pairs])
            else:
                schedule_rounds.append(list(round_pairs))
    return schedule_rounds


def _default_tournament_title(
    carlsen_ver: str,
    *,
    include_queen: bool,
    no_playbook: bool,
) -> str:
    if include_queen:
        if no_playbook:
            return f"Carlsen Mind ({carlsen_ver}) vs Queen (4-bit L4) vs Natural Theory vs SF19"
        return f"Carlsen Mind ({carlsen_ver}) vs Queen (4-bit L4) vs Natural Theory vs Playbook vs SF19"
    if no_playbook:
        return f"Carlsen Mind ({carlsen_ver}) & Natural Theory Live Training vs Stockfish 19"
    return f"Carlsen Mind ({carlsen_ver}) vs Natural Theory vs Playbook vs SF19"


def run_single_tournament(
    cycle_idx: int,
    out_dir: Path,
    games_per_pair: int,
    movetime_ms: int,
    max_plies: int,
    sf_depth: int,
    include_sf_d2: bool,
    relay: RelayStreamer,
    carlsen_trainer: Any,
    theory_trainer: Any,
    version_bumper: Any,
    auto_push_version: bool,
    config_path: Path | None = None,
    eval_depth: int = 6,
    no_playbook: bool = False,
    tracked_state_path: Path | None = TRACKED_TRAINING_STATE_PATH,
    tracked_history_path: Path | None = TRACKED_TRAINING_HISTORY_PATH,
    include_queen: bool = False,
    queen_name: str = "",
    queen_url: str = "",
    queen_endpoint_file: Path = DEFAULT_QUEEN_ENDPOINT_FILE,
    queen_token_file: Path = DEFAULT_QUEEN_TOKEN_FILE,
    queen_fast_stop_after: str = DEFAULT_QUEEN_FAST_STOP_AFTER,
    queen_disconnect_retries: int = DEFAULT_QUEEN_DISCONNECT_RETRIES,
    queen_disconnect_retry_wait: float = DEFAULT_QUEEN_DISCONNECT_RETRY_WAIT,
    queen_on_disconnect: str = DEFAULT_QUEEN_ON_DISCONNECT,
    base_time_ms: int = DEFAULT_BASE_TIME_MS,
    queen_base_time_ms: int = DEFAULT_QUEEN_BASE_TIME_MS,
    queen_inc_ms: int = DEFAULT_QUEEN_INC_MS,
    train_backend: str = "colab",
    colab_train_every_cycles: int = 1,
    colab_gpu_type: str = "L4 GPU",
    colab_epochs: int = 450,
    colab_fetch_more_carlsen: bool = True,
    parallel_games: int = 0,
    skipped_queen_fingerprints: dict[str, tuple[str, str]] | None = None,
) -> dict[str, Any]:
    carlsen_ver = read_carlsen_version()
    resolved_queen_name = resolve_queen_display_name(queen_name, queen_endpoint_file)
    base_time_ms = max(60000, int(base_time_ms))
    queen_base_time_ms = max(60000, int(queen_base_time_ms))
    queen_inc_ms = max(0, int(queen_inc_ms))
    using_config_title = False
    base_config_title = ""
    slug_prefix = f"carlsen-mind-{carlsen_ver}"
    if config_path is not None and config_path.exists():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        raw_slug_prefix = str(cfg.get("slugPrefix") or "").strip()
        if raw_slug_prefix:
            slug_prefix = _sanitize_slug(raw_slug_prefix)
        players_spec = list(cfg["players"])
        if no_playbook:
            players_spec = [p for p in players_spec if "playbook" not in str(p.get("name", "")).lower()]
        if include_queen and not any(is_queen_spec(p) for p in players_spec):
            players_spec.insert(
                0,
                {
                    "key": "queen",
                    "name": resolved_queen_name,
                    "provider": "queen",
                    "model": QUEEN_MODEL_NAME,
                },
            )
        using_config_title = True
        base_config_title = str(cfg.get("title", f"Carlsen Mind {carlsen_ver} Self-Improving Arena"))
        title = base_config_title
        if include_queen and "queen" not in title.lower():
            title = f"{title} + Queen (4-bit L4)"
        cfg_base = cfg.get("timeControlMs", cfg.get("baseTimeMs"))
        if cfg_base is not None:
            base_time_ms = max(60000, int(cfg_base))
        inc_ms = max(1000, int(cfg.get("incrementMs", movetime_ms)))
        max_attempts = int(cfg.get("maxAttempts", 1))
        fmt = str(cfg.get("format", "round-robin"))
        start_elo = float(cfg.get("startElo", 1500))
        elo_k = float(cfg.get("eloK", 32))
    else:
        players_spec = default_players(
            carlsen_ver,
            sf_depth=sf_depth,
            include_sf_d2=include_sf_d2,
            include_playbook=not no_playbook,
            include_queen=include_queen,
            queen_name=resolved_queen_name,
        )
        title = _default_tournament_title(
            carlsen_ver,
            include_queen=include_queen,
            no_playbook=no_playbook,
        )
        inc_ms = max(1000, movetime_ms)
        max_attempts = 1
        fmt = "round-robin"
        start_elo = 1500.0
        elo_k = 32.0

    players_spec = _normalize_players_spec(players_spec, sf_depth=sf_depth)
    spec_by_name = {str(p["name"]): p for p in players_spec}

    def _pair_clock_ms(white_name: str, black_name: str) -> tuple[int, int]:
        if is_queen_player(white_name) or is_queen_player(black_name):
            return queen_base_time_ms, queen_inc_ms
        w_spec = spec_by_name.get(white_name) or {}
        b_spec = spec_by_name.get(black_name) or {}
        w_base = int(w_spec.get("base_time_ms") or 0)
        b_base = int(b_spec.get("base_time_ms") or 0)
        w_inc = int(w_spec.get("inc_ms") or 0)
        b_inc = int(b_spec.get("inc_ms") or 0)
        return max(base_time_ms, w_base, b_base), max(inc_ms, w_inc, b_inc)

    out_dir.mkdir(parents=True, exist_ok=True)
    thinking_carlsen = out_dir / "carlsen_thinking.txt"
    thinking_theory = out_dir / "theory_thinking.txt"
    thinking_queen = out_dir / "queen_thinking.txt"
    queen_dataset_path = out_dir / "queen_games.jsonl"
    state_path = out_dir / "state.json"
    pgn_path = out_dir / "games.pgn"
    summary_path = out_dir / "summary.json"
    ladder_path = out_dir / "ladder.json"
    history_path = out_dir / "tournaments_history.json"

    ladder = load_ladder(ladder_path, start_depth=sf_depth, fallback_state_path=tracked_state_path)
    for p in players_spec:
        pname = str(p.get("name") or "")
        if pname and not is_stockfish_player(pname):
            ensure_ladder_entry(ladder, pname, sf_depth)

    history = load_tournaments_history(history_path, fallback_state_path=tracked_state_path)
    local_max_num = max(
        (int(row["number"]) for row in history if isinstance(row, dict) and isinstance(row.get("number"), (int, float))),
        default=0,
    )
    remote_max_num = relay.probe_max_tournament_number() if relay.enabled else 0
    tournament_number = max(local_max_num, remote_max_num, 0) + 1

    slug = _sanitize_slug(f"{slug_prefix}-c{cycle_idx}-{time.strftime('%Y%m%d-%H%M%S')}")
    live_url = f"https://marvijo.com/ai-chess?id={slug}"
    created_at = _iso_now()
    clients: dict[str, UciClient | QueenTournamentClient] = {}
    eval_cli: UciClient | None = None
    carlsen_player_name: str | None = None
    theory_player_name: str | None = None

    sf_raw_path = _default_sf_bin()
    for p in players_spec:
        if "stockfish" in str(p.get("name", "")).lower() or "stockfish" in str(p.get("path", "")).lower():
            sf_raw_path = str(p["path"])
            break

    eval_depth = max(0, int(eval_depth))
    round_schedule = _build_round_robin_rounds(players_spec, games_per_pair)
    total_games = sum(len(rnd) for rnd in round_schedule)
    max_boards_per_round = max((len(rnd) for rnd in round_schedule), default=1)
    effective_parallel_games = (
        max_boards_per_round
        if int(parallel_games) <= 0
        else max(1, min(int(parallel_games), max_boards_per_round))
    )

    first_round_has_queen = bool(round_schedule) and any(
        is_queen_player(w) or is_queen_player(b) for w, b in round_schedule[0]
    )
    active_time_control_ms = queen_base_time_ms if first_round_has_queen else base_time_ms
    active_inc_ms = queen_inc_ms if first_round_has_queen else inc_ms
    backend_status: dict[str, Any] | None = None

    elos: dict[str, float] = {str(p["name"]): start_elo for p in players_spec}
    stats: dict[str, dict[str, Any]] = {
        str(p["name"]): {
            "name": str(p["name"]),
            "points": 0.0,
            "played": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "invalid_attempts": 0,
            "forfeits": 0,
            "flags": 0,
        }
        for p in players_spec
    }

    state_games: dict[str, dict[str, Any]] = {}
    rounds: list[dict[str, Any]] = []
    eval_track: dict[str, dict[str, Any]] = {}
    analysis: dict[str, dict[str, Any]] = {}
    pgn_chunks: list[str] = []
    carlsen_training_prog: list[dict[str, Any]] = []
    theory_training_prog: list[dict[str, Any]] = []
    current_round_num = 1
    games_completed_count = 0

    state_lock = threading.Lock()
    eval_lock = threading.Lock()
    relay_lock = threading.Lock()
    local_train_lock = threading.Lock()
    abort_event = threading.Event()
    queen_stop_info: dict[str, Any] | None = None
    dropped_players: set[str] = set()
    benched_players: list[dict[str, Any]] = []
    state_seq = 0
    latest_state_seq = 0

    def build_and_save_state(
        current_round: int,
        finished_all: bool,
        *,
        abandoned: bool = False,
        stop_reason: str = "",
    ) -> dict[str, Any]:
        nonlocal state_seq, latest_state_seq
        with state_lock:
            active_players_spec = [
                p for p in players_spec if str(p["name"]) not in dropped_players
            ]
            standings = []
            ranked = sorted(
                (r for r in stats.values() if r["name"] not in dropped_players),
                key=lambda r: (-r["points"], -r["wins"], -elos[r["name"]], r["name"]),
            )
            for rank, row in enumerate(ranked, start=1):
                e_now = elos[row["name"]]
                standings.append({
                    **row,
                    "rank": rank,
                    "elo": round(e_now, 1),
                    "elo_delta": round(e_now - start_elo, 1),
                })
            winner = standings[0]["name"] if finished_all and not abandoned and standings else None
            runner_up = standings[1]["name"] if finished_all and not abandoned and len(standings) >= 2 else None
            current_finished_row = (
                {
                    "id": slug,
                    "number": tournament_number,
                    "finished": True,
                    "champion": winner,
                    "runner_up": runner_up,
                    "players": [p["name"] for p in active_players_spec],
                }
                if finished_all and not abandoned and winner
                else None
            )
            training_status, notes = _build_training_status(
                carlsen_ver, carlsen_training_prog, theory_training_prog
            )
            payload: dict[str, Any] = {
                "id": slug,
                "number": tournament_number,
                "title": title,
                "live_url": live_url,
                "games": state_games,
                "standings": standings,
                "players": [
                    {"name": p["name"], "provider": p.get("provider", "uci"), "model": p.get("model", p["name"])}
                    for p in active_players_spec
                ],
                "benched": list(benched_players),
                "config": {
                    "format": fmt,
                    "timeControlMs": active_time_control_ms,
                    "incrementMs": active_inc_ms,
                    "baseTimeMs": base_time_ms,
                    "queenTimeControlMs": queen_base_time_ms,
                    "queenIncrementMs": queen_inc_ms,
                    "movetimeMs": movetime_ms,
                    "maxAttempts": max_attempts,
                    "startElo": int(start_elo),
                    "eloK": int(elo_k),
                    "rounds": len(round_schedule),
                    "parallelGames": effective_parallel_games,
                },
                "current_round": current_round,
                "rounds": rounds,
                "games_total": total_games,
                "eval_track": eval_track,
                "analysis": analysis,
                "analysis_engine": SF_ANALYSIS_NAME if eval_depth > 0 and eval_cli is not None else None,
                "finished": finished_all,
                "abandoned": abandoned,
                "backend_status": backend_status,
                "winner": winner,
                "champion": winner,
                "runner_up": runner_up,
                "ladder": build_ladder_view(ladder, active_players_spec, sf_depth),
                "tournament_wins": compute_tournament_wins(history, current_finished_row, active_players_spec),
                "carlsen_version": carlsen_ver,
                "training_status": training_status,
                "notes": notes,
                "carlsen_training_progression": carlsen_training_prog,
                "theory_training_progression": theory_training_prog,
                "created_at": created_at,
                "updated_at": _iso_now(),
                "updated_epoch_ms": int(time.time() * 1000),
            }
            if stop_reason:
                payload["stop_reason"] = _clean_no_dashes(stop_reason)
            payload_text = json.dumps(payload, indent=2) + "\n"
            compact_bytes = json.dumps(payload).encode("utf-8")
            _atomic_write_text(state_path, payload_text)
            state_seq += 1
            my_seq = state_seq
            latest_state_seq = my_seq
            snapshot = json.loads(compact_bytes)
        if relay.enabled:
            with relay_lock:
                with state_lock:
                    is_stale = my_seq < latest_state_seq
                if not is_stale:
                    relay.push_state(snapshot, pre_encoded_json=compact_bytes)
        return snapshot

    try:
        if eval_depth > 0:
            try:
                eval_cli = UciClient(
                    {
                        "key": "eval_sf19",
                        "name": SF_ANALYSIS_NAME,
                        "provider": "uci",
                        "model": "stockfish-19-eval",
                        "path": sf_raw_path,
                        "options": {"Threads": "1", "Hash": "32"},
                    }
                )
            except Exception as exc:
                print(f"[eval] SF19 eval client unavailable ({exc}); live eval bar disabled", flush=True)
                eval_cli = None
                eval_depth = 0

        for p in players_spec:
            pname = str(p["name"])
            if is_queen_spec(p):
                clients[pname] = QueenTournamentClient(
                    p,
                    queen_url=queen_url,
                    endpoint_file=queen_endpoint_file,
                    token_file=queen_token_file,
                    fast_stop_after=queen_fast_stop_after,
                    disconnect_retries=queen_disconnect_retries,
                    disconnect_retry_wait=queen_disconnect_retry_wait,
                    thinking_file=thinking_queen,
                    dataset_path=queen_dataset_path,
                )
                continue
            tfile = None
            if "carlsen" in pname.lower():
                tfile = thinking_carlsen
                carlsen_player_name = pname
            elif "theory" in pname.lower():
                tfile = thinking_theory
                theory_player_name = pname
            clients[pname] = UciClient(p, thinking_file=tfile)

        def _stop_on_queen_disconnect(
            q_name: str,
            exc: Exception,
            *,
            active_gid: str | None = None,
            active_game_num: int = 1,
        ) -> dict[str, Any]:
            nonlocal backend_status
            err_short = _clean_no_dashes(f"{type(exc).__name__}: {exc}")[:220]
            stop_reason = _clean_no_dashes(
                f"Stopped - {q_name} Colab disconnected after {queen_disconnect_retries} retries ({err_short})"
            )
            now_iso = _iso_now()
            now_ms = int(time.time() * 1000)
            with state_lock:
                for g_id, g_row in state_games.items():
                    if g_id == active_gid or g_row.get("status") in ("live", "pending"):
                        g_row["thinking"] = None
                        g_row["status"] = "aborted"
                        g_row["result"] = "*"
                        if not g_row.get("termination"):
                            g_row["termination"] = stop_reason
                        if not g_row.get("end"):
                            g_row["end"] = now_iso
                for rnd in rounds:
                    if rnd.get("status") in ("live", "running", "playing"):
                        rnd["status"] = "aborted"
                backend_status = {
                    "state": "stopped",
                    "player": q_name,
                    "reason": err_short,
                    "attempt": queen_disconnect_retries,
                    "max_attempts": queen_disconnect_retries,
                    "updated_epoch_ms": now_ms,
                }
            stopped_state = build_and_save_state(
                active_game_num,
                True,
                abandoned=True,
                stop_reason=stop_reason,
            )
            stopped_summary: dict[str, Any] = {
                "id": slug,
                "number": tournament_number,
                "cycle": cycle_idx,
                "slug": slug,
                "title": title,
                "live_url": live_url,
                "finished": True,
                "abandoned": True,
                "stop_reason": stop_reason,
                "exit_code": QUEEN_DISCONNECT_EXIT_CODE,
                "champion": None,
                "runner_up": None,
                "players": [p["name"] for p in players_spec],
                "games": len(state_games),
                "rounds": len(rounds),
                "carlsen_version_before": carlsen_ver,
                "carlsen_version_after": carlsen_ver,
                "version_bump": None,
                "games_played": sum(1 for g in state_games.values() if g.get("status") == "finished"),
                "movetime_ms": movetime_ms,
                "standings": stopped_state["standings"],
                "training_status": stopped_state.get("training_status"),
                "carlsen_training_progression": carlsen_training_prog,
                "theory_training_progression": theory_training_prog,
                "state_path": str(state_path),
                "pgn_path": str(pgn_path),
                "created_at": created_at,
                "updated_at": now_iso,
                "updated_epoch_ms": now_ms,
            }
            _atomic_write_text(summary_path, json.dumps(stopped_summary, indent=2) + "\n")
            if relay.enabled:
                relay.push_archive(stopped_state, stopped_summary)
            print(f"[queen] {stop_reason}", flush=True)
            return stopped_summary

        # Preflight Queen /health before starting any games so a dead or out-of-quota Colab
        # either drops the model cleanly (default) or stops the tournament without 0-ply forfeits.
        if queen_on_disconnect in ("drop", "stop"):
            preflight_dropped: list[tuple[str, Exception]] = []
            for q_name, q_cli in list(clients.items()):
                if not isinstance(q_cli, QueenTournamentClient):
                    continue
                cur_fp = _queen_endpoint_fingerprint(queen_url, queen_endpoint_file)
                if (
                    queen_on_disconnect == "drop"
                    and skipped_queen_fingerprints is not None
                    and q_name in skipped_queen_fingerprints
                    and skipped_queen_fingerprints[q_name][0] == cur_fp
                ):
                    prev_reason = skipped_queen_fingerprints[q_name][1]
                    reason_kind = (
                        "out of quota / Colab Spot"
                        if _is_quota_or_spot_error(prev_reason)
                        else "Colab/Spot unavailable"
                    )
                    dropped_players.add(q_name)
                    benched_players.append({
                        "name": q_name,
                        "kind": reason_kind,
                        "reason": prev_reason,
                        "removed_at": _iso_now(),
                    })
                    q_cli.close()
                    clients.pop(q_name, None)
                    preflight_dropped.append((q_name, QueenDisconnectError(prev_reason)))
                    print(
                        f"[queen] Skipping {q_name} (previously removed, endpoint unchanged: {prev_reason})",
                        flush=True,
                    )
                    continue
                try:
                    q_health = q_cli.preflight_health(
                        max_retries=(1 if queen_on_disconnect == "drop" else None)
                    )
                    if skipped_queen_fingerprints is not None:
                        skipped_queen_fingerprints.pop(q_name, None)
                    print(f"[queen] Preflight OK for {q_cli.name}: {q_health}", flush=True)
                except QueenDisconnectError as q_exc:
                    if queen_on_disconnect == "stop":
                        return _stop_on_queen_disconnect(q_cli.name, q_exc, active_gid=None, active_game_num=1)
                    err_short = _clean_no_dashes(f"{type(q_exc).__name__}: {q_exc}")[:220]
                    reason_kind = (
                        "out of quota / Colab Spot"
                        if _is_quota_or_spot_error(q_exc)
                        else "Colab/Spot unavailable"
                    )
                    dropped_players.add(q_name)
                    benched_players.append({
                        "name": q_name,
                        "kind": reason_kind,
                        "reason": err_short,
                        "removed_at": _iso_now(),
                    })
                    if skipped_queen_fingerprints is not None:
                        skipped_queen_fingerprints[q_name] = (cur_fp, err_short)
                    q_cli.close()
                    clients.pop(q_name, None)
                    preflight_dropped.append((q_name, q_exc))
                    print(
                        f"[queen] Removed {q_name} before start ({reason_kind}: {err_short}); "
                        "continuing with remaining players",
                        flush=True,
                    )
            if preflight_dropped:
                players_spec = [p for p in players_spec if str(p["name"]) not in dropped_players]
                for dropped_name, _ in preflight_dropped:
                    elos.pop(dropped_name, None)
                    stats.pop(dropped_name, None)
                if len(players_spec) < 2:
                    last_name, last_exc = preflight_dropped[-1]
                    return _stop_on_queen_disconnect(last_name, last_exc, active_gid=None, active_game_num=1)
                still_has_queen = any(is_queen_spec(p) for p in players_spec)
                if using_config_title:
                    title = (
                        f"{base_config_title} + Queen (4-bit L4)"
                        if still_has_queen and "queen" not in base_config_title.lower()
                        else base_config_title
                    )
                else:
                    title = _default_tournament_title(
                        carlsen_ver,
                        include_queen=still_has_queen,
                        no_playbook=no_playbook,
                    )
                round_schedule = _build_round_robin_rounds(players_spec, games_per_pair)
                total_games = sum(len(rnd) for rnd in round_schedule)
                max_boards_per_round = max((len(rnd) for rnd in round_schedule), default=1)
                effective_parallel_games = (
                    max_boards_per_round
                    if int(parallel_games) <= 0
                    else max(1, min(int(parallel_games), max_boards_per_round))
                )
                first_round_has_queen = bool(round_schedule) and any(
                    is_queen_player(w) or is_queen_player(b) for w, b in round_schedule[0]
                )
                active_time_control_ms = queen_base_time_ms if first_round_has_queen else base_time_ms
                active_inc_ms = queen_inc_ms if first_round_has_queen else inc_ms

        for round_num, round_pairings in enumerate(round_schedule, start=1):
            with state_lock:
                active_pairings = [
                    (w, b) for w, b in round_pairings
                    if w not in dropped_players and b not in dropped_players
                ]
                skipped_in_round = len(round_pairings) - len(active_pairings)
                if skipped_in_round > 0:
                    total_games = max(games_completed_count, total_games - skipped_in_round)
            if not active_pairings:
                continue
            current_round_num = round_num
            round_has_queen = any(
                is_queen_player(w) or is_queen_player(b) for w, b in active_pairings
            )
            active_time_control_ms = queen_base_time_ms if round_has_queen else base_time_ms
            active_inc_ms = queen_inc_ms if round_has_queen else inc_ms
            max_workers = (
                len(active_pairings)
                if int(parallel_games) <= 0
                else max(1, min(int(parallel_games), len(active_pairings)))
            )

            if eval_cli is not None:
                with eval_lock:
                    try:
                        eval_cli.new_game()
                    except Exception:
                        pass

            round_pairings_meta: list[dict[str, Any]] = []
            board_tasks: list[tuple[int, str, str, str]] = []
            with state_lock:
                backend_status = None
                for board_num, (white_name, black_name) in enumerate(active_pairings, start=1):
                    gid = f"r{round_num}b{board_num}"
                    game_base_time_ms, game_inc_ms = _pair_clock_ms(white_name, black_name)
                    round_pairings_meta.append({
                        "board": board_num,
                        "game_id": gid,
                        "white": white_name,
                        "black": black_name,
                    })
                    state_games[gid] = {
                        "id": gid,
                        "board": board_num,
                        "round": round_num,
                        "white": white_name,
                        "black": black_name,
                        "status": "pending",
                        "result": "*",
                        "termination": "",
                        "fen": chess.STARTING_FEN,
                        "moves": [],
                        "clocks": {"white": game_base_time_ms, "black": game_base_time_ms},
                        "time_control_ms": game_base_time_ms,
                        "increment_ms": game_inc_ms,
                        "thinking": None,
                    }
                    board_tasks.append((board_num, gid, white_name, black_name))
                rounds.append({
                    "round": round_num,
                    "status": "live",
                    "pairings": round_pairings_meta,
                })

            build_and_save_state(round_num, False)

            def _play_board(board_num: int, gid: str, white_name: str, black_name: str) -> None:
                nonlocal backend_status, games_completed_count, queen_stop_info, total_games, title
                if abort_event.is_set():
                    with state_lock:
                        state_games[gid]["thinking"] = None
                        state_games[gid]["status"] = "aborted"
                        state_games[gid]["result"] = "*"
                    return

                w_cli = clients[white_name]
                b_cli = clients[black_name]
                is_queen_game = is_queen_player(white_name) or is_queen_player(black_name)
                game_base_time_ms, game_inc_ms = _pair_clock_ms(white_name, black_name)
                queen_game_clients: list[QueenTournamentClient] = [
                    cli for cli in (w_cli, b_cli) if isinstance(cli, QueenTournamentClient)
                ]

                sf_challenger_name: str | None = None
                game_sf_depth: int | None = None
                w_is_sf = is_stockfish_player(white_name)
                b_is_sf = is_stockfish_player(black_name)
                if w_is_sf != b_is_sf:
                    sf_cli = w_cli if w_is_sf else b_cli
                    sf_challenger_name = black_name if w_is_sf else white_name
                    with state_lock:
                        lad_entry = prepare_ladder_game(ladder, sf_challenger_name, sf_depth)
                        game_sf_depth = int(lad_entry["depth"])
                    sf_cli.depth = game_sf_depth
                for cli in (w_cli, b_cli):
                    if isinstance(cli, UciClient) and cli.proc is not None and cli.proc.poll() is not None:
                        cli.restart()
                w_cli.new_game()
                b_cli.new_game()

                board = chess.Board()
                moves_log: list[dict[str, Any]] = []
                pgn_game = chess.pgn.Game()
                pgn_game.headers["Event"] = _pgn_header_safe(title)
                pgn_game.headers["Site"] = "marvijo.com/ai-chess"
                pgn_game.headers["Date"] = time.strftime("%Y.%m.%d")
                pgn_game.headers["Round"] = f"{round_num}.{board_num}"
                pgn_game.headers["White"] = _pgn_header_safe(white_name)
                pgn_game.headers["Black"] = _pgn_header_safe(black_name)
                pgn_game.headers["TimeControl"] = f"{game_base_time_ms // 1000}+{game_inc_ms // 1000}"
                pgn_node = pgn_game

                clocks = {"white": game_base_time_ms, "black": game_base_time_ms}
                cp0: int | None = None
                mate0: int | None = None
                best0 = ""
                pv0 = ""
                d0 = 0
                if eval_depth > 0 and eval_cli is not None and not abort_event.is_set():
                    with eval_lock:
                        cp0, mate0, best0, pv0, d0 = _evaluate_position_sf(
                            eval_cli, board, eval_depth, timeout=4.0
                        )

                with state_lock:
                    if abort_event.is_set():
                        state_games[gid]["thinking"] = None
                        state_games[gid]["status"] = "aborted"
                        state_games[gid]["result"] = "*"
                        return
                    state_games[gid]["status"] = "live"
                    state_games[gid]["fen"] = board.fen()
                    state_games[gid]["moves"] = moves_log
                    state_games[gid]["clocks"] = dict(clocks)
                    state_games[gid]["time_control_ms"] = game_base_time_ms
                    state_games[gid]["increment_ms"] = game_inc_ms
                    state_games[gid]["thinking"] = None
                    if game_sf_depth is not None:
                        state_games[gid]["stockfish_depth"] = game_sf_depth
                    if eval_depth > 0 and eval_cli is not None:
                        eval_track[gid] = {
                            "depth": d0 or eval_depth,
                            "cp": [cp0 if cp0 is not None else 20],
                            "best": [best0 or "e4"],
                        }
                        if cp0 is not None or mate0 is not None:
                            ann0: dict[str, Any] = {
                                "depth": d0 or eval_depth,
                                "best": best0,
                                "pv": pv0,
                                "engine": SF_ANALYSIS_NAME,
                            }
                            if mate0 is not None and mate0 != 0:
                                ann0["mate"] = mate0
                            elif cp0 is not None:
                                ann0["cp"] = cp0
                            analysis[gid] = ann0

                build_and_save_state(round_num, False)

                result = "*"
                termination = ""
                while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
                    if abort_event.is_set():
                        with state_lock:
                            state_games[gid]["thinking"] = None
                            state_games[gid]["status"] = "aborted"
                            state_games[gid]["result"] = "*"
                        return

                    stm_cli = w_cli if board.turn == chess.WHITE else b_cli
                    opp_name = black_name if board.turn == chess.WHITE else white_name
                    side_str = "white" if board.turn == chess.WHITE else "black"

                    if clocks[side_str] <= 0:
                        with state_lock:
                            clocks[side_str] = 0
                            state_games[gid]["clocks"] = dict(clocks)
                            state_games[gid]["thinking"] = None
                            result, termination = _handle_time_flag(
                                board, side_str, stm_cli.name, opp_name, stats
                            )
                        break

                    turn_start_mono = time.monotonic()
                    with state_lock:
                        state_games[gid]["thinking"] = {
                            "side": side_str,
                            "since_epoch_ms": int(time.time() * 1000),
                        }
                    build_and_save_state(round_num, False)

                    if isinstance(stm_cli, QueenTournamentClient):
                        ply_next = board.ply() + 1
                        deadline_mono = turn_start_mono + (clocks[side_str] / 1000.0)

                        def _on_queen_delta(decoded_text: str) -> None:
                            if relay.enabled and decoded_text and not abort_event.is_set():
                                relay.push_thinking(slug, gid, ply_next, decoded_text)

                        def _on_queen_retry(
                            state_label: str,
                            attempt_idx: int,
                            max_retries: int,
                            reason_text: str,
                            wait_s: float,
                        ) -> None:
                            nonlocal backend_status
                            with state_lock:
                                if state_label == "retrying":
                                    state_games[gid]["thinking"] = None
                                    backend_status = {
                                        "state": "retrying",
                                        "player": stm_cli.name,
                                        "reason": reason_text,
                                        "attempt": attempt_idx,
                                        "max_attempts": max_retries,
                                        "next_retry_epoch_ms": int((time.time() + wait_s) * 1000),
                                        "updated_epoch_ms": int(time.time() * 1000),
                                    }
                                else:
                                    backend_status = None
                                    state_games[gid]["thinking"] = {
                                        "side": side_str,
                                        "since_epoch_ms": int(time.time() * 1000),
                                    }
                            build_and_save_state(round_num, False)

                        try:
                            mv, raw_lines, elapsed_ms = stm_cli.go(
                                board,
                                movetime_ms,
                                wtime_ms=clocks["white"],
                                btime_ms=clocks["black"],
                                game_id=f"{slug}-{gid}",
                                deadline_monotonic=deadline_mono,
                                on_stream_delta=_on_queen_delta,
                                on_retry_status=_on_queen_retry,
                            )
                            with state_lock:
                                backend_status = None
                        except stm_cli._timeout_cls:
                            with state_lock:
                                backend_status = None
                                clocks[side_str] = 0
                                state_games[gid]["clocks"] = dict(clocks)
                                state_games[gid]["thinking"] = None
                                result, termination = _handle_time_flag(
                                    board, side_str, stm_cli.name, opp_name, stats
                                )
                            break
                        except QueenDisconnectError as q_exc:
                            if queen_on_disconnect == "stop":
                                with state_lock:
                                    if queen_stop_info is None:
                                        queen_stop_info = {
                                            "q_name": stm_cli.name,
                                            "exc": q_exc,
                                            "gid": gid,
                                            "round_num": round_num,
                                        }
                                    abort_event.set()
                                    state_games[gid]["thinking"] = None
                                    state_games[gid]["status"] = "aborted"
                                    state_games[gid]["result"] = "*"
                                return
                            if queen_on_disconnect == "drop":
                                err_short = _clean_no_dashes(f"{type(q_exc).__name__}: {q_exc}")[:220]
                                reason_kind = (
                                    "out of quota / Colab Spot"
                                    if _is_quota_or_spot_error(q_exc)
                                    else "Colab/Spot unavailable"
                                )
                                drop_msg = _clean_no_dashes(
                                    f"Removed - {stm_cli.name} unavailable ({reason_kind})"
                                )
                                with state_lock:
                                    backend_status = None
                                    state_games[gid]["thinking"] = None
                                    state_games[gid]["status"] = "aborted"
                                    state_games[gid]["result"] = "*"
                                    state_games[gid]["termination"] = drop_msg
                                    state_games[gid]["end"] = _iso_now()
                                    total_games = max(games_completed_count, total_games - 1)
                                    if stm_cli.name not in dropped_players:
                                        dropped_players.add(stm_cli.name)
                                        benched_players.append({
                                            "name": stm_cli.name,
                                            "kind": reason_kind,
                                            "reason": err_short,
                                            "removed_at": _iso_now(),
                                        })
                                        if skipped_queen_fingerprints is not None:
                                            skipped_queen_fingerprints[stm_cli.name] = (
                                                _queen_endpoint_fingerprint(queen_url, queen_endpoint_file),
                                                err_short,
                                            )
                                        still_has_queen = any(
                                            is_queen_spec(p) and str(p["name"]) not in dropped_players
                                            for p in players_spec
                                        )
                                        if using_config_title:
                                            title = (
                                                f"{base_config_title} + Queen (4-bit L4)"
                                                if still_has_queen and "queen" not in base_config_title.lower()
                                                else base_config_title
                                            )
                                        else:
                                            title = _default_tournament_title(
                                                carlsen_ver,
                                                include_queen=still_has_queen,
                                                no_playbook=no_playbook,
                                            )
                                print(
                                    f"[queen] Removed {stm_cli.name} mid-tournament ({reason_kind}: {err_short}); "
                                    "continuing remaining players",
                                    flush=True,
                                )
                                build_and_save_state(round_num, False)
                                return
                            with state_lock:
                                backend_status = None
                                state_games[gid]["thinking"] = None
                                result = "0-1" if board.turn == chess.WHITE else "1-0"
                                termination = _clean_no_dashes(f"{stm_cli.name} disconnected")
                                stats[stm_cli.name]["forfeits"] += 1
                            break
                        except Exception as exc:
                            with state_lock:
                                backend_status = None
                                state_games[gid]["thinking"] = None
                                result = "0-1" if board.turn == chess.WHITE else "1-0"
                                err_short = _pgn_header_safe(f"{type(exc).__name__}: {exc}")[:160]
                                termination = _pgn_header_safe(f"{stm_cli.name} forfeit ({err_short})")
                                stats[stm_cli.name]["forfeits"] += 1
                            break

                        clocks[side_str] = max(0, clocks[side_str] - elapsed_ms)
                        if clocks[side_str] <= 0:
                            with state_lock:
                                clocks[side_str] = 0
                                state_games[gid]["thinking"] = None
                                state_games[gid]["clocks"] = dict(clocks)
                                result, termination = _handle_time_flag(
                                    board, side_str, stm_cli.name, opp_name, stats
                                )
                            break
                        clocks[side_str] += game_inc_ms
                        with state_lock:
                            state_games[gid]["thinking"] = None
                    else:
                        eff_movetime_ms = movetime_ms
                        if is_queen_game and not stm_cli.depth:
                            eff_movetime_ms = max(50, min(movetime_ms, max(50, clocks[side_str] - 500)))
                        try:
                            mv, raw_lines, elapsed_ms = stm_cli.go(
                                board, eff_movetime_ms, wtime_ms=clocks["white"], btime_ms=clocks["black"]
                            )
                        except Exception as exc:
                            with state_lock:
                                state_games[gid]["thinking"] = None
                                result = "0-1" if board.turn == chess.WHITE else "1-0"
                                err_short = _pgn_header_safe(f"{type(exc).__name__}: {exc}")[:160]
                                termination = _pgn_header_safe(f"{stm_cli.name} forfeit ({err_short})")
                                stats[stm_cli.name]["forfeits"] += 1
                            print(
                                f"[runner] {stm_cli.name} error in {gid} ({err_short}); recording forfeit",
                                flush=True,
                            )
                            if isinstance(stm_cli, UciClient) and stm_cli.proc is not None and stm_cli.proc.poll() is not None:
                                try:
                                    stm_cli.restart()
                                except Exception as rest_exc:
                                    print(
                                        f"[runner] {stm_cli.name} restart deferred until next game ({rest_exc})",
                                        flush=True,
                                    )
                            break
                        clocks[side_str] = max(0, clocks[side_str] - elapsed_ms)
                        if clocks[side_str] <= 0:
                            with state_lock:
                                clocks[side_str] = 0
                                state_games[gid]["thinking"] = None
                                state_games[gid]["clocks"] = dict(clocks)
                                result, termination = _handle_time_flag(
                                    board, side_str, stm_cli.name, opp_name, stats
                                )
                            break
                        clocks[side_str] += game_inc_ms
                        with state_lock:
                            state_games[gid]["thinking"] = None

                    if mv is None:
                        with state_lock:
                            result = "0-1" if board.turn == chess.WHITE else "1-0"
                            termination = f"{stm_cli.name} forfeit (0000)"
                            stats[stm_cli.name]["forfeits"] += 1
                        break

                    board_before = board.copy(stack=False)
                    san = board.san(mv)
                    comment = _extract_comment(raw_lines)
                    if not comment and "stockfish" in stm_cli.name.lower():
                        comment = _format_uci_thinking(stm_cli.name, board_before, mv, san, raw_lines, elapsed_ms)
                    thinking_text = _build_move_thinking(
                        stm_cli, board_before, mv, san, raw_lines, elapsed_ms, comment
                    )

                    for qcli in queen_game_clients:
                        qcli.record_fen(board.fen())
                    board.push(mv)
                    ply_now = board.ply()
                    pgn_node = pgn_node.add_variation(mv, comment=comment)

                    white_cp: int | None = None
                    white_mate: int | None = None
                    best_san = ""
                    pv_san = ""
                    used_depth = eval_depth
                    if eval_depth > 0 and eval_cli is not None and not abort_event.is_set():
                        with eval_lock:
                            white_cp, white_mate, best_san, pv_san, used_depth = _evaluate_position_sf(
                                eval_cli, board, eval_depth, timeout=4.0
                            )

                    move_entry: dict[str, Any] = {
                        "ply": ply_now,
                        "side": side_str,
                        "san": san,
                        "uci": mv.uci(),
                        "tries": 1,
                        "elapsed_ms": elapsed_ms,
                        "clock_ms": clocks[side_str],
                        "comment": comment,
                    }
                    if white_cp is not None or (white_mate is not None and white_mate != 0):
                        move_entry["eval_pov"] = "white"
                        if white_cp is not None:
                            move_entry["eval_cp"] = white_cp
                        if white_mate is not None and white_mate != 0:
                            move_entry["mate"] = white_mate
                        if pv_san:
                            move_entry["sf_pv"] = pv_san

                    with state_lock:
                        if eval_depth > 0 and eval_cli is not None:
                            track = eval_track.setdefault(
                                gid, {"depth": used_depth or eval_depth, "cp": [], "best": []}
                            )
                            track["depth"] = used_depth or track.get("depth") or eval_depth
                            track["cp"].append(white_cp)
                            track["best"].append(best_san)
                            if white_cp is not None or white_mate is not None:
                                ann: dict[str, Any] = {
                                    "depth": used_depth or eval_depth,
                                    "best": best_san,
                                    "pv": pv_san,
                                    "engine": SF_ANALYSIS_NAME,
                                }
                                if white_mate is not None and white_mate != 0:
                                    ann["mate"] = white_mate
                                elif white_cp is not None:
                                    ann["cp"] = white_cp
                                analysis[gid] = ann
                        moves_log.append(move_entry)
                        state_games[gid]["fen"] = board.fen()
                        state_games[gid]["clocks"] = dict(clocks)

                    if relay.enabled and thinking_text and not abort_event.is_set():
                        relay.push_thinking(slug, gid, ply_now, thinking_text)
                    build_and_save_state(round_num, False)

                if abort_event.is_set():
                    with state_lock:
                        state_games[gid]["thinking"] = None
                        state_games[gid]["status"] = "aborted"
                        state_games[gid]["result"] = "*"
                    return

                if result == "*":
                    outcome = board.outcome(claim_draw=True)
                    if outcome is not None:
                        result = outcome.result()
                        termination = outcome.termination.name.lower().replace("_", " ")
                    else:
                        result, termination = _material_adjudicate(board)

                pgn_game.headers["Result"] = _pgn_header_safe(result)
                pgn_game.headers["Termination"] = _pgn_header_safe(termination)

                w_pts = 1.0 if result == "1-0" else (0.0 if result == "0-1" else 0.5)
                b_pts = 1.0 - w_pts
                outcome_tok = "white" if result == "1-0" else ("black" if result == "0-1" else "draw")
                log_notes: list[str] = []

                if carlsen_player_name and carlsen_player_name in (white_name, black_name):
                    clients[carlsen_player_name].record_result(outcome_tok)
                    if train_backend == "local" and carlsen_trainer is not None:
                        with local_train_lock:
                            tr_c = carlsen_trainer.train_weights(
                                weights_path=CARLSEN_DIR / "weights.json",
                                pt_path=CARLSEN_DIR / "weights.pt",
                                replay_path=CARLSEN_DIR / "replay_buffer.jsonl",
                                log_path=CARLSEN_DIR / "training_log.jsonl",
                                stats_path=CARLSEN_DIR / "principles_stats.json",
                                epochs=20,
                            )
                        with state_lock:
                            carlsen_training_prog.append({
                                "game_num": f"{round_num}.{board_num}",
                                "match": f"{white_name} vs {black_name}",
                                "result": result,
                                **tr_c,
                            })
                        if tr_c.get("trained") and tr_c.get("kept", True):
                            log_notes.append(f"carlsen loss {tr_c['loss_before']}->{tr_c['loss_after']}")
                    else:
                        log_notes.append("carlsen trace queued for Colab GPU")

                if theory_player_name and theory_player_name in (white_name, black_name):
                    clients[theory_player_name].record_result(outcome_tok)
                    if train_backend == "local" and theory_trainer is not None:
                        with local_train_lock:
                            tr_t = theory_trainer.train_weights(
                                weights_path=THEORY_DIR / "weights.json",
                                pt_path=THEORY_DIR / "weights.pt",
                                replay_path=THEORY_DIR / "replay_buffer.jsonl",
                                log_path=THEORY_DIR / "training_log.jsonl",
                                epochs=20,
                            )
                        with state_lock:
                            theory_training_prog.append({
                                "game_num": f"{round_num}.{board_num}",
                                "match": f"{white_name} vs {black_name}",
                                "result": result,
                                **tr_t,
                            })
                        if tr_t.get("trained") and tr_t.get("kept", True):
                            log_notes.append(f"theory loss {tr_t['loss_before']}->{tr_t['loss_after']}")
                    else:
                        log_notes.append("theory trace queued for Colab GPU")

                with state_lock:
                    if abort_event.is_set():
                        state_games[gid]["thinking"] = None
                        state_games[gid]["status"] = "aborted"
                        state_games[gid]["result"] = "*"
                        return

                    pgn_chunks.append(str(pgn_game) + "\n")
                    _atomic_write_text(pgn_path, "\n".join(pgn_chunks))

                    state_games[gid]["thinking"] = None
                    state_games[gid]["status"] = "finished"
                    state_games[gid]["result"] = result
                    state_games[gid]["termination"] = termination
                    state_games[gid]["fen"] = board.fen()
                    state_games[gid]["end"] = _iso_now()

                    for name, pts in ((white_name, w_pts), (black_name, b_pts)):
                        stats[name]["played"] += 1
                        stats[name]["points"] += pts
                        if pts == 1.0:
                            stats[name]["wins"] += 1
                        elif pts == 0.5:
                            stats[name]["draws"] += 1
                        else:
                            stats[name]["losses"] += 1
                    elos[white_name], elos[black_name] = _elo_update(
                        elos[white_name], elos[black_name], w_pts, k=elo_k
                    )

                    if sf_challenger_name is not None:
                        challenger_pts = w_pts if sf_challenger_name == white_name else b_pts
                        lad_entry, promoted = record_ladder_game(
                            ladder,
                            sf_challenger_name,
                            challenger_pts,
                            sf_depth,
                            slug,
                            gid,
                        )
                        save_ladder(ladder_path, ladder)
                        if promoted:
                            step = lad_entry["steps"][-1]
                            print(
                                f"[ladder] {sf_challenger_name} promoted vs {SF_PLAYER_NAME}: "
                                f"depth {step['from']} -> {step['to']} "
                                f"({step['score']}/{lad_entry['series_games']} in {step['games']} games)",
                                flush=True,
                            )
                            log_notes.append(f"ladder SF depth {step['from']}->{step['to']}")

                    games_completed_count += 1
                    completed_now = games_completed_count

                note_str = (" | " + "; ".join(log_notes)) if log_notes else ""
                print(
                    f"[cycle {cycle_idx} round {round_num}/{len(round_schedule)} board {board_num} ({completed_now}/{total_games})] "
                    f"{white_name} vs {black_name}: {result} ({board.ply()} plies, {termination}){note_str}",
                    flush=True,
                )

                game_state = build_and_save_state(round_num, False)
                if tracked_state_path is not None:
                    with state_lock:
                        tracked_snap = build_tracked_training_state(
                            payload=game_state,
                            cycle_idx=cycle_idx,
                            movetime_ms=movetime_ms,
                            ladder=ladder,
                            history=history,
                            state_games=state_games,
                            carlsen_training_prog=carlsen_training_prog,
                            theory_training_prog=theory_training_prog,
                        )
                        save_tracked_training_state(tracked_state_path, tracked_snap)

            if max_workers == 1:
                for b_num, gid_item, w_name, b_name in board_tasks:
                    _play_board(b_num, gid_item, w_name, b_name)
                    if abort_event.is_set():
                        break
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = [
                        executor.submit(_play_board, b_num, gid_item, w_name, b_name)
                        for b_num, gid_item, w_name, b_name in board_tasks
                    ]
                    try:
                        for fut in concurrent.futures.as_completed(futures):
                            fut.result()
                    except BaseException:
                        abort_event.set()
                        raise

            if abort_event.is_set() and queen_stop_info is not None:
                return _stop_on_queen_disconnect(
                    str(queen_stop_info["q_name"]),
                    queen_stop_info["exc"],
                    active_gid=str(queen_stop_info["gid"]),
                    active_game_num=int(queen_stop_info["round_num"]),
                )

            with state_lock:
                rounds[-1]["status"] = "finished"
            build_and_save_state(round_num, False)

        # Offload cycle weight training to Google Colab Pro+ GPU (keep updates ONLY if loss drops with >= games)
        colab_report: dict[str, Any] | None = None
        if train_backend == "colab" and (cycle_idx % max(1, int(colab_train_every_cycles)) == 0):
            colab_targets: list[str] = []
            if carlsen_player_name:
                colab_targets.append("carlsen")
            if theory_player_name:
                colab_targets.append("theory")
            if colab_targets:
                try:
                    colab_mod = _load_isolated_module(
                        "train_chess_colab",
                        ROOT / "tools" / "train_chess_colab.py",
                    )
                    colab_report = colab_mod.run_colab_training_cycle(
                        carlsen_dir=CARLSEN_DIR,
                        theory_dir=THEORY_DIR,
                        targets=colab_targets,
                        gpu_type=colab_gpu_type,
                        epochs=colab_epochs,
                        fetch_more_carlsen=colab_fetch_more_carlsen,
                        auto_push=False,
                        tracked_state_path=None,
                    )
                    c_promo = colab_report.get("carlsen") if isinstance(colab_report, dict) else None
                    t_promo = colab_report.get("theory") if isinstance(colab_report, dict) else None
                    if isinstance(c_promo, dict):
                        carlsen_training_prog.append({
                            "game_num": total_games,
                            "match": f"Colab Pro+ {colab_report.get('gpu_name', 'GPU')} cycle {cycle_idx}",
                            "result": "promoted" if c_promo.get("promoted") else "kept_previous",
                            "trained": bool(c_promo.get("promoted")),
                            "kept": bool(c_promo.get("promoted")),
                            **c_promo,
                        })
                        if c_promo.get("promoted"):
                            print(
                                f"[colab] Promoted uci_carlsen_mind ({colab_report.get('gpu_name')}): "
                                f"replay {c_promo['loss_before']}->{c_promo['loss_after']}, "
                                f"joint {c_promo['joint_loss_before']}->{c_promo['joint_loss_after']} "
                                f"({c_promo['pretrain_games']} Carlsen + {c_promo['games_trained']} played games)",
                                flush=True,
                            )
                        else:
                            print(
                                f"[colab] Kept previous uci_carlsen_mind weights ({c_promo.get('reason', 'not_promoted')})",
                                flush=True,
                            )
                    if isinstance(t_promo, dict):
                        theory_training_prog.append({
                            "game_num": total_games,
                            "match": f"Colab Pro+ {colab_report.get('gpu_name', 'GPU')} cycle {cycle_idx}",
                            "result": "promoted" if t_promo.get("promoted") else "kept_previous",
                            "trained": bool(t_promo.get("promoted")),
                            "kept": bool(t_promo.get("promoted")),
                            **t_promo,
                        })
                        if t_promo.get("promoted"):
                            print(
                                f"[colab] Promoted uci_natural_theory ({colab_report.get('gpu_name')}): "
                                f"loss {t_promo['loss_before']}->{t_promo['loss_after']} "
                                f"({t_promo['games_trained']} played games)",
                                flush=True,
                            )
                        else:
                            print(
                                f"[colab] Kept previous uci_natural_theory weights ({t_promo.get('reason', 'not_promoted')})",
                                flush=True,
                            )
                except Exception as exc:
                    colab_report = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                    print(f"[colab] GPU training warning (live weights kept): {colab_report['error']}", flush=True)

        final_state = build_and_save_state(len(round_schedule), True)

        finished_epoch_ms = int(final_state.get("updated_epoch_ms") or int(time.time() * 1000))
        active_player_names = [p["name"] for p in players_spec if str(p["name"]) not in dropped_players]
        history_entry = {
            "id": slug,
            "number": tournament_number,
            "finished": True,
            "champion": final_state.get("winner"),
            "runner_up": final_state.get("runner_up"),
            "players": active_player_names,
            "updated_epoch_ms": finished_epoch_ms,
        }
        history = [r for r in history if str(r.get("id") or "") != slug]
        history.append(history_entry)
        save_tournaments_history(history_path, history)

        final_tracked_snapshot = build_tracked_training_state(
            payload=final_state,
            cycle_idx=cycle_idx,
            movetime_ms=movetime_ms,
            ladder=ladder,
            history=history,
            state_games=state_games,
            carlsen_training_prog=carlsen_training_prog,
            theory_training_prog=theory_training_prog,
        )
        if colab_report is not None:
            final_tracked_snapshot["colab_training"] = colab_report
        if tracked_state_path is not None:
            save_tracked_training_state(tracked_state_path, final_tracked_snapshot)
        if tracked_history_path is not None:
            append_tracked_training_history(
                tracked_history_path,
                {
                    "timestamp": final_tracked_snapshot["updated_at"],
                    "id": slug,
                    "number": tournament_number,
                    "cycle": cycle_idx,
                    "title": title,
                    "carlsen_version_before": carlsen_ver,
                    "carlsen_version_after": carlsen_ver,
                    "movetime_ms": movetime_ms,
                    "champion": final_state.get("winner"),
                    "runner_up": final_state.get("runner_up"),
                    "standings": final_state["standings"],
                    "training_status": final_state.get("training_status"),
                    "ladder": ladder,
                    "tournament_wins": final_state.get("tournament_wins"),
                    "games": final_tracked_snapshot["games"],
                    "carlsen_training_progression": carlsen_training_prog,
                    "theory_training_progression": theory_training_prog,
                    "colab_training": colab_report,
                },
            )

        # Evaluate whether Carlsen Mind wisdom improved and bump VERSION (never crash live runner)
        bump_res: dict[str, Any] | None = None
        theory_promoted_cycle = any(
            e.get("trained") and e.get("kept", True) for e in theory_training_prog
        )
        theory_pushed_with_carlsen = False
        if carlsen_training_prog:
            trained_entries = [e for e in carlsen_training_prog if e.get("trained") and e.get("kept", True)]
            if trained_entries:
                cum_delta = round(sum(float(e.get("loss_delta", 0.0)) for e in trained_entries), 6)
                last_entry = trained_entries[-1]
                last_before = last_entry.get("loss_before")
                last_after = last_entry.get("loss_after")
                last_before_raw = last_entry.get("loss_before_raw")
                last_after_raw = last_entry.get("loss_after_raw")
                c_stat = stats.get(carlsen_player_name or "", {})
                c_pts = c_stat.get("points", 0.0)
                c_played = c_stat.get("played", 0)
                raw_improved = (
                    last_before_raw is not None
                    and last_after_raw is not None
                    and float(last_after_raw) < float(last_before_raw)
                )
                rounded_improved = (
                    last_before is not None
                    and last_after is not None
                    and float(last_after) < float(last_before)
                )
                improved = cum_delta < -1e-4 or raw_improved or rounded_improved
                if improved:
                    gpu_label = (
                        f"Colab {colab_report.get('gpu_name', 'GPU')} "
                        if isinstance(colab_report, dict) and colab_report.get("gpu_name")
                        else ""
                    )
                    reason = (
                        f"Cycle {cycle_idx} {gpu_label}calibration: {c_pts:.1f}/{c_played} pts, "
                        f"loss {last_before} -> {last_after} (delta {cum_delta:+.6f})"
                    )
                    extra_commit_files: list[Path] = []
                    if theory_promoted_cycle:
                        extra_commit_files.extend([
                            THEORY_DIR / "weights.json",
                            THEORY_DIR / "training_log.jsonl",
                        ])
                    try:
                        bump_res = version_bumper.bump_version(
                            bump="minor",
                            reason=reason,
                            push=auto_push_version,
                            engine_dir=CARLSEN_DIR,
                            extra_commit_files=extra_commit_files,
                        )
                        print(
                            f"[version] Bumped uci_carlsen_mind {bump_res['old_version']} -> {bump_res['new_version']}: {reason}",
                            flush=True,
                        )
                        git_info = bump_res.get("git") if isinstance(bump_res, dict) else None
                        if auto_push_version and isinstance(git_info, dict):
                            if theory_promoted_cycle and (git_info.get("pushed") or git_info.get("committed")):
                                theory_pushed_with_carlsen = True
                            if not git_info.get("pushed"):
                                warn_err = git_info.get("error") or git_info.get("reason") or "push skipped"
                                print(f"[version] bump/push warning: {warn_err}", flush=True)
                    except Exception as exc:
                        print(f"[version] bump/push warning: {type(exc).__name__}: {exc}", flush=True)

        if theory_promoted_cycle and auto_push_version and not theory_pushed_with_carlsen:
            try:
                theory_git = _commit_and_push_theory_weights(
                    repo_root=ROOT,
                    theory_dir=THEORY_DIR,
                    cycle_idx=cycle_idx,
                    colab_report=colab_report,
                )
                if theory_git.get("pushed"):
                    print(
                        f"[theory] Committed and pushed standalone uci_natural_theory weights: {theory_git.get('message')}",
                        flush=True,
                    )
                elif theory_git.get("reason") != "no_staged_diff":
                    warn_err = theory_git.get("error") or theory_git.get("reason") or "push skipped"
                    print(f"[theory] commit/push warning: {warn_err}", flush=True)
            except Exception as exc:
                print(f"[theory] commit/push warning: {type(exc).__name__}: {exc}", flush=True)

        summary = {
            "id": slug,
            "number": tournament_number,
            "cycle": cycle_idx,
            "slug": slug,
            "title": title,
            "live_url": live_url,
            "finished": True,
            "champion": final_state.get("winner"),
            "runner_up": final_state.get("runner_up"),
            "players": active_player_names,
            "benched": list(benched_players),
            "dropped_players": sorted(dropped_players),
            "games": len(state_games),
            "rounds": len(rounds),
            "carlsen_version_before": carlsen_ver,
            "carlsen_version_after": bump_res["new_version"] if bump_res else carlsen_ver,
            "version_bump": bump_res,
            "games_played": games_completed_count,
            "movetime_ms": movetime_ms,
            "standings": final_state["standings"],
            "training_status": final_state.get("training_status"),
            "carlsen_training_progression": carlsen_training_prog,
            "theory_training_progression": theory_training_prog,
            "state_path": str(state_path),
            "pgn_path": str(pgn_path),
            "created_at": created_at,
            "updated_at": _iso_now(),
            "updated_epoch_ms": finished_epoch_ms,
        }
        _atomic_write_text(summary_path, json.dumps(summary, indent=2) + "\n")
        if relay.enabled:
            relay.push_archive(final_state, summary)
        return summary
    except BaseException as exc:
        abort_event.set()
        stop_reason = _clean_no_dashes(f"Runner stopped: {type(exc).__name__}: {exc}").strip()
        try:
            with state_lock:
                for g in state_games.values():
                    if g.get("status") in ("live", "pending"):
                        g["status"] = "aborted"
                        g["thinking"] = None
                        if not g.get("termination"):
                            g["termination"] = stop_reason
                for r in rounds:
                    if r.get("status") == "live":
                        r["status"] = "aborted"
            build_and_save_state(current_round_num, True, abandoned=True, stop_reason=stop_reason)
            print(f"[runner] Saved and pushed stopped tournament state: {stop_reason}", flush=True)
        except Exception as save_exc:
            print(f"[runner] Failed to push stopped state ({save_exc})", flush=True)
        raise
    finally:
        for cli in clients.values():
            cli.close()
        if eval_cli is not None:
            eval_cli.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Optional tournament JSON config")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-tournaments", type=int, default=0, help="0 = run forever")
    parser.add_argument("--games-per-pair", type=int, default=2)
    parser.add_argument("--movetime-ms", type=int, default=250)
    parser.add_argument("--max-plies", type=int, default=220)
    parser.add_argument("--sf-depth", type=int, default=1)
    parser.add_argument(
        "--include-sf-d2",
        action="store_true",
        help="Deprecated no-op flag kept for launcher compatibility; single dynamic-depth Stockfish 19 is always used",
    )
    parser.add_argument(
        "--eval-depth",
        type=int,
        default=6,
        help="Stockfish 19 live evaluation bar depth (0 to disable)",
    )
    parser.add_argument(
        "--no-playbook",
        action="store_true",
        help="Omit Playbook-chess to focus live training on Carlsen Mind & Natural Theory vs Stockfish 19",
    )
    parser.add_argument(
        "--include-queen",
        action="store_true",
        help="Include live 4-bit Queen (pawn-8 4-bit) competitor in the round-robin (10 min per player when Queen plays)",
    )
    parser.add_argument(
        "--queen-name",
        type=str,
        default="",
        help="Explicit Queen display name (default: auto-resolved from --queen-endpoint-file quantization)",
    )
    parser.add_argument(
        "--queen-url",
        type=str,
        default="",
        help="Explicit Queen HTTP base URL (overrides --queen-endpoint-file)",
    )
    parser.add_argument(
        "--queen-endpoint-file",
        type=Path,
        default=DEFAULT_QUEEN_ENDPOINT_FILE,
        help="Path to Queen endpoint.json (resolved via worktree ROOT or main repo fallback)",
    )
    parser.add_argument(
        "--queen-token-file",
        type=Path,
        default=DEFAULT_QUEEN_TOKEN_FILE,
        help="Path to Queen auth token file (resolved via worktree ROOT or main repo fallback; never printed)",
    )
    parser.add_argument(
        "--queen-fast-stop-after",
        type=str,
        default=DEFAULT_QUEEN_FAST_STOP_AFTER,
        help="Queen fast-stop boundary sent to /move-stream (default: best_move)",
    )
    parser.add_argument(
        "--queen-disconnect-retries",
        type=int,
        default=DEFAULT_QUEEN_DISCONNECT_RETRIES,
        help="Bounded reconnect retries on transient Queen Colab disconnects (clock paused)",
    )
    parser.add_argument(
        "--queen-disconnect-retry-wait",
        type=float,
        default=DEFAULT_QUEEN_DISCONNECT_RETRY_WAIT,
        help="Seconds between Queen reconnect health-probe retries",
    )
    parser.add_argument(
        "--queen-on-disconnect",
        choices=["drop", "stop", "forfeit"],
        default=DEFAULT_QUEEN_ON_DISCONNECT,
        help=(
            "Action when Queen is out of quota, Colab Spot unavailable, or unreachable after retries: "
            "drop model and continue tournament (default), stop tournament cleanly (exit 4), or forfeit game"
        ),
    )
    parser.add_argument(
        "--base-time-ms",
        type=int,
        default=DEFAULT_BASE_TIME_MS,
        help="Base clock per player in ms for non-Queen games (default: 300000 = 5 min)",
    )
    parser.add_argument(
        "--queen-base-time-ms",
        type=int,
        default=DEFAULT_QUEEN_BASE_TIME_MS,
        help="Base clock per player in ms for games involving Queen (default: 900000 = 15 min)",
    )
    parser.add_argument(
        "--queen-inc-ms",
        type=int,
        default=DEFAULT_QUEEN_INC_MS,
        help="Per-move increment in ms for games involving Queen (default: 0 = strict 15+0)",
    )
    parser.add_argument(
        "--pid-file",
        type=Path,
        default=None,
        help="Single-instance PID file (default: <out-dir>/live-runner.pid)",
    )
    parser.add_argument("--pause-seconds", type=int, default=15)
    parser.add_argument("--relay-ingest", type=str, default="")
    parser.add_argument("--token-file", type=Path, default=None)
    parser.add_argument("--no-relay", action="store_true")
    parser.add_argument(
        "--respect-active-tournament",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Check /healthz and avoid overwriting another live tournament updated within grace window",
    )
    parser.add_argument("--active-grace-seconds", type=float, default=300.0)
    parser.add_argument("--take-live", action="store_true", help="Override --respect-active-tournament")
    parser.add_argument("--auto-push-version", action="store_true", help="Git commit+push version bumps")
    parser.add_argument(
        "--train-backend",
        choices=["colab", "none", "local"],
        default="colab",
        help="Where PyTorch weight training runs (default: colab Pro+ GPU; never laptop CPU)",
    )
    parser.add_argument(
        "--colab-train-every-cycles",
        type=int,
        default=1,
        help="Dispatch Colab Pro+ GPU training every N tournament cycles (default: 1)",
    )
    parser.add_argument("--colab-gpu-type", type=str, default="L4 GPU")
    parser.add_argument("--colab-epochs", type=int, default=450)
    parser.add_argument(
        "--colab-fetch-more-carlsen",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Import additional Carlsen games via fetch_carlsen_corpus.py --resume-lichess before Colab training",
    )
    parser.add_argument(
        "--parallel-games",
        type=int,
        default=0,
        help="Max concurrent boards per round (0 = auto all disjoint boards in round; 1 = sequential)",
    )
    args = parser.parse_args(argv)

    if args.include_sf_d2:
        print(
            "[runner] --include-sf-d2 is deprecated and ignored; running single dynamic-depth Stockfish 19",
            flush=True,
        )

    pid_file = args.pid_file if args.pid_file is not None else (args.out_dir / "live-runner.pid")
    if not _claim_pid_file(pid_file):
        return 0

    prev_sigterm = None
    if hasattr(signal, "SIGTERM"):
        def _handle_sigterm(signum: int, _frame: Any) -> None:
            raise SystemExit(f"SIGTERM ({signum}) received")

        try:
            prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
        except Exception:
            prev_sigterm = None

    try:
        token = None
        if args.token_file and args.token_file.exists():
            token = args.token_file.read_text(encoding="utf-8").strip()

        relay_url = "" if args.no_relay else args.relay_ingest
        relay = RelayStreamer(
            ingest_url=relay_url,
            token=token,
            respect_active=args.respect_active_tournament,
            take_live=args.take_live,
            grace_seconds=args.active_grace_seconds,
        )

        if args.train_backend == "local":
            carlsen_trainer = _load_isolated_module("carlsen_torch_trainer", CARLSEN_DIR / "torch_trainer.py")
            theory_trainer = _load_isolated_module("theory_torch_trainer", THEORY_DIR / "torch_trainer.py")
        else:
            carlsen_trainer = None
            theory_trainer = None
        version_bumper = _load_isolated_module("carlsen_bump_version", CARLSEN_DIR / "bump_version.py")

        cycle = 0
        last_summary: dict[str, Any] = {}
        skipped_queen_fingerprints: dict[str, tuple[str, str]] = {}
        while args.max_tournaments <= 0 or cycle < args.max_tournaments:
            cycle += 1
            last_summary = run_single_tournament(
                cycle_idx=cycle,
                out_dir=args.out_dir,
                games_per_pair=args.games_per_pair,
                movetime_ms=args.movetime_ms,
                max_plies=args.max_plies,
                sf_depth=args.sf_depth,
                include_sf_d2=args.include_sf_d2,
                relay=relay,
                carlsen_trainer=carlsen_trainer,
                theory_trainer=theory_trainer,
                version_bumper=version_bumper,
                auto_push_version=args.auto_push_version,
                config_path=args.config,
                eval_depth=args.eval_depth,
                no_playbook=args.no_playbook,
                include_queen=args.include_queen,
                queen_name=args.queen_name,
                queen_url=args.queen_url,
                queen_endpoint_file=args.queen_endpoint_file,
                queen_token_file=args.queen_token_file,
                queen_fast_stop_after=args.queen_fast_stop_after,
                queen_disconnect_retries=args.queen_disconnect_retries,
                queen_disconnect_retry_wait=args.queen_disconnect_retry_wait,
                queen_on_disconnect=args.queen_on_disconnect,
                base_time_ms=args.base_time_ms,
                queen_base_time_ms=args.queen_base_time_ms,
                queen_inc_ms=args.queen_inc_ms,
                train_backend=args.train_backend,
                colab_train_every_cycles=args.colab_train_every_cycles,
                colab_gpu_type=args.colab_gpu_type,
                colab_epochs=args.colab_epochs,
                colab_fetch_more_carlsen=args.colab_fetch_more_carlsen,
                parallel_games=args.parallel_games,
                skipped_queen_fingerprints=skipped_queen_fingerprints,
            )
            if last_summary.get("abandoned") and last_summary.get("exit_code") == QUEEN_DISCONNECT_EXIT_CODE:
                print(
                    f"[runner] Halting tournament loop (exit {QUEEN_DISCONNECT_EXIT_CODE}): "
                    f"{last_summary.get('stop_reason', 'Queen disconnected')}",
                    flush=True,
                )
                print(json.dumps(last_summary, indent=2))
                return QUEEN_DISCONNECT_EXIT_CODE
            if args.max_tournaments <= 0 or cycle < args.max_tournaments:
                time.sleep(max(1, args.pause_seconds))

        print(json.dumps(last_summary, indent=2))
        return 0
    finally:
        if prev_sigterm is not None and hasattr(signal, "SIGTERM"):
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except Exception:
                pass
        _release_pid_file(pid_file)


if __name__ == "__main__":
    raise SystemExit(main())
