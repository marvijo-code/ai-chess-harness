"""Version-bump and optional scoped git-push helper for uci_carlsen_mind.

Increments engines/uci-carlsen-mind/VERSION (minor or patch), updates
weights.json (version + wisdom_changelog) and CARLSEN_PRINCIPLES.md header,
and optionally stages ONLY the tracked Carlsen Mind wisdom/weight files
and commits/pushes with zero AI attribution and zero em/en dashes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

ENGINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = ENGINE_DIR.parents[1]
VERSION_PATH = ENGINE_DIR / "VERSION"
WEIGHTS_PATH = ENGINE_DIR / "weights.json"
PRINCIPLES_PATH = ENGINE_DIR / "CARLSEN_PRINCIPLES.md"
STATS_PATH = ENGINE_DIR / "principles_stats.json"
TRAINING_LOG_PATH = ENGINE_DIR / "training_log.jsonl"

SCOPED_COMMIT_FILES = (
    "VERSION",
    "weights.json",
    "CARLSEN_PRINCIPLES.md",
    "principles_stats.json",
    "training_log.jsonl",
)


def _clean_ascii_no_dashes(text: str) -> str:
    cleaned = (
        (text or "")
        .replace("\u2014", " - ")
        .replace("\u2013", "-")
        .replace("\r", " ")
        .replace("\n", " ")
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned.encode("ascii", errors="replace").decode("ascii")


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


def read_version(version_path: Path = VERSION_PATH) -> str:
    if not version_path.exists():
        return "v0.1"
    raw = version_path.read_text(encoding="utf-8").strip()
    return raw if raw else "v0.1"


def compute_next_version(current: str, bump: str) -> str:
    m = re.match(r"^v?(\d+)\.(\d+)(?:\.(\d+))?$", current.strip())
    if not m:
        major, minor, patch = 0, 1, None
    else:
        major = int(m.group(1))
        minor = int(m.group(2))
        patch = int(m.group(3)) if m.group(3) is not None else None

    if bump == "minor":
        return f"v{major}.{minor + 1}"
    if bump == "patch":
        next_patch = 1 if patch is None else (patch + 1)
        return f"v{major}.{minor}.{next_patch}"
    raise ValueError(f"Unsupported bump kind: {bump!r}")


def _update_principles_header(principles_path: Path, new_version: str, reason: str, timestamp: str) -> None:
    if not principles_path.exists():
        return
    text = principles_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    ver_line = f"> Engine Version: `{new_version}` | Updated: `{timestamp}` | Last Bump: {reason}"
    replaced = False
    for i, ln in enumerate(lines[:10]):
        if ln.startswith("> Engine Version:"):
            lines[i] = ver_line
            replaced = True
            break
    if not replaced:
        if lines and lines[0].startswith("# "):
            lines.insert(1, "")
            lines.insert(2, ver_line)
        else:
            lines.insert(0, ver_line)
            lines.insert(1, "")
    _atomic_write_text(principles_path, "\n".join(lines).rstrip("\n") + "\n")


def bump_version(
    bump: str = "minor",
    reason: str = "wisdom update",
    push: bool = False,
    engine_dir: Path = ENGINE_DIR,
) -> dict[str, Any]:
    ver_path = engine_dir / "VERSION"
    weights_path = engine_dir / "weights.json"
    principles_path = engine_dir / "CARLSEN_PRINCIPLES.md"

    old_ver = read_version(ver_path)
    new_ver = compute_next_version(old_ver, bump)
    clean_reason = _clean_ascii_no_dashes(reason) or "wisdom update"
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    _atomic_write_text(ver_path, new_ver + "\n")

    weights_meta: dict[str, Any] = {}
    if weights_path.exists():
        try:
            payload = json.loads(weights_path.read_text(encoding="utf-8"))
        except ValueError:
            payload = {}
        if isinstance(payload, dict):
            payload["version"] = new_ver
            payload["version_bumped_at"] = timestamp
            changelog = payload.get("wisdom_changelog")
            if not isinstance(changelog, list):
                changelog = []
            entry = {
                "version": new_ver,
                "previous_version": old_ver,
                "bump": bump,
                "timestamp": timestamp,
                "reason": clean_reason,
                "games_trained": int(payload.get("games_trained", 0)),
                "loss_after": payload.get("loss_after"),
            }
            changelog.append(entry)
            payload["wisdom_changelog"] = changelog[-50:]
            _atomic_write_text(weights_path, json.dumps(payload, indent=2) + "\n")
            weights_meta = entry

    _update_principles_header(principles_path, new_ver, clean_reason, timestamp)

    git_result: dict[str, Any] = {"pushed": False}
    if push:
        repo_root = engine_dir.parents[1]
        staged: list[str] = []
        for fname in SCOPED_COMMIT_FILES:
            fpath = engine_dir / fname
            if fpath.exists():
                rel = fpath.relative_to(repo_root).as_posix()
                staged.append(rel)
        if staged:
            subprocess.run(["git", "add", "--", *staged], cwd=str(repo_root), check=True)
            diff_check = subprocess.run(
                ["git", "diff", "--cached", "--quiet"],
                cwd=str(repo_root),
            )
            if diff_check.returncode != 0:
                msg = _clean_ascii_no_dashes(f"chore(carlsen-mind): bump uci_carlsen_mind to {new_ver} - {clean_reason}")
                subprocess.run(["git", "commit", "-m", msg], cwd=str(repo_root), check=True)
                subprocess.run(["git", "push"], cwd=str(repo_root), check=True)
                git_result = {"pushed": True, "files": staged, "message": msg}
            else:
                git_result = {"pushed": False, "reason": "no_staged_diff"}

    return {
        "old_version": old_ver,
        "new_version": new_ver,
        "bump": bump,
        "reason": clean_reason,
        "timestamp": timestamp,
        "changelog_entry": weights_meta,
        "git": git_result,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bump uci_carlsen_mind VERSION and update wisdom metadata.")
    parser.add_argument("--bump", choices=("minor", "patch"), default="minor")
    parser.add_argument("--reason", type=str, required=True)
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--engine-dir", type=Path, default=ENGINE_DIR)
    args = parser.parse_args(argv)

    res = bump_version(bump=args.bump, reason=args.reason, push=args.push, engine_dir=args.engine_dir)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
