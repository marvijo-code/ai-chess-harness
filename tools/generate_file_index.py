#!/usr/bin/env python3
"""Generate and verify FILE-INDEX.md for ai-chess-harness."""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
from pathlib import Path

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "out",
    "target",
    ".fastchess",
}

BINARY_EXTS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".ico",
    ".webp",
    ".mp4",
    ".mkv",
    ".wav",
    ".mp3",
    ".exe",
    ".dll",
    ".pdb",
    ".zip",
    ".tar",
    ".gz",
    ".zst",
    ".lock",
}


def sanitize_ascii(text: str) -> str:
    """Replace em/en dashes and collapse whitespace to keep output ASCII-clean."""
    text = text.replace("\u2014", " - ").replace("\u2013", "-")
    return " ".join(text.split())


def should_skip_path(rel_path: str) -> bool:
    """Return True if a relative path belongs to an ignored directory or binary."""
    parts = Path(rel_path).parts
    if any(part in SKIP_DIRS for part in parts):
        return True
    if rel_path.startswith("tools/.fastchess/"):
        return True
    ext = Path(rel_path).suffix.lower()
    return ext in BINARY_EXTS


def list_disk_files(root: Path) -> list[str]:
    """Walk root on disk and return sorted POSIX relative paths."""
    results: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        rel_dir = Path(dirpath).relative_to(root)
        for name in sorted(filenames):
            rel = (rel_dir / name).as_posix()
            if rel.startswith("./"):
                rel = rel[2:]
            if not should_skip_path(rel):
                results.append(rel)
    return sorted(results)


def read_git_tree(git_repo: Path, git_ref: str) -> dict[str, str]:
    """Read all non-skipped text files from git_ref using git ls-tree + cat-file --batch."""
    ls_proc = subprocess.run(
        ["git", "-C", str(git_repo), "ls-tree", "-r", "--name-only", git_ref],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    paths = [
        line.strip()
        for line in ls_proc.stdout.splitlines()
        if line.strip() and not should_skip_path(line.strip())
    ]
    paths.sort()
    if not paths:
        return {}

    batch_input = "".join(f"{git_ref}:{p}\n" for p in paths).encode("utf-8")
    cat_proc = subprocess.run(
        ["git", "-C", str(git_repo), "cat-file", "--batch"],
        input=batch_input,
        capture_output=True,
        check=True,
    )
    raw = cat_proc.stdout
    contents: dict[str, str] = {}
    pos = 0
    for rel in paths:
        nl = raw.find(b"\n", pos)
        if nl == -1:
            break
        header = raw[pos:nl].decode("utf-8", errors="replace")
        pos = nl + 1
        if header.endswith(" missing"):
            continue
        parts = header.rsplit(" ", 1)
        size = int(parts[1])
        blob = raw[pos : pos + size]
        pos += size + 1  # trailing LF after blob
        if b"\x00" in blob[:4096]:
            continue
        contents[rel] = blob.decode("utf-8", errors="replace")
    return contents


def read_disk_files(root: Path, paths: list[str]) -> dict[str, str]:
    """Read text contents for disk paths."""
    contents: dict[str, str] = {}
    for rel in paths:
        p = root / rel
        try:
            raw = p.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:4096]:
            continue
        contents[rel] = raw.decode("utf-8", errors="replace")
    return contents


def extract_python_summary(src: str, is_test: bool = False) -> str:
    """Extract docstring first line, top classes/functions, and CLI flags from Python source."""
    parts: list[str] = []
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return "Python script (syntax error during index parse)"

    doc = ast.get_docstring(tree)
    if doc:
        first_line = sanitize_ascii(doc.splitlines()[0].strip())
        if first_line:
            parts.append(first_line)

    classes: list[str] = []
    funcs: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            if not node.name.startswith("_"):
                classes.append(node.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                funcs.append(node.name)

    if classes:
        limit = 6 if is_test else 5
        suffix = f" (+{len(classes) - limit})" if len(classes) > limit else ""
        parts.append("classes: " + ", ".join(classes[:limit]) + suffix)
    if funcs:
        limit = 8 if is_test else 6
        suffix = f" (+{len(funcs) - limit})" if len(funcs) > limit else ""
        label = "tests" if is_test else "defs"
        parts.append(f"{label}: " + ", ".join(funcs[:limit]) + suffix)

    if not is_test:
        flags: list[str] = []
        seen_flags: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "add_argument":
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            if arg.value.startswith("--") and arg.value not in seen_flags:
                                seen_flags.add(arg.value)
                                flags.append(arg.value)
        if flags:
            limit = 8
            suffix = f" (+{len(flags) - limit})" if len(flags) > limit else ""
            parts.append("flags: " + ", ".join(flags[:limit]) + suffix)

    return "; ".join(parts) if parts else "Python module"


def extract_ps1_summary(src: str) -> str:
    """Extract comment header, functions, and param switches from PowerShell scripts."""
    parts: list[str] = []
    for line in src.splitlines()[:15]:
        s = line.strip()
        if s.startswith("#") and not s.startswith("#!"):
            text = sanitize_ascii(s.lstrip("#").strip())
            if text:
                parts.append(text)
                break

    funcs = re.findall(r"(?im)^\s*function\s+([A-Za-z0-9_-]+)", src)
    if funcs:
        parts.append("funcs: " + ", ".join(funcs[:6]))

    params = re.findall(r"(?m)\[\s*(?:string|int|switch|bool|double|object)?[^\]]*\]\s*\$([A-Za-z0-9_]+)", src)
    if not params:
        param_block = re.search(r"(?is)\bparam\s*\((.*?)\)", src)
        if param_block:
            params = re.findall(r"\$([A-Za-z0-9_]+)", param_block.group(1))
    seen: list[str] = []
    for p in params:
        flag = f"-{p}"
        if flag not in seen:
            seen.append(flag)
    if seen:
        limit = 8
        suffix = f" (+{len(seen) - limit})" if len(seen) > limit else ""
        parts.append("params: " + ", ".join(seen[:limit]) + suffix)

    return "; ".join(parts) if parts else "PowerShell script"


def extract_shell_summary(src: str) -> str:
    """Extract first descriptive comment and functions from shell scripts."""
    parts: list[str] = []
    for line in src.splitlines()[:15]:
        s = line.strip()
        if s.startswith("#") and not s.startswith("#!"):
            text = sanitize_ascii(s.lstrip("#").strip())
            if text:
                parts.append(text)
                break
    funcs = re.findall(r"(?m)^([A-Za-z0-9_]+)\s*\(\)\s*\{", src)
    if funcs:
        parts.append("funcs: " + ", ".join(funcs[:6]))
    return "; ".join(parts) if parts else "Shell script"


def extract_rust_summary(src: str) -> str:
    """Extract pub structs/enums/fns from Rust source."""
    structs = re.findall(r"(?m)^\s*pub\s+(?:struct|enum)\s+([A-Za-z0-9_]+)", src)
    fns = re.findall(r"(?m)^\s*(?:pub\s+)?fn\s+([A-Za-z0-9_]+)", src)
    parts: list[str] = []
    if structs:
        parts.append("types: " + ", ".join(structs[:6]))
    if fns:
        limit = 6
        suffix = f" (+{len(fns) - limit})" if len(fns) > limit else ""
        parts.append("fns: " + ", ".join(fns[:limit]) + suffix)
    return "; ".join(parts) if parts else "Rust module"


def extract_md_summary(src: str) -> str:
    """Extract first Markdown heading or non-empty line."""
    for line in src.splitlines()[:20]:
        s = line.strip()
        if s.startswith("#"):
            return sanitize_ascii(s.lstrip("#").strip())
    for line in src.splitlines()[:10]:
        s = sanitize_ascii(line.strip())
        if s:
            return s[:100]
    return "Markdown doc"


def summarize_file(rel: str, src: str) -> str:
    """Return a concise one-line summary for a file based on its extension and location."""
    ext = Path(rel).suffix.lower()
    is_test = rel.startswith("tests/")
    if ext == ".py":
        return extract_python_summary(src, is_test=is_test)
    if ext == ".ps1":
        return extract_ps1_summary(src)
    if ext == ".sh":
        return extract_shell_summary(src)
    if ext == ".rs":
        return extract_rust_summary(src)
    if ext == ".md":
        return extract_md_summary(src)
    if ext == ".cmd":
        return "Windows launcher script"
    if ext == ".vbs":
        return "Windows hidden launcher wrapper"
    if ext == ".json":
        return "JSON config/data"
    if ext == ".toml":
        return "TOML config"
    if ext in {".yml", ".yaml"}:
        return "YAML workflow/config"
    if ext == ".service":
        return "systemd unit definition"
    return f"{ext.lstrip('.') or 'text'} file"


def render_section(title: str, items: list[tuple[str, str]]) -> list[str]:
    """Render a Markdown section with bulleted file entries."""
    lines = [f"## {title} ({len(items)})", ""]
    for rel, summary in items:
        lines.append(f"- `{rel}` - {sanitize_ascii(summary)}")
    lines.append("")
    return lines


def generate_index(files: dict[str, str]) -> str:
    """Build the complete FILE-INDEX.md content from a map of rel_path -> text."""
    tools_items: list[tuple[str, str]] = []
    engines_items: list[tuple[str, str]] = []
    tests_items: list[tuple[str, str]] = []
    root_and_docs_items: list[tuple[str, str]] = []

    for rel in sorted(files):
        summary = summarize_file(rel, files[rel])
        if rel.startswith("tools/"):
            tools_items.append((rel, summary))
        elif rel.startswith("engines/"):
            engines_items.append((rel, summary))
        elif rel.startswith("tests/"):
            tests_items.append((rel, summary))
        else:
            root_and_docs_items.append((rel, summary))

    total = len(files)
    lines: list[str] = [
        "# File Index",
        "",
        "Generated by `python tools/generate_file_index.py`. Do not edit by hand.",
        f"Indexed files: {total} (tools: {len(tools_items)}, engines: {len(engines_items)}, tests: {len(tests_items)}, root/docs/other: {len(root_and_docs_items)}).",
        "",
    ]

    lines.extend(render_section("Tools (`tools/**`)", tools_items))
    lines.extend(render_section("Engines (`engines/**`)", engines_items))
    lines.extend(render_section("Tests (`tests/**`)", tests_items))
    lines.extend(render_section("Root Scripts, Configs, and Docs", root_and_docs_items))

    lines.extend(
        [
            "## Runtime Outputs (`out/`) and Ledger (`AGENTS-LEDGER.md`)",
            "",
            "- `out/` (gitignored) - runtime artifacts created during matches and training runs:",
            "  - `out/live/` - live PGN mirrors (`codex-vs-stockfish-live.pgn`, `master-wisdom-live.pgn`) and viewer state.",
            "  - `out/zero-depth-matches/` - Codex-chess-zero depth-gate PGNs and round logs.",
            "  - `out/runs/` / match logs - per-run FastChess PGNs, engine stderr logs, and summary JSONs.",
            "- `AGENTS-LEDGER.md` (when present) - shared multi-agent coordination ledger tracking active worktrees, ports, and run ownership.",
            "",
        ]
    )

    output = "\n".join(lines).rstrip() + "\n"
    return output.replace("\u2014", " - ").replace("\u2013", "-")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify FILE-INDEX.md for ai-chess-harness."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root on disk (default: parent of tools/).",
    )
    parser.add_argument(
        "--git-repo",
        type=Path,
        default=None,
        help="Read tracked files from a git repository without modifying its working tree.",
    )
    parser.add_argument(
        "--git-ref",
        default="origin/main",
        help="Git ref to index when --git-repo is set (default: origin/main).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path for FILE-INDEX.md (default: <root>/FILE-INDEX.md).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit 0 if --out matches generated output, non-zero if missing or stale.",
    )
    args = parser.parse_args(argv)

    out_path = args.out if args.out is not None else (args.root / "FILE-INDEX.md")

    if args.git_repo is not None:
        files = read_git_tree(args.git_repo, args.git_ref)
    else:
        paths = list_disk_files(args.root)
        files = read_disk_files(args.root, paths)

    generated = generate_index(files)

    if args.check:
        if not out_path.exists():
            print(f"MISSING: {out_path}", file=sys.stderr)
            return 1
        existing = out_path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
        if existing != generated:
            print(f"STALE: {out_path} does not match generated output.", file=sys.stderr)
            return 1
        print(f"OK: {out_path} is up to date ({len(files)} files indexed).")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(generated, encoding="utf-8", newline="\n")
    print(f"Wrote {out_path} ({len(files)} files indexed, {len(generated.encode('utf-8'))} bytes).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
