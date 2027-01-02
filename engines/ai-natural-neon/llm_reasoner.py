"""Pure reasoning LLM chess player for ai_natural_neon (Reasoning LLM).

Zero tree search, zero Leela, zero Stockfish. Uses only python-chess objective
board facts, a labeled ASCII board, and a hot-reloaded COACHING_PLAYBOOK.md.
Strictly enforces the no-fallback-move boundary: illegal or missing replies
retry up to max_retries times and otherwise raise ReasoningLLMError.
"""

from __future__ import annotations

import argparse
import dataclasses
from datetime import datetime, timezone
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request
import uuid

import chess

ENGINE_DIR = Path(__file__).resolve().parent
ROOT_DIR = ENGINE_DIR.parents[1]
DEFAULT_PLAYBOOK_PATH = ENGINE_DIR / "COACHING_PLAYBOOK.md"
DEFAULT_MEMORY_PATH = ENGINE_DIR / "MEMORY.md"
DEFAULT_MEMORY_MAX_CHARS = 3000
DEFAULT_DATASET_PATH = (
    ROOT_DIR / "out" / "ai-natural-neon-orch" / "human-coaching" / "games.jsonl"
)

DEFAULT_BACKEND = "opencode"
DEFAULT_MODELS = {
    "opencode": "opencode/hy4-flash-free",
    "codex": "gpt-6.2-sol",
    "claude": "sonnet",
    "http": "llama3.1",
}
OPENCODE_AUTH_PATH = Path.home() / ".local" / "share" / "opencode" / "auth.json"
OPENCODE_CONFIG_PATH = Path.home() / ".config" / "opencode" / "opencode.json"
OPENCODE_ZEN_BASE_URL = "https://opencode.ai/zen/v1"
OPENCODE_GO_DEFAULT_BASE_URL = "https://opencode.ai/zen/go/v1"

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,
}

CODEX_DISABLED_FEATURES = (
    "shell_tool",
    "unified_exec",
    "unified_exec_tty",
    "apps",
    "browser_use",
    "browser_use_external",
    "computer_use",
    "in_app_browser",
    "multi_agent",
    "image_generation",
    "view_image",
    "memories",
    "plugins",
    "remote_plugin",
    "code_mode_host",
    "sleep_tool",
    "skill_search",
    "tool_suggest",
    "goals",
    "workspace_dependencies",
    "hooks",
)

STRIPPED_ENV = {
    "codex": ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL"),
    "claude": (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "CLAUDECODE",
        "CLAUDE_CODE_ENTRYPOINT",
    ),
}

BEST_MOVE_LINE_RE = re.compile(
    r"^\s*(?:[-*#>\s]*)?BEST_MOVE\s*[:=]\s*(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
BEST_MOVE_INLINE_RE = re.compile(
    r"BEST_MOVE\s*[:=]\s*([^\s,;]+(?:\s*\([^)]+\))?)",
    re.IGNORECASE,
)


class ReasoningLLMError(RuntimeError):
    """Raised when the reasoning LLM fails or returns no legal move after retries."""


@dataclasses.dataclass
class MoveDecision:
    """Structured result returned by ReasoningLLMPlayer.choose_move."""

    move: chess.Move
    uci: str
    san: str
    reasoning: str
    comment: str
    playbook_hash: str
    attempts: int
    elapsed_ms: int
    backend: str
    model: str
    prompt: str
    ascii_board: str
    facts: str


def sanitize_no_dashes(text: str) -> str:
    """Replace Unicode em/en dashes with plain ASCII hyphens."""
    return (text or "").replace("\u2014", " - ").replace("\u2013", "-")


def iso_now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def render_ascii_board(board: chess.Board) -> str:
    """Render a 1-char-per-square labeled ASCII diagram with position metadata."""
    lines: list[str] = []
    for rank in range(7, -1, -1):
        cells: list[str] = []
        for file_idx in range(8):
            piece = board.piece_at(chess.square(file_idx, rank))
            cells.append(piece.symbol() if piece else ".")
        lines.append(f"{rank + 1} | {' '.join(cells)}")
    lines.append("  +----------------")
    lines.append("    a b c d e f g h")

    side_name = "White" if board.turn == chess.WHITE else "Black"
    castling = board.castling_xfen()
    ep_sq = chess.square_name(board.ep_square) if board.ep_square is not None else "none"
    in_check = "yes" if board.is_check() else "no"
    lines.append(
        f"Side to move: {side_name} | Move number: {board.fullmove_number} | "
        f"Castling: {castling} | En passant: {ep_sq} | In check: {in_check}"
    )
    return "\n".join(lines)


def _lowest_attacker(
    board: chess.Board, attacker_color: chess.Color, square: chess.Square
) -> tuple[int, str]:
    best_val = 999
    best_sym = "-"
    for sq in board.attackers(attacker_color, square):
        piece = board.piece_at(sq)
        if piece is None:
            continue
        val = PIECE_VALUES[piece.piece_type]
        if val < best_val:
            best_val = val
            best_sym = piece.symbol()
    return best_val, best_sym


def build_board_facts(board: chess.Board) -> str:
    """Compute objective python-chess board facts (zero engine scores)."""
    own_color = board.turn
    opp_color = not own_color
    sorted_legal = sorted(board.legal_moves, key=lambda m: m.uci())

    # 1. Own pieces currently under attack
    own_attacked_rows: list[tuple[int, str, str]] = []
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece is None or piece.color != own_color:
            continue
        attackers = board.attackers(opp_color, sq)
        if not attackers:
            continue
        defenders = board.attackers(own_color, sq)
        low_val, low_sym = _lowest_attacker(board, opp_color, sq)
        own_val = PIECE_VALUES[piece.piece_type]
        tags: list[str] = []
        if piece.piece_type == chess.KING:
            tags.append("IN_CHECK")
        elif len(defenders) == 0 or low_val < own_val:
            tags.append("EN_PRISE")
        tag_str = f" [{' '.join(tags)}]" if tags else ""
        line = (
            f"- {piece.symbol()} on {chess.square_name(sq)}: "
            f"{len(attackers)} attackers (lowest: {low_sym}), "
            f"{len(defenders)} defenders{tag_str}"
        )
        own_attacked_rows.append((-own_val, chess.square_name(sq), line))
    own_attacked_rows.sort()

    # 2. Opponent pieces currently undefended or attacked more than defended
    opp_vuln_rows: list[tuple[int, str, str]] = []
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece is None or piece.color != opp_color or piece.piece_type == chess.KING:
            continue
        our_att = board.attackers(own_color, sq)
        opp_def = board.attackers(opp_color, sq)
        is_undefended = len(opp_def) == 0
        outnumbered = len(our_att) > len(opp_def)
        if not (is_undefended or outnumbered):
            continue
        tags = []
        if is_undefended:
            tags.append("UNDEFENDED")
        if outnumbered:
            tags.append("ATTACKED_GT_DEFENDED")
        opp_val = PIECE_VALUES[piece.piece_type]
        line = (
            f"- {piece.symbol()} on {chess.square_name(sq)}: "
            f"{len(our_att)} our attackers, {len(opp_def)} opp defenders [{' '.join(tags)}]"
        )
        opp_vuln_rows.append((-opp_val, chess.square_name(sq), line))
    opp_vuln_rows.sort()

    # 3. Legal checking moves
    checking_moves = [
        f"{board.san(m)} ({m.uci()})" for m in sorted_legal if board.gives_check(m)
    ]

    # 4. Legal captures with post-move destination attackers/defenders
    capture_lines: list[str] = []
    for m in sorted_legal:
        if not board.is_capture(m):
            continue
        san = board.san(m)
        if board.is_en_passant(m):
            target_sym = "p" if own_color == chess.WHITE else "P"
        else:
            target = board.piece_at(m.to_square)
            target_sym = target.symbol() if target else "?"
        board.push(m)
        post_opp_att = board.attackers(board.turn, m.to_square)
        post_own_def = board.attackers(not board.turn, m.to_square)
        if post_opp_att:
            _, post_low_sym = _lowest_attacker(board, board.turn, m.to_square)
            att_detail = f"{len(post_opp_att)} opp attackers (lowest: {post_low_sym})"
        else:
            att_detail = "0 opp attackers"
        board.pop()
        capture_lines.append(
            f"- {san} ({m.uci()}): captures {target_sym}, "
            f"dest after move: {att_detail}, {len(post_own_def)} own defenders"
        )

    # 5. Full legal moves list
    legal_items = [f"{board.san(m)} ({m.uci()})" for m in sorted_legal]

    sections = [
        "Own pieces under attack:",
        "\n".join(row[2] for row in own_attacked_rows) if own_attacked_rows else "- none",
        "",
        "Opponent pieces undefended or attacked more than defended:",
        "\n".join(row[2] for row in opp_vuln_rows) if opp_vuln_rows else "- none",
        "",
        "Legal checking moves:",
        ", ".join(checking_moves) if checking_moves else "- none",
        "",
        "Legal captures (post-move destination counts):",
        "\n".join(capture_lines) if capture_lines else "- none",
        "",
        "Legal moves (SAN (uci)):",
        ", ".join(legal_items) if legal_items else "- none",
    ]
    return "\n".join(sections)


def extract_best_move_raw(text: str) -> str:
    """Extract the raw token/value after the final BEST_MOVE: marker, or ''."""
    matches = BEST_MOVE_LINE_RE.findall(text or "")
    if matches:
        return matches[-1].strip()
    inline = BEST_MOVE_INLINE_RE.findall(text or "")
    if inline:
        return inline[-1].strip()
    return ""


def _candidate_move_tokens(raw: str) -> list[str]:
    if not raw:
        return []
    cleaned = raw.strip().strip("`*_\"'<>")
    tokens: list[str] = []
    # Check parenthesized token, e.g. "Nf3 (g1f3)" or "g1f3 (Nf3)"
    for paren in re.findall(r"\(([^)]+)\)", cleaned):
        tok = paren.strip().strip("`*_\"'.,;:")
        if tok:
            tokens.append(tok)
    first_word = cleaned.split()[0].strip("`*_\"'.,;:") if cleaned.split() else ""
    if first_word:
        tokens.insert(0, first_word)
    if cleaned not in tokens:
        tokens.append(cleaned.strip("`*_\"'.,;:"))
    return tokens


def parse_llm_move(text: str, board: chess.Board) -> chess.Move | None:
    """Parse BEST_MOVE from LLM output as a strictly legal move, or return None."""
    raw = extract_best_move_raw(text)
    if not raw:
        return None
    for tok in _candidate_move_tokens(raw):
        # 1. Exact legal UCI
        uci_cand = tok.lower()
        try:
            mv = chess.Move.from_uci(uci_cand)
            if mv in board.legal_moves:
                return mv
        except ValueError:
            pass
        # 2. Unambiguous legal SAN
        san_cand = tok.rstrip("!?")
        try:
            mv = board.parse_san(san_cand)
            if mv in board.legal_moves:
                return mv
        except (chess.InvalidMoveError, chess.IllegalMoveError, chess.AmbiguousMoveError, ValueError):
            pass
    return None


def extract_short_comment(reasoning: str, move_san: str) -> str:
    """Pull a concise 1-2 sentence summary from structured reasoning for PGN comments."""
    plan = ""
    threat = ""
    for line in (reasoning or "").splitlines():
        s = line.strip()
        low = s.lower()
        if low.startswith("plan:"):
            plan = s.split(":", 1)[1].strip()
        elif low.startswith("opponent threat:"):
            threat = s.split(":", 1)[1].strip()
    parts = [p for p in (plan, threat) if p and p.lower() != "none"]
    if parts:
        summary = " | ".join(parts)
    else:
        summary = f"Played {move_san}"
    summary = sanitize_no_dashes(" ".join(summary.split()))
    return summary[:220]


def resolve_cli_binary(backend: str) -> str:
    """Resolve opencode, codex, or claude binary cleanly on Windows and Linux."""
    env_override = os.environ.get(f"NEON_LLM_{backend.upper()}_BIN", "").strip()
    if env_override:
        return env_override

    if os.name == "nt":
        appdata = Path(os.environ.get("APPDATA", ""))
        npm_nm = appdata / "npm" / "node_modules"
        candidates: dict[str, Path] = {
            "opencode": npm_nm / "@opencode" / "cli" / "bin" / "opencode.exe",
            "codex": (
                npm_nm
                / "@openai"
                / "codex"
                / "node_modules"
                / "@openai"
                / "codex-win32-x64"
                / "vendor"
                / "x86_64-pc-windows-msvc"
                / "bin"
                / "codex.exe"
            ),
            "claude": npm_nm / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe",
        }
        cand = candidates.get(backend)
        if cand and cand.is_file():
            return str(cand)
        found = shutil.which(backend)
        if found:
            return found
    else:
        found = shutil.which(backend)
        if found:
            return found
        for folder in (
            Path.home() / ".local" / "bin",
            Path("/usr/local/bin"),
            Path("/usr/bin"),
            Path.home() / ".npm-global" / "bin",
        ):
            cand = folder / backend
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)

    raise ReasoningLLMError(f"{backend} CLI binary not found on this machine")


def _clean_env_for(backend: str) -> dict[str, str]:
    drop = set(STRIPPED_ENV.get(backend, ()))
    return {k: v for k, v in os.environ.items() if k not in drop}


def _kill_proc_tree(proc: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
            capture_output=True,
            check=False,
        )
    else:
        proc.kill()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def _validate_opencode_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or host != "opencode.ai":
        raise ReasoningLLMError(f"Refusing non-opencode.ai HTTPS endpoint: {url!r}")
    return url


def _load_opencode_http_config() -> dict[str, str]:
    auth_opencode_key = ""
    auth_go_key = ""
    if OPENCODE_AUTH_PATH.is_file():
        try:
            auth = json.loads(OPENCODE_AUTH_PATH.read_text(encoding="utf-8"))
            if isinstance(auth, dict):
                oc = auth.get("opencode")
                if isinstance(oc, dict):
                    auth_opencode_key = str(oc.get("key") or "").strip()
                oc_go = auth.get("opencode-go")
                if isinstance(oc_go, dict):
                    auth_go_key = str(oc_go.get("key") or "").strip()
        except (OSError, ValueError):
            pass

    cfg_go_key = ""
    go_base = OPENCODE_GO_DEFAULT_BASE_URL
    if OPENCODE_CONFIG_PATH.is_file():
        try:
            cfg = json.loads(OPENCODE_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(cfg, dict):
                opts = (((cfg.get("provider") or {}).get("opencode-go") or {}).get("options") or {})
                if isinstance(opts, dict):
                    raw_base = str(opts.get("baseURL") or "").strip().rstrip("/")
                    if raw_base:
                        go_base = raw_base
                    raw_key = str(opts.get("apiKey") or "").strip()
                    if raw_key and not raw_key.startswith("{"):
                        cfg_go_key = raw_key
        except (OSError, ValueError):
            pass

    _validate_opencode_url(go_base)
    zen_key = auth_opencode_key or auth_go_key or cfg_go_key
    go_key = auth_go_key or cfg_go_key or auth_opencode_key
    return {"zen_key": zen_key, "go_key": go_key, "go_base": go_base}


def _has_opencode_auth_key() -> bool:
    try:
        cfg = _load_opencode_http_config()
    except ReasoningLLMError:
        return False
    return bool(cfg["zen_key"] or cfg["go_key"])


def _post_opencode_chat(
    endpoint: str,
    api_key: str,
    model_id: str,
    prompt: str,
    timeout_seconds: float,
    session_id: str,
    effort: str = "low",
) -> tuple[int, str, str]:
    """POST to an opencode.ai chat completions endpoint. Returns (status, err_body, text)."""
    _validate_opencode_url(endpoint)
    body_dict: dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }
    eff = (effort or "").strip().lower()
    if eff == "none":
        body_dict["reasoning_effort"] = "none"
        body_dict["max_tokens"] = 700
    elif eff in ("low", "medium", "high"):
        body_dict["reasoning_effort"] = eff

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "opencode/1.0",
        "x-opencode-session": session_id,
    }

    def _send(req_body: dict[str, Any]) -> tuple[int, str, str]:
        payload = json.dumps(req_body).encode("utf-8")
        req = urllib.request.Request(endpoint, data=payload, method="POST", headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                status = getattr(resp, "status", 200)
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            return exc.code, body, ""
        except (OSError, ValueError) as exc:
            raise ReasoningLLMError(f"opencode HTTPS request failed: {exc}") from exc

        try:
            data = json.loads(raw)
        except ValueError as exc:
            raise ReasoningLLMError(f"opencode HTTPS returned invalid JSON: {raw[:200]}") from exc
        choices = data.get("choices") if isinstance(data, dict) else None
        if not choices or not isinstance(choices, list):
            raise ReasoningLLMError("opencode HTTPS returned no choices")
        msg = choices[0].get("message") if isinstance(choices[0], dict) else None
        if not isinstance(msg, dict):
            raise ReasoningLLMError("opencode HTTPS returned malformed message")
        content = (msg.get("content") or "").strip()
        if not content:
            content = (msg.get("reasoning_content") or "").strip()
        if not content:
            raise ReasoningLLMError("opencode HTTPS returned empty content")
        return status, "", content

    status, err_body, content = _send(body_dict)
    if eff == "none" and status == 400 and "reasoning_effort" in (err_body or "").lower():
        fallback_body = dict(body_dict)
        fallback_body.pop("reasoning_effort", None)
        fallback_body["thinking"] = {"type": "disabled"}
        return _send(fallback_body)
    return status, err_body, content


def call_opencode_http(
    prompt: str,
    model: str,
    timeout_seconds: float,
    session_id: str | None = None,
    effort: str = "low",
) -> str:
    """Call OpenCode Zen free-first over direct HTTPS, falling back once to OpenCode Go subscription."""
    cfg = _load_opencode_http_config()
    sid = (session_id or "").strip() or f"ses_{uuid.uuid4().hex}"
    raw_model = (model or "").strip()

    if raw_model.startswith("opencode-go/"):
        model_id = raw_model.split("/", 1)[1].strip()
        go_key = cfg["go_key"]
        if not go_key:
            raise ReasoningLLMError("opencode-go API key not found in local OpenCode config")
        endpoint = f"{cfg['go_base']}/chat/completions"
        code, body, text = _post_opencode_chat(
            endpoint, go_key, model_id, prompt, timeout_seconds, sid, effort=effort
        )
        if 200 <= code < 300 and text:
            return text
        raise ReasoningLLMError(f"opencode-go HTTP {code}: {body.strip()[:300]}")

    if raw_model.startswith("opencode/"):
        model_id = raw_model.split("/", 1)[1].strip()
        zen_key = cfg["zen_key"]
        if not zen_key:
            raise ReasoningLLMError("opencode API key not found in local OpenCode config")
        zen_endpoint = f"{OPENCODE_ZEN_BASE_URL}/chat/completions"
        code, body, text = _post_opencode_chat(
            zen_endpoint, zen_key, model_id, prompt, timeout_seconds, sid, effort=effort
        )
        if 200 <= code < 300 and text:
            return text
        body_low = body.lower()
        is_free_limit = code == 429 and (
            "freeusagelimiterror" in body_low or "free usage limit" in body_low
        )
        if is_free_limit and cfg["go_key"] and model_id.endswith("-free"):
            go_model_id = model_id[: -len("-free")]
            go_endpoint = f"{cfg['go_base']}/chat/completions"
            fb_code, fb_body, fb_text = _post_opencode_chat(
                go_endpoint, cfg["go_key"], go_model_id, prompt, timeout_seconds, sid, effort=effort
            )
            if 200 <= fb_code < 300 and fb_text:
                return fb_text
            raise ReasoningLLMError(f"opencode-go HTTP {fb_code}: {fb_body.strip()[:300]}")
        raise ReasoningLLMError(f"opencode HTTP {code}: {body.strip()[:300]}")

    raise ReasoningLLMError(
        f"opencode direct HTTPS supports only opencode/ or opencode-go/ models, got {raw_model!r}"
    )


def call_opencode_cli(prompt: str, model: str, timeout_seconds: float) -> str:
    """Invoke `opencode run -m <model>` in an isolated temp directory."""
    binary = resolve_cli_binary("opencode")
    with tempfile.TemporaryDirectory(prefix="neon-opencode-") as tmp:
        prompt_file = Path(tmp) / "prompt.txt"
        prompt_file.write_text(prompt, encoding="utf-8")
        argv = [
            binary,
            "run",
            "--archived",
            "-m",
            model,
            "--format",
            "default",
            "-f",
            str(prompt_file),
            "Read the attached chess prompt file and reply directly in the exact requested format.",
        ]
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=tmp,
            env=_clean_env_for("opencode"),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            stdout, stderr = proc.communicate(input="", timeout=timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            _kill_proc_tree(proc)
            raise ReasoningLLMError(
                f"opencode CLI timed out after {timeout_seconds:.1f}s"
            ) from exc
        if proc.returncode != 0 or not (stdout or "").strip():
            raise ReasoningLLMError(
                f"opencode CLI failed (rc={proc.returncode}): {(stderr or stdout or '').strip()[:300]}"
            )
        return stdout.strip()


def call_codex_cli(
    prompt: str, model: str, timeout_seconds: float, effort: str = "low"
) -> str:
    """Invoke `codex exec -m <model>` on the ChatGPT Codex subscription (never OpenRouter)."""
    binary = resolve_cli_binary("codex")
    with tempfile.TemporaryDirectory(prefix="neon-codex-") as tmp:
        last_message = Path(tmp) / "last_message.txt"
        argv = [
            binary,
            "exec",
            "--skip-git-repo-check",
            "--ignore-user-config",
            "--ephemeral",
            "--sandbox",
            "read-only",
            "-m",
            model,
            "-c",
            f"model_reasoning_effort={effort}",
            "-c",
            "project_doc_max_bytes=0",
            "-c",
            "web_search=disabled",
            "--color",
            "never",
            "-o",
            str(last_message),
        ]
        for feature in CODEX_DISABLED_FEATURES:
            argv += ["--disable", feature]
        argv.append("-")

        proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=tmp,
            env=_clean_env_for("codex"),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            stdout, stderr = proc.communicate(input=prompt, timeout=timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            _kill_proc_tree(proc)
            raise ReasoningLLMError(
                f"codex CLI timed out after {timeout_seconds:.1f}s"
            ) from exc
        if last_message.is_file():
            text = last_message.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                return text
        if proc.returncode != 0:
            raise ReasoningLLMError(
                f"codex CLI failed (rc={proc.returncode}): {(stderr or stdout or '').strip()[:300]}"
            )
        if (stdout or "").strip():
            return stdout.strip()
        raise ReasoningLLMError("codex CLI returned an empty response")


def call_claude_cli(
    prompt: str, model: str, timeout_seconds: float, effort: str = "low"
) -> str:
    """Invoke `claude -p --model <model>` on the Claude subscription (never OpenRouter)."""
    binary = resolve_cli_binary("claude")
    with tempfile.TemporaryDirectory(prefix="neon-claude-") as tmp:
        settings = Path(tmp) / "claude-settings.json"
        settings.write_text(json.dumps({"disableAllHooks": True}), encoding="utf-8")
        argv = [
            binary,
            "-p",
            "--model",
            model,
            "--effort",
            effort,
            "--tools",
            "",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--setting-sources",
            "",
            "--settings",
            str(settings),
            "--output-format",
            "text",
        ]
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=tmp,
            env=_clean_env_for("claude"),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            stdout, stderr = proc.communicate(input=prompt, timeout=timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            _kill_proc_tree(proc)
            raise ReasoningLLMError(
                f"claude CLI timed out after {timeout_seconds:.1f}s"
            ) from exc
        if proc.returncode != 0 or not (stdout or "").strip():
            raise ReasoningLLMError(
                f"claude CLI failed (rc={proc.returncode}): {(stderr or stdout or '').strip()[:300]}"
            )
        return stdout.strip()


def call_openai_http(
    prompt: str,
    model: str,
    http_url: str,
    timeout_seconds: float,
    api_key: str | None = None,
) -> str:
    """Call an OpenAI-compatible HTTP chat completions endpoint (e.g. Ollama/vLLM)."""
    base = (http_url or "").rstrip("/")
    if not base:
        raise ReasoningLLMError("http backend requires http_url")
    endpoint = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(endpoint, data=payload, method="POST", headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (OSError, urllib.error.HTTPError, ValueError) as exc:
        raise ReasoningLLMError(f"http backend failed: {exc}") from exc
    choices = data.get("choices") or []
    if not choices:
        raise ReasoningLLMError("http backend returned no choices")
    msg = choices[0].get("message") or {}
    content = (msg.get("content") or "").strip()
    if not content:
        raise ReasoningLLMError("http backend returned empty content")
    return content


class ReasoningLLMPlayer:
    """Pure reasoning chess LLM with hot-reloaded playbook and dataset logging."""

    def __init__(
        self,
        *,
        backend: str = DEFAULT_BACKEND,
        model: str | None = None,
        playbook_path: Path | str = DEFAULT_PLAYBOOK_PATH,
        memory_path: Path | str | None = DEFAULT_MEMORY_PATH,
        memory_max_chars: int = DEFAULT_MEMORY_MAX_CHARS,
        dataset_path: Path | str | None = DEFAULT_DATASET_PATH,
        http_url: str | None = None,
        http_api_key: str | None = None,
        timeout_seconds: float = 45.0,
        max_retries: int = 2,
        effort: str = "low",
        llm_callable: Callable[[str], str] | None = None,
        game_id: str = "coaching",
    ) -> None:
        self.backend = backend.strip().lower()
        if self.backend not in DEFAULT_MODELS and llm_callable is None:
            raise ValueError(
                f"Unknown backend {backend!r}; expected one of {tuple(DEFAULT_MODELS)}"
            )
        self.model = (model or DEFAULT_MODELS.get(self.backend, "custom")).strip()
        self.playbook_path = Path(playbook_path)
        self.memory_path = Path(memory_path) if memory_path is not None else None
        self.memory_max_chars = max(0, int(memory_max_chars))
        self.dataset_path = Path(dataset_path) if dataset_path is not None else None
        self.http_url = http_url
        self.http_api_key = http_api_key
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = max(0, int(max_retries))
        self.effort = effort
        self.llm_callable = llm_callable
        self.game_id = game_id
        self._opencode_session_id = f"ses_{uuid.uuid4().hex}"

    def load_playbook(self) -> tuple[str, str]:
        """Read COACHING_PLAYBOOK.md fresh on every move; return (text, sha256_prefix)."""
        if not self.playbook_path.is_file():
            raise ReasoningLLMError(f"Playbook file not found: {self.playbook_path}")
        text = self.playbook_path.read_text(encoding="utf-8")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        return text, digest

    def load_memory(self) -> tuple[str, str]:
        """Hot-reload MEMORY.md (core standards + newest mistake patterns, bounded)."""
        if self.memory_path is None or self.memory_max_chars <= 0 or not self.memory_path.is_file():
            return "", ""
        raw = self.memory_path.read_text(encoding="utf-8").strip()
        if not raw:
            return "", ""
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        if len(raw) <= self.memory_max_chars:
            return raw, digest
        # Keep the top standards section and the newest mistake pattern bullets.
        marker = "## Recent Mistake Patterns"
        if marker in raw:
            head, tail = raw.split(marker, 1)
            head = head.strip()
            bullets = [ln.strip() for ln in tail.splitlines() if ln.strip()]
            kept: list[str] = []
            budget = self.memory_max_chars - len(head) - len(marker) - 8
            for ln in reversed(bullets):
                if budget - (len(ln) + 1) < 0:
                    break
                kept.append(ln)
                budget -= len(ln) + 1
            kept.reverse()
            trimmed = f"{head}\n\n{marker}\n" + "\n".join(kept)
            return trimmed[: self.memory_max_chars].strip(), digest
        return raw[-self.memory_max_chars :].strip(), digest

    def build_prompt(
        self,
        board: chess.Board,
        *,
        history_san: list[str] | None = None,
        last_move_san: str | None = None,
    ) -> tuple[str, dict[str, str]]:
        """Build the structured reasoning prompt with fresh playbook, memory, ASCII board, and facts."""
        playbook_text, playbook_hash = self.load_playbook()
        memory_text, memory_hash = self.load_memory()
        ascii_board = render_ascii_board(board)
        facts = build_board_facts(board)

        if history_san:
            recent = history_san[-16:]
            history_line = " ".join(recent)
            if len(history_san) > 16:
                history_line = "... " + history_line
        elif board.move_stack:
            history_line = f"(move stack length: {len(board.move_stack)})"
        else:
            history_line = "(opening position, no moves played yet)"

        last_opp = last_move_san or "(none)"
        memory_block: list[str] = []
        if memory_text:
            memory_block = [
                "",
                f"SELF-IMPROVEMENT MEMORY (hash {memory_hash}, updated after every game):",
                memory_text,
            ]
        prompt = "\n".join(
            [
                "You are ai_natural_neon (Reasoning LLM), playing chess purely by human-style reasoning.",
                "Do not run tools, search engines, or external chess software.",
                f"Playbook (hash {playbook_hash}):",
                playbook_text.strip(),
                *memory_block,
                "",
                "POSITION",
                f"FEN: {board.fen()}",
                f"Recent moves: {history_line}",
                f"Opponent last move: {last_opp}",
                ascii_board,
                "",
                "OBJECTIVE BOARD FACTS (python-chess only)",
                facts,
                "",
                "INSTRUCTIONS",
                "Think step-by-step in concise, scannable plain English (~150-250 words total).",
                "Reply using this exact structure:",
                "OPPONENT THREAT: <what opponent's last move attacks or threatens>",
                "TACTICAL CHECK: <hanging pieces, checks, captures, forks/pins to watch>",
                "CANDIDATES:",
                "- <move 1>: <short 2-4 ply variation and assessment>",
                "- <move 2>: <short 2-4 ply variation and assessment>",
                "PLAN: <1-2 sentence positional or tactical plan>",
                "BEST_MOVE: <single legal UCI move from Legal moves list, e.g. e2e4>",
            ]
        )
        meta = {
            "playbook_hash": playbook_hash,
            "memory_hash": memory_hash,
            "ascii_board": ascii_board,
            "facts": facts,
        }
        return prompt, meta

    def _build_retry_prompt(
        self,
        board: chess.Board,
        invalid_token: str,
        previous_reply: str,
    ) -> str:
        legal_items = [
            f"{board.san(m)} ({m.uci()})"
            for m in sorted(board.legal_moves, key=lambda mv: mv.uci())
        ]
        bad_label = repr(invalid_token) if invalid_token else "(missing BEST_MOVE line)"
        return "\n".join(
            [
                f"Your previous BEST_MOVE {bad_label} is missing or illegal in FEN: {board.fen()}.",
                f"Legal moves (SAN (uci)): {', '.join(legal_items)}",
                "Pick ONE move strictly from the legal moves list above and reply with:",
                "PLAN: <short 1 sentence plan>",
                "BEST_MOVE: <legal uci>",
                "",
                "Previous reasoning tail:",
                (previous_reply or "")[-500:],
            ]
        )

    def _invoke_backend(self, prompt: str) -> str:
        if self.llm_callable is not None:
            return self.llm_callable(prompt)
        if self.backend == "opencode":
            if os.environ.get("AI_NATURAL_NEON_OPENCODE_CLI") != "1" and _has_opencode_auth_key():
                return call_opencode_http(
                    prompt,
                    self.model,
                    self.timeout_seconds,
                    session_id=self._opencode_session_id,
                    effort=self.effort,
                )
            return call_opencode_cli(prompt, self.model, self.timeout_seconds)
        if self.backend == "codex":
            return call_codex_cli(prompt, self.model, self.timeout_seconds, effort=self.effort)
        if self.backend == "claude":
            return call_claude_cli(prompt, self.model, self.timeout_seconds, effort=self.effort)
        if self.backend == "http":
            return call_openai_http(
                prompt,
                self.model,
                self.http_url or "",
                self.timeout_seconds,
                api_key=self.http_api_key,
            )
        raise ReasoningLLMError(f"Unsupported backend: {self.backend}")

    def _append_dataset(self, record: dict) -> None:
        if self.dataset_path is None:
            return
        self.dataset_path.parent.mkdir(parents=True, exist_ok=True)
        with self.dataset_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def choose_move(
        self,
        board: chess.Board,
        *,
        game_id: str | None = None,
        ply: int | None = None,
        history_san: list[str] | None = None,
        last_move_san: str | None = None,
        record_dataset: bool = True,
    ) -> MoveDecision:
        """Select a strictly legal move using pure LLM reasoning; raise on failure."""
        if board.is_game_over() or not any(board.legal_moves):
            raise ReasoningLLMError("No legal moves available in current position")

        t0 = time.monotonic()
        prompt, meta = self.build_prompt(
            board, history_san=history_san, last_move_san=last_move_san
        )

        active_prompt = prompt
        last_reply = ""
        chosen_move: chess.Move | None = None
        attempts_used = 0
        total_allowed = 1 + self.max_retries

        for attempt in range(1, total_allowed + 1):
            attempts_used = attempt
            reply = sanitize_no_dashes(self._invoke_backend(active_prompt))
            last_reply = reply
            parsed = parse_llm_move(reply, board)
            if parsed is not None:
                chosen_move = parsed
                break
            bad_tok = extract_best_move_raw(reply)
            if attempt < total_allowed:
                active_prompt = self._build_retry_prompt(board, bad_tok, reply)

        if chosen_move is None:
            bad_tok = extract_best_move_raw(last_reply)
            raise ReasoningLLMError(
                f"LLM failed to return a legal BEST_MOVE after {attempts_used} attempts "
                f"(last BEST_MOVE={bad_tok!r})"
            )

        elapsed_ms = max(1, int((time.monotonic() - t0) * 1000))
        uci = chosen_move.uci()
        san = board.san(chosen_move)
        side = "white" if board.turn == chess.WHITE else "black"
        comment = extract_short_comment(last_reply, san)
        effective_gid = game_id or self.game_id
        effective_ply = ply if ply is not None else (len(board.move_stack) + 1)

        record = {
            "ts": iso_now_utc(),
            "game_id": effective_gid,
            "ply": effective_ply,
            "side": side,
            "fen": board.fen(),
            "ascii": meta["ascii_board"],
            "facts": meta["facts"],
            "playbook_hash": meta["playbook_hash"],
            "backend": self.backend,
            "model": self.model,
            "reasoning": last_reply,
            "move_uci": uci,
            "move_san": san,
            "attempts": attempts_used,
            "elapsed_ms": elapsed_ms,
        }
        if record_dataset:
            self._append_dataset(record)

        return MoveDecision(
            move=chosen_move,
            uci=uci,
            san=san,
            reasoning=last_reply,
            comment=comment,
            playbook_hash=meta["playbook_hash"],
            attempts=attempts_used,
            elapsed_ms=elapsed_ms,
            backend=self.backend,
            model=self.model,
            prompt=prompt,
            ascii_board=meta["ascii_board"],
            facts=meta["facts"],
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe ai_natural_neon Reasoning LLM on one FEN.")
    parser.add_argument("--fen", default=chess.STARTING_FEN)
    parser.add_argument("--backend", default=DEFAULT_BACKEND, choices=tuple(DEFAULT_MODELS))
    parser.add_argument("--model", default=None)
    parser.add_argument("--effort", default="low")
    parser.add_argument("--http-url", default=None)
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--playbook", type=Path, default=DEFAULT_PLAYBOOK_PATH)
    parser.add_argument("--no-dataset", action="store_true")
    args = parser.parse_args(argv)

    board = chess.Board(args.fen)
    player = ReasoningLLMPlayer(
        backend=args.backend,
        model=args.model,
        playbook_path=args.playbook,
        dataset_path=None if args.no_dataset else DEFAULT_DATASET_PATH,
        http_url=args.http_url,
        timeout_seconds=args.timeout,
        effort=args.effort,
    )
    decision = player.choose_move(board, game_id="probe", ply=1, record_dataset=not args.no_dataset)
    print(f"backend={decision.backend} model={decision.model} elapsed_ms={decision.elapsed_ms}")
    print(f"move={decision.san} ({decision.uci}) attempts={decision.attempts} playbook_hash={decision.playbook_hash}")
    print("--- REASONING ---")
    print(decision.reasoning)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
