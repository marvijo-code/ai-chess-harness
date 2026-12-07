"""Build Qwen3-4B (Thinking) SFT and DPO coaching datasets for ai_natural_neon.

Reads live coaching records from games.jsonl, optional Marvin coaching
corrections from coaching_corrections.jsonl, and COACHING_PLAYBOOK.md.
Rebuilds the exact llm_reasoner.py system + user prompt format so training
and inference match 100%, validates every target move with python-chess,
and emits Qwen3 chat JSONL plus optional DPO preference pairs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import chess

TRAIN_DIR = Path(__file__).resolve().parent
ENGINE_DIR = TRAIN_DIR.parent
ROOT_DIR = ENGINE_DIR.parents[1]

if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from llm_reasoner import (  # noqa: E402
    DEFAULT_DATASET_PATH,
    DEFAULT_PLAYBOOK_PATH,
    build_board_facts,
    render_ascii_board,
    sanitize_no_dashes,
)

DEFAULT_SFT_OUT = ROOT_DIR / "out" / "ai-natural-neon-orch" / "train" / "sft_train.jsonl"
DEFAULT_DPO_OUT = ROOT_DIR / "out" / "ai-natural-neon-orch" / "train" / "dpo_train.jsonl"


def load_playbook_text(playbook_path: Path) -> tuple[str, str]:
    """Load COACHING_PLAYBOOK.md and return (sanitized_text, sha256_prefix)."""
    if not playbook_path.is_file():
        raise FileNotFoundError(f"Playbook file not found: {playbook_path}")
    text = sanitize_no_dashes(playbook_path.read_text(encoding="utf-8")).strip()
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return text, digest


def build_system_prompt(playbook_text: str, playbook_hash: str) -> str:
    """Build the system prompt matching llm_reasoner.py."""
    return "\n".join(
        [
            "You are ai_natural_neon (Reasoning LLM), playing chess purely by human-style reasoning.",
            "Do not run tools, search engines, or external chess software.",
            f"Playbook (hash {playbook_hash}):",
            playbook_text,
        ]
    )


def build_user_prompt(
    board: chess.Board,
    *,
    history_san: list[str] | None = None,
    last_move_san: str | None = None,
) -> str:
    """Rebuild the exact llm_reasoner.py POSITION + FACTS + INSTRUCTIONS prompt."""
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
    return "\n".join(
        [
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


def validate_legal_move(fen: str, move_uci: str) -> tuple[chess.Board, chess.Move] | None:
    """Parse FEN and verify move_uci is legal in that position."""
    try:
        board = chess.Board(fen)
    except ValueError:
        return None
    try:
        move = chess.Move.from_uci((move_uci or "").strip().lower())
    except ValueError:
        return None
    if move not in board.legal_moves:
        return None
    return board, move


def _extract_think_and_reason(raw_reasoning: str, move_san: str) -> tuple[str, str]:
    """Split raw llm_reasoner output into clean thinking body and short plain reason."""
    cleaned = sanitize_no_dashes(raw_reasoning or "").strip()
    think_lines: list[str] = []
    plan_text = ""
    for line in cleaned.splitlines():
        stripped = line.strip()
        low = stripped.lower()
        if low.startswith("best_move:") or low.startswith("best_move="):
            continue
        if low.startswith("plan:") and not plan_text:
            plan_text = stripped.split(":", 1)[1].strip()
        think_lines.append(line)
    think_body = "\n".join(think_lines).strip()
    if not think_body:
        think_body = f"Evaluated legal moves and selected {move_san} based on board facts."
    reason = plan_text or f"Played {move_san} after checking threats and candidate lines."
    return think_body, sanitize_no_dashes(reason)


def format_assistant_reply(think_body: str, move_uci: str, reason: str) -> str:
    """Format the assistant response with Qwen3 <think> tags, MOVE, and REASON."""
    safe_think = sanitize_no_dashes(think_body).strip()
    safe_reason = sanitize_no_dashes(reason).strip()
    return f"<think>\n{safe_think}\n</think>\nMOVE: {move_uci}\nREASON: {safe_reason}"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            text = raw.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as exc:
                print(f"[warn] {path}:{line_no}: invalid JSON ({exc}), skipping", file=sys.stderr)
                continue
            if not isinstance(obj, dict):
                print(f"[warn] {path}:{line_no}: expected JSON object, skipping", file=sys.stderr)
                continue
            rows.append(obj)
    return rows


def prepare_datasets(
    *,
    games_path: Path | None,
    corrections_path: Path | None,
    playbook_path: Path,
    sft_out: Path,
    dpo_out: Path | None,
) -> dict[str, int]:
    """Convert games.jsonl and coaching_corrections.jsonl into SFT and DPO JSONL."""
    playbook_text, playbook_hash = load_playbook_text(playbook_path)
    system_prompt = build_system_prompt(playbook_text, playbook_hash)

    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    skipped_games = 0
    skipped_corrections = 0

    if games_path is not None and games_path.is_file():
        for idx, rec in enumerate(_read_jsonl(games_path), start=1):
            fen = str(rec.get("fen") or "").strip()
            move_uci = str(rec.get("move_uci") or "").strip().lower()
            validated = validate_legal_move(fen, move_uci)
            if validated is None:
                skipped_games += 1
                print(
                    f"[warn] games.jsonl row {idx}: invalid FEN or illegal move {move_uci!r}, skipping",
                    file=sys.stderr,
                )
                continue
            board, move = validated
            move_san = board.san(move)
            history_san = rec.get("history_san") if isinstance(rec.get("history_san"), list) else None
            last_move_san = str(rec.get("last_move_san") or "") or None
            user_prompt = build_user_prompt(
                board,
                history_san=history_san,
                last_move_san=last_move_san,
            )
            think_body, reason = _extract_think_and_reason(str(rec.get("reasoning") or ""), move_san)
            assistant_content = format_assistant_reply(think_body, move.uci(), reason)
            sft_rows.append(
                {
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": assistant_content},
                    ],
                    "meta": {
                        "source": "games_jsonl",
                        "game_id": rec.get("game_id", ""),
                        "ply": rec.get("ply", 0),
                        "move_uci": move.uci(),
                    },
                }
            )
    elif games_path is not None:
        print(f"[info] games.jsonl not found at {games_path}; continuing without it.", file=sys.stderr)

    if corrections_path is not None and corrections_path.is_file():
        for idx, rec in enumerate(_read_jsonl(corrections_path), start=1):
            fen = str(rec.get("fen") or "").strip()
            bad_uci = str(rec.get("bad_move_uci") or "").strip().lower()
            better_uci = str(rec.get("better_move_uci") or "").strip().lower()
            marvin_note = sanitize_no_dashes(str(rec.get("marvin_note") or "").strip())
            reasoning_trace = sanitize_no_dashes(str(rec.get("reasoning_trace") or "").strip())

            val_better = validate_legal_move(fen, better_uci)
            val_bad = validate_legal_move(fen, bad_uci)
            if val_better is None or val_bad is None:
                skipped_corrections += 1
                print(
                    f"[warn] coaching_corrections.jsonl row {idx}: invalid FEN or illegal move "
                    f"(bad={bad_uci!r}, better={better_uci!r}), skipping",
                    file=sys.stderr,
                )
                continue
            board, better_move = val_better
            _, bad_move = val_bad
            if better_move == bad_move:
                skipped_corrections += 1
                print(
                    f"[warn] coaching_corrections.jsonl row {idx}: bad_move_uci equals better_move_uci, skipping",
                    file=sys.stderr,
                )
                continue

            better_san = board.san(better_move)
            bad_san = board.san(bad_move)
            user_prompt = build_user_prompt(board)

            chosen_think = reasoning_trace or (
                f"OPPONENT THREAT: Checked opponent threats carefully.\n"
                f"TACTICAL CHECK: Avoided {bad_san} ({bad_move.uci()}). {marvin_note}\n"
                f"PLAN: {marvin_note or f'Play {better_san} for stronger positional and tactical control.'}"
            )
            chosen_reason = marvin_note or f"Prefer {better_san} over {bad_san}."
            chosen_content = format_assistant_reply(chosen_think, better_move.uci(), chosen_reason)

            rejected_think = (
                f"OPPONENT THREAT: Underestimated tactical risk.\n"
                f"CANDIDATES:\n- {bad_san} ({bad_move.uci()}): Chosen without noticing drawback.\n"
                f"PLAN: Play {bad_san}."
            )
            rejected_reason = f"Played {bad_san} without accounting for: {marvin_note or 'the tactical refutation'}."
            rejected_content = format_assistant_reply(rejected_think, bad_move.uci(), rejected_reason)

            sft_rows.append(
                {
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": chosen_content},
                    ],
                    "meta": {
                        "source": "coaching_correction",
                        "move_uci": better_move.uci(),
                    },
                }
            )
            dpo_rows.append(
                {
                    "prompt": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "chosen": [{"role": "assistant", "content": chosen_content}],
                    "rejected": [{"role": "assistant", "content": rejected_content}],
                    "meta": {
                        "fen": board.fen(),
                        "bad_move_uci": bad_move.uci(),
                        "better_move_uci": better_move.uci(),
                    },
                }
            )
    elif corrections_path is not None:
        print(
            f"[info] coaching_corrections.jsonl not found at {corrections_path}; skipping DPO pairs.",
            file=sys.stderr,
        )

    sft_out.parent.mkdir(parents=True, exist_ok=True)
    with sft_out.open("w", encoding="utf-8", newline="\n") as fh:
        for row in sft_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    if dpo_out is not None and dpo_rows:
        dpo_out.parent.mkdir(parents=True, exist_ok=True)
        with dpo_out.open("w", encoding="utf-8", newline="\n") as fh:
            for row in dpo_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "sft_rows": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "skipped_games": skipped_games,
        "skipped_corrections": skipped_corrections,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare Qwen3-4B (Thinking) SFT and DPO datasets from ai_natural_neon coaching logs."
    )
    parser.add_argument("--games", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--corrections", type=Path, default=None)
    parser.add_argument("--playbook", type=Path, default=DEFAULT_PLAYBOOK_PATH)
    parser.add_argument("--sft-out", type=Path, default=DEFAULT_SFT_OUT)
    parser.add_argument("--dpo-out", type=Path, default=DEFAULT_DPO_OUT)
    args = parser.parse_args(argv)

    stats = prepare_datasets(
        games_path=args.games,
        corrections_path=args.corrections,
        playbook_path=args.playbook,
        sft_out=args.sft_out,
        dpo_out=args.dpo_out,
    )
    print(json.dumps({"sft_out": str(args.sft_out), "dpo_out": str(args.dpo_out), **stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
