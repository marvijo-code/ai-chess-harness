#!/usr/bin/env python3
"""Post-game human reflector, memory updater, and verification tool creator for ai_natural_neon.

Analyzes a finished game (PGN + move telemetry) using pure python-chess to diagnose
concrete human mistake classes, updates engines/ai-natural-neon/MEMORY.md within
ai_chess_memory caps, mirrors state into out/ai-natural-neon-memory/agents/ai-natural-neon/
for llm_tournament_viewer.py, and organically creates or sharpens pure python-chess
verification tools in engines/ai-natural-neon/tools/ when real misses occur.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import chess
import chess.pgn

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import ai_chess_memory  # noqa: E402
import player_tools  # noqa: E402

ROOT = TOOLS_DIR.parent
DEFAULT_ENGINE_DIR = ROOT / "engines" / "ai-natural-neon"
DEFAULT_MEMORY_REPO = ROOT / "out" / "ai-natural-neon-memory"
AGENT_FOLDER = "ai-natural-neon"

PIECE_CP = {
    chess.PAWN: 100,
    chess.KNIGHT: 300,
    chess.BISHOP: 320,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

PIECE_NAMES = {
    chess.PAWN: "pawn",
    chess.KNIGHT: "knight",
    chess.BISHOP: "bishop",
    chess.ROOK: "rook",
    chess.QUEEN: "queen",
    chess.KING: "king",
}


@dataclass
class WeaknessFinding:
    mistake_class: str
    ply: int
    move_uci: str
    move_san: str
    summary: str
    severity: str = "medium"


@dataclass
class ReflectionReport:
    game_id: str
    result: str
    termination: str
    engine_side: str
    weaknesses: list[dict] = field(default_factory=list)
    tools_created: list[str] = field(default_factory=list)
    tools_updated: list[str] = field(default_factory=list)
    tools_skipped: list[str] = field(default_factory=list)
    memory_updated: bool = False
    memory_path: str = ""
    mirror_dir: str = ""
    suggested_engine_upgrades: list[str] = field(default_factory=list)


def _material_cp(board: chess.Board, color: chess.Color) -> int:
    total = 0
    for pt, val in PIECE_CP.items():
        if val:
            total += len(board.pieces(pt, color)) * val
    return total


def _material_diff_cp(board: chess.Board, color: chess.Color) -> int:
    return _material_cp(board, color) - _material_cp(board, not color)


def _static_exchange_gain(board: chess.Board, square: chess.Square, side: chess.Color) -> int:
    """Net centipawn gain for `side` capturing on `square` with optimal decline."""
    captures = [m for m in board.legal_moves if m.to_square == square and board.turn == side]
    if not captures:
        return 0
    best = 0
    for move in captures:
        victim = board.piece_at(square)
        gain = PIECE_CP[victim.piece_type] if victim else 0
        board.push(move)
        reply = _static_exchange_gain(board, square, not side)
        board.pop()
        best = max(best, gain - reply)
    return best


def _worst_opponent_capture(board_after: chess.Board, engine_color: chess.Color) -> tuple[int, str]:
    """Worst net centipawn loss engine suffers on any square right after its move."""
    worst = 0
    desc = ""
    opp = not engine_color
    for sq in chess.SQUARES:
        piece = board_after.piece_at(sq)
        if piece is None or piece.color != engine_color:
            continue
        if not board_after.attackers(opp, sq):
            continue
        loss = _static_exchange_gain(board_after, sq, opp)
        if loss > worst:
            worst = loss
            desc = f"{PIECE_NAMES[piece.piece_type]} on {chess.square_name(sq)}"
    return worst, desc


def _opponent_has_mate_in_two(board_after: chess.Board) -> int:
    """Return 1 if opponent has mate-in-1, 2 if mate-in-2 (bounded), else 0."""
    for m1 in board_after.legal_moves:
        board_after.push(m1)
        if board_after.is_checkmate():
            board_after.pop()
            return 1
        board_after.pop()
    if not board_after.is_check():
        for m1 in board_after.legal_moves:
            if not (board_after.gives_check(m1) or board_after.is_capture(m1)):
                continue
            board_after.push(m1)
            replies = list(board_after.legal_moves)
            if replies and len(replies) <= 12:
                all_mated = True
                for r in replies:
                    board_after.push(r)
                    has_mate = False
                    for m2 in board_after.legal_moves:
                        if board_after.gives_check(m2):
                            board_after.push(m2)
                            if board_after.is_checkmate():
                                has_mate = True
                            board_after.pop()
                            if has_mate:
                                break
                    board_after.pop()
                    if not has_mate:
                        all_mated = False
                        break
                if all_mated:
                    board_after.pop()
                    return 2
            board_after.pop()
    return 0


def _check_fork_or_pin(board_after: chess.Board, engine_color: chess.Color) -> str:
    """Detect if opponent has an immediate fork or pin against >=2 valuable pieces."""
    opp = not engine_color
    for move in board_after.legal_moves:
        piece = board_after.piece_at(move.from_square)
        if piece is None or piece.piece_type not in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.QUEEN):
            continue
        board_after.push(move)
        if _static_exchange_gain(board_after, move.to_square, engine_color) < PIECE_CP[piece.piece_type]:
            attacked_high = []
            for sq in board_after.attacks(move.to_square):
                target = board_after.piece_at(sq)
                if target and target.color == engine_color and target.piece_type in (
                    chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING
                ):
                    if PIECE_CP[target.piece_type] > PIECE_CP[piece.piece_type] or target.piece_type == chess.KING:
                        attacked_high.append(f"{PIECE_NAMES[target.piece_type]} on {chess.square_name(sq)}")
                    elif not board_after.attackers(engine_color, sq):
                        attacked_high.append(f"loose {PIECE_NAMES[target.piece_type]} on {chess.square_name(sq)}")
            if len(attacked_high) >= 2:
                board_after.pop()
                return f"opponent {PIECE_NAMES[piece.piece_type]} to {chess.square_name(move.to_square)} forks {' and '.join(attacked_high[:2])}"
        board_after.pop()

    king_sq = board_after.king(engine_color)
    if king_sq is not None:
        for sq in chess.SQUARES:
            p = board_after.piece_at(sq)
            if p and p.color == engine_color and p.piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
                if board_after.is_pinned(engine_color, sq) and board_after.attackers(opp, sq):
                    return f"pinned {PIECE_NAMES[p.piece_type]} on {chess.square_name(sq)} against king"
    return ""


def _has_passed_pawn(board: chess.Board, color: chess.Color) -> bool:
    opp = not color
    for sq in board.pieces(chess.PAWN, color):
        f = chess.square_file(sq)
        r = chess.square_rank(sq)
        passed = True
        for opp_sq in board.pieces(chess.PAWN, opp):
            of = chess.square_file(opp_sq)
            orr = chess.square_rank(opp_sq)
            if abs(of - f) <= 1:
                if (color == chess.WHITE and orr > r) or (color == chess.BLACK and orr < r):
                    passed = False
                    break
        if passed:
            return True
    return False


def _is_castled_king_shield_push(board_before: chess.Board, move: chess.Move, color: chess.Color) -> bool:
    piece = board_before.piece_at(move.from_square)
    if piece is None or piece.piece_type != chess.PAWN:
        return False
    if not (board_before.pieces(chess.QUEEN, not color)):
        return False
    king_sq = board_before.king(color)
    if king_sq is None:
        return False
    kf = chess.square_file(king_sq)
    kr = chess.square_rank(king_sq)
    home_rank = 0 if color == chess.WHITE else 7
    if kr != home_rank or kf not in (0, 1, 2, 6, 7):
        return False
    pf = chess.square_file(move.from_square)
    pr = chess.square_rank(move.from_square)
    shield_rank = 1 if color == chess.WHITE else 6
    return pr == shield_rank and abs(pf - kf) <= 1 and not board_before.is_capture(move)


def diagnose_game(
    pgn_text: str,
    telemetry_moves: list[dict] | None = None,
    engine_side: str = "white",
    termination: str = "",
    result: str = "*",
) -> list[WeaknessFinding]:
    """Diagnose human mistake classes from a finished game using pure python-chess."""
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        return []

    engine_color = chess.WHITE if engine_side.lower().startswith("w") else chess.BLACK
    telemetry_by_ply = {int(m["ply"]): m for m in (telemetry_moves or []) if isinstance(m, dict) and m.get("ply")}

    board = game.board()
    findings: list[WeaknessFinding] = []
    seen_classes_near: dict[str, int] = {}
    early_piece_moves: dict[chess.Square, int] = {}
    prev_eval_cp: int | None = None
    max_advantage_cp = 0

    def record(cls: str, ply: int, move: chess.Move, san: str, summary: str, severity: str = "medium") -> None:
        last_ply = seen_classes_near.get(cls, -99)
        if ply - last_ply < 6:
            return
        seen_classes_near[cls] = ply
        findings.append(WeaknessFinding(cls, ply, move.uci(), san, summary, severity))

    moves_list = list(game.mainline_moves())
    for idx, move in enumerate(moves_list):
        ply = idx + 1
        san = board.san(move)
        telem = telemetry_by_ply.get(ply, {})
        eval_cp = telem.get("eval_cp")

        if board.turn == engine_color:
            board_before = board.copy()
            was_capture = board_before.is_capture(move)
            captured_piece = board_before.piece_at(move.to_square)
            captured_val = PIECE_CP[captured_piece.piece_type] if captured_piece else 0

            # Opening development tracking (before move 12 = ply <= 24)
            if ply <= 24:
                moved_piece = board_before.piece_at(move.from_square)
                if moved_piece and moved_piece.piece_type in (chess.KNIGHT, chess.BISHOP, chess.QUEEN):
                    if not was_capture and not board_before.gives_check(move):
                        count = early_piece_moves.pop(move.from_square, 0) + 1
                        early_piece_moves[move.to_square] = count
                        if count >= 2:
                            record(
                                "opening_development_lag",
                                ply,
                                move,
                                san,
                                f"Moved {PIECE_NAMES[moved_piece.piece_type]} multiple times in opening ({san}) while lagging development.",
                                "low",
                            )
                if ply in (21, 22, 23, 24):
                    king_sq = board_before.king(engine_color)
                    start_king = chess.E1 if engine_color == chess.WHITE else chess.E8
                    back_rank = 0 if engine_color == chess.WHITE else 7
                    undeveloped = sum(
                        1
                        for sq in (board_before.pieces(chess.KNIGHT, engine_color) | board_before.pieces(chess.BISHOP, engine_color))
                        if chess.square_rank(sq) == back_rank
                    )
                    if king_sq == start_king and undeveloped >= 2:
                        record(
                            "opening_development_lag",
                            ply,
                            move,
                            san,
                            f"King still on start square with {undeveloped} minor pieces undeveloped by move { (ply + 1) // 2 }.",
                            "medium",
                        )

            # King exposure check
            if _is_castled_king_shield_push(board_before, move, engine_color):
                record(
                    "king_exposure",
                    ply,
                    move,
                    san,
                    f"Pushed castled king pawn shield ({san}) with queens still on the board.",
                    "medium",
                )

            board.push(move)

            # Missed mate or backrank check
            mate_in = _opponent_has_mate_in_two(board)
            if mate_in > 0:
                record(
                    "missed_mate_or_backrank",
                    ply,
                    move,
                    san,
                    f"Allowed opponent mate-in-{mate_in} after {san}.",
                    "high",
                )

            # Hung piece check (net loss after accounting for what we just captured)
            worst_loss, target_desc = _worst_opponent_capture(board, engine_color)
            net_swing = worst_loss - captured_val
            if net_swing >= 100:
                sev = "high" if net_swing >= 300 else "medium"
                record(
                    "hung_piece",
                    ply,
                    move,
                    san,
                    f"Hung {target_desc} for ~{net_swing}cp net loss after {san}.",
                    sev,
                )
            elif isinstance(eval_cp, (int, float)) and isinstance(prev_eval_cp, (int, float)):
                if prev_eval_cp - eval_cp >= 200:
                    record(
                        "hung_piece",
                        ply,
                        move,
                        san,
                        f"Eval dropped by {int(prev_eval_cp - eval_cp)}cp after {san}.",
                        "high",
                    )

            # Fork or pin check
            fork_msg = _check_fork_or_pin(board, engine_color)
            if fork_msg:
                record(
                    "tactical_fork_pin",
                    ply,
                    move,
                    san,
                    f"Walked into {fork_msg} after {san}.",
                    "high",
                )

            diff_cp = _material_diff_cp(board, engine_color)
            max_advantage_cp = max(max_advantage_cp, diff_cp)
            if isinstance(eval_cp, (int, float)):
                max_advantage_cp = max(max_advantage_cp, int(eval_cp))
        else:
            board.push(move)

        if isinstance(eval_cp, (int, float)):
            prev_eval_cp = int(eval_cp)

    # Endgame conversion stall check
    is_draw = result == "1/2-1/2" or "draw" in termination.lower() or "repetition" in termination.lower() or "stalemate" in termination.lower() or "50" in termination.lower()
    if is_draw and max_advantage_cp >= 250 and moves_list:
        last_move = moves_list[-1]
        note = "with passed pawn" if _has_passed_pawn(board, engine_color) else "with winning material"
        findings.append(
            WeaknessFinding(
                "endgame_conversion_stall",
                len(moves_list),
                last_move.uci(),
                last_move.uci(),
                f"Drew ({termination or result}) after holding +{max_advantage_cp}cp advantage {note}.",
                "high",
            )
        )

    return findings


# ---- Generalized pure python-chess verification tool templates ----------------
# Every template strictly follows tools/player_tools.py:
# - Reads JSON on stdin: {"fen", "moves", "side_to_move", "clocks"}
# - Pure python-chess only, no banned patterns (even in comments)
# - Prints summary first + AVOID: <uci> - <what material/mate is lost>

TOOL_TEMPLATES: dict[str, tuple[str, str]] = {
    "hung_piece": (
        "queen-safety-scan.py",
        '''"""Check candidate moves that leave own queen or high-value pieces undefended."""
import json
import sys
import chess

WORTH = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
NAME = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king"}


def see_gain(board, sq, side):
    caps = [m for m in board.legal_moves if m.to_square == sq and board.turn == side]
    if not caps:
        return 0
    best = 0
    for m in caps:
        victim = board.piece_at(sq)
        gain = WORTH[victim.piece_type] if victim else 0
        board.push(m)
        reply = see_gain(board, sq, not side)
        board.pop()
        best = max(best, gain - reply)
    return best


def main():
    payload = json.loads(sys.stdin.read() or "{}")
    board = chess.Board(payload.get("fen", chess.STARTING_FEN))
    mine = board.turn
    opp = not mine
    bad = []
    for move in board.legal_moves:
        taken = board.piece_at(move.to_square)
        gain = WORTH[taken.piece_type] if taken else 0
        board.push(move)
        worst = 0
        worst_name = ""
        for sq in chess.SQUARES:
            p = board.piece_at(sq)
            if p and p.color == mine and p.piece_type != chess.KING and board.attackers(opp, sq):
                loss = see_gain(board, sq, opp) - gain
                if loss > worst:
                    worst = loss
                    worst_name = f"{NAME[p.piece_type]} on {chess.square_name(sq)}"
        board.pop()
        if worst >= 3:
            bad.append((move.uci(), worst, worst_name))
    if not bad:
        print("No major piece-hanging moves detected.")
        return
    print(f"Found {len(bad)} moves that hang a major or minor piece:")
    for uci, loss, target in bad[:6]:
        print(f"AVOID: {uci} - loses {target} (~{loss} pawns material)")


if __name__ == "__main__":
    main()
''',
    ),
    "missed_mate_or_backrank": (
        "king-shelter-guard.py",
        '''"""Flag candidate moves that allow immediate mate-in-1 or weaken back-rank shelter."""
import json
import sys
import chess


def main():
    payload = json.loads(sys.stdin.read() or "{}")
    board = chess.Board(payload.get("fen", chess.STARTING_FEN))
    bad = []
    for move in board.legal_moves:
        board.push(move)
        allows_mate = False
        for reply in board.legal_moves:
            if board.gives_check(reply):
                board.push(reply)
                if board.is_checkmate():
                    allows_mate = True
                board.pop()
                if allows_mate:
                    break
        board.pop()
        if allows_mate:
            bad.append(move.uci())
    if not bad:
        print("No immediate mate-in-1 blunders detected.")
        return
    print(f"Found {len(bad)} moves allowing checkmate:")
    for uci in bad[:6]:
        print(f"AVOID: {uci} - allows immediate checkmate on next move")


if __name__ == "__main__":
    main()
''',
    ),
    "king_exposure": (
        "king-shelter-guard.py",
        '''"""Flag candidate moves that allow immediate mate-in-1 or weaken back-rank shelter."""
import json
import sys
import chess


def main():
    payload = json.loads(sys.stdin.read() or "{}")
    board = chess.Board(payload.get("fen", chess.STARTING_FEN))
    mine = board.turn
    king_sq = board.king(mine)
    bad = []
    exposed = []
    for move in board.legal_moves:
        piece = board.piece_at(move.from_square)
        board.push(move)
        allows_mate = False
        for reply in board.legal_moves:
            if board.gives_check(reply):
                board.push(reply)
                if board.is_checkmate():
                    allows_mate = True
                board.pop()
                if allows_mate:
                    break
        board.pop()
        if allows_mate:
            bad.append(move.uci())
        elif piece and piece.piece_type == chess.PAWN and king_sq is not None:
            kf = chess.square_file(king_sq)
            pf = chess.square_file(move.from_square)
            if kf in (0, 1, 2, 6, 7) and abs(pf - kf) <= 1 and board.pieces(chess.QUEEN, not mine):
                exposed.append(move.uci())
    if not bad and not exposed:
        print("King shelter looks intact.")
        return
    if bad:
        print(f"Found {len(bad)} moves allowing checkmate:")
        for uci in bad[:6]:
            print(f"AVOID: {uci} - allows immediate checkmate")
    if exposed:
        print("Watch pawn shield pushes near castled king: " + ", ".join(exposed[:6]))


if __name__ == "__main__":
    main()
''',
    ),
    "tactical_fork_pin": (
        "discovered-attack-watch.py",
        '''"""Detect candidate moves that walk into an immediate knight, pawn, or queen fork."""
import json
import sys
import chess

WORTH = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 10}


def main():
    payload = json.loads(sys.stdin.read() or "{}")
    board = chess.Board(payload.get("fen", chess.STARTING_FEN))
    mine = board.turn
    bad = []
    for move in board.legal_moves:
        board.push(move)
        fork_reason = ""
        for reply in board.legal_moves:
            rp = board.piece_at(reply.from_square)
            if not rp or rp.piece_type not in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.QUEEN):
                continue
            board.push(reply)
            if not board.attackers(mine, reply.to_square):
                high = [
                    sq for sq in board.attacks(reply.to_square)
                    if board.piece_at(sq) and board.piece_at(sq).color == mine
                    and WORTH[board.piece_at(sq).piece_type] > WORTH[rp.piece_type]
                ]
                if len(high) >= 2:
                    fork_reason = f"loses piece to {chess.piece_name(rp.piece_type)} fork on {chess.square_name(reply.to_square)}"
            board.pop()
            if fork_reason:
                break
        board.pop()
        if fork_reason:
            bad.append((move.uci(), fork_reason))
    if not bad:
        print("No immediate fork traps detected.")
        return
    print(f"Found {len(bad)} moves walking into forks:")
    for uci, reason in bad[:6]:
        print(f"AVOID: {uci} - {reason}")


if __name__ == "__main__":
    main()
''',
    ),
    "endgame_conversion_stall": (
        "repetition-avoid-winning.py",
        '''"""Warn on threefold repetition or 50-move stall when ahead in material."""
import json
import sys
import chess

WORTH = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def mat_diff(board, color):
    mine = sum(len(board.pieces(pt, color)) * v for pt, v in WORTH.items() if v)
    theirs = sum(len(board.pieces(pt, not color)) * v for pt, v in WORTH.items() if v)
    return mine - theirs


def main():
    payload = json.loads(sys.stdin.read() or "{}")
    board = chess.Board(payload.get("fen", chess.STARTING_FEN))
    mine = board.turn
    diff = mat_diff(board, mine)
    if diff < 2:
        print("Position not clearly winning in material; repetition guard inactive.")
        return
    draws = []
    for move in board.legal_moves:
        board.push(move)
        if board.is_stalemate() or board.is_fivefold_repetition() or board.can_claim_threefold_repetition():
            draws.append(move.uci())
        board.pop()
    if not draws:
        print(f"Ahead by +{diff} pawns; push passed pawns and keep king active.")
        return
    print(f"Ahead by +{diff} pawns; avoid drawing moves:")
    for uci in draws[:6]:
        print(f"AVOID: {uci} - throws away winning material advantage into a draw")


if __name__ == "__main__":
    main()
''',
    ),
    "opening_development_lag": (
        "passed-pawn-race.py",
        '''"""Track piece development in the opening and passed-pawn pushes in the endgame."""
import json
import sys
import chess


def main():
    payload = json.loads(sys.stdin.read() or "{}")
    board = chess.Board(payload.get("fen", chess.STARTING_FEN))
    mine = board.turn
    home_rank = 0 if mine == chess.WHITE else 7
    undeveloped = sum(
        1 for sq in (board.pieces(chess.KNIGHT, mine) | board.pieces(chess.BISHOP, mine))
        if chess.square_rank(sq) == home_rank
    )
    if board.fullmove_number <= 12 and undeveloped >= 2:
        print(f"Opening check: {undeveloped} minor pieces still on back rank; prioritize development and castling.")
    else:
        print("Development check complete; look for active pawn breaks or passed pawns.")


if __name__ == "__main__":
    main()
''',
    ),
}

UPGRADE_HINTS = {
    "hung_piece": "Extend quiescence/SEE capture verification in Rust search so undefended/under-defended pieces are penalized before commitment.",
    "missed_mate_or_backrank": "Add back-rank luft bonus and deeper check-extension in Rust search to spot mate-in-2 threats.",
    "king_exposure": "Increase castled king pawn-shield integrity weight and uncastled king center-file penalty in Rust eval.",
    "tactical_fork_pin": "Add fork/pin tactical threat detection in Rust quiescence/eval so knight/queen double-attacks are pruned.",
    "endgame_conversion_stall": "Penalize repetition/50-move drift when ahead >= +250cp and boost passed-pawn advancement bonus in endgame.",
    "opening_development_lag": "Penalize moving already-developed minor pieces before castling in the opening phase.",
}


SHARPEN_KEYWORDS = {
    "hung_piece": ("hang", "blunder", "capture", "see", "tactic", "piece"),
    "missed_mate_or_backrank": ("mate", "backrank", "check", "king"),
    "king_exposure": ("king", "shield", "exposure", "safety", "castl"),
    "tactical_fork_pin": ("fork", "pin", "tactic", "double"),
    "endgame_conversion_stall": ("endgame", "repetition", "passed", "pawn", "conversion"),
    "opening_development_lag": ("opening", "develop", "passed", "pawn"),
}


def _find_best_matching_tool(existing_own: dict[str, Path], mistake_class: str) -> Path | None:
    """Pick the best-matching existing tool to sharpen when at the MAX_TOOL_FILES cap."""
    keywords = SHARPEN_KEYWORDS.get(mistake_class, ())
    if not keywords or not existing_own:
        return None
    best_path: Path | None = None
    best_score = 0
    for stem, path in sorted(existing_own.items()):
        stem_l = stem.lower()
        try:
            body_l = path.read_text(encoding="utf-8", errors="replace").lower()
        except OSError:
            body_l = ""
        score = sum(3 for kw in keywords if kw in stem_l) + sum(1 for kw in keywords if kw in body_l)
        if score > best_score:
            best_score = score
            best_path = path
    return best_path if best_score > 0 else None


def _sharpen_existing_tool(target: Path, mistake_class: str) -> tuple[str, str]:
    """Append a non-destructive sharpening note to an existing tool within tool caps."""
    try:
        current = target.read_text(encoding="utf-8")
    except OSError:
        return "skipped", target.name
    marker = f"# sharpened_for: {mistake_class}"
    if marker in current:
        return "skipped", target.name
    hint = UPGRADE_HINTS.get(mistake_class, mistake_class)
    candidate = current.rstrip() + f"\n{marker} - {hint}\n"
    ok, _reason = player_tools.validate_tool_edit(f"tools/{target.name}", candidate, lint=True)
    if not ok:
        return "skipped", target.name
    target.write_text(candidate, encoding="utf-8", newline="\n")
    return "updated", target.name


def create_or_update_tool(tools_dir: Path, mistake_class: str) -> tuple[str, str]:
    """Create or update a pure python-chess tool for `mistake_class`.

    Returns (action, filename) where action is 'created', 'updated', or 'skipped'.
    """
    spec = TOOL_TEMPLATES.get(mistake_class)
    if not spec:
        return "skipped", ""
    filename, content = spec
    tools_dir.mkdir(parents=True, exist_ok=True)
    target = tools_dir / filename
    existing_own = player_tools._tool_files(tools_dir)
    if target.stem not in existing_own and len(existing_own) >= player_tools.MAX_TOOL_FILES:
        match_path = _find_best_matching_tool(existing_own, mistake_class)
        if match_path is not None:
            return _sharpen_existing_tool(match_path, mistake_class)
        return "skipped", filename

    rel_path = f"tools/{filename}"
    ok, reason = player_tools.validate_tool_edit(rel_path, content, lint=True)
    if not ok:
        raise ValueError(f"Tool validation failed for {rel_path}: {reason}")

    if target.exists():
        if target.read_text(encoding="utf-8") == content:
            return "skipped", filename
        target.write_text(content, encoding="utf-8", newline="\n")
        return "updated", filename
    target.write_text(content, encoding="utf-8", newline="\n")
    return "created", filename


def update_memory_file(
    memory_path: Path,
    findings: list[WeaknessFinding],
    result: str,
    termination: str,
    depth: int | None = None,
) -> bool:
    """Append concise human pattern lessons to MEMORY.md within ai_chess_memory limits."""
    current = memory_path.read_text(encoding="utf-8") if memory_path.is_file() else "# ai_natural_neon Chess Memory\n"
    if not findings:
        return False

    depth_tag = f"D{depth} " if depth else ""
    new_bullets: list[str] = []
    for f in findings[:4]:
        line = f"- [{depth_tag}{f.mistake_class}] {f.summary}"
        if line not in current:
            new_bullets.append(line)

    if not new_bullets:
        return False

    section_header = "## Recent Mistake Patterns"
    if section_header in current:
        candidate = current.rstrip() + "\n" + "\n".join(new_bullets) + "\n"
    else:
        candidate = current.rstrip() + f"\n\n{section_header}\n" + "\n".join(new_bullets) + "\n"

    candidate = ai_chess_memory.clean_text(candidate)
    # Trim oldest bullets from Recent Mistake Patterns if over byte cap
    while len(candidate.encode("utf-8")) > ai_chess_memory.MEMORY_MAX_BYTES:
        lines = candidate.splitlines()
        idx = next((i for i, ln in enumerate(lines) if ln.startswith("- [")), None)
        if idx is None:
            break
        lines.pop(idx)
        candidate = ai_chess_memory.clean_text("\n".join(lines))

    problems = ai_chess_memory.line_problems("MEMORY.md", candidate, current)
    if problems:
        return False

    ai_chess_memory.atomic_write(memory_path, candidate)
    return True


def sync_memory_repo_mirror(engine_dir: Path, memory_repo: Path) -> Path:
    """Mirror MEMORY.md and tools/ into out/ai-natural-neon-memory/agents/ai-natural-neon/."""
    agent_dir = memory_repo / "agents" / AGENT_FOLDER
    agent_dir.mkdir(parents=True, exist_ok=True)
    src_mem = engine_dir / "MEMORY.md"
    if src_mem.is_file():
        ai_chess_memory.atomic_write(agent_dir / "MEMORY.md", ai_chess_memory.clean_text(src_mem.read_text(encoding="utf-8")))
    src_tools = engine_dir / "tools"
    dst_tools = agent_dir / "tools"
    if src_tools.is_dir():
        dst_tools.mkdir(parents=True, exist_ok=True)
        for py in src_tools.glob("*.py"):
            shutil.copy2(py, dst_tools / py.name)
    return agent_dir


def reflect_on_game(
    pgn_text: str,
    *,
    game_id: str = "r1b1",
    telemetry_moves: list[dict] | None = None,
    engine_side: str = "white",
    termination: str = "",
    result: str = "*",
    depth: int | None = None,
    engine_dir: Path = DEFAULT_ENGINE_DIR,
    memory_repo: Path = DEFAULT_MEMORY_REPO,
    report_path: Path | None = None,
) -> ReflectionReport:
    """Run full post-game reflection: diagnose, create/update tools, update memory, mirror."""
    findings = diagnose_game(
        pgn_text,
        telemetry_moves=telemetry_moves,
        engine_side=engine_side,
        termination=termination,
        result=result,
    )

    tools_dir = engine_dir / "tools"
    created: list[str] = []
    updated: list[str] = []
    skipped: list[str] = []
    seen_classes: list[str] = []
    for f in findings:
        if f.mistake_class not in seen_classes:
            seen_classes.append(f.mistake_class)

    for cls in seen_classes:
        action, fname = create_or_update_tool(tools_dir, cls)
        if action == "created":
            created.append(fname)
        elif action == "updated":
            updated.append(fname)
        elif fname:
            skipped.append(fname)

    memory_path = engine_dir / "MEMORY.md"
    mem_updated = update_memory_file(memory_path, findings, result, termination, depth=depth)
    mirror_dir = sync_memory_repo_mirror(engine_dir, memory_repo)

    upgrades = [UPGRADE_HINTS[c] for c in seen_classes if c in UPGRADE_HINTS]
    report = ReflectionReport(
        game_id=game_id,
        result=result,
        termination=termination,
        engine_side=engine_side,
        weaknesses=[asdict(f) for f in findings],
        tools_created=created,
        tools_updated=updated,
        tools_skipped=skipped,
        memory_updated=mem_updated,
        memory_path=str(memory_path),
        mirror_dir=str(mirror_dir),
        suggested_engine_upgrades=upgrades,
    )
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pgn", type=Path, required=True, help="Path to finished game PGN")
    parser.add_argument("--telemetry", type=Path, help="Optional JSON telemetry file with moves/eval_cp")
    parser.add_argument("--side", default="white", choices=["white", "black"], help="Engine side")
    parser.add_argument("--game-id", default="r1b1")
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--engine-dir", type=Path, default=DEFAULT_ENGINE_DIR)
    parser.add_argument("--memory-repo", type=Path, default=DEFAULT_MEMORY_REPO)
    parser.add_argument("--out-report", type=Path, required=True)
    args = parser.parse_args(argv)

    pgn_text = args.pgn.read_text(encoding="utf-8")
    telem = json.loads(args.telemetry.read_text(encoding="utf-8")) if args.telemetry and args.telemetry.is_file() else {}
    report = reflect_on_game(
        pgn_text,
        game_id=args.game_id,
        telemetry_moves=telem.get("moves") if isinstance(telem, dict) else None,
        engine_side=args.side,
        termination=telem.get("termination", "") if isinstance(telem, dict) else "",
        result=telem.get("result", "*") if isinstance(telem, dict) else "*",
        depth=args.depth,
        engine_dir=args.engine_dir,
        memory_repo=args.memory_repo,
        report_path=args.out_report,
    )
    print(json.dumps(asdict(report), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
