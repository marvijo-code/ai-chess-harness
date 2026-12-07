"""Watch for knight/pawn/queen forks and absolute pins on high-value pieces.

Pure python-chess verification tool: reads {"fen", "moves", "side_to_move", "clocks"}
on stdin, reports active pins/fork dangers, and emits AVOID lines only when a move
allows an uncompensated checking fork that clearly loses material.
"""
import json
import sys

import chess

WORTH = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}
NAME = {
    chess.PAWN: "pawn",
    chess.KNIGHT: "knight",
    chess.BISHOP: "bishop",
    chess.ROOK: "rook",
    chess.QUEEN: "queen",
    chess.KING: "king",
}


def active_pins(board: chess.Board, mine: chess.Color) -> list[str]:
    pins: list[str] = []
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece is None or piece.color != mine or piece.piece_type == chess.KING:
            continue
        if board.is_pinned(mine, sq):
            pins.append(f"{NAME[piece.piece_type]} on {chess.square_name(sq)}")
    return pins


def find_checking_fork(board: chess.Board, mine: chess.Color, taken_worth: int) -> tuple[int, str]:
    """Detect if opponent has an immediate checking fork winning net material >= 3 pawns."""
    best_net = 0
    best_desc = ""
    for reply in board.legal_moves:
        mover = board.piece_at(reply.from_square)
        if mover is None or mover.piece_type not in (chess.KNIGHT, chess.PAWN, chess.QUEEN):
            continue
        captured = board.piece_at(reply.to_square)
        cap_val = WORTH[captured.piece_type] if captured else 0
        board.push(reply)
        if not board.is_check():
            board.pop()
            continue

        target_sq = reply.to_square
        # Can we capture the checking piece safely?
        our_capturers = board.attackers(mine, target_sq)
        can_take_cheap = False
        mover_val = WORTH[mover.piece_type]
        for cap_sq in our_capturers:
            cp = board.piece_at(cap_sq)
            if cp is None:
                continue
            if cp.piece_type == chess.KING and not board.is_attacked_by(not mine, target_sq):
                can_take_cheap = True
                break
            if cp.piece_type != chess.KING and not board.is_pinned(mine, cap_sq):
                if WORTH[cp.piece_type] <= mover_val or not board.is_attacked_by(not mine, target_sq):
                    can_take_cheap = True
                    break

        if can_take_cheap:
            board.pop()
            continue

        # Look for secondary high-value target attacked by the checking piece
        attacked_targets = board.attacks(target_sq)
        best_fork_val = 0
        best_fork_piece = ""
        for sq in attacked_targets:
            p = board.piece_at(sq)
            if p is None or p.color != mine or p.piece_type in (chess.KING, chess.PAWN):
                continue
            pval = WORTH[p.piece_type]
            # Even if defended, if mover is worth less or target is undefended, it is a real fork loss
            is_undefended = not board.is_attacked_by(mine, sq)
            gain = pval if is_undefended else max(0, pval - mover_val)
            if gain > best_fork_val:
                best_fork_val = gain
                best_fork_piece = f"{NAME[p.piece_type]} on {chess.square_name(sq)}"

        board.pop()
        total_loss = cap_val + best_fork_val - taken_worth
        if best_fork_val >= 3 and total_loss >= 3 and total_loss > best_net:
            best_net = total_loss
            best_desc = (
                f"allows {NAME[mover.piece_type]} check fork to {chess.square_name(target_sq)} "
                f"winning your {best_fork_piece} (loses about {total_loss} pawns)"
            )
    return best_net, best_desc


def main() -> None:
    payload = json.load(sys.stdin)
    board = chess.Board(payload["fen"])
    mine = board.turn
    pins = active_pins(board, mine)

    fork_flags: list[tuple[int, str, str, str]] = []
    for move in board.legal_moves:
        taken = board.piece_at(move.to_square)
        taken_worth = WORTH[taken.piece_type] if taken else 0
        san = board.san(move)
        board.push(move)
        net, desc = find_checking_fork(board, mine, taken_worth)
        board.pop()
        if net >= 3:
            fork_flags.append((net, san, move.uci(), desc))

    if pins:
        print("Pinned pieces right now: " + ", ".join(pins) + ".")
    else:
        print("No own pieces are currently pinned to your king.")

    if not fork_flags:
        print("Fork and pin watch: no immediate checking forks detected.")
        return

    fork_flags.sort(key=lambda item: -item[0])
    print(f"{len(fork_flags)} move(s) allow a checking fork losing material:")
    for _net, san, uci, desc in fork_flags[:6]:
        print(f"  {san}: {desc}")
    for _net, _san, uci, desc in fork_flags:
        print(f"AVOID: {uci} - {desc}")


if __name__ == "__main__":
    main()
