"""Check candidate moves that leave own queen or high-value pieces undefended."""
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
