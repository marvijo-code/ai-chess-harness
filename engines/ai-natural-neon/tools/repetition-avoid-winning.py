"""Warn on threefold repetition or 50-move stall when ahead in material."""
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
