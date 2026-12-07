"""Detect candidate moves that walk into an immediate knight, pawn, or queen fork."""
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
