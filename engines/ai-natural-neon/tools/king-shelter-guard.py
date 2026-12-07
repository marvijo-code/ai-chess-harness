"""Flag candidate moves that allow immediate mate-in-1 or weaken back-rank shelter."""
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
