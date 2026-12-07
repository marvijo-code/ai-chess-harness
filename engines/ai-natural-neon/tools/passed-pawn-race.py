"""Track piece development in the opening and passed-pawn pushes in the endgame."""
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
