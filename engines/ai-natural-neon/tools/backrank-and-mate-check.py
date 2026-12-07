"""Check for immediate mate-in-1 threats and back-rank vulnerability.

Pure python-chess verification tool: reads {"fen", "moves", "side_to_move", "clocks"}
on stdin and emits AVOID lines for any legal move that allows immediate checkmate.
"""
import json
import sys

import chess

NAME = {
    chess.PAWN: "pawn",
    chess.KNIGHT: "knight",
    chess.BISHOP: "bishop",
    chess.ROOK: "rook",
    chess.QUEEN: "queen",
    chess.KING: "king",
}


def backrank_status(board: chess.Board, mine: chess.Color) -> str:
    ksq = board.king(mine)
    if ksq is None:
        return "king missing"
    home_rank = 0 if mine == chess.WHITE else 7
    if chess.square_rank(ksq) != home_rank:
        return "king off back rank"
    step_rank = 1 if mine == chess.WHITE else 6
    kf = chess.square_file(ksq)
    luft_squares = 0
    for df in (-1, 0, 1):
        nf = kf + df
        if 0 <= nf < 8:
            sq = chess.square(nf, step_rank)
            piece = board.piece_at(sq)
            if piece is None or piece.color != mine:
                if not board.is_attacked_by(not mine, sq):
                    luft_squares += 1
    opp_heavies = len(board.pieces(chess.ROOK, not mine)) + len(board.pieces(chess.QUEEN, not mine))
    if luft_squares == 0 and opp_heavies > 0:
        return f"back-rank vulnerable (no safe luft vs {opp_heavies} enemy heavy pieces)"
    return f"back-rank adequate ({luft_squares} safe luft squares)"


def threat_mate_in_1(board: chess.Board) -> str:
    if board.is_check():
        return ""
    probe = board.copy()
    probe.push(chess.Move.null())
    for opp_move in probe.legal_moves:
        probe.push(opp_move)
        is_mate = probe.is_checkmate()
        probe.pop()
        if is_mate:
            return probe.san(opp_move)
    return ""


def main() -> None:
    payload = json.load(sys.stdin)
    board = chess.Board(payload["fen"])
    mine = board.turn
    br = backrank_status(board, mine)
    current_threat = threat_mate_in_1(board)

    mate_blunders: dict[str, list[tuple[str, str]]] = {}
    safe_count = 0
    for move in board.legal_moves:
        san = board.san(move)
        board.push(move)
        opp_mate = ""
        for reply in board.legal_moves:
            board.push(reply)
            if board.is_checkmate():
                board.pop()
                opp_mate = board.san(reply)
                break
            board.pop()
        board.pop()
        if opp_mate:
            mate_blunders.setdefault(opp_mate, []).append((san, move.uci()))
        else:
            safe_count += 1

    if current_threat:
        print(f"URGENT: opponent threatens checkmate in 1 with {current_threat}; {br}.")
    else:
        print(f"No immediate mate-in-1 threat if left alone; {br}.")

    if not mate_blunders:
        print(f"All {safe_count} legal moves avoid immediate checkmate.")
        return

    print(f"{sum(len(v) for v in mate_blunders.values())} move(s) allow immediate checkmate:")
    for opp_mate, entries in sorted(mate_blunders.items()):
        sans = ", ".join(s for s, _ in entries[:6])
        ucis = " ".join(u for _, u in entries)
        print(f"  {sans}: allows checkmate by {opp_mate}")
        print(f"AVOID: {ucis} - allows immediate checkmate by {opp_mate}")


if __name__ == "__main__":
    main()
