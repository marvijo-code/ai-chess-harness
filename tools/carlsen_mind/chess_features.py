"""Chess geometry, heuristics, blunder-induction, and tie-breaker feature extractors."""
from __future__ import annotations

import math
from typing import Any

import chess

PIECE_CP = {
    chess.PAWN: 100,
    chess.KNIGHT: 300,
    chess.BISHOP: 320,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

NON_PAWN_WEIGHT = {
    chess.PAWN: 0,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}

CENTER_4 = (chess.D4, chess.E4, chess.D5, chess.E5)
EXTENDED_CENTER = {
    chess.C3, chess.D3, chess.E3, chess.F3,
    chess.C4, chess.D4, chess.E4, chess.F4,
    chess.C5, chess.D5, chess.E5, chess.F5,
    chess.C6, chess.D6, chess.E6, chess.F6,
}


def non_pawn_material_total(board: chess.Board) -> int:
    total = 0
    for pt, w in NON_PAWN_WEIGHT.items():
        if w:
            total += w * (len(board.pieces(pt, chess.WHITE)) + len(board.pieces(pt, chess.BLACK)))
    return total


def is_endgame(board: chess.Board) -> bool:
    has_wq = bool(board.pieces(chess.QUEEN, chess.WHITE))
    has_bq = bool(board.pieces(chess.QUEEN, chess.BLACK))
    if not has_wq and not has_bq:
        return True
    return non_pawn_material_total(board) <= 24


def material_cp(board: chess.Board, color: chess.Color) -> int:
    return sum(val * len(board.pieces(pt, color)) for pt, val in PIECE_CP.items() if val)


def minor_imbalance_signature(board: chess.Board) -> tuple[int, int, int, int, int, int, int, int]:
    return (
        len(board.pieces(chess.QUEEN, chess.WHITE)),
        len(board.pieces(chess.ROOK, chess.WHITE)),
        len(board.pieces(chess.BISHOP, chess.WHITE)),
        len(board.pieces(chess.KNIGHT, chess.WHITE)),
        len(board.pieces(chess.QUEEN, chess.BLACK)),
        len(board.pieces(chess.ROOK, chess.BLACK)),
        len(board.pieces(chess.BISHOP, chess.BLACK)),
        len(board.pieces(chess.KNIGHT, chess.BLACK)),
    )


def has_asymmetric_imbalance(board: chess.Board) -> bool:
    wq = len(board.pieces(chess.QUEEN, chess.WHITE))
    wr = len(board.pieces(chess.ROOK, chess.WHITE))
    wb = len(board.pieces(chess.BISHOP, chess.WHITE))
    wn = len(board.pieces(chess.KNIGHT, chess.WHITE))
    bq = len(board.pieces(chess.QUEEN, chess.BLACK))
    br = len(board.pieces(chess.ROOK, chess.BLACK))
    bb = len(board.pieces(chess.BISHOP, chess.BLACK))
    bn = len(board.pieces(chess.KNIGHT, chess.BLACK))
    if (wq, wr, wb, wn) != (bq, br, bb, bn):
        return True
    # Opposite-colored bishops
    if wb == 1 and bb == 1:
        wsq = next(iter(board.pieces(chess.BISHOP, chess.WHITE)))
        bsq = next(iter(board.pieces(chess.BISHOP, chess.BLACK)))
        if ((chess.square_file(wsq) + chess.square_rank(wsq)) % 2) != (
            (chess.square_file(bsq) + chess.square_rank(bsq)) % 2
        ):
            return True
    return False


def king_centrality_score(board: chess.Board, color: chess.Color) -> float:
    ksq = board.king(color)
    if ksq is None:
        return 0.0
    kf = chess.square_file(ksq)
    kr = chess.square_rank(ksq)
    dist = min(abs(kf - cf) + abs(kr - cr) for cf, cr in ((3, 3), (4, 3), (3, 4), (4, 4)))
    adv = kr if color == chess.WHITE else (7 - kr)
    return (6.0 - dist) + 0.35 * adv


def king_ring_pressure(board: chess.Board, defender_color: chess.Color) -> int:
    ksq = board.king(defender_color)
    if ksq is None:
        return 0
    kf = chess.square_file(ksq)
    kr = chess.square_rank(ksq)
    attacker = not defender_color
    pressure = 0
    for df in (-1, 0, 1):
        for dr in (-1, 0, 1):
            nf, nr = kf + df, kr + dr
            if 0 <= nf <= 7 and 0 <= nr <= 7:
                sq = chess.square(nf, nr)
                if board.is_attacked_by(attacker, sq):
                    pressure += 1
    return pressure


def king_shield_intact(board: chess.Board, color: chess.Color) -> int:
    ksq = board.king(color)
    if ksq is None:
        return 0
    kf = chess.square_file(ksq)
    kr = chess.square_rank(ksq)
    forward = 1 if color == chess.WHITE else -1
    shield = 0
    pawns = board.pieces(chess.PAWN, color)
    for df in (-1, 0, 1):
        nf = kf + df
        nr = kr + forward
        if 0 <= nf <= 7 and 0 <= nr <= 7:
            if chess.square(nf, nr) in pawns:
                shield += 1
    return shield


def pawn_flaw_counts(board: chess.Board, color: chess.Color) -> tuple[int, int]:
    pawns = board.pieces(chess.PAWN, color)
    files = [0] * 8
    for sq in pawns:
        files[chess.square_file(sq)] += 1
    doubled = sum(max(0, c - 1) for c in files)
    isolated = 0
    for f in range(8):
        if files[f] > 0:
            left = files[f - 1] if f > 0 else 0
            right = files[f + 1] if f < 7 else 0
            if left == 0 and right == 0:
                isolated += files[f]
    return doubled, isolated


def count_capture_tension(board: chess.Board) -> int:
    """Count distinct squares where one side's pawn/piece currently attacks an enemy piece/pawn."""
    tensions = 0
    for color in (chess.WHITE, chess.BLACK):
        enemy = not color
        for sq in chess.SquareSet(board.occupied_co[enemy]):
            if board.piece_type_at(sq) == chess.KING:
                continue
            if board.is_attacked_by(color, sq):
                tensions += 1
    return tensions


def attacked_targets_count(board: chess.Board, attacker_color: chess.Color) -> int:
    """Count enemy pieces/pawns that are undefended or attacked by a lesser piece or overloaded."""
    enemy = not attacker_color
    targets = 0
    for sq in chess.SquareSet(board.occupied_co[enemy]):
        pt = board.piece_type_at(sq)
        if pt is None or pt == chess.KING:
            continue
        attackers = board.attackers(attacker_color, sq)
        if not attackers:
            continue
        defenders = board.attackers(enemy, sq)
        if not defenders:
            targets += 1
            continue
        min_atk_val = min(PIECE_CP[board.piece_type_at(a) or chess.PAWN] for a in attackers)
        if min_atk_val < PIECE_CP[pt] or len(attackers) > len(defenders):
            targets += 1
    return targets


def count_developed_minors(board: chess.Board, color: chess.Color) -> int:
    start_rank = 0 if color == chess.WHITE else 7
    count = 0
    for pt in (chess.KNIGHT, chess.BISHOP):
        for sq in board.pieces(pt, color):
            if chess.square_rank(sq) != start_rank:
                count += 1
    return count


def rook_file_score(board: chess.Board, color: chess.Color) -> int:
    own_pawns = board.pieces(chess.PAWN, color)
    enemy_pawns = board.pieces(chess.PAWN, not color)
    score = 0
    seventh = 6 if color == chess.WHITE else 1
    for sq in board.pieces(chess.ROOK, color):
        f = chess.square_file(sq)
        r = chess.square_rank(sq)
        own_on_file = any(chess.square_file(p) == f for p in own_pawns)
        enemy_on_file = any(chess.square_file(p) == f for p in enemy_pawns)
        if not own_on_file and not enemy_on_file:
            score += 2
        elif not own_on_file:
            score += 1
        if r == seventh:
            score += 2
    return score


def legal_mobility_for_side(board: chess.Board, color: chess.Color) -> int:
    if board.turn == color:
        return board.legal_moves.count()
    b = board.copy(stack=False)
    b.turn = color
    if b.is_valid():
        return b.legal_moves.count()
    return 0


def has_legal_queen_trade(board: chess.Board) -> bool:
    if not board.pieces(chess.QUEEN, board.turn) or not board.pieces(chess.QUEEN, not board.turn):
        return False
    for move in board.legal_moves:
        moving_pt = board.piece_type_at(move.from_square)
        captured_pt = board.piece_type_at(move.to_square)
        if moving_pt == chess.QUEEN and captured_pt == chess.QUEEN:
            return True
    return False


def detect_bracket_a_heuristics(
    board_before: chess.Board,
    move: chess.Move,
    board_after: chess.Board,
    carlsen_color: chess.Color,
    eval_before_cp: int,
    eval_after_cp: int,
    ply_idx: int,
) -> list[str]:
    """Detect measurable natural heuristics on a Carlsen move during edge-building."""
    # Only count moves that do not blunder away advantage
    if eval_after_cp - eval_before_cp < -35:
        return []

    hits: list[str] = []
    moving_pt = board_before.piece_type_at(move.from_square)
    captured_pt = board_before.piece_type_at(move.to_square)
    is_capture = board_before.is_capture(move)
    gives_check = board_after.is_check()
    endgame_now = is_endgame(board_before)
    from_file = chess.square_file(move.from_square)
    to_file = chess.square_file(move.to_square)
    to_rank = chess.square_rank(move.to_square)
    from_rank = chess.square_rank(move.from_square)

    # 1. Prophylactic king/pawn nudges (h3/a3/g3/Kh1/Kg1 etc. in non-endgame, quiet)
    if (
        not endgame_now
        and not is_capture
        and not gives_check
        and not board_before.is_castling(move)
        and ply_idx >= 8
    ):
        if moving_pt == chess.PAWN and from_file in (0, 1, 6, 7):
            rel_to = to_rank if carlsen_color == chess.WHITE else (7 - to_rank)
            if rel_to in (2, 3) and abs(to_rank - from_rank) == 1:
                hits.append("prophylactic_king_pawn_nudge")
        elif moving_pt == chess.KING:
            rel_to = to_rank if carlsen_color == chess.WHITE else (7 - to_rank)
            if rel_to == 0:
                hits.append("prophylactic_king_pawn_nudge")

    # 2. Endgame king activity
    if endgame_now and moving_pt == chess.KING:
        if king_centrality_score(board_after, carlsen_color) > king_centrality_score(board_before, carlsen_color) + 0.25:
            hits.append("endgame_king_activation")

    # 3. Flank pawn probe (a/b/g/h pawn push forward to 4th/5th/6th rank)
    if moving_pt == chess.PAWN and not is_capture and from_file in (0, 1, 6, 7):
        rel_to = to_rank if carlsen_color == chess.WHITE else (7 - to_rank)
        if rel_to >= 3:
            hits.append("flank_pawn_probe")

    # 4. Space gain / central clamp
    if not is_capture:
        if moving_pt == chess.PAWN and to_file in (2, 3, 4, 5):
            rel_to = to_rank if carlsen_color == chess.WHITE else (7 - to_rank)
            if rel_to >= 3:
                hits.append("space_gain_central_clamp")
        elif moving_pt in (chess.KNIGHT, chess.BISHOP) and move.to_square in EXTENDED_CENTER:
            rel_to = to_rank if carlsen_color == chess.WHITE else (7 - to_rank)
            if rel_to >= 3:
                hits.append("space_gain_central_clamp")

    # 5. Piece coordination / regrouping
    if not is_capture and not gives_check:
        if moving_pt == chess.ROOK and rook_file_score(board_after, carlsen_color) > rook_file_score(board_before, carlsen_color):
            hits.append("piece_coordination_regroup")
        elif moving_pt in (chess.KNIGHT, chess.BISHOP):
            rel_from = from_rank if carlsen_color == chess.WHITE else (7 - from_rank)
            rel_to = to_rank if carlsen_color == chess.WHITE else (7 - to_rank)
            if rel_from >= 2 and move.to_square in EXTENDED_CENTER and rel_to != rel_from:
                hits.append("piece_coordination_regroup")

    # 6. Keeping vs trading queens
    if has_legal_queen_trade(board_before):
        traded_q = moving_pt == chess.QUEEN and captured_pt == chess.QUEEN
        if traded_q and eval_before_cp >= 40:
            hits.append("queen_trade_simplification")
        elif not traded_q and -60 <= eval_before_cp <= 150:
            hits.append("queen_keep_complexity")

    # 7. Minor piece imbalance trade (e.g., B for N or creating bishop pair edge)
    if is_capture and moving_pt in (chess.BISHOP, chess.KNIGHT) and captured_pt in (chess.BISHOP, chess.KNIGHT):
        if moving_pt != captured_pt:
            hits.append("minor_piece_imbalance_trade")

    # 8. Pawn-structure micro-decision (damaging enemy structure or advancing passed/connected pawns)
    opp_before = pawn_flaw_counts(board_before, not carlsen_color)
    opp_after = pawn_flaw_counts(board_after, not carlsen_color)
    if sum(opp_after) > sum(opp_before):
        hits.append("pawn_structure_micro_damage")

    # 9. Move-order flexibility (delaying castling or preserving capture tension when a capture exists)
    if not is_capture and not board_before.is_castling(move) and ply_idx <= 28:
        if board_before.has_castling_rights(carlsen_color) and any(board_before.is_castling(m) for m in board_before.legal_moves):
            hits.append("move_order_flexibility_delay_castle")
        elif count_capture_tension(board_before) > 0 and count_capture_tension(board_after) >= count_capture_tension(board_before):
            hits.append("move_order_flexibility_keep_tension")

    return list(dict.fromkeys(hits))


def detect_bracket_b_causes(
    window_states: list[dict[str, Any]],
    carlsen_color: chess.Color,
    opp_clock_sec: float | None,
    carlsen_clock_sec: float | None,
    time_class: str,
) -> list[str]:
    """Classify why opponent blundered using 3..10 plies before the blunder."""
    if not window_states:
        return []
    causes: list[str] = []
    pre = window_states[-1]
    pre_board: chess.Board = pre["board"]

    # 1. long_equal_endgame_grind (>= 12 plies in equal |eval| <= 80 cp endgame, or all available >=8 if short window, wait: we pass full history slice!)
    # Caller can pass extended_states or precomputed consecutive equal endgame plies
    if pre.get("consec_equal_endgame_plies", 0) >= 12:
        causes.append("long_equal_endgame_grind")

    # 2. multi_threat_overload (>= 2 simultaneous targets/threats on preceding move)
    targets = attacked_targets_count(pre_board, carlsen_color)
    if targets >= 2 or (targets >= 1 and pre_board.is_check()):
        causes.append("multi_threat_overload")

    # 3. unresolved_tension_patience (capture tension maintained >= 3 plies before crack)
    recent_tensions = [s["capture_tension"] for s in window_states[-4:]]
    if len(recent_tensions) >= 3 and sum(1 for t in recent_tensions if t >= 1) >= 3:
        causes.append("unresolved_tension_patience")

    # 4. time_pressure_squeeze
    if opp_clock_sec is not None:
        thresh = 180.0 if time_class == "classical" else (60.0 if time_class in ("rapid", "blitz") else 25.0)
        if opp_clock_sec <= thresh or (carlsen_clock_sec is not None and opp_clock_sec < 0.45 * max(1.0, carlsen_clock_sec) and opp_clock_sec < 300.0):
            causes.append("time_pressure_squeeze")

    # 5. king_safety_anxiety
    opp_color = not carlsen_color
    queens_on = bool(pre_board.pieces(chess.QUEEN, carlsen_color))
    opp_shield = king_shield_intact(pre_board, opp_color)
    ring_press = king_ring_pressure(pre_board, opp_color)
    if (queens_on and opp_shield <= 1 and ring_press >= 2) or ring_press >= 3:
        causes.append("king_safety_anxiety")

    # 6. mobility_bind_squeeze (opponent legal moves squeezed downward over prior >= 4 plies)
    mob_series = [s["opp_mobility"] for s in window_states[-6:]]
    if len(mob_series) >= 4:
        first_m = mob_series[0]
        last_m = mob_series[-1]
        if first_m >= 12 and (first_m - last_m >= 6 or last_m <= first_m * 0.72):
            causes.append("mobility_bind_squeeze")

    # 7. quiet_waiting_impatience (Carlsen played a quiet non-capture, non-check improving move right before blunder)
    last_carlsen = next((s for s in reversed(window_states) if s.get("mover_is_carlsen")), None)
    if last_carlsen is not None:
        if not last_carlsen.get("is_capture") and not last_carlsen.get("is_check") and not last_carlsen.get("is_pawn_break"):
            causes.append("quiet_waiting_impatience")

    # 8. asymmetric_imbalance_complexity
    if has_asymmetric_imbalance(pre_board):
        causes.append("asymmetric_imbalance_complexity")

    return list(dict.fromkeys(causes))


def describe_candidate_move(
    board: chess.Board,
    move: chess.Move,
    carlsen_color: chess.Color,
    ply_idx: int,
) -> set[str]:
    """Compute atomic descriptor tags for a candidate move M in position board."""
    tags: set[str] = set()
    moving_pt = board.piece_type_at(move.from_square)
    captured_pt = board.piece_type_at(move.to_square)
    is_cap = board.is_capture(move)
    is_castle = board.is_castling(move)
    from_file = chess.square_file(move.from_square)
    from_rank = chess.square_rank(move.from_square)
    to_file = chess.square_file(move.to_square)
    to_rank = chess.square_rank(move.to_square)
    start_rank = 0 if carlsen_color == chess.WHITE else 7
    rel_from = from_rank if carlsen_color == chess.WHITE else (7 - from_rank)
    rel_to = to_rank if carlsen_color == chess.WHITE else (7 - to_rank)

    board_after = board.copy(stack=False)
    board_after.push(move)
    gives_check = board_after.is_check()

    if is_cap:
        tags.add("capture")
    else:
        tags.add("quiet")
    if gives_check:
        tags.add("check")
    if is_castle:
        tags.add("castle_now")

    if moving_pt == chess.KNIGHT and from_rank == start_rank and not is_cap:
        tags.add("knight_dev")
    if moving_pt == chess.BISHOP and from_rank == start_rank and not is_cap:
        tags.add("bishop_dev")
    if moving_pt in (chess.KNIGHT, chess.BISHOP) and from_rank == start_rank:
        tags.add("developing")

    if moving_pt == chess.PAWN and not is_cap:
        if from_file in (0, 1, 6, 7):
            tags.add("flank_pawn_push")
        elif from_file in (2, 3, 4, 5):
            tags.add("central_pawn_push")
        if from_file in (0, 6, 7) and rel_to in (2, 3) and abs(to_rank - from_rank) == 1 and not gives_check:
            tags.add("quiet_prophylaxis")

    if moving_pt == chess.KING and not is_castle and not is_cap and not gives_check:
        if is_endgame(board):
            if king_centrality_score(board_after, carlsen_color) > king_centrality_score(board, carlsen_color):
                tags.add("king_activity")
        elif rel_to == 0:
            tags.add("quiet_prophylaxis")

    if is_endgame(board) and moving_pt == chess.PAWN:
        tags.add("pawn_push_endgame")
    if is_endgame(board) and is_cap and captured_pt == chess.PAWN:
        tags.add("pawn_grab")

    # Tension
    t_before = count_capture_tension(board)
    t_after = count_capture_tension(board_after)
    if is_cap:
        tags.add("resolves_tension")
    elif t_before > 0 and t_after >= t_before:
        tags.add("keep_tension")

    # Queen trade vs keep
    if has_legal_queen_trade(board):
        if moving_pt == chess.QUEEN and captured_pt == chess.QUEEN:
            tags.add("trade_queens")
        else:
            tags.add("keep_queens")

    # Rook centralization / open file
    if moving_pt == chess.ROOK and not is_cap:
        if rook_file_score(board_after, carlsen_color) >= rook_file_score(board, carlsen_color) and to_file in (2, 3, 4, 5):
            tags.add("centralize_rook")

    # Pawn flaw vs activity
    flaws_before = sum(pawn_flaw_counts(board, carlsen_color))
    flaws_after = sum(pawn_flaw_counts(board_after, carlsen_color))
    if flaws_after > flaws_before:
        tags.add("accept_pawn_flaw")
    else:
        tags.add("keep_clean_pawns")

    # Minor imbalance trade
    if is_cap and moving_pt in (chess.BISHOP, chess.KNIGHT) and captured_pt in (chess.BISHOP, chess.KNIGHT) and moving_pt != captured_pt:
        tags.add("trade_minor_imbalance")

    # Regroup retreat vs forward commit
    if moving_pt in (chess.KNIGHT, chess.BISHOP, chess.QUEEN) and not is_cap and not is_castle:
        if rel_to < rel_from and from_rank != start_rank:
            tags.add("retreat_regroup")
        elif rel_to > rel_from:
            tags.add("forward_commit")

    # Delay castling
    if not is_castle and ply_idx <= 28 and any(board.is_castling(m) for m in board.legal_moves):
        tags.add("delay_castle")

    return tags


NAMED_TIEBREAKERS: list[tuple[str, str, str, str]] = [
    ("knight_dev_vs_bishop_dev", "knight_dev", "bishop_dev", "Develop knight before bishop when eval is equal"),
    ("quiet_prophylaxis_vs_developing", "quiet_prophylaxis", "developing", "Play quiet prophylaxis before finishing development"),
    ("keep_tension_vs_capture", "keep_tension", "capture", "Maintain board tension rather than releasing with a capture"),
    ("keep_queens_vs_trade_queens", "keep_queens", "trade_queens", "Keep queens on the board rather than simplifying"),
    ("trade_queens_vs_keep_queens", "trade_queens", "keep_queens", "Trade queens to simplify into an endgame"),
    ("flank_pawn_probe_vs_central", "flank_pawn_push", "central_pawn_push", "Probe with a flank pawn (a/b/g/h) instead of central pawn"),
    ("king_activity_vs_pawn_grab", "king_activity", "pawn_grab", "Activate the king in the endgame over grabbing a pawn"),
    ("king_activity_vs_pawn_push", "king_activity", "pawn_push_endgame", "Activate the endgame king before pushing pawns"),
    ("delay_castle_vs_castle_now", "delay_castle", "castle_now", "Delay castling to retain king/rook flexibility"),
    ("castle_now_vs_delay_castle", "castle_now", "delay_castle", "Castle immediately rather than delaying"),
    ("centralize_rook_vs_pawn_push", "centralize_rook", "central_pawn_push", "Centralize or activate a rook instead of pushing central pawns"),
    ("accept_pawn_flaw_for_activity", "accept_pawn_flaw", "keep_clean_pawns", "Accept doubled/isolated pawn structure for piece activity"),
    ("trade_into_minor_imbalance", "trade_minor_imbalance", "quiet", "Create a bishop-vs-knight minor piece imbalance"),
    ("regroup_retreat_vs_forward_commit", "retreat_regroup", "forward_commit", "Retreat/regroup an already-developed piece instead of pushing forward"),
]

# Asymmetric pairs for open-ended discovery (avoid trivial opposites like quiet vs capture already covered)
DISCOVERY_ATOMS = (
    "knight_dev",
    "bishop_dev",
    "quiet_prophylaxis",
    "flank_pawn_push",
    "central_pawn_push",
    "keep_tension",
    "resolves_tension",
    "keep_queens",
    "trade_queens",
    "king_activity",
    "centralize_rook",
    "accept_pawn_flaw",
    "trade_minor_imbalance",
    "retreat_regroup",
    "forward_commit",
    "delay_castle",
    "castle_now",
    "check",
)


def extract_tiebreakers(
    tags_chosen: set[str],
    tags_other: set[str],
) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """
    Return:
      - named_events: list of (key, direction) where direction is +1 if chosen matched A over B, -1 if reverse
      - open_events: list of ("<fa>_vs_<fb>", +1) / ("<fb>_vs_<fa>", -1) for open-ended pairwise discovery
    """
    named_events: list[tuple[str, int]] = []
    for key, req_a, req_b, _desc in NAMED_TIEBREAKERS:
        if req_a in tags_chosen and req_b in tags_other and req_a not in tags_other and req_b not in tags_chosen:
            named_events.append((key, 1))
        elif req_b in tags_chosen and req_a in tags_other and req_b not in tags_other and req_a not in tags_chosen:
            named_events.append((key, -1))

    open_events: list[tuple[str, int]] = []
    for fa in DISCOVERY_ATOMS:
        if fa not in tags_chosen or fa in tags_other:
            continue
        for fb in DISCOVERY_ATOMS:
            if fa == fb or fb not in tags_other or fb in tags_chosen:
                continue
            # Canonical alphabetical orientation so we track (k vs n-k) cleanly
            if fa < fb:
                open_events.append((f"{fa}_vs_{fb}", 1))
            else:
                open_events.append((f"{fb}_vs_{fa}", -1))

    return named_events, open_events


def binomial_z_score(k: int, n: int) -> float:
    if n <= 0:
        return 0.0
    return (k - 0.5 * n) / math.sqrt(0.25 * n)
