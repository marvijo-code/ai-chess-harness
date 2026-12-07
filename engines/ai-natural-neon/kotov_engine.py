"""Kotov Neural Tree of Analysis engine (v5) for ai_natural_neon.

Implements Alexander Kotov's "Think Like a Grandmaster" (1971) methodology:
1. 1-node neural intuition query (Lc0 LD2 policy + value).
2. Candidate move selection: top K policy moves covering >= 85% mass plus
   immediate mate/forcing tactical moves (never brute-force over all moves).
3. Two-stage selective Tree of Analysis with negamax alpha-beta pruning,
   refutation-first reply ordering, per-search transposition table, real
   neural-miss node-budget accounting, and SEE + queen-promotion quiescence.
4. Blunder / refutation gate using engines/ai-natural-neon/tools/*.py.
5. Scannable human-readable Kotov thinking trace compatible with marvijo.com/ai-chess.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Sequence

import chess

from neural_oracle import NeuralOracle, OracleEval, position_cache_key

PIECE_CP = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

_SEE_CP = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}

_SEE_ORDER = {
    chess.PAWN: 1,
    chess.KNIGHT: 2,
    chess.BISHOP: 3,
    chess.ROOK: 4,
    chess.QUEEN: 5,
    chess.KING: 6,
}


@dataclass(frozen=True)
class KotovConfig:
    """Configuration for Kotov selective Tree of Analysis."""

    candidates_k: int = 4
    max_depth: int = 6
    max_nodes: int = 240
    reply_branch_ply1: int = 3
    reply_branch_deep: int = 2
    quiescence_plies: int = 2
    cum_policy_mass: float = 0.85
    avoid_rep_threshold_cp: int = 120
    fast_path_prior: float = 0.88

    @classmethod
    def from_env(cls) -> "KotovConfig":
        def _int_env(name: str, default: int, lo: int, hi: int) -> int:
            raw = os.environ.get(name, "").strip()
            if not raw:
                return default
            try:
                return max(lo, min(hi, int(raw)))
            except ValueError:
                return default

        return cls(
            candidates_k=_int_env("NEON_KOTOV_CANDIDATES", 4, 2, 6),
            max_depth=_int_env("NEON_KOTOV_DEPTH", 6, 1, 8),
            max_nodes=_int_env("NEON_KOTOV_MAX_NODES", 240, 16, 1000),
        )


@dataclass
class CandidateAnalysis:
    """Analyzed root candidate move and its concrete Kotov variation."""

    uci: str
    san: str
    prior: float
    score_cp: int
    mate: int | None
    pv_uci: list[str]
    pv_san: str
    status: str  # BEST, OK, or REFUTED by ...
    refuted_by: str = ""
    nodes_spent: int = 0


@dataclass
class KotovResult:
    """Complete move decision and human-readable Kotov thinking trace."""

    chosen_uci: str
    chosen_san: str
    eval_cp: int
    mate: int | None
    depth: int
    nodes: int
    elapsed_ms: int
    pv_uci: list[str]
    pv_san: str
    root_eval: OracleEval
    candidates: list[CandidateAnalysis] = field(default_factory=list)
    trace: str = ""
    comment: str = ""
    ab_cutoffs: int = 0
    cache_hits: int = 0
    tree_visits: int = 0


@dataclass
class _TTEntry:
    depth: int
    score: int
    mate: int | None
    flag: str  # EXACT, LOWER, UPPER
    best_move: str | None
    pv: list[str]


def format_score(cp: int, mate: int | None) -> str:
    """Format side-to-move score as +M<n> / -M<n> or +<cp> cp."""
    if mate is not None and mate != 0:
        return f"+M{abs(mate)}" if mate > 0 else f"-M{abs(mate)}"
    return f"{cp:+d} cp"


def _pv_to_san(board: chess.Board, pv_uci: Sequence[str], limit: int = 8) -> str:
    scratch = board.copy(stack=False)
    sans: list[str] = []
    for uci in pv_uci[:limit]:
        try:
            mv = chess.Move.from_uci(uci)
        except ValueError:
            break
        if mv not in scratch.legal_moves:
            break
        sans.append(scratch.san(mv))
        scratch.push(mv)
    return " ".join(sans) if sans else " ".join(pv_uci[:limit])


def _material_eval_cp(board: chess.Board) -> int:
    score = 0
    for piece in board.piece_map().values():
        val = PIECE_CP[piece.piece_type]
        score += val if piece.color == board.turn else -val
    return score


def see_capture_cp(board: chess.Board, move: chess.Move) -> int:
    """Return Static Exchange Evaluation gain in centipawns for `move`."""
    is_ep = board.is_en_passant(move)
    victim = board.piece_at(move.to_square)
    if victim is None and not is_ep and move.promotion is None:
        return 0

    gain0 = PIECE_CP[chess.PAWN] if is_ep else (PIECE_CP[victim.piece_type] if victim else 0)
    promo_delta = (PIECE_CP[move.promotion] - PIECE_CP[chess.PAWN]) if move.promotion else 0

    scratch = board.copy(stack=False)
    mover = scratch.remove_piece_at(move.from_square)
    if mover is None:
        return 0
    if is_ep:
        ep_sq = chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square))
        scratch.remove_piece_at(ep_sq)

    placed_type = move.promotion if move.promotion else mover.piece_type
    scratch.set_piece_at(move.to_square, chess.Piece(placed_type, mover.color))

    gains = [gain0 + promo_delta]
    piece_on_sq_val = _SEE_CP[placed_type]
    side = not board.turn
    sq = move.to_square

    for _ in range(30):
        attackers = scratch.attackers(side, sq)
        if not attackers:
            break
        best_sq = None
        best_rank = 99
        for att_sq in attackers:
            p = scratch.piece_at(att_sq)
            if p is None:
                continue
            rank = _SEE_ORDER[p.piece_type]
            if rank < best_rank:
                best_rank = rank
                best_sq = att_sq
                if p.piece_type == chess.PAWN:
                    break
        if best_sq is None:
            break
        att_piece = scratch.piece_at(best_sq)
        if att_piece is None:
            break
        if att_piece.piece_type == chess.KING and scratch.attackers(not side, sq):
            # King cannot legally recapture onto a defended square.
            break

        scratch.remove_piece_at(best_sq)
        gains.append(piece_on_sq_val - gains[-1])
        if att_piece.piece_type == chess.KING:
            break
        scratch.set_piece_at(sq, chess.Piece(att_piece.piece_type, side))
        piece_on_sq_val = _SEE_CP[att_piece.piece_type]
        side = not side

    for idx in range(len(gains) - 1, 0, -1):
        gains[idx - 1] = -max(-gains[idx - 1], gains[idx])
    return gains[0]


def _is_winning_capture(board: chess.Board, move: chess.Move) -> int:
    """Return SEE gain in cp if move is a winning capture or promotion, else 0."""
    if not board.is_capture(move) and move.promotion != chess.QUEEN:
        return 0
    see = see_capture_cp(board, move)
    return see if see > 0 else 0


def _endgame_progress_bonus_cp(board: chess.Board, side: chess.Color) -> int:
    """Tiny tie-break (0..15 cp) for advancing passed pawns and restricting enemy king."""
    enemy = not side
    enemy_king_sq = board.king(enemy)
    friendly_king_sq = board.king(side)

    bonus = 0
    enemy_pawns = board.pieces(chess.PAWN, enemy)
    for sq in board.pieces(chess.PAWN, side):
        file_idx = chess.square_file(sq)
        rank_idx = chess.square_rank(sq)
        rel_rank = rank_idx if side == chess.WHITE else (7 - rank_idx)
        is_passed = True
        for ep_sq in enemy_pawns:
            if abs(chess.square_file(ep_sq) - file_idx) <= 1:
                ep_rank = chess.square_rank(ep_sq)
                if (side == chess.WHITE and ep_rank > rank_idx) or (
                    side == chess.BLACK and ep_rank < rank_idx
                ):
                    is_passed = False
                    break
        if is_passed and rel_rank >= 3:
            bonus += min(5, rel_rank - 2)

    if enemy_king_sq is not None:
        ek_f = chess.square_file(enemy_king_sq)
        ek_r = chess.square_rank(enemy_king_sq)
        edge_dist = max(abs(ek_f - 3.5), abs(ek_r - 3.5))
        if edge_dist >= 2.0:
            bonus += 3 if edge_dist >= 3.0 else 1
        if friendly_king_sq is not None:
            fk_f = chess.square_file(friendly_king_sq)
            fk_r = chess.square_rank(friendly_king_sq)
            king_dist = abs(ek_f - fk_f) + abs(ek_r - fk_r)
            if king_dist <= 4:
                bonus += 2
        if board.turn == enemy:
            mob = 0
            for mv in board.legal_moves:
                if mv.from_square == enemy_king_sq:
                    mob += 1
            if mob <= 3:
                bonus += 3 - mob

    return max(0, min(15, bonus))


def _apply_endgame_tiebreak(board: chess.Board, value_cp: int, mate: int | None) -> int:
    """Apply symmetric +/-15 cp max progress tie-break when one side is clearly winning."""
    if mate is not None:
        return value_cp
    if value_cp >= 350:
        return min(9900, value_cp + _endgame_progress_bonus_cp(board, board.turn))
    if value_cp <= -350:
        return max(-9900, value_cp - _endgame_progress_bonus_cp(board, not board.turn))
    return value_cp


def _find_immediate_mate_in_1(board: chess.Board) -> chess.Move | None:
    """Check only checking moves (fast) for an immediate checkmate in 1."""
    for mv in board.legal_moves:
        if not board.gives_check(mv):
            continue
        board.push(mv)
        is_mate = board.is_checkmate()
        board.pop()
        if is_mate:
            return mv
    return None


def _forcing_tactical_moves(
    board: chess.Board,
    policy: dict[str, float],
    *,
    last_to_square: int | None = None,
    limit: int = 2,
) -> list[chess.Move]:
    """Return top forcing moves (promotions, winning/equal SEE captures, safe checks)."""
    scored: list[tuple[int, float, chess.Move]] = []
    for mv in board.legal_moves:
        if board.is_capture(mv) or mv.promotion == chess.QUEEN:
            see = see_capture_cp(board, mv)
            is_recapture = last_to_square is not None and mv.to_square == last_to_square
            if see > 0 or mv.promotion == chess.QUEEN or (is_recapture and see >= 0):
                bonus = max(0, see) + (150 if is_recapture else 0) + (80 if board.gives_check(mv) else 0)
                scored.append((bonus, policy.get(mv.uci(), 0.0), mv))

    if len(scored) < limit:
        for mv in board.legal_moves:
            if board.is_capture(mv) or mv.promotion == chess.QUEEN:
                continue
            if board.gives_check(mv):
                attacker = board.piece_at(mv.from_square)
                att_cp = PIECE_CP[attacker.piece_type] if attacker else 300
                attacked = board.is_attacked_by(not board.turn, mv.to_square)
                defended = board.is_attacked_by(board.turn, mv.to_square)
                if not attacked or defended or att_cp <= 100:
                    scored.append((90, policy.get(mv.uci(), 0.0), mv))

    scored.sort(key=lambda item: (item[0], item[1], item[2].uci()), reverse=True)
    out: list[chess.Move] = []
    seen: set[str] = set()
    for _, _, mv in scored:
        u = mv.uci()
        if u not in seen:
            seen.add(u)
            out.append(mv)
            if len(out) >= limit:
                break
    return out


def select_kotov_candidates(
    board: chess.Board,
    root_eval: OracleEval,
    cfg: KotovConfig,
) -> list[tuple[chess.Move, float]]:
    """Kotov Rule 1: select top K policy candidates (>=85% mass) plus critical forcing moves."""
    legal = list(board.legal_moves)
    if not legal:
        return []
    legal_by_uci = {mv.uci(): mv for mv in legal}
    total_mass = sum(max(0.0, root_eval.policy.get(u, 0.0)) for u in legal_by_uci)
    denom = total_mass if total_mass > 1e-6 else 1.0

    ranked = sorted(
        legal,
        key=lambda mv: (root_eval.policy.get(mv.uci(), 0.0), mv.uci()),
        reverse=True,
    )

    k_cap = max(2, min(6, cfg.candidates_k))
    selected: list[tuple[chess.Move, float]] = []
    selected_ucis: set[str] = set()
    cum_mass = 0.0
    min_keep = min(2, len(ranked))

    for mv in ranked:
        u = mv.uci()
        prior = max(0.0, root_eval.policy.get(u, 0.0))
        selected.append((mv, prior))
        selected_ucis.add(u)
        cum_mass += prior / denom
        if len(selected) >= k_cap:
            break
        if len(selected) >= min_keep and cum_mass >= cfg.cum_policy_mass:
            break

    mate_mv = _find_immediate_mate_in_1(board)
    if mate_mv is not None and mate_mv.uci() not in selected_ucis:
        selected.append((mate_mv, root_eval.policy.get(mate_mv.uci(), 0.0)))
        selected_ucis.add(mate_mv.uci())

    forcing = _forcing_tactical_moves(board, root_eval.policy, limit=2)
    extra_added = 0
    for mv in forcing:
        u = mv.uci()
        if u not in selected_ucis:
            selected.append((mv, root_eval.policy.get(u, 0.0)))
            selected_ucis.add(u)
            extra_added += 1
            if extra_added >= 2:
                break

    return selected


def _select_reply_moves(
    board: chess.Board,
    ev: OracleEval,
    *,
    ply: int,
    cfg: KotovConfig,
    last_to_square: int | None,
    tt_move_uci: str | None = None,
) -> list[chess.Move]:
    """Select and order narrow human replies best-first at an internal Kotov node."""
    legal = list(board.legal_moves)
    if not legal:
        return []
    legal_by_uci = {mv.uci(): mv for mv in legal}

    branch_limit = cfg.reply_branch_ply1 if ply <= 1 else cfg.reply_branch_deep
    branch_limit = max(1, branch_limit)

    ranked = sorted(
        legal,
        key=lambda mv: (ev.policy.get(mv.uci(), 0.0), mv.uci()),
        reverse=True,
    )

    pool: list[chess.Move] = []
    seen: set[str] = set()

    mate_mv = _find_immediate_mate_in_1(board)
    if mate_mv is not None:
        pool.append(mate_mv)
        seen.add(mate_mv.uci())

    if tt_move_uci and tt_move_uci in legal_by_uci and tt_move_uci not in seen:
        pool.append(legal_by_uci[tt_move_uci])
        seen.add(tt_move_uci)

    forcing = _forcing_tactical_moves(
        board,
        ev.policy,
        last_to_square=last_to_square,
        limit=2 if ply <= 1 else 1,
    )
    for mv in forcing:
        u = mv.uci()
        if u not in seen:
            pool.append(mv)
            seen.add(u)

    max_total = branch_limit + (1 if ply <= 1 else 0)
    for mv in ranked:
        if len(pool) >= max_total:
            break
        u = mv.uci()
        if u not in seen:
            pool.append(mv)
            seen.add(u)

    # Order selected replies best-first for early alpha-beta cutoffs:
    # immediate mate -> TT/PV move -> winning captures/promotions -> policy prior.
    mate_uci = mate_mv.uci() if mate_mv is not None else None

    def _order_key(mv: chess.Move) -> tuple[int, int, float, str]:
        u = mv.uci()
        if u == mate_uci:
            tier = 4
        elif tt_move_uci and u == tt_move_uci:
            tier = 3
        elif mv.promotion == chess.QUEEN or see_capture_cp(board, mv) > 0:
            tier = 2
        elif (last_to_square is not None and mv.to_square == last_to_square) or board.gives_check(mv):
            tier = 1
        else:
            tier = 0
        see_val = see_capture_cp(board, mv) if (board.is_capture(mv) or mv.promotion) else 0
        return (tier, see_val, ev.policy.get(u, 0.0), u)

    pool.sort(key=_order_key, reverse=True)
    return pool[:max_total]


class _TreeBudget:
    def __init__(
        self,
        max_nodes: int,
        deadline_mono: float,
        stop_event: threading.Event | None,
        initial_nodes: int = 0,
    ) -> None:
        self.max_nodes = max_nodes
        self.max_tree_visits = max(max_nodes * 8, 800)
        self.deadline_mono = deadline_mono
        self.stop_event = stop_event
        self.nodes_used = initial_nodes
        self.tree_visits = 0
        self.ab_cutoffs = 0
        self.tt_hits = 0
        self.cache_hits = 0

    def exhausted(self, branch_cap: int | None = None) -> bool:
        if self.stop_event is not None and self.stop_event.is_set():
            return True
        if time.monotonic() >= self.deadline_mono:
            return True
        if self.nodes_used >= self.max_nodes:
            return True
        if self.tree_visits >= self.max_tree_visits:
            return True
        if branch_cap is not None and self.nodes_used >= branch_cap:
            return True
        return False


def _query_oracle(board: chess.Board, oracle: NeuralOracle, budget: _TreeBudget) -> OracleEval:
    """Evaluate `board` via oracle, consuming nodes_used ONLY on real cache misses."""
    misses_before = getattr(oracle, "cache_misses", None)
    hits_before = getattr(oracle, "cache_hits", None)
    ev = oracle.evaluate(board)
    budget.tree_visits += 1
    if isinstance(misses_before, int):
        budget.nodes_used += max(0, oracle.cache_misses - misses_before)
        if isinstance(hits_before, int):
            budget.cache_hits += max(0, oracle.cache_hits - hits_before)
    else:
        budget.nodes_used += 1
    return ev


def _exhausted_leaf_eval(
    board: chess.Board,
    oracle: NeuralOracle,
    ply_from_root: int,
) -> tuple[int, int | None, list[str]]:
    """Zero-neural-cost tactical leaf evaluation when budget is exhausted."""
    mate_mv = _find_immediate_mate_in_1(board)
    if mate_mv is not None:
        mate_plies = max(1, (ply_from_root + 2) // 2)
        return 10000 - (ply_from_root + 1), mate_plies, [mate_mv.uci()]

    peek_fn = getattr(oracle, "peek_cached", None)
    cached = peek_fn(board) if callable(peek_fn) else None
    if cached is not None:
        return _apply_endgame_tiebreak(board, cached.value_cp, cached.mate), cached.mate, []

    mat_cp = _material_eval_cp(board)
    best_see = 0
    if not board.is_check():
        for mv in board.legal_moves:
            if board.is_capture(mv) or mv.promotion == chess.QUEEN:
                see = see_capture_cp(board, mv)
                if see > best_see:
                    best_see = see
    return _apply_endgame_tiebreak(board, mat_cp + best_see, None), None, []


def _tactical_quiescence(
    board: chess.Board,
    oracle: NeuralOracle,
    budget: _TreeBudget,
    *,
    q_plies_left: int,
    ply_from_root: int,
    last_to_square: int | None,
    branch_cap: int,
    alpha: int = -10001,
    beta: int = 10001,
) -> tuple[int, int | None, list[str]]:
    """Resolve up to q_plies_left plies of checks, promotions, and SEE>=0 captures with alpha-beta."""
    if board.is_checkmate():
        mate_plies = max(1, (ply_from_root + 1) // 2)
        return -10000 + ply_from_root, -mate_plies, []
    if board.is_stalemate() or board.is_insufficient_material():
        return 0, None, []

    mate_mv = _find_immediate_mate_in_1(board)
    if mate_mv is not None:
        mate_plies = max(1, (ply_from_root + 2) // 2)
        return 10000 - (ply_from_root + 1), mate_plies, [mate_mv.uci()]

    if budget.exhausted(branch_cap):
        return _exhausted_leaf_eval(board, oracle, ply_from_root)

    ev = _query_oracle(board, oracle, budget)
    stand_pat = _apply_endgame_tiebreak(board, ev.value_cp, ev.mate)

    if q_plies_left <= 0 or budget.exhausted(branch_cap):
        return stand_pat, ev.mate, []

    if board.is_check():
        ranked_evasions = sorted(
            board.legal_moves,
            key=lambda mv: (see_capture_cp(board, mv) if board.is_capture(mv) else 0, ev.policy.get(mv.uci(), 0.0), mv.uci()),
            reverse=True,
        )[:2]
        if not ranked_evasions:
            mate_plies = max(1, (ply_from_root + 1) // 2)
            return -10000 + ply_from_root, -mate_plies, []
        best_score = -10001
        best_mate: int | None = None
        best_pv: list[str] = []
        for mv in ranked_evasions:
            if budget.exhausted(branch_cap) and best_pv:
                break
            board.push(mv)
            c_score, c_mate, c_pv = _tactical_quiescence(
                board,
                oracle,
                budget,
                q_plies_left=q_plies_left - 1,
                ply_from_root=ply_from_root + 1,
                last_to_square=mv.to_square,
                branch_cap=branch_cap,
                alpha=-beta,
                beta=-alpha,
            )
            board.pop()
            score = -c_score
            mate = -c_mate if c_mate is not None else None
            if score > best_score:
                best_score = score
                best_mate = mate
                best_pv = [mv.uci()] + c_pv
            if score > alpha:
                alpha = score
            if alpha >= beta:
                budget.ab_cutoffs += 1
                break
        if best_score == -10001:
            return stand_pat, ev.mate, []
        return best_score, best_mate, best_pv

    # Not in check: stand-pat alpha-beta check before resolving forcing captures/promotions.
    if stand_pat >= beta:
        budget.ab_cutoffs += 1
        return stand_pat, ev.mate, []
    if stand_pat > alpha:
        alpha = stand_pat

    forcing_caps: list[tuple[int, chess.Move]] = []
    for mv in board.legal_moves:
        if mv.promotion == chess.QUEEN:
            see = see_capture_cp(board, mv)
            if see >= 0:
                forcing_caps.append((see + 800, mv))
            continue
        if board.is_capture(mv):
            see = see_capture_cp(board, mv)
            victim = board.piece_at(mv.to_square)
            victim_cp = PIECE_CP[victim.piece_type] if victim else PIECE_CP[chess.PAWN]
            is_recap = last_to_square is not None and mv.to_square == last_to_square
            if see > 0 or (see >= 0 and (is_recap or victim_cp >= PIECE_CP[chess.KNIGHT])):
                forcing_caps.append((see + (120 if is_recap else 0), mv))

    if not forcing_caps:
        return stand_pat, ev.mate, []

    forcing_caps.sort(key=lambda item: (item[0], item[1].uci()), reverse=True)
    best_score = stand_pat
    best_mate = ev.mate
    best_pv: list[str] = []
    for _, mv in forcing_caps[:2]:
        if budget.exhausted(branch_cap):
            break
        board.push(mv)
        c_score, c_mate, c_pv = _tactical_quiescence(
            board,
            oracle,
            budget,
            q_plies_left=q_plies_left - 1,
            ply_from_root=ply_from_root + 1,
            last_to_square=mv.to_square,
            branch_cap=branch_cap,
            alpha=-beta,
            beta=-alpha,
        )
        board.pop()
        score = -c_score
        mate = -c_mate if c_mate is not None else None
        if score > best_score:
            best_score = score
            best_mate = mate
            best_pv = [mv.uci()] + c_pv
        if score > alpha:
            alpha = score
        if alpha >= beta:
            budget.ab_cutoffs += 1
            break

    return best_score, best_mate, best_pv


def _evaluate_branch(
    board: chess.Board,
    oracle: NeuralOracle,
    cfg: KotovConfig,
    budget: _TreeBudget,
    *,
    ply: int,
    max_depth: int,
    root_value_cp: int,
    last_to_square: int | None,
    branch_cap: int,
    alpha: int = -10001,
    beta: int = 10001,
    tt: dict[tuple[str, int], _TTEntry] | None = None,
    best_moves: dict[str, str] | None = None,
) -> tuple[int, int | None, list[str], bool]:
    """Selective Kotov calculation with negamax alpha-beta pruning and per-search TT.

    Returns (score_cp, mate, pv_uci, completed).
    """
    if board.is_checkmate():
        mate_plies = max(1, (ply + 1) // 2)
        return -10000 + ply, -mate_plies, [], True
    if board.is_stalemate() or board.is_insufficient_material():
        return 0, None, [], True
    if board.is_repetition(2) or board.can_claim_threefold_repetition() or board.is_fivefold_repetition():
        if root_value_cp >= cfg.avoid_rep_threshold_cp:
            return (150 if (ply % 2 == 1) else -150), None, [], True
        return 0, None, [], True

    # Zero-cost immediate mate-in-1 detection before neural query or TT.
    mate_mv = _find_immediate_mate_in_1(board)
    if mate_mv is not None:
        mate_plies = max(1, (ply + 2) // 2)
        return 10000 - (ply + 1), mate_plies, [mate_mv.uci()], True

    remaining_depth = max(0, max_depth - ply)
    epd = position_cache_key(board)
    tt_move_uci: str | None = best_moves.get(epd) if best_moves is not None else None

    if tt is not None and remaining_depth > 0:
        entry = tt.get((epd, remaining_depth))
        if entry is not None:
            budget.tt_hits += 1
            if entry.best_move:
                tt_move_uci = entry.best_move
            if entry.flag == "EXACT":
                return entry.score, entry.mate, list(entry.pv), True
            if entry.flag == "LOWER" and entry.score >= beta:
                budget.ab_cutoffs += 1
                return entry.score, entry.mate, list(entry.pv), True
            if entry.flag == "UPPER" and entry.score <= alpha:
                budget.ab_cutoffs += 1
                return entry.score, entry.mate, list(entry.pv), True
            if entry.flag == "LOWER" and entry.score > alpha:
                alpha = entry.score
            elif entry.flag == "UPPER" and entry.score < beta:
                beta = entry.score

    if ply >= max_depth or budget.exhausted(branch_cap):
        q_score, q_mate, q_pv = _tactical_quiescence(
            board,
            oracle,
            budget,
            q_plies_left=cfg.quiescence_plies,
            ply_from_root=ply,
            last_to_square=last_to_square,
            branch_cap=branch_cap,
            alpha=alpha,
            beta=beta,
        )
        return q_score, q_mate, q_pv, True

    ev = _query_oracle(board, oracle, budget)

    replies = _select_reply_moves(
        board,
        ev,
        ply=ply,
        cfg=cfg,
        last_to_square=last_to_square,
        tt_move_uci=tt_move_uci,
    )
    if not replies:
        return _apply_endgame_tiebreak(board, ev.value_cp, ev.mate), ev.mate, [], True

    orig_alpha = alpha
    best_score = -10001
    best_mate: int | None = None
    best_pv: list[str] = []
    best_move_uci: str | None = None
    completed = True

    for mv in replies:
        if budget.exhausted(branch_cap) and best_pv:
            completed = False
            break
        board.push(mv)
        c_score, c_mate, c_pv, c_done = _evaluate_branch(
            board,
            oracle,
            cfg,
            budget,
            ply=ply + 1,
            max_depth=max_depth,
            root_value_cp=root_value_cp,
            last_to_square=mv.to_square,
            branch_cap=branch_cap,
            alpha=-beta,
            beta=-alpha,
            tt=tt,
            best_moves=best_moves,
        )
        board.pop()
        if not c_done:
            completed = False

        score = -c_score
        mate = -c_mate if c_mate is not None else None
        if score > best_score:
            best_score = score
            best_mate = mate
            best_pv = [mv.uci()] + c_pv
            best_move_uci = mv.uci()
        if score > alpha:
            alpha = score
        if alpha >= beta:
            budget.ab_cutoffs += 1
            completed = True
            break

    if best_score == -10001:
        return _apply_endgame_tiebreak(board, ev.value_cp, ev.mate), ev.mate, [], False

    if completed and tt is not None and remaining_depth > 0:
        if best_score <= orig_alpha:
            flag = "UPPER"
        elif best_score >= beta:
            flag = "LOWER"
        else:
            flag = "EXACT"
        tt[(epd, remaining_depth)] = _TTEntry(
            depth=remaining_depth,
            score=best_score,
            mate=best_mate,
            flag=flag,
            best_move=best_move_uci,
            pv=list(best_pv),
        )
        if best_moves is not None and best_move_uci:
            best_moves[epd] = best_move_uci

    return best_score, best_mate, best_pv, completed


def _format_intuition(root_eval: OracleEval) -> str:
    base = format_score(root_eval.value_cp, root_eval.mate)
    if root_eval.wdl is not None:
        w, d, l = root_eval.wdl
        return f"{base} (W {w * 100:.1f}% / D {d * 100:.1f}% / L {l * 100:.1f}%)"
    return base


def _format_trace(
    board: chess.Board,
    root_eval: OracleEval,
    candidates: list[CandidateAnalysis],
    chosen: CandidateAnalysis,
    *,
    tool_notes: list[str],
    flagged: dict[str, str],
    gate_msg: str,
    depth: int,
    nodes_used: int,
    cache_hits: int,
    ab_cutoffs: int,
    elapsed_ms: int,
) -> str:
    legal_count = board.legal_moves.count()
    cand_summary = " | ".join(
        f"{idx}. {c.san} (P={c.prior * 100:.1f}%)"
        for idx, c in enumerate(candidates, start=1)
    )

    lines = [
        "Engine: ai_natural_neon (Kotov Neural v5 - LD2 + Selective Tree)",
        f"Intuition: {_format_intuition(root_eval)} | Legal moves: {legal_count} -> Kotov candidates: {len(candidates)}",
        f"Candidates: {cand_summary}",
        "Kotov Tree of Analysis:",
    ]
    for cand in candidates:
        sc = format_score(cand.score_cp, cand.mate)
        lines.append(f"  - {cand.san}: {cand.pv_san} => {sc} ({cand.status})")

    guard_parts: list[str] = []
    if tool_notes:
        guard_parts.append("; ".join(tool_notes[:3]))
    if flagged:
        flag_txt = ", ".join(f"{u}: {r}" for u, r in list(flagged.items())[:3])
        guard_parts.append(f"AVOID({len(flagged)}): {flag_txt}")
    if gate_msg:
        guard_parts.append(gate_msg)
    guard_line = " | ".join(guard_parts) if guard_parts else "clean (no tactical flags)"

    lines.extend(
        [
            f"Tactical Guard: {guard_line}",
            (
                f"Search: depth={depth} | kotov_nodes={nodes_used} "
                f"(cache_hits={cache_hits}, ab_cutoffs={ab_cutoffs}) | {elapsed_ms} ms"
            ),
            f"Eval: {format_score(chosen.score_cp, chosen.mate)}",
            f"PV: {chosen.pv_san}",
            f"Decision: {chosen.san} ({chosen.uci})",
        ]
    )
    return "\n".join(lines) + "\n"


def _rank_key(c: CandidateAnalysis) -> tuple[int, int, float]:
    if c.mate is not None:
        mate_key = (20000 - abs(c.mate)) if c.mate > 0 else (-20000 + abs(c.mate))
        return (mate_key, c.score_cp, c.prior)
    return (c.score_cp, c.score_cp, c.prior)


def _evaluate_root_candidate(
    board: chess.Board,
    mv: chess.Move,
    prior: float,
    oracle: NeuralOracle,
    cfg: KotovConfig,
    budget: _TreeBudget,
    *,
    target_depth: int,
    root_value_cp: int,
    branch_cap: int,
    alpha: int,
    tt: dict[tuple[str, int], _TTEntry],
    best_moves: dict[str, str],
) -> tuple[CandidateAnalysis, bool]:
    nodes_before = budget.nodes_used
    san = board.san(mv)
    board.push(mv)
    c_score, c_mate, c_pv, completed = _evaluate_branch(
        board,
        oracle,
        cfg,
        budget,
        ply=1,
        max_depth=target_depth,
        root_value_cp=root_value_cp,
        last_to_square=mv.to_square,
        branch_cap=branch_cap,
        alpha=-10001,
        beta=-alpha if alpha > -10001 else 10001,
        tt=tt,
        best_moves=best_moves,
    )
    board.pop()

    score = -c_score
    mate = -c_mate if c_mate is not None else None
    pv_uci = [mv.uci()] + c_pv
    pv_san = _pv_to_san(board, pv_uci)
    refuted_by = ""
    if c_pv:
        board.push(mv)
        try:
            rep_mv = chess.Move.from_uci(c_pv[0])
            if rep_mv in board.legal_moves:
                refuted_by = board.san(rep_mv)
        except ValueError:
            pass
        board.pop()

    return (
        CandidateAnalysis(
            uci=mv.uci(),
            san=san,
            prior=prior,
            score_cp=score,
            mate=mate,
            pv_uci=pv_uci,
            pv_san=pv_san,
            status="OK",
            refuted_by=refuted_by,
            nodes_spent=max(0, budget.nodes_used - nodes_before),
        ),
        completed,
    )


def _prefetch_candidate_children(
    board: chess.Board,
    raw_candidates: Sequence[tuple[chess.Move, float]],
    oracle: NeuralOracle,
    budget: _TreeBudget,
) -> None:
    """Optionally warm oracle cache for non-terminal ply-1 candidate boards in parallel."""
    batch_fn = getattr(oracle, "evaluate_batch", None)
    if not callable(batch_fn) or len(raw_candidates) <= 1:
        return
    if getattr(oracle, "workers", 1) <= 1:
        return

    boards_to_eval: list[chess.Board] = []
    for mv, _ in raw_candidates:
        board.push(mv)
        if (
            not board.is_game_over()
            and _find_immediate_mate_in_1(board) is None
        ):
            boards_to_eval.append(board.copy(stack=False))
        board.pop()

    if not boards_to_eval:
        return

    misses_before = getattr(oracle, "cache_misses", None)
    hits_before = getattr(oracle, "cache_hits", None)
    batch_fn(boards_to_eval)
    budget.tree_visits += len(boards_to_eval)
    if isinstance(misses_before, int):
        budget.nodes_used += max(0, oracle.cache_misses - misses_before)
        if isinstance(hits_before, int):
            budget.cache_hits += max(0, oracle.cache_hits - hits_before)


def choose_move(
    board: chess.Board,
    oracle: NeuralOracle,
    *,
    config: KotovConfig | None = None,
    budget_ms: int = 3000,
    flagged_moves: dict[str, str] | None = None,
    tool_notes: list[str] | None = None,
    stop_event: threading.Event | None = None,
) -> KotovResult:
    """Run Kotov Neural Intuition + Two-Stage Selective Tree of Analysis.

    Raises NeuralOracleError (never picks a silent fallback move) if the oracle fails.
    """
    cfg = config or KotovConfig.from_env()
    flagged = dict(flagged_moves or {})
    notes = list(tool_notes or [])
    t0 = time.monotonic()
    deadline = t0 + max(0.15, budget_ms / 1000.0)

    legal_moves = list(board.legal_moves)
    if not legal_moves:
        raise ValueError("choose_move called on position with no legal moves")

    budget = _TreeBudget(cfg.max_nodes, deadline, stop_event, initial_nodes=0)

    # Step 1: 1-node neural intuition + immediate mate-in-1 / forced-move detection.
    root_eval = _query_oracle(board, oracle, budget)
    mate1 = _find_immediate_mate_in_1(board)
    if mate1 is not None:
        san = board.san(mate1)
        prior = root_eval.policy.get(mate1.uci(), 1.0)
        cand = CandidateAnalysis(
            uci=mate1.uci(),
            san=san,
            prior=prior,
            score_cp=10000,
            mate=1,
            pv_uci=[mate1.uci()],
            pv_san=san,
            status="BEST - immediate checkmate",
            nodes_spent=budget.nodes_used,
        )
        elapsed_ms = max(1, int((time.monotonic() - t0) * 1000))
        trace = _format_trace(
            board,
            root_eval,
            [cand],
            cand,
            tool_notes=notes,
            flagged=flagged,
            gate_msg="immediate checkmate found",
            depth=1,
            nodes_used=budget.nodes_used,
            cache_hits=budget.cache_hits,
            ab_cutoffs=budget.ab_cutoffs,
            elapsed_ms=elapsed_ms,
        )
        return KotovResult(
            chosen_uci=cand.uci,
            chosen_san=cand.san,
            eval_cp=10000,
            mate=1,
            depth=1,
            nodes=budget.nodes_used,
            elapsed_ms=elapsed_ms,
            pv_uci=[cand.uci],
            pv_san=cand.san,
            root_eval=root_eval,
            candidates=[cand],
            trace=trace,
            comment=f"Kotov immediate checkmate {san} (+M1)",
            ab_cutoffs=budget.ab_cutoffs,
            cache_hits=budget.cache_hits,
            tree_visits=budget.tree_visits,
        )

    if len(legal_moves) == 1:
        only_mv = legal_moves[0]
        san = board.san(only_mv)
        cand = CandidateAnalysis(
            uci=only_mv.uci(),
            san=san,
            prior=root_eval.policy.get(only_mv.uci(), 1.0),
            score_cp=root_eval.value_cp,
            mate=root_eval.mate,
            pv_uci=[only_mv.uci()],
            pv_san=san,
            status="BEST - only legal move",
            nodes_spent=budget.nodes_used,
        )
        elapsed_ms = max(1, int((time.monotonic() - t0) * 1000))
        trace = _format_trace(
            board,
            root_eval,
            [cand],
            cand,
            tool_notes=notes,
            flagged=flagged,
            gate_msg="forced only legal move",
            depth=1,
            nodes_used=budget.nodes_used,
            cache_hits=budget.cache_hits,
            ab_cutoffs=budget.ab_cutoffs,
            elapsed_ms=elapsed_ms,
        )
        return KotovResult(
            chosen_uci=cand.uci,
            chosen_san=cand.san,
            eval_cp=cand.score_cp,
            mate=cand.mate,
            depth=1,
            nodes=budget.nodes_used,
            elapsed_ms=elapsed_ms,
            pv_uci=cand.pv_uci,
            pv_san=cand.pv_san,
            root_eval=root_eval,
            candidates=[cand],
            trace=trace,
            comment=f"Kotov forced move {san} ({format_score(cand.score_cp, cand.mate)})",
            ab_cutoffs=budget.ab_cutoffs,
            cache_hits=budget.cache_hits,
            tree_visits=budget.tree_visits,
        )

    # Step 2: Kotov Candidate Move Selection.
    raw_candidates = select_kotov_candidates(board, root_eval, cfg)
    tt: dict[tuple[str, int], _TTEntry] = {}
    best_moves: dict[str, str] = {}

    # Fast Path: dominant policy >= 0.88 surviving a fast 2-ply tactical check without drops.
    top_mv, top_prior = raw_candidates[0]
    if top_prior >= cfg.fast_path_prior and top_mv.uci() not in flagged and not budget.exhausted():
        fast_depth = min(2, cfg.max_depth)
        fast_cap = min(cfg.max_nodes, budget.nodes_used + max(8, cfg.max_nodes // 4))
        fast_cand, fast_done = _evaluate_root_candidate(
            board,
            top_mv,
            top_prior,
            oracle,
            cfg,
            budget,
            target_depth=fast_depth,
            root_value_cp=root_eval.value_cp,
            branch_cap=fast_cap,
            alpha=-10001,
            tt=tt,
            best_moves=best_moves,
        )
        board.push(top_mv)
        fast_rep = (
            board.is_repetition(2) or board.can_claim_threefold_repetition() or board.is_fivefold_repetition()
        ) and root_eval.value_cp >= cfg.avoid_rep_threshold_cp
        board.pop()
        is_safe = (
            fast_done
            and not fast_rep
            and (fast_cand.mate is None or fast_cand.mate > 0)
            and fast_cand.score_cp >= root_eval.value_cp - 180
        )
        if is_safe:
            fast_cand.status = "BEST - fast path"
            elapsed_ms = max(1, int((time.monotonic() - t0) * 1000))
            trace = _format_trace(
                board,
                root_eval,
                [fast_cand],
                fast_cand,
                tool_notes=notes,
                flagged=flagged,
                gate_msg="fast path (dominant safe prior)",
                depth=fast_depth,
                nodes_used=budget.nodes_used,
                cache_hits=budget.cache_hits,
                ab_cutoffs=budget.ab_cutoffs,
                elapsed_ms=elapsed_ms,
            )
            return KotovResult(
                chosen_uci=fast_cand.uci,
                chosen_san=fast_cand.san,
                eval_cp=fast_cand.score_cp,
                mate=fast_cand.mate,
                depth=fast_depth,
                nodes=budget.nodes_used,
                elapsed_ms=elapsed_ms,
                pv_uci=fast_cand.pv_uci,
                pv_san=fast_cand.pv_san,
                root_eval=root_eval,
                candidates=[fast_cand],
                trace=trace,
                comment=(
                    f"Kotov {fast_cand.san} ({format_score(fast_cand.score_cp, fast_cand.mate)}) "
                    f"| fast path, {budget.nodes_used} neural nodes | PV: {fast_cand.pv_san}"
                ),
                ab_cutoffs=budget.ab_cutoffs,
                cache_hits=budget.cache_hits,
                tree_visits=budget.tree_visits,
            )

    # Step 3A: Stage A Depth-2 Tactical Screen across all Kotov candidates.
    _prefetch_candidate_children(board, raw_candidates, oracle, budget)
    stage_a_depth = min(2, cfg.max_depth)
    cand_by_uci: dict[str, CandidateAnalysis] = {}
    move_by_uci = {mv.uci(): (mv, prior) for mv, prior in raw_candidates}

    num_cands = max(1, len(raw_candidates))
    stage_a_alpha = -10001
    stage_a_budget_limit = cfg.max_nodes if cfg.max_depth <= 2 else max(24, int(cfg.max_nodes * 0.55))

    for idx, (mv, prior) in enumerate(raw_candidates):
        remaining_cands = num_cands - idx
        remaining_a = max(2, stage_a_budget_limit - budget.nodes_used)
        per_cand_alloc = max(2, remaining_a // remaining_cands)
        branch_cap = min(cfg.max_nodes, budget.nodes_used + per_cand_alloc)

        cand, _ = _evaluate_root_candidate(
            board,
            mv,
            prior,
            oracle,
            cfg,
            budget,
            target_depth=stage_a_depth,
            root_value_cp=root_eval.value_cp,
            branch_cap=branch_cap,
            alpha=stage_a_alpha,
            tt=tt,
            best_moves=best_moves,
        )
        cand_by_uci[cand.uci] = cand
        if cand.score_cp > stage_a_alpha and cand.mate is None:
            stage_a_alpha = cand.score_cp
        elif cand.mate is not None and cand.mate > 0:
            stage_a_alpha = max(stage_a_alpha, 9500)

    analyzed = sorted(cand_by_uci.values(), key=_rank_key, reverse=True)
    achieved_depth = stage_a_depth

    # Step 3B: Stage B Deep Kotov Tree (depth 4 up to max_depth) on surviving candidates.
    if cfg.max_depth > 2 and not budget.exhausted():
        best_a = analyzed[0]
        best_a_is_mate = best_a.mate is not None and best_a.mate > 0

        surviving: list[CandidateAnalysis] = []
        for cand in analyzed:
            if len(surviving) < min(2, len(analyzed)):
                surviving.append(cand)
                continue
            loses_mate = cand.mate is not None and cand.mate < 0 and (best_a.mate is None or best_a.mate >= 0)
            missed_mate = best_a_is_mate and (cand.mate is None or cand.mate <= 0)
            too_far_below = cand.score_cp <= best_a.score_cp - 350
            if not loses_mate and not missed_mate and not too_far_below:
                surviving.append(cand)

        if cfg.max_depth <= 3:
            depth_schedule = [cfg.max_depth]
        else:
            depth_schedule = list(range(4, cfg.max_depth + 1))

        for target_depth in depth_schedule:
            if budget.exhausted():
                break
            surviving.sort(key=_rank_key, reverse=True)
            iter_alpha = -10001
            iter_updates: list[CandidateAnalysis] = []
            iter_ok = True

            for idx, prev_cand in enumerate(surviving):
                if budget.exhausted():
                    if idx == 0:
                        iter_ok = False
                    break
                mv, prior = move_by_uci[prev_cand.uci]
                remaining_cands = len(surviving) - idx
                remaining_nodes = max(1, cfg.max_nodes - budget.nodes_used)
                per_cand_alloc = max(4, remaining_nodes // remaining_cands)
                branch_cap = min(cfg.max_nodes, budget.nodes_used + per_cand_alloc)

                cand, completed = _evaluate_root_candidate(
                    board,
                    mv,
                    prior,
                    oracle,
                    cfg,
                    budget,
                    target_depth=target_depth,
                    root_value_cp=root_eval.value_cp,
                    branch_cap=branch_cap,
                    alpha=iter_alpha,
                    tt=tt,
                    best_moves=best_moves,
                )
                if not completed and idx == 0:
                    iter_ok = False
                    break
                if completed or cand.score_cp <= iter_alpha:
                    iter_updates.append(cand)
                    if cand.score_cp > iter_alpha and cand.mate is None:
                        iter_alpha = cand.score_cp
                    elif cand.mate is not None and cand.mate > 0:
                        iter_alpha = max(iter_alpha, 9500)

            if iter_ok and iter_updates:
                for u_cand in iter_updates:
                    cand_by_uci[u_cand.uci] = u_cand
                surviving = [cand_by_uci[c.uci] for c in surviving]
                achieved_depth = target_depth

        analyzed = sorted(cand_by_uci.values(), key=_rank_key, reverse=True)

    best_unfiltered = max(analyzed, key=_rank_key)
    best_score = best_unfiltered.score_cp

    # Step 4: Blunder / Refutation Gate & status labels.
    gate_msg = ""
    chosen = best_unfiltered
    is_decisive_win = (chosen.mate is not None and chosen.mate > 0) or chosen.score_cp >= 350

    if chosen.uci in flagged and not is_decisive_win:
        non_flagged = [c for c in analyzed if c.uci not in flagged]
        if not non_flagged:
            cand_ucis = {c.uci for c in analyzed}
            extra_unflagged = sorted(
                (mv for mv in legal_moves if mv.uci() not in flagged and mv.uci() not in cand_ucis),
                key=lambda mv: (root_eval.policy.get(mv.uci(), 0.0), mv.uci()),
                reverse=True,
            )[:2]
            for mv in extra_unflagged:
                san = board.san(mv)
                board.push(mv)
                ev_leaf = _query_oracle(board, oracle, budget)
                board.pop()
                sc = -ev_leaf.value_cp
                mt = -ev_leaf.mate if ev_leaf.mate is not None else None
                extra_cand = CandidateAnalysis(
                    uci=mv.uci(),
                    san=san,
                    prior=root_eval.policy.get(mv.uci(), 0.0),
                    score_cp=sc,
                    mate=mt,
                    pv_uci=[mv.uci()],
                    pv_san=san,
                    status="OK",
                    nodes_spent=1,
                )
                analyzed.append(extra_cand)
                non_flagged.append(extra_cand)
        if non_flagged:
            safe_best = max(non_flagged, key=_rank_key)
            if not (safe_best.mate is not None and safe_best.mate < 0 and (chosen.mate is None or chosen.mate >= 0)):
                gate_msg = f"tool gate refused {chosen.san} ({flagged[chosen.uci]}) -> adopted {safe_best.san}"
                chosen = safe_best

    for cand in analyzed:
        if cand.uci == chosen.uci:
            cand.status = "BEST"
        elif cand.uci in flagged:
            cand.status = f"REFUTED by tool ({flagged[cand.uci]})"
        elif (cand.mate is not None and cand.mate < 0) or (
            cand.score_cp <= best_score - 180 and cand.score_cp < root_eval.value_cp - 120
        ):
            why = f"by {cand.refuted_by}" if cand.refuted_by else "tactically"
            cand.status = f"REFUTED {why}"
        else:
            cand.status = "OK"

    elapsed_ms = max(1, int((time.monotonic() - t0) * 1000))
    effective_depth = max(1, min(cfg.max_depth, max(achieved_depth, max((len(c.pv_uci) for c in analyzed), default=1))))

    # Step 5: Build human-readable Kotov thinking trace.
    trace = _format_trace(
        board,
        root_eval,
        analyzed,
        chosen,
        tool_notes=notes,
        flagged=flagged,
        gate_msg=gate_msg,
        depth=effective_depth,
        nodes_used=budget.nodes_used,
        cache_hits=budget.cache_hits,
        ab_cutoffs=budget.ab_cutoffs,
        elapsed_ms=elapsed_ms,
    )
    comment = (
        f"Kotov {chosen.san} ({format_score(chosen.score_cp, chosen.mate)}) "
        f"| {len(analyzed)} candidates, {budget.nodes_used} neural nodes | PV: {chosen.pv_san}"
    )

    return KotovResult(
        chosen_uci=chosen.uci,
        chosen_san=chosen.san,
        eval_cp=chosen.score_cp,
        mate=chosen.mate,
        depth=effective_depth,
        nodes=budget.nodes_used,
        elapsed_ms=elapsed_ms,
        pv_uci=chosen.pv_uci,
        pv_san=chosen.pv_san,
        root_eval=root_eval,
        candidates=analyzed,
        trace=trace,
        comment=comment,
        ab_cutoffs=budget.ab_cutoffs,
        cache_hits=budget.cache_hits,
        tree_visits=budget.tree_visits,
    )
