"""Kotov Neural Tree of Analysis engine for ai_natural_neon.

Implements Alexander Kotov's "Think Like a Grandmaster" (1971) methodology:
1. 1-node neural intuition query (Lc0 LD2 policy + value).
2. Candidate move selection: top K policy moves covering >= 85% mass plus
   immediate mate/forcing tactical moves (never brute-force over all moves).
3. Single-pass Tree of Analysis: narrow branching (2-3 replies at ply 1,
   1-2 deeper up to max_depth=4) with a 2-ply tactical quiescence resolver
   and hard selective node budget.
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

from neural_oracle import NeuralOracle, OracleEval

PIECE_CP = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}


@dataclass(frozen=True)
class KotovConfig:
    """Configuration for Kotov selective Tree of Analysis."""

    candidates_k: int = 4
    max_depth: int = 4
    max_nodes: int = 160
    reply_branch_ply1: int = 3
    reply_branch_deep: int = 2
    quiescence_plies: int = 2
    cum_policy_mass: float = 0.85
    avoid_rep_threshold_cp: int = 80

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
            max_depth=_int_env("NEON_KOTOV_DEPTH", 4, 1, 8),
            max_nodes=_int_env("NEON_KOTOV_MAX_NODES", 160, 16, 1000),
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


def _is_winning_capture(board: chess.Board, move: chess.Move) -> int:
    """Return rough positive capture gain in cp if move is a forcing capture, else 0."""
    if not board.is_capture(move):
        return 0
    victim = board.piece_at(move.to_square)
    victim_cp = PIECE_CP[victim.piece_type] if victim else PIECE_CP[chess.PAWN]
    attacker = board.piece_at(move.from_square)
    attacker_cp = PIECE_CP[attacker.piece_type] if attacker else PIECE_CP[chess.PAWN]
    if victim_cp > attacker_cp:
        return victim_cp - attacker_cp
    if not board.is_attacked_by(not board.turn, move.to_square):
        return victim_cp
    return 0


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
    """Return top forcing moves (checks, winning captures, recaptures) without scoring quiet moves."""
    scored: list[tuple[int, float, chess.Move]] = []
    for mv in board.generate_legal_captures():
        gain = _is_winning_capture(board, mv)
        is_recapture = last_to_square is not None and mv.to_square == last_to_square
        if gain > 0 or is_recapture:
            bonus = gain + (150 if is_recapture else 0) + (80 if board.gives_check(mv) else 0)
            scored.append((bonus, policy.get(mv.uci(), 0.0), mv))

    if len(scored) < limit:
        for mv in board.legal_moves:
            if board.is_capture(mv):
                continue
            if board.gives_check(mv):
                # Only include safe or pawn-level checks if not already captured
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

    # Append immediate mate or high-value forcing tactical moves missed by policy.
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
) -> list[chess.Move]:
    """Select narrow human replies at an internal Kotov tree node."""
    legal = list(board.legal_moves)
    if not legal:
        return []

    branch_limit = cfg.reply_branch_ply1 if ply <= 1 else cfg.reply_branch_deep
    branch_limit = max(1, branch_limit)

    ranked = sorted(
        legal,
        key=lambda mv: (ev.policy.get(mv.uci(), 0.0), mv.uci()),
        reverse=True,
    )

    chosen: list[chess.Move] = []
    seen: set[str] = set()

    # Always notice an immediate mate reply first.
    mate_mv = _find_immediate_mate_in_1(board)
    if mate_mv is not None:
        chosen.append(mate_mv)
        seen.add(mate_mv.uci())

    # Reserve at least 1 slot at ply 1 for forcing checks/captures/recaptures.
    forcing = _forcing_tactical_moves(
        board,
        ev.policy,
        last_to_square=last_to_square,
        limit=2 if ply <= 1 else 1,
    )

    policy_slots = branch_limit if ply <= 1 else max(1, branch_limit)
    for mv in ranked:
        u = mv.uci()
        if u not in seen:
            chosen.append(mv)
            seen.add(u)
        if len(chosen) >= policy_slots:
            break

    for mv in forcing:
        u = mv.uci()
        if u not in seen:
            chosen.append(mv)
            seen.add(u)
            if len(chosen) >= branch_limit + (1 if ply <= 1 else 0):
                break

    return chosen


class _TreeBudget:
    def __init__(self, max_nodes: int, deadline_mono: float, stop_event: threading.Event | None) -> None:
        self.max_nodes = max_nodes
        self.deadline_mono = deadline_mono
        self.stop_event = stop_event
        self.nodes_used = 1  # Root intuition already queried.

    def exhausted(self, branch_cap: int | None = None) -> bool:
        if self.stop_event is not None and self.stop_event.is_set():
            return True
        if time.monotonic() >= self.deadline_mono:
            return True
        if self.nodes_used >= self.max_nodes:
            return True
        if branch_cap is not None and self.nodes_used >= branch_cap:
            return True
        return False


def _tactical_quiescence(
    board: chess.Board,
    oracle: NeuralOracle,
    budget: _TreeBudget,
    *,
    q_plies_left: int,
    ply_from_root: int,
    last_to_square: int | None,
    branch_cap: int,
) -> tuple[int, int | None, list[str]]:
    """Resolve up to 2 extra plies of checks or hanging high-value captures."""
    if board.is_checkmate():
        return -10000 + ply_from_root, -(ply_from_root if ply_from_root > 0 else 1), []
    if board.is_stalemate() or board.is_insufficient_material():
        return 0, None, []

    if budget.exhausted(branch_cap):
        ev = oracle.evaluate(board)
        return ev.value_cp, ev.mate, []

    ev = oracle.evaluate(board)
    budget.nodes_used += 1
    stand_pat = ev.value_cp

    if q_plies_left <= 0 or budget.exhausted(branch_cap):
        return stand_pat, ev.mate, []

    if board.is_check():
        ranked_evasions = sorted(
            board.legal_moves,
            key=lambda mv: (ev.policy.get(mv.uci(), 0.0), mv.uci()),
            reverse=True,
        )[:2]
        if not ranked_evasions:
            return -10000 + ply_from_root, -ply_from_root, []
        best_score = -10001
        best_mate: int | None = None
        best_pv: list[str] = []
        for mv in ranked_evasions:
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
            )
            board.pop()
            score = -c_score
            mate = (-c_mate if c_mate is not None else None)
            if score > best_score:
                best_score = score
                best_mate = mate
                best_pv = [mv.uci()] + c_pv
        if best_score == -10001:
            return stand_pat, ev.mate, []
        return best_score, best_mate, best_pv

    # Not in check: resolve only top 1-2 immediate winning captures / recaptures.
    forcing_caps: list[tuple[int, chess.Move]] = []
    for mv in board.generate_legal_captures():
        gain = _is_winning_capture(board, mv)
        is_recap = last_to_square is not None and mv.to_square == last_to_square
        if gain > 0 or is_recap:
            forcing_caps.append((gain + (120 if is_recap else 0), mv))

    if not forcing_caps:
        return stand_pat, ev.mate, []

    forcing_caps.sort(key=lambda item: (item[0], item[1].uci()), reverse=True)
    best_score = stand_pat
    best_mate = ev.mate
    best_pv = []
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
        )
        board.pop()
        score = -c_score
        mate = (-c_mate if c_mate is not None else None)
        if score > best_score:
            best_score = score
            best_mate = mate
            best_pv = [mv.uci()] + c_pv

    return best_score, best_mate, best_pv


def _evaluate_branch(
    board: chess.Board,
    oracle: NeuralOracle,
    cfg: KotovConfig,
    budget: _TreeBudget,
    *,
    ply: int,
    root_value_cp: int,
    last_to_square: int | None,
    branch_cap: int,
) -> tuple[int, int | None, list[str]]:
    """Single-pass narrow recursive calculation for one Kotov candidate branch."""
    if board.is_checkmate():
        mate_plies = max(1, (ply + 1) // 2)
        return -10000 + ply, -mate_plies, []
    if board.is_stalemate() or board.is_insufficient_material():
        return 0, None, []
    if board.is_repetition(2) or board.can_claim_threefold_repetition() or board.is_fivefold_repetition():
        # Discourage pointless repetition when ahead.
        if root_value_cp > cfg.avoid_rep_threshold_cp:
            return 50 if (ply % 2 == 1) else -50, None, []
        return 0, None, []

    if ply >= cfg.max_depth or budget.exhausted(branch_cap):
        return _tactical_quiescence(
            board,
            oracle,
            budget,
            q_plies_left=cfg.quiescence_plies,
            ply_from_root=ply,
            last_to_square=last_to_square,
            branch_cap=branch_cap,
        )

    ev = oracle.evaluate(board)
    budget.nodes_used += 1

    replies = _select_reply_moves(
        board,
        ev,
        ply=ply,
        cfg=cfg,
        last_to_square=last_to_square,
    )
    if not replies:
        return ev.value_cp, ev.mate, []

    best_score = -10001
    best_mate: int | None = None
    best_pv: list[str] = []

    for mv in replies:
        if budget.exhausted(branch_cap) and best_pv:
            break
        board.push(mv)
        c_score, c_mate, c_pv = _evaluate_branch(
            board,
            oracle,
            cfg,
            budget,
            ply=ply + 1,
            root_value_cp=root_value_cp,
            last_to_square=mv.to_square,
            branch_cap=branch_cap,
        )
        board.pop()
        score = -c_score
        mate = (-c_mate if c_mate is not None else None)
        if score > best_score:
            best_score = score
            best_mate = mate
            best_pv = [mv.uci()] + c_pv

    if best_score == -10001:
        return ev.value_cp, ev.mate, []
    return best_score, best_mate, best_pv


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
    elapsed_ms: int,
) -> str:
    legal_count = board.legal_moves.count()
    cand_summary = " | ".join(
        f"{idx}. {c.san} (P={c.prior * 100:.1f}%)"
        for idx, c in enumerate(candidates, start=1)
    )

    lines = [
        "Engine: ai_natural_neon (Kotov Neural - LD2 + Tree of Analysis)",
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
            f"Search: depth={depth} | kotov_nodes={nodes_used} (non-brute-force, 1-node neural oracle) | {elapsed_ms} ms",
            f"Eval: {format_score(chosen.score_cp, chosen.mate)}",
            f"PV: {chosen.pv_san}",
            f"Decision: {chosen.san} ({chosen.uci})",
        ]
    )
    return "\n".join(lines) + "\n"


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
    """Run Kotov Neural Intuition + Tree of Analysis to select the best move.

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

    # Step 1: 1-node neural intuition + immediate mate-in-1 detection.
    root_eval = oracle.evaluate(board)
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
            nodes_spent=1,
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
            nodes_used=1,
            elapsed_ms=elapsed_ms,
        )
        return KotovResult(
            chosen_uci=cand.uci,
            chosen_san=cand.san,
            eval_cp=10000,
            mate=1,
            depth=1,
            nodes=1,
            elapsed_ms=elapsed_ms,
            pv_uci=[cand.uci],
            pv_san=cand.san,
            root_eval=root_eval,
            candidates=[cand],
            trace=trace,
            comment=f"Kotov immediate checkmate {san} (+M1)",
        )

    # Step 2: Kotov Candidate Move Selection.
    raw_candidates = select_kotov_candidates(board, root_eval, cfg)
    budget = _TreeBudget(cfg.max_nodes, deadline, stop_event)

    # Step 3: Single-pass Tree of Analysis per candidate.
    analyzed: list[CandidateAnalysis] = []
    num_cands = max(1, len(raw_candidates))
    for idx, (mv, prior) in enumerate(raw_candidates):
        remaining_cands = num_cands - idx
        remaining_nodes = max(1, cfg.max_nodes - budget.nodes_used)
        per_cand_alloc = max(1, remaining_nodes // remaining_cands)
        branch_cap = min(cfg.max_nodes, budget.nodes_used + per_cand_alloc)

        nodes_before = budget.nodes_used
        san = board.san(mv)
        board.push(mv)
        c_score, c_mate, c_pv = _evaluate_branch(
            board,
            oracle,
            cfg,
            budget,
            ply=1,
            root_value_cp=root_eval.value_cp,
            last_to_square=mv.to_square,
            branch_cap=branch_cap,
        )
        board.pop()

        score = -c_score
        mate = (-c_mate if c_mate is not None else None)
        pv_uci = [mv.uci()] + c_pv
        pv_san = _pv_to_san(board, pv_uci)
        refuted_by = ""
        if len(c_pv) >= 1:
            board.push(mv)
            try:
                rep_mv = chess.Move.from_uci(c_pv[0])
                if rep_mv in board.legal_moves:
                    refuted_by = board.san(rep_mv)
            except ValueError:
                pass
            board.pop()

        analyzed.append(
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
                nodes_spent=max(1, budget.nodes_used - nodes_before),
            )
        )

    # Rank candidates by Kotov Tree score (mate > cp > policy prior).
    def _rank_key(c: CandidateAnalysis) -> tuple[int, int, float]:
        if c.mate is not None:
            # Faster positive mate is better; slower negative mate is less bad.
            mate_key = (20000 - abs(c.mate)) if c.mate > 0 else (-20000 + abs(c.mate))
            return (mate_key, c.score_cp, c.prior)
        return (c.score_cp, c.score_cp, c.prior)

    best_unfiltered = max(analyzed, key=_rank_key)
    best_score = best_unfiltered.score_cp

    # Step 4: Blunder / Refutation Gate & status labels.
    gate_msg = ""
    chosen = best_unfiltered
    is_decisive_win = (chosen.mate is not None and chosen.mate > 0) or chosen.score_cp >= 350

    if chosen.uci in flagged and not is_decisive_win:
        non_flagged = [c for c in analyzed if c.uci not in flagged]
        if not non_flagged:
            # Evaluate up to 2 highest-policy unflagged legal moves outside top K.
            cand_ucis = {c.uci for c in analyzed}
            extra_unflagged = sorted(
                (mv for mv in legal_moves if mv.uci() not in flagged and mv.uci() not in cand_ucis),
                key=lambda mv: (root_eval.policy.get(mv.uci(), 0.0), mv.uci()),
                reverse=True,
            )[:2]
            for mv in extra_unflagged:
                san = board.san(mv)
                board.push(mv)
                ev_leaf = oracle.evaluate(board)
                board.pop()
                budget.nodes_used += 1
                sc = -ev_leaf.value_cp
                mt = (-ev_leaf.mate if ev_leaf.mate is not None else None)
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
            # Accept safe alternative unless it loses immediately into mate while flagged didn't.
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
    effective_depth = max(1, min(cfg.max_depth, max((len(c.pv_uci) for c in analyzed), default=1)))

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
    )
