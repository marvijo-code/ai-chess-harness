"""Pure-Python Carlsen-mined feature extractor for uci_carlsen_mind.

Encodes ONLY learned MG/EG material plus the real mined Magnus Carlsen
Bracket A (clean-win heuristics), Bracket B (blunder-induction pressure
including live opponent clock pressure), and Bracket C (equal-eval root
tie-breakers) extracted from Carlsen's real game corpus.

Hard rules:
- Zero textbook priors (no Nimzowitsch/Watson/Silman heuristics).
- Zero torch import so uci_carlsen_mind starts and searches in pure Python.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import chess

ENGINE_DIR = Path(__file__).resolve().parent
STATS_PATH = ENGINE_DIR / "principles_stats.json"
VERSION_PATH = ENGINE_DIR / "VERSION"

FEATURE_META: list[tuple[str, str, str, float, float, float]] = [
    # (name, bracket, label, default_mg, default_eg, scale)
    # Material base (5)
    ("mat_pawn", "Material", "Pawn material", 100.0, 108.0, 4.0),
    ("mat_knight", "Material", "Knight material", 312.0, 302.0, 2.0),
    ("mat_bishop", "Material", "Bishop material", 326.0, 328.0, 2.0),
    ("mat_rook", "Material", "Rook material", 500.0, 518.0, 2.0),
    ("mat_queen", "Material", "Queen material", 925.0, 945.0, 1.0),
    # Bracket A: Clean-Win Carlsen Heuristics (11)
    ("queen_trade_simplification", "Bracket A", "Queen trade simplification", 4.0, 22.0, 2.0),
    ("queen_keep_complexity", "Bracket A", "Queen keep complexity", 10.0, 4.0, 2.0),
    ("prophylactic_king_pawn_nudge", "Bracket A", "Prophylactic king/pawn nudge", 11.0, 2.0, 2.0),
    ("endgame_king_activation", "Bracket A", "Endgame king activation", 2.0, 18.0, 4.0),
    ("piece_coordination_regroup", "Bracket A", "Piece coordination & regroup", 13.0, 14.0, 4.0),
    ("flank_pawn_probe", "Bracket A", "Flank pawn probe", 8.0, 10.0, 3.0),
    ("minor_piece_imbalance_trade", "Bracket A", "Minor piece imbalance", 14.0, 16.0, 2.0),
    ("pawn_structure_micro_damage", "Bracket A", "Opponent pawn micro-damage", 11.0, 16.0, 3.0),
    ("space_gain_central_clamp", "Bracket A", "Central space clamp", 14.0, 9.0, 5.0),
    ("move_order_flexibility_keep_tension", "Bracket A", "Keep capture tension", 6.0, 4.0, 4.0),
    ("move_order_flexibility_delay_castle", "Bracket A", "Castling flexibility", 8.0, 0.0, 2.0),
    # Bracket B: Blunder-Induction Pressure Features (8)
    ("unresolved_tension_patience", "Bracket B", "Unresolved tension patience", 9.0, 7.0, 4.0),
    ("quiet_waiting_impatience", "Bracket B", "Quiet waiting squeeze", 7.0, 9.0, 3.0),
    ("asymmetric_imbalance_complexity", "Bracket B", "Asymmetric imbalance burden", 8.0, 10.0, 2.0),
    ("king_safety_anxiety", "Bracket B", "Enemy king safety anxiety", 16.0, 4.0, 4.0),
    ("mobility_bind_squeeze", "Bracket B", "Mobility bind squeeze", 5.0, 5.0, 10.0),
    ("multi_threat_overload", "Bracket B", "Multi-threat overload", 18.0, 14.0, 3.0),
    ("long_equal_endgame_grind", "Bracket B", "Equal endgame grind", 0.0, 14.0, 3.0),
    ("clock_pressure_complexity", "Bracket B", "Clock-pressure complexity", 12.0, 12.0, 4.0),
]

FEATURE_NAMES: list[str] = [row[0] for row in FEATURE_META]
FEATURE_BRACKETS: dict[str, str] = {row[0]: row[1] for row in FEATURE_META}
FEATURE_LABELS: dict[str, str] = {row[0]: row[2] for row in FEATURE_META}
DEFAULT_MG_WEIGHTS: list[float] = [row[3] for row in FEATURE_META]
DEFAULT_EG_WEIGHTS: list[float] = [row[4] for row in FEATURE_META]
FEATURE_SCALES: list[float] = [row[5] for row in FEATURE_META]
NUM_FEATURES: int = len(FEATURE_NAMES)
DEFAULT_MLP_HIDDEN: int = 16

# Bracket C: 8 mined Carlsen equal-move root tie-breakers
# Positive weight favors the first term (A); negative weight favors the second term (B).
TIEBREAKER_NAMES: list[str] = [
    "castle_now_vs_delay_castle",
    "knight_dev_vs_bishop_dev",
    "trade_into_minor_imbalance",
    "quiet_prophylaxis_vs_developing",
    "keep_tension_vs_capture",
    "regroup_retreat_vs_forward_commit",
    "centralize_rook_vs_pawn_push",
    "accept_pawn_flaw_for_activity",
]
NUM_TIEBREAKERS: int = len(TIEBREAKER_NAMES)

# Default tie-breaker weights seeded directly from Batch 1 + Batch 3 mined preference z-scores
DEFAULT_TIEBREAKER_WEIGHTS: dict[str, float] = {
    "castle_now_vs_delay_castle": 10.5,
    "knight_dev_vs_bishop_dev": 5.0,
    "trade_into_minor_imbalance": 3.5,
    "quiet_prophylaxis_vs_developing": -5.5,
    "keep_tension_vs_capture": -6.0,
    "regroup_retreat_vs_forward_commit": -4.0,
    "centralize_rook_vs_pawn_push": -3.5,
    "accept_pawn_flaw_for_activity": 2.5,
}

# Precomputed bitmasks for fast pure-Python feature extraction
_EXTENDED_CENTER_MASK = 0
for _sq in (
    chess.C3, chess.D3, chess.E3, chess.F3,
    chess.C4, chess.D4, chess.E4, chess.F4,
    chess.C5, chess.D5, chess.E5, chess.F5,
    chess.C6, chess.D6, chess.E6, chess.F6,
):
    _EXTENDED_CENTER_MASK |= chess.BB_SQUARES[_sq]

_CENTRAL_FILES_MASK = chess.BB_FILE_C | chess.BB_FILE_D | chess.BB_FILE_E | chess.BB_FILE_F
_FLANK_FILES_MASK = chess.BB_FILE_A | chess.BB_FILE_B | chess.BB_FILE_G | chess.BB_FILE_H
_WHITE_CLAMP_RANKS = chess.BB_RANK_4 | chess.BB_RANK_5 | chess.BB_RANK_6
_BLACK_CLAMP_RANKS = chess.BB_RANK_5 | chess.BB_RANK_4 | chess.BB_RANK_3
_WHITE_LUFT_MASK = chess.BB_SQUARES[chess.A3] | chess.BB_SQUARES[chess.H3] | chess.BB_SQUARES[chess.G3]
_BLACK_LUFT_MASK = chess.BB_SQUARES[chess.A6] | chess.BB_SQUARES[chess.H6] | chess.BB_SQUARES[chess.G6]
_WHITE_CORNER_KINGS = chess.BB_SQUARES[chess.G1] | chess.BB_SQUARES[chess.H1] | chess.BB_SQUARES[chess.B1]
_BLACK_CORNER_KINGS = chess.BB_SQUARES[chess.G8] | chess.BB_SQUARES[chess.H8] | chess.BB_SQUARES[chess.B8]

_FILE_MASKS = [
    chess.BB_FILE_A, chess.BB_FILE_B, chess.BB_FILE_C, chess.BB_FILE_D,
    chess.BB_FILE_E, chess.BB_FILE_F, chess.BB_FILE_G, chess.BB_FILE_H,
]
_ADJ_FILE_MASKS = [
    (_FILE_MASKS[f - 1] if f > 0 else 0) | (_FILE_MASKS[f + 1] if f < 7 else 0)
    for f in range(8)
]
_KING_RING_MASKS = [chess.BB_KING_ATTACKS[sq] | chess.BB_SQUARES[sq] for sq in range(64)]
_KING_CENTRALITY = [0.0] * 64
for _sq in range(64):
    _f = chess.square_file(_sq)
    _r = chess.square_rank(_sq)
    _dist = min(abs(_f - cf) + abs(_r - cr) for cf, cr in ((3, 3), (4, 3), (3, 4), (4, 4)))
    _KING_CENTRALITY[_sq] = 6.0 - float(_dist)

_PIECE_BASE_CP = {
    chess.PAWN: 100,
    chess.KNIGHT: 310,
    chess.BISHOP: 325,
    chess.ROOK: 500,
    chess.QUEEN: 925,
    chess.KING: 20000,
}


def read_engine_version(version_path: Path = VERSION_PATH) -> str:
    if version_path.exists():
        raw = version_path.read_text(encoding="utf-8").strip()
        if raw:
            return raw
    return "v0.1"


def seed_tiebreakers_from_stats(stats_path: Path = STATS_PATH) -> dict[str, float]:
    """Derive initial signed Bracket C weights from mined principles_stats.json."""
    weights = dict(DEFAULT_TIEBREAKER_WEIGHTS)
    if not stats_path.exists():
        return weights
    try:
        data = json.loads(stats_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return weights
    for row in data.get("bracket_c_named_tiebreakers", []):
        key = row.get("tiebreaker")
        if key not in weights:
            continue
        pref = float(row.get("preference_rate", 50.0)) / 100.0
        z = float(row.get("z_score", 0.0))
        # Smooth signed centipawn tie-breaker bounded in [-12, +12] cp
        signed = (pref - 0.5) * 24.0 + max(-4.0, min(4.0, z * 0.45))
        weights[key] = round(max(-12.0, min(12.0, signed)), 3)
    return weights


def default_weights_dict(stats_path: Path = STATS_PATH) -> dict[str, Any]:
    tb_weights = seed_tiebreakers_from_stats(stats_path)
    return {
        "version": read_engine_version(),
        "games_trained": 0,
        "pretrain_games": 0,
        "train_steps": 0,
        "positions_trained": 0,
        "texel_k": 400.0,
        "feature_names": list(FEATURE_NAMES),
        "mg_weights": {name: DEFAULT_MG_WEIGHTS[i] for i, name in enumerate(FEATURE_NAMES)},
        "eg_weights": {name: DEFAULT_EG_WEIGHTS[i] for i, name in enumerate(FEATURE_NAMES)},
        "tiebreaker_weights": tb_weights,
        "mlp": {
            "enabled": False,
            "hidden": DEFAULT_MLP_HIDDEN,
            "scale_cp": 24.0,
            "w1": [[0.0] * NUM_FEATURES for _ in range(DEFAULT_MLP_HIDDEN)],
            "b1": [0.0] * DEFAULT_MLP_HIDDEN,
            "w2": [0.0] * DEFAULT_MLP_HIDDEN,
            "b2": 0.0,
        },
        "wisdom_changelog": [],
    }


def load_weights(path: Path) -> dict[str, Any]:
    base = default_weights_dict()
    if not path.exists():
        return base
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return base
    if not isinstance(raw, dict):
        return base

    merged = dict(base)
    for k in (
        "version",
        "games_trained",
        "pretrain_games",
        "train_steps",
        "positions_trained",
        "texel_k",
        "updated_at",
        "version_bumped_at",
        "loss_before",
        "loss_after",
        "wisdom_changelog",
    ):
        if k in raw:
            merged[k] = raw[k]

    raw_mg = raw.get("mg_weights") or {}
    raw_eg = raw.get("eg_weights") or {}
    merged["mg_weights"] = {
        name: float(raw_mg.get(name, DEFAULT_MG_WEIGHTS[i]))
        for i, name in enumerate(FEATURE_NAMES)
    }
    merged["eg_weights"] = {
        name: float(raw_eg.get(name, DEFAULT_EG_WEIGHTS[i]))
        for i, name in enumerate(FEATURE_NAMES)
    }

    raw_tb = raw.get("tiebreaker_weights") or {}
    merged["tiebreaker_weights"] = {
        name: float(raw_tb.get(name, base["tiebreaker_weights"][name]))
        for name in TIEBREAKER_NAMES
    }

    raw_mlp = raw.get("mlp")
    if isinstance(raw_mlp, dict):
        w1 = raw_mlp.get("w1")
        b1 = raw_mlp.get("b1")
        w2 = raw_mlp.get("w2")
        if (
            isinstance(w1, list)
            and isinstance(b1, list)
            and isinstance(w2, list)
            and len(w1) == len(b1) == len(w2)
            and len(w1) > 0
            and all(isinstance(row, list) and len(row) == NUM_FEATURES for row in w1)
        ):
            merged["mlp"] = {
                "enabled": bool(raw_mlp.get("enabled", True)),
                "hidden": len(w1),
                "scale_cp": float(raw_mlp.get("scale_cp", 24.0)),
                "w1": [[float(v) for v in row] for row in w1],
                "b1": [float(v) for v in b1],
                "w2": [float(v) for v in w2],
                "b2": float(raw_mlp.get("b2", 0.0)),
            }
    return merged


def compile_weights(weights: dict[str, Any]) -> dict[str, Any]:
    mg_map = weights.get("mg_weights") or {}
    eg_map = weights.get("eg_weights") or {}
    tb_map = weights.get("tiebreaker_weights") or DEFAULT_TIEBREAKER_WEIGHTS
    compiled = dict(weights)
    compiled["mg_vec"] = [float(mg_map.get(n, DEFAULT_MG_WEIGHTS[i])) for i, n in enumerate(FEATURE_NAMES)]
    compiled["eg_vec"] = [float(eg_map.get(n, DEFAULT_EG_WEIGHTS[i])) for i, n in enumerate(FEATURE_NAMES)]
    compiled["tb_vec"] = [float(tb_map.get(n, DEFAULT_TIEBREAKER_WEIGHTS[n])) for n in TIEBREAKER_NAMES]
    return compiled


def game_phase(board: chess.Board) -> float:
    """Return endgame phase in [0.0 (opening/MG), 1.0 (pure endgame)]."""
    phase_points = (
        chess.popcount(board.knights)
        + chess.popcount(board.bishops)
        + 2 * chess.popcount(board.rooks)
        + 4 * chess.popcount(board.queens)
    )
    return max(0.0, min(1.0, 1.0 - phase_points / 24.0))


def _pawn_flaw_score(pawns_mask: int) -> int:
    doubled = 0
    isolated = 0
    for f in range(8):
        f_pawns = pawns_mask & _FILE_MASKS[f]
        if f_pawns:
            c = chess.popcount(f_pawns)
            if c > 1:
                doubled += c - 1
            if not (pawns_mask & _ADJ_FILE_MASKS[f]):
                isolated += c
    return doubled + isolated


def _king_shield_count(board: chess.Board, color: chess.Color) -> int:
    ksq = board.king(color)
    if ksq is None:
        return 0
    kf = chess.square_file(ksq)
    kr = chess.square_rank(ksq)
    fwd = 1 if color == chess.WHITE else -1
    nr = kr + fwd
    if not (0 <= nr <= 7):
        return 0
    pawns = board.pieces_mask(chess.PAWN, color)
    shield = 0
    for df in (-1, 0, 1):
        nf = kf + df
        if 0 <= nf <= 7 and (pawns & chess.BB_SQUARES[chess.square(nf, nr)]):
            shield += 1
    return shield


def _rook_coordination_score(board: chess.Board, color: chess.Color) -> float:
    own_pawns = board.pieces_mask(chess.PAWN, color)
    opp_pawns = board.pieces_mask(chess.PAWN, not color)
    rooks = board.pieces_mask(chess.ROOK, color)
    seventh = 6 if color == chess.WHITE else 1
    score = 0.0
    for sq in chess.scan_forward(rooks):
        f = chess.square_file(sq)
        r = chess.square_rank(sq)
        fm = _FILE_MASKS[f]
        if not (own_pawns & fm):
            score += 1.0 if (opp_pawns & fm) else 1.8
        if r == seventh:
            score += 1.4
    # Connected rooks bonus
    if chess.popcount(rooks) >= 2:
        r_sqs = list(chess.scan_forward(rooks))
        if board.attacks_mask(r_sqs[0]) & chess.BB_SQUARES[r_sqs[1]]:
            score += 0.8
    return score


def _side_attack_summary(board: chess.Board, color: chess.Color) -> tuple[int, int, int, int]:
    """Return (attack_mobility, tension_hits, overload_targets, enemy_king_ring_hits)."""
    enemy = not color
    enemy_occ = board.occupied_co[enemy]
    enemy_king_sq = board.king(enemy)
    enemy_ring = _KING_RING_MASKS[enemy_king_sq] if enemy_king_sq is not None else 0
    enemy_non_king = enemy_occ & ~(chess.BB_SQUARES[enemy_king_sq] if enemy_king_sq is not None else 0)
    own_occ = board.occupied_co[color]

    mobility = 0
    attacked_enemy_mask = 0
    ring_hits = 0
    lesser_attack_mask = 0

    for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        pieces = board.pieces_mask(pt, color)
        while pieces:
            lsb = pieces & -pieces
            sq = lsb.bit_length() - 1
            pieces ^= lsb
            atk = board.attacks_mask(sq)
            if pt != chess.PAWN:
                mobility += chess.popcount(atk & ~own_occ)
            if atk & enemy_ring:
                ring_hits += chess.popcount(atk & enemy_ring)
            hits = atk & enemy_non_king
            if hits:
                attacked_enemy_mask |= hits
                if pt == chess.PAWN:
                    lesser_attack_mask |= hits & ~board.pieces_mask(chess.PAWN, enemy)
                elif pt in (chess.KNIGHT, chess.BISHOP):
                    lesser_attack_mask |= hits & (board.pieces_mask(chess.ROOK, enemy) | board.pieces_mask(chess.QUEEN, enemy))
                elif pt == chess.ROOK:
                    lesser_attack_mask |= hits & board.pieces_mask(chess.QUEEN, enemy)

    tension_hits = chess.popcount(attacked_enemy_mask)

    # Multi-threat overload: count enemy targets attacked by lesser piece or undefended
    overload_targets = 0
    scan = attacked_enemy_mask
    while scan:
        lsb = scan & -scan
        sq = lsb.bit_length() - 1
        scan ^= lsb
        if (lesser_attack_mask & lsb) or not board.is_attacked_by(enemy, sq):
            overload_targets += 1

    return mobility, tension_hits, overload_targets, ring_hits


def extract_features(
    board: chess.Board,
    opponent_time_ratio: float = 1.0,
    clock_adv_color: chess.Color | None = None,
) -> tuple[list[float], list[float], float]:
    """Extract White-POV pure Carlsen feature vector (mg_vec, eg_vec, phase).

    opponent_time_ratio = opponent_time / max(1, own_time) clamped to [0.1, 2.0]
    from the perspective of clock_adv_color (defaults to board.turn).
    When opponent is low on clock (< 0.85), clock_pressure_complexity scales up
    practical board complexity (tension, imbalance, king anxiety, multi-threats)
    in favor of the side with more remaining clock.
    """
    phase = game_phase(board)
    wp = chess.popcount(board.pieces_mask(chess.PAWN, chess.WHITE))
    bp = chess.popcount(board.pieces_mask(chess.PAWN, chess.BLACK))
    wn = chess.popcount(board.pieces_mask(chess.KNIGHT, chess.WHITE))
    bn = chess.popcount(board.pieces_mask(chess.KNIGHT, chess.BLACK))
    wb = chess.popcount(board.pieces_mask(chess.BISHOP, chess.WHITE))
    bb = chess.popcount(board.pieces_mask(chess.BISHOP, chess.BLACK))
    wr = chess.popcount(board.pieces_mask(chess.ROOK, chess.WHITE))
    br = chess.popcount(board.pieces_mask(chess.ROOK, chess.BLACK))
    wq = chess.popcount(board.pieces_mask(chess.QUEEN, chess.WHITE))
    bq = chess.popcount(board.pieces_mask(chess.QUEEN, chess.BLACK))

    mat_diff_cp = (
        100 * (wp - bp)
        + 310 * (wn - bn)
        + 325 * (wb - bb)
        + 500 * (wr - br)
        + 925 * (wq - bq)
    )

    # 5-6: Queen trade simplification vs Queen keep complexity
    queens_off = 1.0 if (wq == 0 and bq == 0) else 0.0
    queens_both = 1.0 if (wq > 0 and bq > 0) else 0.0
    # When ahead by >= 70 cp, trading queens simplifies cleanly into Carlsen's technical conversion
    if mat_diff_cp >= 70:
        f_q_trade_simp = queens_off * min(2.0, mat_diff_cp / 150.0)
        f_q_keep_complex = 0.0
    elif mat_diff_cp <= -70:
        f_q_trade_simp = -queens_off * min(2.0, (-mat_diff_cp) / 150.0)
        f_q_keep_complex = 0.0
    else:
        f_q_trade_simp = 0.0
        # Near-equal: keeping queens preserves winning complexity for side with initiative/turn
        f_q_keep_complex = queens_both * (0.45 if board.turn == chess.WHITE else -0.45)

    # 7: Prophylactic king/pawn nudge (middlegame shelter + luft / tucked king)
    w_pawns_mask = board.pieces_mask(chess.PAWN, chess.WHITE)
    b_pawns_mask = board.pieces_mask(chess.PAWN, chess.BLACK)
    w_king_sq = board.king(chess.WHITE)
    b_king_sq = board.king(chess.BLACK)
    w_king_mask = chess.BB_SQUARES[w_king_sq] if w_king_sq is not None else 0
    b_king_mask = chess.BB_SQUARES[b_king_sq] if b_king_sq is not None else 0

    w_proph = (
        0.5 * _king_shield_count(board, chess.WHITE)
        + (0.45 if (w_pawns_mask & _WHITE_LUFT_MASK) else 0.0)
        + (0.55 if (w_king_mask & _WHITE_CORNER_KINGS) else 0.0)
    )
    b_proph = (
        0.5 * _king_shield_count(board, chess.BLACK)
        + (0.45 if (b_pawns_mask & _BLACK_LUFT_MASK) else 0.0)
        + (0.55 if (b_king_mask & _BLACK_CORNER_KINGS) else 0.0)
    )
    f_proph = (w_proph - b_proph) * (1.0 - 0.7 * phase)

    # 8: Endgame king activation
    w_k_act = (_KING_CENTRALITY[w_king_sq] + 0.35 * chess.square_rank(w_king_sq)) if w_king_sq is not None else 0.0
    b_k_act = (_KING_CENTRALITY[b_king_sq] + 0.35 * (7 - chess.square_rank(b_king_sq))) if b_king_sq is not None else 0.0
    f_eg_king = (w_k_act - b_k_act) * (0.2 + 0.8 * phase)

    # 9: Piece coordination & regrouping
    w_minors = board.pieces_mask(chess.KNIGHT, chess.WHITE) | board.pieces_mask(chess.BISHOP, chess.WHITE)
    b_minors = board.pieces_mask(chess.KNIGHT, chess.BLACK) | board.pieces_mask(chess.BISHOP, chess.BLACK)
    w_coord = _rook_coordination_score(board, chess.WHITE) + 0.65 * chess.popcount(w_minors & _EXTENDED_CENTER_MASK)
    b_coord = _rook_coordination_score(board, chess.BLACK) + 0.65 * chess.popcount(b_minors & _EXTENDED_CENTER_MASK)
    f_coord = w_coord - b_coord

    # 10: Flank pawn probe (a/b/g/h pawns advanced to 4th-6th rank)
    w_flank = chess.popcount(w_pawns_mask & _FLANK_FILES_MASK & _WHITE_CLAMP_RANKS)
    b_flank = chess.popcount(b_pawns_mask & _FLANK_FILES_MASK & _BLACK_CLAMP_RANKS)
    f_flank = float(w_flank - b_flank)

    # 11: Minor piece imbalance (bishop pair + asymmetric minor edge)
    w_bpair = 1.0 if wb >= 2 else 0.0
    b_bpair = 1.0 if bb >= 2 else 0.0
    asym_minor = 0.35 if (wb != bb or wn != bn) else 0.0
    f_minor_imb = (w_bpair - b_bpair) + (asym_minor if (wb > bb) else (-asym_minor if bb > wb else 0.0))

    # 12: Opponent pawn structure micro-damage (enemy isolated + doubled minus own)
    w_flaws = _pawn_flaw_score(w_pawns_mask)
    b_flaws = _pawn_flaw_score(b_pawns_mask)
    f_pawn_dmg = float(b_flaws - w_flaws)

    # 13: Space gain / central clamp
    w_space = (
        chess.popcount(w_pawns_mask & _CENTRAL_FILES_MASK & _WHITE_CLAMP_RANKS)
        + 0.7 * chess.popcount(w_minors & _EXTENDED_CENTER_MASK & _WHITE_CLAMP_RANKS)
    )
    b_space = (
        chess.popcount(b_pawns_mask & _CENTRAL_FILES_MASK & _BLACK_CLAMP_RANKS)
        + 0.7 * chess.popcount(b_minors & _EXTENDED_CENTER_MASK & _BLACK_CLAMP_RANKS)
    )
    f_space = w_space - b_space

    # Attack / mobility / tension / king anxiety summaries
    w_mob, w_tens, w_over, w_kring = _side_attack_summary(board, chess.WHITE)
    b_mob, b_tens, b_over, b_kring = _side_attack_summary(board, chess.BLACK)

    # 14: Move-order flexibility - keep tension (attacking tension maintained)
    f_keep_tens = float(w_tens - b_tens)

    # 15: Move-order flexibility - castling rights / early flexibility
    w_castle_flex = (0.5 if board.has_kingside_castling_rights(chess.WHITE) else 0.0) + (
        0.35 if board.has_queenside_castling_rights(chess.WHITE) else 0.0
    )
    b_castle_flex = (0.5 if board.has_kingside_castling_rights(chess.BLACK) else 0.0) + (
        0.35 if board.has_queenside_castling_rights(chess.BLACK) else 0.0
    )
    f_delay_castle = (w_castle_flex - b_castle_flex) * (1.0 - phase)

    # Bracket B features (16..23)
    # 16: Unresolved tension patience (total tension weighted toward side with better space/mobility)
    total_tension = float(w_tens + b_tens)
    pos_edge_sign = 1.0 if (w_mob + w_space >= b_mob + b_space) else -1.0
    f_tension_patience = min(4.0, total_tension * 0.5) * pos_edge_sign

    # 17: Quiet waiting impatience (positional squeeze when ahead in coordination/space with low material diff)
    squeeze_edge = max(-3.0, min(3.0, 0.35 * (w_coord - b_coord) + 0.25 * (w_space - b_space)))
    f_quiet_waiting = squeeze_edge if abs(mat_diff_cp) <= 180 else (0.3 * squeeze_edge)

    # 18: Asymmetric imbalance complexity (material signature mismatch or opposite bishops)
    asym_flag = 1.0 if (wq, wr, wb, wn) != (bq, br, bb, bn) else 0.0
    if not asym_flag and wb == 1 and bb == 1:
        wsq = chess.lsb(board.pieces_mask(chess.BISHOP, chess.WHITE))
        bsq = chess.lsb(board.pieces_mask(chess.BISHOP, chess.BLACK))
        if ((chess.square_file(wsq) + chess.square_rank(wsq)) & 1) != (
            (chess.square_file(bsq) + chess.square_rank(bsq)) & 1
        ):
            asym_flag = 1.0
    f_asym_complex = asym_flag * (0.6 if (w_mob >= b_mob) else -0.6)

    # 19: King safety anxiety (enemy king ring pressure amplified when enemy shield is weak and own queen is on)
    w_shield = _king_shield_count(board, chess.WHITE)
    b_shield = _king_shield_count(board, chess.BLACK)
    w_k_anxiety = float(w_kring) * (1.4 if (wq > 0 and b_shield <= 1) else (1.0 if wq > 0 else 0.35))
    b_k_anxiety = float(b_kring) * (1.4 if (bq > 0 and w_shield <= 1) else (1.0 if bq > 0 else 0.35))
    f_king_anxiety = w_k_anxiety - b_k_anxiety

    # 20: Mobility bind squeeze
    f_mob_squeeze = float(w_mob - b_mob)

    # 21: Multi-threat overload (super-linear reward when presenting >= 2 simultaneous targets)
    w_multi = float(w_over) + (0.75 if w_over >= 2 else 0.0)
    b_multi = float(b_over) + (0.75 if b_over >= 2 else 0.0)
    f_multi_threat = w_multi - b_multi

    # 22: Long equal endgame grind (endgame king + pawn-flaw + space edge in near-equal endgame)
    if phase >= 0.55 and abs(mat_diff_cp) <= 150:
        f_eg_grind = (0.4 * (w_k_act - b_k_act) + 0.5 * (b_flaws - w_flaws) + 0.3 * (w_coord - b_coord)) * phase
    else:
        f_eg_grind = 0.0

    # 23: Clock pressure complexity (amplifies practical complexity for the side ahead on clock)
    opp_ratio = max(0.1, min(2.0, float(opponent_time_ratio)))
    pressure_amp = max(0.0, (0.85 - opp_ratio) / 0.75)
    adv_color = board.turn if clock_adv_color is None else clock_adv_color
    adv_sign = 1.0 if adv_color == chess.WHITE else -1.0
    board_complexity = min(
        4.0,
        0.35 * total_tension
        + 0.65 * asym_flag
        + 0.35 * (w_over + b_over)
        + 0.25 * (w_kring + b_kring),
    )
    f_clock_complex = pressure_amp * board_complexity * adv_sign

    vec = [
        float(wp - bp),
        float(wn - bn),
        float(wb - bb),
        float(wr - br),
        float(wq - bq),
        f_q_trade_simp,
        f_q_keep_complex,
        f_proph,
        f_eg_king,
        f_coord,
        f_flank,
        f_minor_imb,
        f_pawn_dmg,
        f_space,
        f_keep_tens,
        f_delay_castle,
        f_tension_patience,
        f_quiet_waiting,
        f_asym_complex,
        f_king_anxiety,
        f_mob_squeeze,
        f_multi_threat,
        f_eg_grind,
        f_clock_complex,
    ]
    return vec, vec, phase


def _silu(x: float) -> float:
    if x < -40.0:
        return 0.0
    if x > 40.0:
        return x
    return x / (1.0 + math.exp(-x))


def score_from_weights(
    mg_vec: list[float],
    eg_vec: list[float],
    phase: float,
    weights: dict[str, Any],
) -> float:
    """Compute White-POV centipawn evaluation (tapered linear + residual SiLU/Tanh MLP)."""
    mg_w = weights.get("mg_vec")
    eg_w = weights.get("eg_vec")
    if mg_w is None or eg_w is None:
        mg_map = weights.get("mg_weights") or {}
        eg_map = weights.get("eg_weights") or {}
        mg_w = [float(mg_map.get(n, DEFAULT_MG_WEIGHTS[i])) for i, n in enumerate(FEATURE_NAMES)]
        eg_w = [float(eg_map.get(n, DEFAULT_EG_WEIGHTS[i])) for i, n in enumerate(FEATURE_NAMES)]

    one_minus = 1.0 - phase
    mg_dot = 0.0
    eg_dot = 0.0
    for i in range(NUM_FEATURES):
        mg_dot += mg_vec[i] * mg_w[i]
        eg_dot += eg_vec[i] * eg_w[i]
    linear_cp = one_minus * mg_dot + phase * eg_dot

    mlp = weights.get("mlp")
    if not mlp or not mlp.get("enabled"):
        return linear_cp

    w1 = mlp["w1"]
    b1 = mlp["b1"]
    w2 = mlp["w2"]
    b2 = float(mlp.get("b2", 0.0))
    scale_cp = float(mlp.get("scale_cp", 24.0))

    blended = [
        (one_minus * mg_vec[i] + phase * eg_vec[i]) / FEATURE_SCALES[i]
        for i in range(NUM_FEATURES)
    ]
    out = b2
    for j in range(len(b1)):
        row = w1[j]
        acc = b1[j]
        for i in range(NUM_FEATURES):
            acc += row[i] * blended[i]
        out += w2[j] * _silu(acc)

    return linear_cp + scale_cp * math.tanh(out)


def extract_tiebreaker_vector(board: chess.Board, move: chess.Move) -> list[float]:
    """Compute the 8 Bracket C tie-breaker indicators in {-1, 0, +1} for a candidate root move."""
    color = board.turn
    moving_pt = board.piece_type_at(move.from_square)
    captured_pt = board.piece_type_at(move.to_square)
    is_cap = board.is_capture(move)
    is_castle = board.is_castling(move)
    from_file = chess.square_file(move.from_square)
    from_rank = chess.square_rank(move.from_square)
    to_file = chess.square_file(move.to_square)
    to_rank = chess.square_rank(move.to_square)
    start_rank = 0 if color == chess.WHITE else 7
    rel_from = from_rank if color == chess.WHITE else (7 - from_rank)
    rel_to = to_rank if color == chess.WHITE else (7 - to_rank)

    board_after = board.copy(stack=False)
    board_after.push(move)
    gives_check = board_after.is_check()

    # 0. castle_now_vs_delay_castle (+1 castling now, -1 delaying when castling is legal)
    can_castle_now = any(board.is_castling(m) for m in board.legal_moves)
    tb_castle = 1.0 if is_castle else (-1.0 if (can_castle_now and board.ply() <= 28) else 0.0)

    # 1. knight_dev_vs_bishop_dev (+1 developing knight from home rank, -1 developing bishop)
    if not is_cap and from_rank == start_rank and moving_pt == chess.KNIGHT:
        tb_n_vs_b = 1.0
    elif not is_cap and from_rank == start_rank and moving_pt == chess.BISHOP:
        tb_n_vs_b = -1.0
    else:
        tb_n_vs_b = 0.0

    # 2. trade_into_minor_imbalance (+1 B takes N or N takes B, -1 quiet non-capture)
    if is_cap and moving_pt in (chess.BISHOP, chess.KNIGHT) and captured_pt in (chess.BISHOP, chess.KNIGHT) and moving_pt != captured_pt:
        tb_minor_imb = 1.0
    elif not is_cap:
        tb_minor_imb = -0.25
    else:
        tb_minor_imb = 0.0

    # 3. quiet_prophylaxis_vs_developing (+1 quiet prophylaxis h3/a3/Kh1, -1 developing minor from home rank)
    is_proph = (
        not is_cap
        and not gives_check
        and not is_castle
        and (
            (moving_pt == chess.PAWN and from_file in (0, 6, 7) and rel_to in (2, 3) and abs(to_rank - from_rank) == 1)
            or (moving_pt == chess.KING and rel_to == 0 and game_phase(board) < 0.6)
        )
    )
    is_dev = moving_pt in (chess.KNIGHT, chess.BISHOP) and from_rank == start_rank and not is_cap
    tb_proph_dev = 1.0 if is_proph else (-1.0 if is_dev else 0.0)

    # 4. keep_tension_vs_capture (+1 quiet move preserving existing tension, -1 resolving capture)
    _, w_t_b, _, _ = _side_attack_summary(board, chess.WHITE)
    _, b_t_b, _, _ = _side_attack_summary(board, chess.BLACK)
    tens_before = w_t_b + b_t_b
    if is_cap:
        tb_tension = -1.0
    elif tens_before > 0:
        _, w_t_a, _, _ = _side_attack_summary(board_after, chess.WHITE)
        _, b_t_a, _, _ = _side_attack_summary(board_after, chess.BLACK)
        tb_tension = 1.0 if (w_t_a + b_t_a) >= tens_before else 0.0
    else:
        tb_tension = 0.0

    # 5. regroup_retreat_vs_forward_commit (+1 retreating developed piece to regroup, -1 pushing forward)
    if moving_pt in (chess.KNIGHT, chess.BISHOP, chess.QUEEN) and not is_cap and not is_castle:
        if rel_to < rel_from and from_rank != start_rank:
            tb_regroup = 1.0
        elif rel_to > rel_from:
            tb_regroup = -1.0
        else:
            tb_regroup = 0.0
    else:
        tb_regroup = 0.0

    # 6. centralize_rook_vs_pawn_push (+1 centralizing rook to c/d/e/f file, -1 central pawn push)
    if moving_pt == chess.ROOK and not is_cap and to_file in (2, 3, 4, 5):
        tb_rook_pawn = 1.0
    elif moving_pt == chess.PAWN and not is_cap and from_file in (2, 3, 4, 5):
        tb_rook_pawn = -1.0
    else:
        tb_rook_pawn = 0.0

    # 7. accept_pawn_flaw_for_activity (+1 accepting doubled/isolated pawn for activity, -1 keeping clean pawns)
    flaws_before = _pawn_flaw_score(board.pieces_mask(chess.PAWN, color))
    flaws_after = _pawn_flaw_score(board_after.pieces_mask(chess.PAWN, color))
    tb_pawn_flaw = 1.0 if flaws_after > flaws_before else 0.0

    return [
        tb_castle,
        tb_n_vs_b,
        tb_minor_imb,
        tb_proph_dev,
        tb_tension,
        tb_regroup,
        tb_rook_pawn,
        tb_pawn_flaw,
    ]


def score_root_tiebreaker(
    board: chess.Board,
    move: chess.Move,
    opponent_time_ratio: float,
    weights: dict[str, Any],
) -> tuple[float, list[str]]:
    """Score a near-equal root move (<= 30 cp from best) using mined Carlsen Bracket C rules.

    Returns (bonus_cp clamped to [-18, +18], list of fired tie-breaker descriptions).
    """
    vec = extract_tiebreaker_vector(board, move)
    tb_vec = weights.get("tb_vec")
    if tb_vec is None:
        tb_map = weights.get("tiebreaker_weights") or DEFAULT_TIEBREAKER_WEIGHTS
        tb_vec = [float(tb_map.get(n, DEFAULT_TIEBREAKER_WEIGHTS[n])) for n in TIEBREAKER_NAMES]

    # When opponent is low on clock, slightly boost tension/imbalance practical tie-breakers
    opp_ratio = max(0.1, min(2.0, float(opponent_time_ratio)))
    clock_boost = 1.0 + max(0.0, (0.75 - opp_ratio) * 0.4)

    total = 0.0
    fired: list[tuple[float, str]] = []
    for idx, name in enumerate(TIEBREAKER_NAMES):
        ind = vec[idx]
        if ind == 0.0:
            continue
        w = tb_vec[idx]
        if name in ("keep_tension_vs_capture", "trade_into_minor_imbalance"):
            contrib = ind * w * clock_boost
        else:
            contrib = ind * w
        total += contrib
        if abs(contrib) >= 1.5:
            direction = "+" if contrib > 0 else "-"
            fired.append((abs(contrib), f"{name}({direction}{abs(contrib):.1f}cp)"))

    fired.sort(key=lambda item: item[0], reverse=True)
    clamped = max(-18.0, min(18.0, total))
    return clamped, [label for _, label in fired[:3]]


def top_active_principles(
    board: chess.Board,
    weights: dict[str, Any],
    top_k: int = 4,
    pov_color: chess.Color | None = None,
    opponent_time_ratio: float = 1.0,
) -> tuple[float, list[dict[str, Any]]]:
    """Return (pov_score_cp, top_k non-material Carlsen Bracket A/B principles)."""
    pov = board.turn if pov_color is None else pov_color
    mg_vec, eg_vec, phase = extract_features(
        board, opponent_time_ratio=opponent_time_ratio, clock_adv_color=pov
    )
    white_cp = score_from_weights(mg_vec, eg_vec, phase, weights)
    sign = 1.0 if pov == chess.WHITE else -1.0

    mg_w = weights.get("mg_vec") or [float(weights["mg_weights"][n]) for n in FEATURE_NAMES]
    eg_w = weights.get("eg_vec") or [float(weights["eg_weights"][n]) for n in FEATURE_NAMES]

    contribs: list[dict[str, Any]] = []
    one_minus = 1.0 - phase
    for i in range(5, NUM_FEATURES):
        cp_w = one_minus * mg_vec[i] * mg_w[i] + phase * eg_vec[i] * eg_w[i]
        cp_pov = sign * cp_w
        if abs(cp_pov) >= 2.0:
            name = FEATURE_NAMES[i]
            contribs.append({
                "name": name,
                "label": FEATURE_LABELS[name],
                "bracket": FEATURE_BRACKETS[name],
                "cp": round(cp_pov, 1),
            })
    contribs.sort(key=lambda d: abs(d["cp"]), reverse=True)
    return sign * white_cp, contribs[:top_k]
