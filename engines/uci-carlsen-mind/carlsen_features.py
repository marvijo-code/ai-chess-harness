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
from operator import mul
from pathlib import Path
from typing import Any

import chess

ENGINE_DIR = Path(__file__).resolve().parent
STATS_PATH = ENGINE_DIR / "principles_stats.json"
VERSION_PATH = ENGINE_DIR / "VERSION"

# Soft cap on total non-material positional + MLP contribution (centipawns).
# Guarantees Carlsen positional terms can NEVER override losing a minor piece,
# rook, queen, or mate, and enables mathematically exact lazy eval cutoffs in
# quiescence search.
POS_CLAMP_CP: float = 220.0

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

# Default tie-breaker weights seeded directly from mined Carlsen preference z-scores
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

# Precomputed bitmasks and direct python-chess attack table bindings for fast pure-Python eval
_BB_SQ = chess.BB_SQUARES
_BB_ALL = chess.BB_ALL
_NOT_FILE_A = ~chess.BB_FILE_A & _BB_ALL
_NOT_FILE_H = ~chess.BB_FILE_H & _BB_ALL
_BB_KNIGHT_ATK = chess.BB_KNIGHT_ATTACKS
_BB_KING_ATK = chess.BB_KING_ATTACKS
_BB_DIAG_MASKS = chess.BB_DIAG_MASKS
_BB_DIAG_ATK = chess.BB_DIAG_ATTACKS
_BB_FILE_MASKS = chess.BB_FILE_MASKS
_BB_FILE_ATK = chess.BB_FILE_ATTACKS
_BB_RANK_MASKS = chess.BB_RANK_MASKS
_BB_RANK_ATK = chess.BB_RANK_ATTACKS

_EXTENDED_CENTER_MASK = 0
for _sq in (
    chess.C3, chess.D3, chess.E3, chess.F3,
    chess.C4, chess.D4, chess.E4, chess.F4,
    chess.C5, chess.D5, chess.E5, chess.F5,
    chess.C6, chess.D6, chess.E6, chess.F6,
):
    _EXTENDED_CENTER_MASK |= _BB_SQ[_sq]

_CENTRAL_FILES_MASK = chess.BB_FILE_C | chess.BB_FILE_D | chess.BB_FILE_E | chess.BB_FILE_F
_FLANK_FILES_MASK = chess.BB_FILE_A | chess.BB_FILE_B | chess.BB_FILE_G | chess.BB_FILE_H
_WHITE_CLAMP_RANKS = chess.BB_RANK_4 | chess.BB_RANK_5 | chess.BB_RANK_6
_BLACK_CLAMP_RANKS = chess.BB_RANK_5 | chess.BB_RANK_4 | chess.BB_RANK_3
_WHITE_CENTRAL_CLAMP = _CENTRAL_FILES_MASK & _WHITE_CLAMP_RANKS
_BLACK_CENTRAL_CLAMP = _CENTRAL_FILES_MASK & _BLACK_CLAMP_RANKS
_WHITE_EXT_CLAMP = _EXTENDED_CENTER_MASK & _WHITE_CLAMP_RANKS
_BLACK_EXT_CLAMP = _EXTENDED_CENTER_MASK & _BLACK_CLAMP_RANKS
_WHITE_FLANK_CLAMP = _FLANK_FILES_MASK & _WHITE_CLAMP_RANKS
_BLACK_FLANK_CLAMP = _FLANK_FILES_MASK & _BLACK_CLAMP_RANKS
_WHITE_LUFT_MASK = _BB_SQ[chess.A3] | _BB_SQ[chess.H3] | _BB_SQ[chess.G3]
_BLACK_LUFT_MASK = _BB_SQ[chess.A6] | _BB_SQ[chess.H6] | _BB_SQ[chess.G6]
_WHITE_CORNER_KINGS = _BB_SQ[chess.G1] | _BB_SQ[chess.H1] | _BB_SQ[chess.B1]
_BLACK_CORNER_KINGS = _BB_SQ[chess.G8] | _BB_SQ[chess.H8] | _BB_SQ[chess.B8]

_FILE_MASKS = (
    chess.BB_FILE_A, chess.BB_FILE_B, chess.BB_FILE_C, chess.BB_FILE_D,
    chess.BB_FILE_E, chess.BB_FILE_F, chess.BB_FILE_G, chess.BB_FILE_H,
)
_ADJ_FILE_MASKS = tuple(
    (_FILE_MASKS[f - 1] if f > 0 else 0) | (_FILE_MASKS[f + 1] if f < 7 else 0)
    for f in range(8)
)
_KING_RING_MASKS = tuple(_BB_KING_ATK[sq] | _BB_SQ[sq] for sq in range(64))

_WHITE_SHIELD_MASKS = [0] * 64
_BLACK_SHIELD_MASKS = [0] * 64
_KING_CENTRALITY = [0.0] * 64
_KING_ACT_W = [0.0] * 64
_KING_ACT_B = [0.0] * 64
_SQ_COLOR = [0] * 64
for _sq in range(64):
    _f = _sq & 7
    _r = _sq >> 3
    _SQ_COLOR[_sq] = (_f + _r) & 1
    _dist = min(abs(_f - cf) + abs(_r - cr) for cf, cr in ((3, 3), (4, 3), (3, 4), (4, 4)))
    _cent = 6.0 - float(_dist)
    _KING_CENTRALITY[_sq] = _cent
    _KING_ACT_W[_sq] = _cent + 0.35 * _r
    _KING_ACT_B[_sq] = _cent + 0.35 * (7 - _r)
    if _r < 7:
        _m = 0
        for _df in (-1, 0, 1):
            _nf = _f + _df
            if 0 <= _nf <= 7:
                _m |= _BB_SQ[((_r + 1) << 3) | _nf]
        _WHITE_SHIELD_MASKS[_sq] = _m
    if _r > 0:
        _m = 0
        for _df in (-1, 0, 1):
            _nf = _f + _df
            if 0 <= _nf <= 7:
                _m |= _BB_SQ[((_r - 1) << 3) | _nf]
        _BLACK_SHIELD_MASKS[_sq] = _m

_WHITE_SHIELD_MASKS_T = tuple(_WHITE_SHIELD_MASKS)
_BLACK_SHIELD_MASKS_T = tuple(_BLACK_SHIELD_MASKS)
_KING_ACT_W_T = tuple(_KING_ACT_W)
_KING_ACT_B_T = tuple(_KING_ACT_B)
_SQ_COLOR_T = tuple(_SQ_COLOR)

_WHITE_CASTLE_KS = chess.BB_H1
_WHITE_CASTLE_QS = chess.BB_A1
_BLACK_CASTLE_KS = chess.BB_H8
_BLACK_CASTLE_QS = chess.BB_A8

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
        # Smooth signed centipawn tie-breaker bounded in [-10, +10] cp
        signed = (pref - 0.5) * 20.0 + max(-3.0, min(3.0, z * 0.25))
        weights[key] = round(max(-10.0, min(10.0, signed)), 3)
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
    mg_vec = tuple(float(mg_map.get(n, DEFAULT_MG_WEIGHTS[i])) for i, n in enumerate(FEATURE_NAMES))
    eg_vec = tuple(float(eg_map.get(n, DEFAULT_EG_WEIGHTS[i])) for i, n in enumerate(FEATURE_NAMES))
    compiled["mg_vec"] = mg_vec
    compiled["eg_vec"] = eg_vec
    compiled["tb_vec"] = tuple(float(tb_map.get(n, DEFAULT_TIEBREAKER_WEIGHTS[n])) for n in TIEBREAKER_NAMES)
    mlp = weights.get("mlp")
    if mlp and mlp.get("enabled"):
        w1 = mlp["w1"]
        inv_scales = [1.0 / s for s in FEATURE_SCALES]
        compiled["mlp_fast"] = (
            tuple(tuple(row[i] * inv_scales[i] for i in range(NUM_FEATURES)) for row in w1),
            tuple(float(v) for v in mlp["b1"]),
            tuple(float(v) for v in mlp["w2"]),
            float(mlp.get("b2", 0.0)),
            float(mlp.get("scale_cp", 24.0)),
        )
    else:
        compiled["mlp_fast"] = None
    return compiled


def game_phase(board: chess.Board) -> float:
    """Return endgame phase in [0.0 (opening/MG), 1.0 (pure endgame)]."""
    phase_points = (
        board.knights.bit_count()
        + board.bishops.bit_count()
        + 2 * board.rooks.bit_count()
        + 4 * board.queens.bit_count()
    )
    if phase_points >= 24:
        return 0.0
    return 1.0 - phase_points / 24.0


def fast_material_cp(board: chess.Board, weights: dict[str, Any]) -> float:
    """Return exact White-POV tapered material score (features 0..4) in centipawns."""
    occ_w = board.occupied_co[chess.WHITE]
    occ_b = board.occupied_co[chess.BLACK]
    pawns = board.pawns
    knights = board.knights
    bishops = board.bishops
    rooks = board.rooks
    queens = board.queens

    dp = (pawns & occ_w).bit_count() - (pawns & occ_b).bit_count()
    wn = (knights & occ_w).bit_count()
    bn = (knights & occ_b).bit_count()
    wb = (bishops & occ_w).bit_count()
    bb = (bishops & occ_b).bit_count()
    wr = (rooks & occ_w).bit_count()
    br = (rooks & occ_b).bit_count()
    wq = (queens & occ_w).bit_count()
    bq = (queens & occ_b).bit_count()

    phase_points = wn + bn + wb + bb + 2 * (wr + br) + 4 * (wq + bq)
    phase = 0.0 if phase_points >= 24 else (1.0 - phase_points / 24.0)
    one_minus = 1.0 - phase

    mg_w = weights["mg_vec"]
    eg_w = weights["eg_vec"]
    dn = wn - bn
    db = wb - bb
    dr = wr - br
    dq = wq - bq
    mg_mat = dp * mg_w[0] + dn * mg_w[1] + db * mg_w[2] + dr * mg_w[3] + dq * mg_w[4]
    eg_mat = dp * eg_w[0] + dn * eg_w[1] + db * eg_w[2] + dr * eg_w[3] + dq * eg_w[4]
    return one_minus * mg_mat + phase * eg_mat


_PAWN_FLAW_CACHE: dict[int, int] = {}


def _pawn_flaw_score(pawns_mask: int) -> int:
    if not pawns_mask:
        return 0
    cached = _PAWN_FLAW_CACHE.get(pawns_mask)
    if cached is not None:
        return cached
    flaws = 0
    for f in range(8):
        f_pawns = pawns_mask & _FILE_MASKS[f]
        if f_pawns:
            c = f_pawns.bit_count()
            if c > 1:
                flaws += c - 1
            if not (pawns_mask & _ADJ_FILE_MASKS[f]):
                flaws += c
    if len(_PAWN_FLAW_CACHE) > 32_768:
        _PAWN_FLAW_CACHE.clear()
    _PAWN_FLAW_CACHE[pawns_mask] = flaws
    return flaws


def _fast_both_sides_attacks(
    occ: int,
    occ_w: int,
    occ_b: int,
    wp_bb: int,
    bp_bb: int,
    wn_bb: int,
    bn_bb: int,
    wb_bb: int,
    bb_bb: int,
    wr_bb: int,
    br_bb: int,
    wq_bb: int,
    bq_bb: int,
    w_king_sq: int | None,
    b_king_sq: int | None,
) -> tuple[int, int, int, int, int, int, int, int, float, float]:
    """Single-pass bitboard computation of both sides' attack summaries and rook coordination.

    Returns:
        (w_mob, w_tens, w_over, w_kring, b_mob, b_tens, b_over, b_kring, w_rcoord, b_rcoord)
    """
    diag_masks = _BB_DIAG_MASKS
    diag_atk = _BB_DIAG_ATK
    file_masks = _BB_FILE_MASKS
    file_atk = _BB_FILE_ATK
    rank_masks = _BB_RANK_MASKS
    rank_atk = _BB_RANK_ATK
    knight_atk = _BB_KNIGHT_ATK

    w_king_mask = _BB_SQ[w_king_sq] if w_king_sq is not None else 0
    b_king_mask = _BB_SQ[b_king_sq] if b_king_sq is not None else 0
    w_ring = _KING_RING_MASKS[w_king_sq] if w_king_sq is not None else 0
    b_ring = _KING_RING_MASKS[b_king_sq] if b_king_sq is not None else 0
    w_non_king = occ_w & ~w_king_mask
    b_non_king = occ_b & ~b_king_mask

    not_occ_w = ~occ_w
    not_occ_b = ~occ_b
    b_rooks_queens = br_bb | bq_bb
    w_rooks_queens = wr_bb | wq_bb
    b_non_pawns = b_non_king & ~bp_bb
    w_non_pawns = w_non_king & ~wp_bb

    # --- White attacks ---
    w_pawn_atk = (((wp_bb & _NOT_FILE_A) << 7) | ((wp_bb & _NOT_FILE_H) << 9)) & _BB_ALL
    w_all_atk = w_pawn_atk | (_BB_KING_ATK[w_king_sq] if w_king_sq is not None else 0)
    w_attacked_enemy = w_pawn_atk & b_non_king
    w_lesser = w_pawn_atk & b_non_pawns
    # Pawn ring hits (at most 2 pawns hit a given square, bit_count is close and fast)
    w_kring = (w_pawn_atk & b_ring).bit_count()
    w_mob = 0

    bb = wn_bb
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        atk = knight_atk[sq]
        w_all_atk |= atk
        w_mob += (atk & not_occ_w).bit_count()
        if atk & b_ring:
            w_kring += (atk & b_ring).bit_count()
        hits = atk & b_non_king
        if hits:
            w_attacked_enemy |= hits
            w_lesser |= hits & b_rooks_queens

    bb = wb_bb
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        atk = diag_atk[sq][diag_masks[sq] & occ]
        w_all_atk |= atk
        w_mob += (atk & not_occ_w).bit_count()
        if atk & b_ring:
            w_kring += (atk & b_ring).bit_count()
        hits = atk & b_non_king
        if hits:
            w_attacked_enemy |= hits
            w_lesser |= hits & b_rooks_queens

    w_rcoord = 0.0
    w_rook_atks = 0
    w_rook_cnt = 0
    bb = wr_bb
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        w_rook_cnt += 1
        atk = file_atk[sq][file_masks[sq] & occ] | rank_atk[sq][rank_masks[sq] & occ]
        w_all_atk |= atk
        w_rook_atks |= atk
        w_mob += (atk & not_occ_w).bit_count()
        if atk & b_ring:
            w_kring += (atk & b_ring).bit_count()
        hits = atk & b_non_king
        if hits:
            w_attacked_enemy |= hits
            w_lesser |= hits & bq_bb
        fm = _FILE_MASKS[sq & 7]
        if not (wp_bb & fm):
            w_rcoord += 1.0 if (bp_bb & fm) else 1.8
        if (sq >> 3) == 6:
            w_rcoord += 1.4
    if w_rook_cnt >= 2 and (w_rook_atks & wr_bb):
        w_rcoord += 0.8

    bb = wq_bb
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        atk = (
            diag_atk[sq][diag_masks[sq] & occ]
            | file_atk[sq][file_masks[sq] & occ]
            | rank_atk[sq][rank_masks[sq] & occ]
        )
        w_all_atk |= atk
        w_mob += (atk & not_occ_w).bit_count()
        if atk & b_ring:
            w_kring += (atk & b_ring).bit_count()
        hits = atk & b_non_king
        if hits:
            w_attacked_enemy |= hits

    # --- Black attacks ---
    b_pawn_atk = ((bp_bb & _NOT_FILE_H) >> 7) | ((bp_bb & _NOT_FILE_A) >> 9)
    b_all_atk = b_pawn_atk | (_BB_KING_ATK[b_king_sq] if b_king_sq is not None else 0)
    b_attacked_enemy = b_pawn_atk & w_non_king
    b_lesser = b_pawn_atk & w_non_pawns
    b_kring = (b_pawn_atk & w_ring).bit_count()
    b_mob = 0

    bb = bn_bb
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        atk = knight_atk[sq]
        b_all_atk |= atk
        b_mob += (atk & not_occ_b).bit_count()
        if atk & w_ring:
            b_kring += (atk & w_ring).bit_count()
        hits = atk & w_non_king
        if hits:
            b_attacked_enemy |= hits
            b_lesser |= hits & w_rooks_queens

    bb = bb_bb
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        atk = diag_atk[sq][diag_masks[sq] & occ]
        b_all_atk |= atk
        b_mob += (atk & not_occ_b).bit_count()
        if atk & w_ring:
            b_kring += (atk & w_ring).bit_count()
        hits = atk & w_non_king
        if hits:
            b_attacked_enemy |= hits
            b_lesser |= hits & w_rooks_queens

    b_rcoord = 0.0
    b_rook_atks = 0
    b_rook_cnt = 0
    bb = br_bb
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        b_rook_cnt += 1
        atk = file_atk[sq][file_masks[sq] & occ] | rank_atk[sq][rank_masks[sq] & occ]
        b_all_atk |= atk
        b_rook_atks |= atk
        b_mob += (atk & not_occ_b).bit_count()
        if atk & w_ring:
            b_kring += (atk & w_ring).bit_count()
        hits = atk & w_non_king
        if hits:
            b_attacked_enemy |= hits
            b_lesser |= hits & wq_bb
        fm = _FILE_MASKS[sq & 7]
        if not (bp_bb & fm):
            b_rcoord += 1.0 if (wp_bb & fm) else 1.8
        if (sq >> 3) == 1:
            b_rcoord += 1.4
    if b_rook_cnt >= 2 and (b_rook_atks & br_bb):
        b_rcoord += 0.8

    bb = bq_bb
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        atk = (
            diag_atk[sq][diag_masks[sq] & occ]
            | file_atk[sq][file_masks[sq] & occ]
            | rank_atk[sq][rank_masks[sq] & occ]
        )
        b_all_atk |= atk
        b_mob += (atk & not_occ_b).bit_count()
        if atk & w_ring:
            b_kring += (atk & w_ring).bit_count()
        hits = atk & w_non_king
        if hits:
            b_attacked_enemy |= hits

    w_tens = w_attacked_enemy.bit_count()
    b_tens = b_attacked_enemy.bit_count()
    # Multi-threat overload: targets attacked by lesser piece OR undefended by opponent
    w_over = (w_lesser | (w_attacked_enemy & ~b_all_atk)).bit_count()
    b_over = (b_lesser | (b_attacked_enemy & ~w_all_atk)).bit_count()

    return (
        w_mob, w_tens, w_over, w_kring,
        b_mob, b_tens, b_over, b_kring,
        w_rcoord, b_rcoord,
    )


def _side_attack_summary(board: chess.Board, color: chess.Color) -> tuple[int, int, int, int]:
    """Compatibility helper returning (mobility, tension_hits, overload_targets, king_ring_hits)."""
    occ_w = board.occupied_co[chess.WHITE]
    occ_b = board.occupied_co[chess.BLACK]
    pawns = board.pawns
    knights = board.knights
    bishops = board.bishops
    rooks = board.rooks
    queens = board.queens
    res = _fast_both_sides_attacks(
        board.occupied, occ_w, occ_b,
        pawns & occ_w, pawns & occ_b,
        knights & occ_w, knights & occ_b,
        bishops & occ_w, bishops & occ_b,
        rooks & occ_w, rooks & occ_b,
        queens & occ_w, queens & occ_b,
        board.king(chess.WHITE), board.king(chess.BLACK),
    )
    if color == chess.WHITE:
        return res[0], res[1], res[2], res[3]
    return res[4], res[5], res[6], res[7]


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
    occ = board.occupied
    occ_w = board.occupied_co[chess.WHITE]
    occ_b = board.occupied_co[chess.BLACK]
    pawns = board.pawns
    knights = board.knights
    bishops = board.bishops
    rooks = board.rooks
    queens = board.queens
    kings = board.kings

    wp_bb = pawns & occ_w
    bp_bb = pawns & occ_b
    wn_bb = knights & occ_w
    bn_bb = knights & occ_b
    wb_bb = bishops & occ_w
    bb_bb = bishops & occ_b
    wr_bb = rooks & occ_w
    br_bb = rooks & occ_b
    wq_bb = queens & occ_w
    bq_bb = queens & occ_b
    wk_bb = kings & occ_w
    bk_bb = kings & occ_b

    wp = wp_bb.bit_count()
    bp = bp_bb.bit_count()
    wn = wn_bb.bit_count()
    bn = bn_bb.bit_count()
    wb = wb_bb.bit_count()
    bb = bb_bb.bit_count()
    wr = wr_bb.bit_count()
    br = br_bb.bit_count()
    wq = wq_bb.bit_count()
    bq = bq_bb.bit_count()

    phase_points = wn + bn + wb + bb + 2 * (wr + br) + 4 * (wq + bq)
    phase = 0.0 if phase_points >= 24 else (1.0 - phase_points / 24.0)

    mat_diff_cp = (
        100 * (wp - bp)
        + 310 * (wn - bn)
        + 325 * (wb - bb)
        + 500 * (wr - br)
        + 925 * (wq - bq)
    )

    # 5-6: Queen trade simplification vs Queen keep complexity
    if mat_diff_cp >= 70:
        f_q_trade_simp = (min(2.0, mat_diff_cp / 150.0) if (wq == 0 and bq == 0) else 0.0)
        f_q_keep_complex = 0.0
    elif mat_diff_cp <= -70:
        f_q_trade_simp = (-min(2.0, (-mat_diff_cp) / 150.0) if (wq == 0 and bq == 0) else 0.0)
        f_q_keep_complex = 0.0
    else:
        f_q_trade_simp = 0.0
        f_q_keep_complex = (0.45 if board.turn else -0.45) if (wq > 0 and bq > 0) else 0.0

    # 7: Prophylactic king/pawn nudge (middlegame shelter + luft / tucked king)
    w_king_sq = (wk_bb.bit_length() - 1) if wk_bb else None
    b_king_sq = (bk_bb.bit_length() - 1) if bk_bb else None
    w_shield = (wp_bb & _WHITE_SHIELD_MASKS_T[w_king_sq]).bit_count() if w_king_sq is not None else 0
    b_shield = (bp_bb & _BLACK_SHIELD_MASKS_T[b_king_sq]).bit_count() if b_king_sq is not None else 0

    w_proph = (
        0.5 * w_shield
        + (0.45 if (wp_bb & _WHITE_LUFT_MASK) else 0.0)
        + (0.55 if (wk_bb & _WHITE_CORNER_KINGS) else 0.0)
    )
    b_proph = (
        0.5 * b_shield
        + (0.45 if (bp_bb & _BLACK_LUFT_MASK) else 0.0)
        + (0.55 if (bk_bb & _BLACK_CORNER_KINGS) else 0.0)
    )
    f_proph = (w_proph - b_proph) * (1.0 - 0.7 * phase)

    # 8: Endgame king activation
    w_k_act = _KING_ACT_W_T[w_king_sq] if w_king_sq is not None else 0.0
    b_k_act = _KING_ACT_B_T[b_king_sq] if b_king_sq is not None else 0.0
    f_eg_king = (w_k_act - b_k_act) * (0.2 + 0.8 * phase)

    # Single-pass attacks, mobility, tension, overload, king ring, and rook coordination
    (
        w_mob, w_tens, w_over, w_kring,
        b_mob, b_tens, b_over, b_kring,
        w_rcoord, b_rcoord,
    ) = _fast_both_sides_attacks(
        occ, occ_w, occ_b,
        wp_bb, bp_bb, wn_bb, bn_bb, wb_bb, bb_bb, wr_bb, br_bb, wq_bb, bq_bb,
        w_king_sq, b_king_sq,
    )

    # 9: Piece coordination & regrouping
    w_minors = wn_bb | wb_bb
    b_minors = bn_bb | bb_bb
    w_coord = w_rcoord + 0.65 * (w_minors & _EXTENDED_CENTER_MASK).bit_count()
    b_coord = b_rcoord + 0.65 * (b_minors & _EXTENDED_CENTER_MASK).bit_count()
    f_coord = w_coord - b_coord

    # 10: Flank pawn probe (a/b/g/h pawns advanced to 4th-6th rank)
    f_flank = float((wp_bb & _WHITE_FLANK_CLAMP).bit_count() - (bp_bb & _BLACK_FLANK_CLAMP).bit_count())

    # 11: Minor piece imbalance (bishop pair + asymmetric minor edge)
    w_bpair = 1.0 if wb >= 2 else 0.0
    b_bpair = 1.0 if bb >= 2 else 0.0
    asym_minor = 0.35 if (wb != bb or wn != bn) else 0.0
    f_minor_imb = (w_bpair - b_bpair) + (asym_minor if (wb > bb) else (-asym_minor if bb > wb else 0.0))

    # 12: Opponent pawn structure micro-damage (enemy isolated + doubled minus own)
    w_flaws = _pawn_flaw_score(wp_bb)
    b_flaws = _pawn_flaw_score(bp_bb)
    f_pawn_dmg = float(b_flaws - w_flaws)

    # 13: Space gain / central clamp
    w_space = (wp_bb & _WHITE_CENTRAL_CLAMP).bit_count() + 0.7 * (w_minors & _WHITE_EXT_CLAMP).bit_count()
    b_space = (bp_bb & _BLACK_CENTRAL_CLAMP).bit_count() + 0.7 * (b_minors & _BLACK_EXT_CLAMP).bit_count()
    f_space = w_space - b_space

    # 14: Move-order flexibility - keep tension (attacking tension maintained)
    f_keep_tens = float(w_tens - b_tens)

    # 15: Move-order flexibility - castling rights / early flexibility
    cr = board.castling_rights
    w_castle_flex = (0.5 if (cr & _WHITE_CASTLE_KS) else 0.0) + (0.35 if (cr & _WHITE_CASTLE_QS) else 0.0)
    b_castle_flex = (0.5 if (cr & _BLACK_CASTLE_KS) else 0.0) + (0.35 if (cr & _BLACK_CASTLE_QS) else 0.0)
    f_delay_castle = (w_castle_flex - b_castle_flex) * (1.0 - phase)

    # Bracket B features (16..23)
    # 16: Unresolved tension patience
    total_tension = float(w_tens + b_tens)
    pos_edge_sign = 1.0 if (w_mob + w_space >= b_mob + b_space) else -1.0
    f_tension_patience = (4.0 if total_tension >= 8.0 else total_tension * 0.5) * pos_edge_sign

    # 17: Quiet waiting impatience
    squeeze_raw = 0.35 * f_coord + 0.25 * f_space
    squeeze_edge = -3.0 if squeeze_raw < -3.0 else (3.0 if squeeze_raw > 3.0 else squeeze_raw)
    f_quiet_waiting = squeeze_edge if (-180 <= mat_diff_cp <= 180) else (0.3 * squeeze_edge)

    # 18: Asymmetric imbalance complexity
    asym_flag = 1.0 if (wq != bq or wr != br or wb != bb or wn != bn) else 0.0
    if not asym_flag and wb == 1 and bb == 1:
        wsq = wb_bb.bit_length() - 1
        bsq = bb_bb.bit_length() - 1
        if _SQ_COLOR_T[wsq] != _SQ_COLOR_T[bsq]:
            asym_flag = 1.0
    f_asym_complex = asym_flag * (0.6 if (w_mob >= b_mob) else -0.6)

    # 19: King safety anxiety
    w_k_anxiety = float(w_kring) * (1.4 if (wq > 0 and b_shield <= 1) else (1.0 if wq > 0 else 0.35))
    b_k_anxiety = float(b_kring) * (1.4 if (bq > 0 and w_shield <= 1) else (1.0 if bq > 0 else 0.35))
    f_king_anxiety = w_k_anxiety - b_k_anxiety

    # 20: Mobility bind squeeze
    f_mob_squeeze = float(w_mob - b_mob)

    # 21: Multi-threat overload
    w_multi = float(w_over) + (0.75 if w_over >= 2 else 0.0)
    b_multi = float(b_over) + (0.75 if b_over >= 2 else 0.0)
    f_multi_threat = w_multi - b_multi

    # 22: Long equal endgame grind
    if phase >= 0.55 and (-150 <= mat_diff_cp <= 150):
        f_eg_grind = (0.4 * (w_k_act - b_k_act) + 0.5 * f_pawn_dmg + 0.3 * f_coord) * phase
    else:
        f_eg_grind = 0.0

    # 23: Clock pressure complexity
    opp_ratio = 0.1 if opponent_time_ratio < 0.1 else (2.0 if opponent_time_ratio > 2.0 else opponent_time_ratio)
    if opp_ratio < 0.85:
        pressure_amp = (0.85 - opp_ratio) / 0.75
        adv_color = board.turn if clock_adv_color is None else clock_adv_color
        adv_sign = 1.0 if adv_color else -1.0
        comp = 0.35 * total_tension + 0.65 * asym_flag + 0.35 * (w_over + b_over) + 0.25 * (w_kring + b_kring)
        if comp > 4.0:
            comp = 4.0
        f_clock_complex = pressure_amp * comp * adv_sign
    else:
        f_clock_complex = 0.0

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


def score_from_weights(
    mg_vec: list[float],
    eg_vec: list[float],
    phase: float,
    weights: dict[str, Any],
) -> float:
    """Compute White-POV centipawn evaluation (tapered linear + clamped positional + residual MLP).

    Material (features 0..4) is unbounded; positional terms (features 5..23) plus
    the residual MLP are smoothly clamped to [-POS_CLAMP_CP, +POS_CLAMP_CP] so
    positional heuristics can NEVER override losing a minor piece, rook, queen, or mate.
    """
    mg_w = weights.get("mg_vec")
    eg_w = weights.get("eg_vec")
    if mg_w is None or eg_w is None:
        mg_map = weights.get("mg_weights") or {}
        eg_map = weights.get("eg_weights") or {}
        mg_w = tuple(float(mg_map.get(n, DEFAULT_MG_WEIGHTS[i])) for i, n in enumerate(FEATURE_NAMES))
        eg_w = tuple(float(eg_map.get(n, DEFAULT_EG_WEIGHTS[i])) for i, n in enumerate(FEATURE_NAMES))

    one_minus = 1.0 - phase
    if mg_vec is eg_vec:
        v = mg_vec
        mat_mg = v[0] * mg_w[0] + v[1] * mg_w[1] + v[2] * mg_w[2] + v[3] * mg_w[3] + v[4] * mg_w[4]
        mat_eg = v[0] * eg_w[0] + v[1] * eg_w[1] + v[2] * eg_w[2] + v[3] * eg_w[3] + v[4] * eg_w[4]
        material_cp = one_minus * mat_mg + phase * mat_eg

        total_mg = sum(map(mul, v, mg_w))
        total_eg = sum(map(mul, v, eg_w))
        pos_cp = one_minus * (total_mg - mat_mg) + phase * (total_eg - mat_eg)

        mlp_fast = weights.get("mlp_fast")
        if mlp_fast is not None:
            w1_scaled, b1, w2, b2, scale_cp = mlp_fast
            exp = math.exp
            out = b2
            for row, bj, w2j in zip(w1_scaled, b1, w2):
                acc = bj + sum(map(mul, row, v))
                if acc < -40.0:
                    continue
                act = acc if acc > 40.0 else acc / (1.0 + exp(-acc))
                out += w2j * act
            pos_cp += scale_cp * math.tanh(out)
        else:
            mlp = weights.get("mlp")
            if mlp and mlp.get("enabled"):
                w1 = mlp["w1"]
                b1 = mlp["b1"]
                w2 = mlp["w2"]
                b2 = float(mlp.get("b2", 0.0))
                scale_cp = float(mlp.get("scale_cp", 24.0))
                blended = [v[i] / FEATURE_SCALES[i] for i in range(NUM_FEATURES)]
                exp = math.exp
                out = b2
                for j in range(len(b1)):
                    row = w1[j]
                    acc = b1[j]
                    for i in range(NUM_FEATURES):
                        acc += row[i] * blended[i]
                    act = 0.0 if acc < -40.0 else (acc if acc > 40.0 else acc / (1.0 + exp(-acc)))
                    out += w2[j] * act
                pos_cp += scale_cp * math.tanh(out)
    else:
        mat_mg = sum(mg_vec[i] * mg_w[i] for i in range(5))
        mat_eg = sum(eg_vec[i] * eg_w[i] for i in range(5))
        material_cp = one_minus * mat_mg + phase * mat_eg

        pos_mg = sum(mg_vec[i] * mg_w[i] for i in range(5, NUM_FEATURES))
        pos_eg = sum(eg_vec[i] * eg_w[i] for i in range(5, NUM_FEATURES))
        pos_cp = one_minus * pos_mg + phase * pos_eg

        mlp = weights.get("mlp")
        if mlp and mlp.get("enabled"):
            w1 = mlp["w1"]
            b1 = mlp["b1"]
            w2 = mlp["w2"]
            b2 = float(mlp.get("b2", 0.0))
            scale_cp = float(mlp.get("scale_cp", 24.0))
            blended = [
                (one_minus * mg_vec[i] + phase * eg_vec[i]) / FEATURE_SCALES[i]
                for i in range(NUM_FEATURES)
            ]
            exp = math.exp
            out = b2
            for j in range(len(b1)):
                row = w1[j]
                acc = b1[j]
                for i in range(NUM_FEATURES):
                    acc += row[i] * blended[i]
                act = 0.0 if acc < -40.0 else (acc if acc > 40.0 else acc / (1.0 + exp(-acc)))
                out += w2[j] * act
            pos_cp += scale_cp * math.tanh(out)

    clamped_pos = POS_CLAMP_CP * math.tanh(pos_cp / POS_CLAMP_CP)
    return material_cp + clamped_pos


def extract_tiebreaker_vector(board: chess.Board, move: chess.Move) -> list[float]:
    """Compute the 8 Bracket C tie-breaker indicators in {-1, 0, +1} for a candidate root move."""
    color = board.turn
    moving_pt = board.piece_type_at(move.from_square)
    captured_pt = board.piece_type_at(move.to_square)
    is_cap = board.is_capture(move)
    is_castle = board.is_castling(move)
    from_file = move.from_square & 7
    from_rank = move.from_square >> 3
    to_file = move.to_square & 7
    to_rank = move.to_square >> 3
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
    flaws_before = _pawn_flaw_score(board.pawns & board.occupied_co[color])
    flaws_after = _pawn_flaw_score(board_after.pawns & board_after.occupied_co[color])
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

    Returns (bonus_cp clamped to [-12, +12], list of fired tie-breaker descriptions).
    """
    vec = extract_tiebreaker_vector(board, move)
    tb_vec = weights.get("tb_vec")
    if tb_vec is None:
        tb_map = weights.get("tiebreaker_weights") or DEFAULT_TIEBREAKER_WEIGHTS
        tb_vec = tuple(float(tb_map.get(n, DEFAULT_TIEBREAKER_WEIGHTS[n])) for n in TIEBREAKER_NAMES)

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
    clamped = max(-12.0, min(12.0, total))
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
