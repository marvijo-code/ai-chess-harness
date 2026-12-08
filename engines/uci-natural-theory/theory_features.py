"""Pure-Python tapered chess-theory feature extractor for uci_natural_theory.

Covers 5 classical and modern chess theory frameworks using fast bitboard ops:
1. Nimzowitsch (My System Part I - 9 elements)
2. Nimzowitsch (My System Part II & Chess Praxis)
3. John Watson (Secrets of Modern Chess Strategy)
4. Jeremy Silman (How to Reassess Your Chess - 8 Imbalances)
5. Tapered MG/EG evaluation + pure-Python inference of a PyTorch interaction MLP.

Zero torch import, zero LLM, zero external engine/book/tablebase dependencies.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import chess

# Precomputed bitboard tables for O(1) mask lookups
FILE_MASKS = [chess.BB_FILES[f] for f in range(8)]
RANK_MASKS = [chess.BB_RANKS[r] for r in range(8)]
ADJ_FILE_MASKS = [
    (FILE_MASKS[f - 1] if f > 0 else 0) | (FILE_MASKS[f + 1] if f < 7 else 0)
    for f in range(8)
]

CENTER_4 = chess.BB_D4 | chess.BB_E4 | chess.BB_D5 | chess.BB_E5
EXTENDED_CENTER = (
    CENTER_4
    | chess.BB_C4 | chess.BB_C5 | chess.BB_F4 | chess.BB_F5
    | chess.BB_C3 | chess.BB_D3 | chess.BB_E3 | chess.BB_F3
    | chess.BB_C6 | chess.BB_D6 | chess.BB_E6 | chess.BB_F6
)
WHITE_HALF = RANK_MASKS[4] | RANK_MASKS[5] | RANK_MASKS[6] | RANK_MASKS[7]
BLACK_HALF = RANK_MASKS[0] | RANK_MASKS[1] | RANK_MASKS[2] | RANK_MASKS[3]
QUEENSIDE_FILES = FILE_MASKS[0] | FILE_MASKS[1] | FILE_MASKS[2]
KINGSIDE_FILES = FILE_MASKS[5] | FILE_MASKS[6] | FILE_MASKS[7]
CENTRAL_FILES = FILE_MASKS[2] | FILE_MASKS[3] | FILE_MASKS[4] | FILE_MASKS[5]
RIM_FILES = FILE_MASKS[0] | FILE_MASKS[7]

LIGHT_SQUARES = 0x55AA55AA55AA55AA
DARK_SQUARES = 0xAA55AA55AA55AA55

PASSED_MASK: dict[bool, list[int]] = {chess.WHITE: [0] * 64, chess.BLACK: [0] * 64}
BACKWARD_SPAN_MASK: dict[bool, list[int]] = {chess.WHITE: [0] * 64, chess.BLACK: [0] * 64}
for _sq in range(64):
    _f, _r = _sq & 7, _sq >> 3
    _w_pass = _b_pass = 0
    _w_back = _b_back = 0
    for _df in (-1, 0, 1):
        _nf = _f + _df
        if not 0 <= _nf <= 7:
            continue
        for _nr in range(_r + 1, 8):
            _w_pass |= chess.BB_SQUARES[(_nr << 3) | _nf]
        for _nr in range(0, _r):
            _b_pass |= chess.BB_SQUARES[(_nr << 3) | _nf]
        if _df != 0:
            for _nr in range(0, _r + 1):
                _w_back |= chess.BB_SQUARES[(_nr << 3) | _nf]
            for _nr in range(_r, 8):
                _b_back |= chess.BB_SQUARES[(_nr << 3) | _nf]
    PASSED_MASK[chess.WHITE][_sq] = _w_pass
    PASSED_MASK[chess.BLACK][_sq] = _b_pass
    BACKWARD_SPAN_MASK[chess.WHITE][_sq] = _w_back
    BACKWARD_SPAN_MASK[chess.BLACK][_sq] = _b_back

# Piece-Square Tables (from White's perspective, index 0 = a1 .. 63 = h8)
PST_PAWN = [
    0, 0, 0, 0, 0, 0, 0, 0,
    5, 10, 10, -20, -20, 10, 10, 5,
    5, -5, -10, 0, 0, -10, -5, 5,
    0, 0, 0, 20, 20, 0, 0, 0,
    5, 5, 10, 26, 26, 10, 5, 5,
    10, 10, 20, 30, 30, 20, 10, 10,
    50, 50, 50, 50, 50, 50, 50, 50,
    0, 0, 0, 0, 0, 0, 0, 0,
]
PST_KNIGHT = [
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20, 0, 5, 5, 0, -20, -40,
    -30, 5, 10, 15, 15, 10, 5, -30,
    -30, 0, 15, 20, 20, 15, 0, -30,
    -30, 5, 15, 20, 20, 15, 5, -30,
    -30, 0, 10, 15, 15, 10, 0, -30,
    -40, -20, 0, 0, 0, 0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
]
PST_BISHOP = [
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10, 5, 0, 0, 0, 0, 5, -10,
    -10, 10, 10, 10, 10, 10, 10, -10,
    -10, 0, 10, 10, 10, 10, 0, -10,
    -10, 5, 5, 10, 10, 5, 5, -10,
    -10, 0, 5, 10, 10, 5, 0, -10,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
]
PST_ROOK = [
    0, 0, 0, 5, 5, 0, 0, 0,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    5, 10, 10, 10, 10, 10, 10, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
]
PST_QUEEN = [
    -20, -10, -10, -5, -5, -10, -10, -20,
    -10, 0, 5, 0, 0, 0, 0, -10,
    -10, 5, 5, 5, 5, 5, 0, -10,
    0, 0, 5, 5, 5, 5, 0, -5,
    -5, 0, 5, 5, 5, 5, 0, -5,
    -10, 0, 5, 5, 5, 5, 0, -10,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -20, -10, -10, -5, -5, -10, -10, -20,
]
PST_BY_TYPE = {
    chess.PAWN: PST_PAWN,
    chess.KNIGHT: PST_KNIGHT,
    chess.BISHOP: PST_BISHOP,
    chess.ROOK: PST_ROOK,
    chess.QUEEN: PST_QUEEN,
}

# (name, framework, label, default_mg_cp, default_eg_cp, norm_scale)
FEATURE_SPECS: list[tuple[str, str, str, float, float, float]] = [
    ("mat_pawn", "Silman", "Material: Pawns", 100.0, 115.0, 4.0),
    ("mat_knight", "Silman", "Material: Knights", 320.0, 305.0, 2.0),
    ("mat_bishop", "Silman", "Material: Bishops", 335.0, 340.0, 2.0),
    ("mat_rook", "Silman", "Material: Rooks", 500.0, 530.0, 2.0),
    ("mat_queen", "Silman", "Material: Queens", 920.0, 960.0, 1.0),
    ("pst_positional", "Classical", "Piece-Square Placement", 100.0, 85.0, 2.0),
    ("center_control", "Nimzowitsch-I", "Center Control", 14.0, 6.0, 4.0),
    ("lead_development", "Nimzowitsch-I/Silman", "Lead in Development", 18.0, 4.0, 3.0),
    ("rook_open_file", "Nimzowitsch-I/Silman", "Open Files (Rooks)", 22.0, 18.0, 2.0),
    ("rook_semi_open_file", "Nimzowitsch-I/Silman", "Semi-Open Files (Rooks)", 12.0, 10.0, 2.0),
    ("rook_doubled_open", "Nimzowitsch-I", "Doubled Rooks on Open File", 16.0, 14.0, 1.0),
    ("rook_seventh_eighth", "Nimzowitsch-I", "7th and 8th Rank Control", 24.0, 32.0, 2.0),
    ("passed_pawn_rank", "Nimzowitsch-I", "Passed Pawns (Advancement)", 14.0, 26.0, 4.0),
    ("passed_pawn_protected", "Nimzowitsch-I", "Protected Passed Pawns", 12.0, 22.0, 2.0),
    ("passed_pawn_connected", "Nimzowitsch-I", "Connected Passed Pawns", 16.0, 28.0, 2.0),
    ("passed_pawn_free_path", "Nimzowitsch-I", "Unobstructed Passed Pawn", 10.0, 24.0, 2.0),
    ("exchange_when_ahead", "Nimzowitsch-I", "Exchanging Ahead in Material", 10.0, 18.0, 4.0),
    ("king_centralization", "Nimzowitsch-I", "Endgame King Centralization", -4.0, 18.0, 4.0),
    ("enemy_pinned_pieces", "Nimzowitsch-I", "Pins on Enemy Pieces", 18.0, 12.0, 2.0),
    ("discovered_alignment", "Nimzowitsch-I", "Discovered Attack Alignment", 14.0, 8.0, 2.0),
    ("pawn_chain_links", "Nimzowitsch-I", "Pawn Chain Cohesion", 8.0, 6.0, 4.0),
    ("pawn_chain_base_pressure", "Nimzowitsch-I", "Pawn Chain Base Pressure", 10.0, 8.0, 2.0),
    ("prophylaxis_restraint", "Nimzowitsch-II", "Prophylaxis and Break Restraint", 8.0, 6.0, 4.0),
    ("overprotection", "Nimzowitsch-II", "Overprotection of Center", 7.0, 4.0, 3.0),
    ("blockade_knight_bishop", "Nimzowitsch-II", "Blockade of Enemy Pawns", 16.0, 22.0, 2.0),
    ("doubled_pawns", "Nimzowitsch-II", "Doubled Pawns", -14.0, -18.0, 2.0),
    ("isolated_pawns", "Nimzowitsch-II", "Isolated Pawns", -14.0, -16.0, 2.0),
    ("iqp_presence", "Nimzowitsch-II", "Isolated Queens Pawn (IQP)", 6.0, -12.0, 1.0),
    ("two_bishops_open", "Nimzowitsch-II", "Two Bishops in Open Board", 22.0, 30.0, 1.5),
    ("two_weaknesses", "Nimzowitsch-II", "Two Weaknesses Principle", 14.0, 24.0, 1.5),
    ("hanging_pawns", "Nimzowitsch-II", "Hanging Pawns Dynamics", 4.0, -8.0, 1.0),
    ("concrete_dynamism", "Watson", "Concrete Dynamism vs Flaws", 10.0, 6.0, 3.0),
    ("flank_pawn_storm", "Watson", "Modern Flank Pawn Play", 8.0, 4.0, 3.0),
    ("fianchetto_long_diagonal", "Watson", "Modern Fianchetto Diagonal", 14.0, 10.0, 2.0),
    ("bad_vs_active_bishop", "Watson/Silman", "Active vs Bad Bishop", 10.0, 12.0, 2.0),
    ("outpost_knight", "Watson/Silman", "Outpost Knight Dominance", 20.0, 14.0, 2.0),
    ("rim_knight_penalty", "Watson/Silman", "Sidelined Rim Knight", -14.0, -12.0, 2.0),
    ("bishops_vs_knights_open", "Watson", "Bishops vs Knights Openness", 8.0, 14.0, 2.0),
    ("backward_pawns", "Silman", "Backward Pawns", -12.0, -14.0, 2.0),
    ("pawn_majorities", "Silman", "Wing Pawn Majorities", 8.0, 18.0, 2.0),
    ("space_advantage", "Silman", "Space Advantage", 4.0, 3.0, 6.0),
    ("outpost_holes", "Silman", "Weak Outpost Holes", 10.0, 8.0, 3.0),
    ("initiative_forcing", "Silman/Watson", "Initiative and Forcing Threats", 12.0, 8.0, 3.0),
    ("king_shield_pawns", "Silman", "King Safety: Pawn Shield", 12.0, 2.0, 3.0),
    ("king_open_files_near", "Silman", "King Safety: Open Files Near King", -16.0, -4.0, 2.0),
    ("king_attacker_pressure", "Silman", "King Safety: Attacker Ring Pressure", -10.0, -3.0, 6.0),
]

FEATURE_NAMES: tuple[str, ...] = tuple(spec[0] for spec in FEATURE_SPECS)
FEATURE_INDEX: dict[str, int] = {name: i for i, name in enumerate(FEATURE_NAMES)}
NUM_FEATURES = len(FEATURE_SPECS)

FEATURE_FRAMEWORKS: dict[str, tuple[str, str]] = {
    spec[0]: (spec[1], spec[2]) for spec in FEATURE_SPECS
}
DEFAULT_MG_WEIGHTS: list[float] = [spec[3] for spec in FEATURE_SPECS]
DEFAULT_EG_WEIGHTS: list[float] = [spec[4] for spec in FEATURE_SPECS]
FEATURE_SCALES: list[float] = [spec[5] for spec in FEATURE_SPECS]

DEFAULT_MLP_HIDDEN = 12


def default_weights_dict() -> dict[str, Any]:
    """Return a clean initial weights.json payload with classical chess priors."""
    return {
        "version": 1,
        "games_trained": 0,
        "train_steps": 0,
        "texel_k": 400.0,
        "feature_names": list(FEATURE_NAMES),
        "mg_weights": {name: DEFAULT_MG_WEIGHTS[i] for i, name in enumerate(FEATURE_NAMES)},
        "eg_weights": {name: DEFAULT_EG_WEIGHTS[i] for i, name in enumerate(FEATURE_NAMES)},
        "mlp": {
            "enabled": True,
            "hidden": DEFAULT_MLP_HIDDEN,
            "scale_cp": 25.0,
            "w1": [[0.0] * NUM_FEATURES for _ in range(DEFAULT_MLP_HIDDEN)],
            "b1": [0.0] * DEFAULT_MLP_HIDDEN,
            "w2": [0.0] * DEFAULT_MLP_HIDDEN,
            "b2": 0.0,
        },
        "loss_before": None,
        "loss_after": None,
        "top_weight_deltas": [],
    }


def load_weights(path: Path | None) -> dict[str, Any]:
    """Load weights.json quickly in pure Python, falling back to classical priors."""
    base = default_weights_dict()
    if path is None or not path.exists():
        return base
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return base
    if not isinstance(raw, dict):
        return base

    mg_map = dict(base["mg_weights"])
    eg_map = dict(base["eg_weights"])
    if isinstance(raw.get("mg_weights"), dict):
        for k, v in raw["mg_weights"].items():
            if k in mg_map and isinstance(v, (int, float)):
                mg_map[k] = float(v)
    if isinstance(raw.get("eg_weights"), dict):
        for k, v in raw["eg_weights"].items():
            if k in eg_map and isinstance(v, (int, float)):
                eg_map[k] = float(v)

    base["version"] = int(raw.get("version", 1) or 1)
    base["games_trained"] = int(raw.get("games_trained", 0) or 0)
    base["train_steps"] = int(raw.get("train_steps", 0) or 0)
    base["texel_k"] = float(raw.get("texel_k", 400.0) or 400.0)
    base["mg_weights"] = mg_map
    base["eg_weights"] = eg_map
    base["mg_vec"] = [mg_map[n] for n in FEATURE_NAMES]
    base["eg_vec"] = [eg_map[n] for n in FEATURE_NAMES]

    mlp = raw.get("mlp")
    if isinstance(mlp, dict) and isinstance(mlp.get("w1"), list) and isinstance(mlp.get("w2"), list):
        w1 = mlp["w1"]
        b1 = mlp.get("b1") or [0.0] * len(w1)
        w2 = mlp["w2"]
        if len(w1) == len(w2) == len(b1) and all(isinstance(r, list) and len(r) == NUM_FEATURES for r in w1):
            base["mlp"] = {
                "enabled": bool(mlp.get("enabled", True)),
                "hidden": len(w1),
                "scale_cp": float(mlp.get("scale_cp", 25.0)),
                "w1": [[float(x) for x in r] for r in w1],
                "b1": [float(x) for x in b1],
                "w2": [float(x) for x in w2],
                "b2": float(mlp.get("b2", 0.0)),
            }
    return base


def compile_weights(weights_data: dict[str, Any]) -> dict[str, Any]:
    """Attach flat float vectors so inner-loop evaluation has zero dict lookups."""
    mg_map = weights_data.get("mg_weights") or {}
    eg_map = weights_data.get("eg_weights") or {}
    weights_data["mg_vec"] = [float(mg_map.get(n, DEFAULT_MG_WEIGHTS[i])) for i, n in enumerate(FEATURE_NAMES)]
    weights_data["eg_vec"] = [float(eg_map.get(n, DEFAULT_EG_WEIGHTS[i])) for i, n in enumerate(FEATURE_NAMES)]
    mlp = weights_data.get("mlp") or {}
    w2 = mlp.get("w2") or []
    weights_data["mlp_active"] = bool(mlp.get("enabled", True)) and any(abs(v) > 1e-7 for v in w2)
    return weights_data


def _pawn_attacks_bb(pawns_bb: int, color: bool) -> int:
    if color == chess.WHITE:
        return ((pawns_bb & ~FILE_MASKS[0]) << 7) | ((pawns_bb & ~FILE_MASKS[7]) << 9)
    return ((pawns_bb & ~FILE_MASKS[7]) >> 7) | ((pawns_bb & ~FILE_MASKS[0]) >> 9)


def _silu(x: float) -> float:
    if x < -20.0:
        return 0.0
    if x > 20.0:
        return x
    return x / (1.0 + math.exp(-x))


def game_phase(board: chess.Board) -> float:
    """Return 0.0 in full middlegame, 1.0 in bare/pawn endgame."""
    popcount = chess.popcount
    pm = board.pieces_mask
    phase_units = (
        popcount(pm(chess.KNIGHT, chess.WHITE) | pm(chess.KNIGHT, chess.BLACK))
        + popcount(pm(chess.BISHOP, chess.WHITE) | pm(chess.BISHOP, chess.BLACK))
        + 2 * popcount(pm(chess.ROOK, chess.WHITE) | pm(chess.ROOK, chess.BLACK))
        + 4 * popcount(pm(chess.QUEEN, chess.WHITE) | pm(chess.QUEEN, chess.BLACK))
    )
    if phase_units >= 24:
        return 0.0
    return 1.0 - (phase_units / 24.0)


def extract_features(board: chess.Board) -> tuple[list[float], list[float], float]:
    """Compute White-minus-Black tapered MG/EG feature vectors and game phase."""
    popcount = chess.popcount
    scan_forward = chess.scan_forward
    square_mirror = chess.square_mirror
    pieces_mask = board.pieces_mask
    attacks_mask = board.attacks_mask
    bb_squares = chess.BB_SQUARES
    occ = board.occupied

    phase = game_phase(board)

    wp = pieces_mask(chess.PAWN, chess.WHITE)
    bp = pieces_mask(chess.PAWN, chess.BLACK)
    wn = pieces_mask(chess.KNIGHT, chess.WHITE)
    bn = pieces_mask(chess.KNIGHT, chess.BLACK)
    wb = pieces_mask(chess.BISHOP, chess.WHITE)
    bb = pieces_mask(chess.BISHOP, chess.BLACK)
    wr = pieces_mask(chess.ROOK, chess.WHITE)
    br = pieces_mask(chess.ROOK, chess.BLACK)
    wq = pieces_mask(chess.QUEEN, chess.WHITE)
    bq = pieces_mask(chess.QUEEN, chess.BLACK)
    wk_sq = board.king(chess.WHITE)
    bk_sq = board.king(chess.BLACK)

    all_pawns = wp | bp
    w_occ = board.occupied_co[chess.WHITE]
    b_occ = board.occupied_co[chess.BLACK]

    w_pawn_att = _pawn_attacks_bb(wp, chess.WHITE)
    b_pawn_att = _pawn_attacks_bb(bp, chess.BLACK)

    w_file_pawns = [popcount(wp & FILE_MASKS[f]) for f in range(8)]
    b_file_pawns = [popcount(bp & FILE_MASKS[f]) for f in range(8)]
    both_file_pawns = [w_file_pawns[f] + b_file_pawns[f] for f in range(8)]

    central_pawns = popcount(all_pawns & CENTRAL_FILES)
    openness = max(0.0, 1.0 - central_pawns / 8.0)

    # Material counts
    d_pawn = popcount(wp) - popcount(bp)
    d_knight = popcount(wn) - popcount(bn)
    d_bishop = popcount(wb) - popcount(bb)
    d_rook = popcount(wr) - popcount(br)
    d_queen = popcount(wq) - popcount(bq)

    mat_cp_diff = 100 * d_pawn + 320 * d_knight + 335 * d_bishop + 500 * d_rook + 920 * d_queen

    # Aggregate attack maps (filled per color)
    w_piece_att = w_pawn_att
    b_piece_att = b_pawn_att
    w_defend_counts: dict[int, int] = {}
    b_defend_counts: dict[int, int] = {}

    pst_diff = 0.0
    center_ctrl = 0.0
    lead_dev = 0.0
    rook_open = 0.0
    rook_semi = 0.0
    rook_dbl = 0.0
    rook_7th = 0.0
    pass_rank = 0.0
    pass_prot = 0.0
    pass_conn = 0.0
    pass_free = 0.0
    king_cent = 0.0
    enemy_pins = 0.0
    disc_align = 0.0
    chain_links = 0.0
    chain_base_press = 0.0
    prophylaxis = 0.0
    overprot = 0.0
    blockade = 0.0
    doubled = 0.0
    isolated = 0.0
    iqp = 0.0
    two_bishops = 0.0
    two_weak = 0.0
    hanging = 0.0
    dynamism = 0.0
    flank_storm = 0.0
    fianchetto = 0.0
    bad_active_b = 0.0
    outpost_n = 0.0
    rim_n = 0.0
    backward = 0.0
    majorities = 0.0
    space_adv = 0.0
    holes = 0.0
    initiative = 0.0
    k_shield = 0.0
    k_open_files = 0.0
    k_att_press = 0.0

    # Per-side stats for cross-terms
    side_mob = {chess.WHITE: 0, chess.BLACK: 0}
    side_flaws = {chess.WHITE: 0, chess.BLACK: 0}
    side_wing_weak = {chess.WHITE: [False, False], chess.BLACK: [False, False]}
    side_space_raw = {chess.WHITE: 0, chess.BLACK: 0}
    side_active_rooks = {chess.WHITE: 0, chess.BLACK: 0}

    w_king_ring = (chess.BB_KING_ATTACKS[wk_sq] | bb_squares[wk_sq]) if wk_sq is not None else 0
    b_king_ring = (chess.BB_KING_ATTACKS[bk_sq] | bb_squares[bk_sq]) if bk_sq is not None else 0

    for color in (chess.WHITE, chess.BLACK):
        sign = 1.0 if color == chess.WHITE else -1.0
        own_p = wp if color == chess.WHITE else bp
        enemy_p = bp if color == chess.WHITE else wp
        own_p_att = w_pawn_att if color == chess.WHITE else b_pawn_att
        enemy_p_att = b_pawn_att if color == chess.WHITE else w_pawn_att
        own_counts = w_file_pawns if color == chess.WHITE else b_file_pawns
        enemy_counts = b_file_pawns if color == chess.WHITE else w_file_pawns
        own_occ = w_occ if color == chess.WHITE else b_occ
        enemy_occ = b_occ if color == chess.WHITE else w_occ
        own_king = wk_sq if color == chess.WHITE else bk_sq
        enemy_king = bk_sq if color == chess.WHITE else wk_sq
        enemy_ring = b_king_ring if color == chess.WHITE else w_king_ring
        own_n = wn if color == chess.WHITE else bn
        own_b = wb if color == chess.WHITE else bb
        own_r = wr if color == chess.WHITE else br
        own_q = wq if color == chess.WHITE else bq
        def_map = w_defend_counts if color == chess.WHITE else b_defend_counts

        # --- Pawns ---
        passed_files_mask = 0
        passed_sqs: list[int] = []
        for sq in scan_forward(own_p):
            idx = sq if color == chess.WHITE else square_mirror(sq)
            pst_diff += sign * (PST_PAWN[idx] / 100.0)
            f = sq & 7
            r = sq >> 3
            rel_r = r if color == chess.WHITE else 7 - r

            # Center pawns
            if bb_squares[sq] & CENTER_4:
                center_ctrl += sign * 1.2
            elif bb_squares[sq] & EXTENDED_CENTER:
                center_ctrl += sign * 0.45

            # Pawn chain links (defended by own pawn)
            is_protected_by_pawn = bool(bb_squares[sq] & own_p_att)
            if is_protected_by_pawn:
                chain_links += sign * 1.0
            else:
                # Chain base candidate: no friendly pawn behind on adjacent files
                if not (own_p & BACKWARD_SPAN_MASK[color][sq] & ADJ_FILE_MASKS[f]):
                    # Attacked by enemy pawns or minor/major pieces -> base pressure
                    if bb_squares[sq] & enemy_p_att:
                        chain_base_press -= sign * 1.0

            # Doubled pawns (count extra pawns beyond 1 per file once per file below)
            adj = (own_counts[f - 1] if f > 0 else 0) + (own_counts[f + 1] if f < 7 else 0)
            if adj == 0:
                isolated += sign * 1.0
                side_flaws[color] += 1
                if f == 3:
                    iqp += sign * 1.0
                if f <= 2:
                    side_wing_weak[color][0] = True
                elif f >= 5:
                    side_wing_weak[color][1] = True
            else:
                # Backward pawn: no friendly pawn at or behind on adjacent files, stop sq controlled by enemy pawn
                if not (own_p & BACKWARD_SPAN_MASK[color][sq]):
                    stop_sq = sq + 8 if color == chess.WHITE else sq - 8
                    if 0 <= stop_sq < 64 and (bb_squares[stop_sq] & enemy_p_att):
                        backward += sign * 1.0
                        side_flaws[color] += 1
                        if f <= 2:
                            side_wing_weak[color][0] = True
                        elif f >= 5:
                            side_wing_weak[color][1] = True

            # Passed pawn
            if not (enemy_p & PASSED_MASK[color][sq]):
                passed_sqs.append(sq)
                passed_files_mask |= (1 << f)
                pass_rank += sign * (0.4 + 0.18 * (rel_r * rel_r) / 10.0)
                if is_protected_by_pawn:
                    pass_prot += sign * 1.0
                stop_sq = sq + 8 if color == chess.WHITE else sq - 8
                if 0 <= stop_sq < 64 and not (bb_squares[stop_sq] & occ):
                    if not (bb_squares[stop_sq] & enemy_p_att):
                        pass_free += sign * 1.0
                # Blockade check: enemy N or B directly on stop square
                if 0 <= stop_sq < 64:
                    block_piece = board.piece_at(stop_sq)
                    if block_piece and block_piece.color != color and block_piece.piece_type in (chess.KNIGHT, chess.BISHOP):
                        blockade -= sign * 1.0

            # Blockade check on enemy isolated pawn stop square
            # (handled symmetrically by enemy pass for isolated pawns too)
            # Flank pawn storm (a/b/g/h/f pawns advanced past rank 3)
            if f in (0, 1, 6, 7) and rel_r >= 3:
                flank_storm += sign * (0.3 * (rel_r - 2))

            # Space: own pawns in ranks 3..5
            if rel_r >= 3:
                side_space_raw[color] += 1

        # File-level pawn terms (doubled, hanging, majorities)
        for f in range(8):
            if own_counts[f] > 1:
                doubled += sign * (own_counts[f] - 1)
                side_flaws[color] += own_counts[f] - 1
                if f <= 2:
                    side_wing_weak[color][0] = True
                elif f >= 5:
                    side_wing_weak[color][1] = True
        # Hanging pawns: c and d pawns present, b and e own pawns absent
        if own_counts[2] >= 1 and own_counts[3] >= 1 and own_counts[1] == 0 and own_counts[4] == 0:
            hanging += sign * 1.0
        # Connected passed pawns
        for sq in passed_sqs:
            f = sq & 7
            if (f > 0 and (passed_files_mask & (1 << (f - 1)))) or (f < 7 and (passed_files_mask & (1 << (f + 1)))):
                pass_conn += sign * 0.5
        # Wing pawn majorities (queenside files a-c, kingside files f-h)
        qs_diff = (own_counts[0] + own_counts[1] + own_counts[2]) - (enemy_counts[0] + enemy_counts[1] + enemy_counts[2])
        ks_diff = (own_counts[5] + own_counts[6] + own_counts[7]) - (enemy_counts[5] + enemy_counts[6] + enemy_counts[7])
        if qs_diff > 0:
            majorities += sign * 1.0
        if ks_diff > 0:
            majorities += sign * 1.0

        # --- Development & Castling ---
        home_rank = 0 if color == chess.WHITE else 7
        back_minors = popcount((own_n | own_b) & RANK_MASKS[home_rank])
        total_minors = popcount(own_n | own_b)
        developed_minors = max(0, total_minors - back_minors)
        lead_dev += sign * (0.45 * developed_minors)
        if own_king is not None:
            kf, kr = own_king & 7, own_king >> 3
            if kr == home_rank and kf in (1, 2, 6):
                lead_dev += sign * 0.9
            elif kr == home_rank and kf == 4 and board.fullmove_number >= 8:
                lead_dev -= sign * 0.5
            # King centralization (0..6, higher = closer to center)
            k_cent_val = (3.5 - abs(kf - 3.5)) + (3.5 - abs(kr - 3.5))
            king_cent += sign * (k_cent_val / 3.0)

            # King pawn shield (3 squares in front of king)
            shield_rank = kr + 1 if color == chess.WHITE else kr - 1
            if 0 <= shield_rank <= 7:
                for df in (-1, 0, 1):
                    nf = kf + df
                    if 0 <= nf <= 7:
                        s_sq = (shield_rank << 3) | nf
                        if bb_squares[s_sq] & own_p:
                            k_shield += sign * 1.0
                        elif own_counts[nf] == 0:
                            k_open_files += sign * (1.0 if enemy_counts[nf] == 0 else 0.65)
            # King-wing open file weakness
            if kf <= 2 and own_counts[0] + own_counts[1] + own_counts[2] <= 1:
                side_wing_weak[color][0] = True
            elif kf >= 5 and own_counts[5] + own_counts[6] + own_counts[7] <= 1:
                side_wing_weak[color][1] = True

        # --- Minor & Major Pieces ---
        # Two bishops scaled by openness
        if popcount(own_b) >= 2:
            two_bishops += sign * (0.6 + 0.4 * openness)
        bishops_vs_knights_diff = popcount(own_b) - popcount(own_n)
        # Added to feature later via openness

        # Knights
        for sq in scan_forward(own_n):
            idx = sq if color == chess.WHITE else square_mirror(sq)
            pst_diff += sign * (PST_KNIGHT[idx] / 100.0)
            att = attacks_mask(sq)
            if color == chess.WHITE:
                w_piece_att |= att
            else:
                b_piece_att |= att
            mob = popcount(att & ~own_occ & ~enemy_p_att)
            side_mob[color] += mob
            center_ctrl += sign * (0.25 * popcount(att & CENTER_4))

            f, r = sq & 7, sq >> 3
            rel_r = r if color == chess.WHITE else 7 - r
            # Outpost knight: on ranks 4..6 (rel_r 3..5), defended by own pawn, no enemy pawn can attack from adj files ahead
            if 3 <= rel_r <= 5 and (bb_squares[sq] & own_p_att):
                enemy_pawn_can_chase = bool(enemy_p & PASSED_MASK[color][sq] & ADJ_FILE_MASKS[f])
                if not enemy_pawn_can_chase:
                    outpost_n += sign * 1.0
            # Rim knight penalty (only if low forward mobility)
            if (f in (0, 7) or rel_r == 0) and mob <= 3:
                rim_n += sign * 1.0

            # Blockade against enemy isolated pawn
            rear_sq = sq + 8 if color == chess.WHITE else sq - 8
            if 0 <= rear_sq < 64 and (bb_squares[rear_sq] & enemy_p):
                ef = rear_sq & 7
                if (enemy_counts[ef - 1] if ef > 0 else 0) + (enemy_counts[ef + 1] if ef < 7 else 0) == 0:
                    blockade += sign * 0.8

            # King ring pressure & initiative
            ring_hits = popcount(att & enemy_ring)
            if ring_hits:
                k_att_press -= sign * (2.0 * ring_hits)
            if att & enemy_occ:
                initiative += sign * 0.25 * popcount(att & (enemy_ring | (wq | br if False else enemy_occ)))

            for dsq in scan_forward(att & own_occ):
                def_map[dsq] = def_map.get(dsq, 0) + 1

        # Bishops
        for sq in scan_forward(own_b):
            idx = sq if color == chess.WHITE else square_mirror(sq)
            pst_diff += sign * (PST_BISHOP[idx] / 100.0)
            att = attacks_mask(sq)
            if color == chess.WHITE:
                w_piece_att |= att
            else:
                b_piece_att |= att
            mob = popcount(att & ~own_occ & ~enemy_p_att)
            side_mob[color] += mob
            center_ctrl += sign * (0.22 * popcount(att & CENTER_4))

            # Fianchetto long diagonal (b2/g2 vs b7/g7)
            if (color == chess.WHITE and sq in (chess.B2, chess.G2)) or (color == chess.BLACK and sq in (chess.B7, chess.G7)):
                if mob >= 4:
                    fianchetto += sign * 1.0

            # Bad vs active bishop (count own central pawns on same square color)
            is_light = bool(bb_squares[sq] & LIGHT_SQUARES)
            color_mask = LIGHT_SQUARES if is_light else DARK_SQUARES
            same_color_central_pawns = popcount(own_p & CENTRAL_FILES & color_mask)
            if same_color_central_pawns >= 3 and mob <= 4:
                bad_active_b -= sign * 1.0
            elif mob >= 6:
                bad_active_b += sign * 0.65

            ring_hits = popcount(att & enemy_ring)
            if ring_hits:
                k_att_press -= sign * (2.0 * ring_hits)
            if att & enemy_occ:
                initiative += sign * 0.22 * popcount(att & enemy_occ)

            for dsq in scan_forward(att & own_occ):
                def_map[dsq] = def_map.get(dsq, 0) + 1

        # Rooks
        rook_open_files_seen: list[int] = []
        for sq in scan_forward(own_r):
            idx = sq if color == chess.WHITE else square_mirror(sq)
            pst_diff += sign * (PST_ROOK[idx] / 100.0)
            att = attacks_mask(sq)
            if color == chess.WHITE:
                w_piece_att |= att
            else:
                b_piece_att |= att
            mob = popcount(att & ~own_occ)
            side_mob[color] += mob

            f, r = sq & 7, sq >> 3
            rel_r = r if color == chess.WHITE else 7 - r
            if own_counts[f] == 0:
                if enemy_counts[f] == 0:
                    rook_open += sign * 1.0
                    rook_open_files_seen.append(f)
                    side_active_rooks[color] += 1
                else:
                    rook_semi += sign * 1.0
                    side_active_rooks[color] += 1
                    if f in rook_open_files_seen:
                        pass
            # Doubled rooks / rook+queen battery on open or semi-open file
            if own_counts[f] == 0 and popcount((own_r | own_q) & FILE_MASKS[f]) >= 2:
                rook_dbl += sign * 0.5

            if rel_r >= 6:
                rook_7th += sign * 1.0

            ring_hits = popcount(att & enemy_ring)
            if ring_hits:
                k_att_press -= sign * (3.0 * ring_hits)
            if att & enemy_occ:
                initiative += sign * 0.25 * popcount(att & enemy_occ)

            for dsq in scan_forward(att & own_occ):
                def_map[dsq] = def_map.get(dsq, 0) + 1

        # Queens
        for sq in scan_forward(own_q):
            idx = sq if color == chess.WHITE else square_mirror(sq)
            pst_diff += sign * (PST_QUEEN[idx] / 100.0)
            att = attacks_mask(sq)
            if color == chess.WHITE:
                w_piece_att |= att
            else:
                b_piece_att |= att
            mob = popcount(att & ~own_occ)
            side_mob[color] += mob // 2
            r = sq >> 3
            rel_r = r if color == chess.WHITE else 7 - r
            if rel_r >= 6:
                rook_7th += sign * 0.6
            if rel_r >= 2 and (board.fullmove_number <= 8 or developed_minors < 2):
                lead_dev -= sign * 1.65

            ring_hits = popcount(att & enemy_ring)
            if ring_hits:
                k_att_press -= sign * (5.0 * ring_hits)
            if att & enemy_occ:
                initiative += sign * 0.3 * popcount(att & enemy_occ)

            for dsq in scan_forward(att & own_occ):
                def_map[dsq] = def_map.get(dsq, 0) + 1

        # Pins on enemy pieces & discovered attack alignment
        if enemy_king is not None:
            diag_rays = chess.BB_DIAG_ATTACKS[enemy_king][0]
            line_rays = chess.BB_FILE_ATTACKS[enemy_king][0] | chess.BB_RANK_ATTACKS[enemy_king][0]
            # Check enemy pieces potentially pinned to enemy king by own sliders
            enemy_non_king = (enemy_occ & ~bb_squares[enemy_king])
            own_diag_sliders = own_b | own_q
            own_line_sliders = own_r | own_q
            if own_diag_sliders & diag_rays:
                for bsq in scan_forward(own_diag_sliders & diag_rays):
                    between = chess.between(bsq, enemy_king)
                    blockers = between & occ
                    if popcount(blockers) == 1:
                        if blockers & enemy_non_king:
                            enemy_pins += sign * 1.0
                        elif blockers & own_occ:
                            disc_align += sign * 1.0
            if own_line_sliders & line_rays:
                for rsq in scan_forward(own_line_sliders & line_rays):
                    between = chess.between(rsq, enemy_king)
                    blockers = between & occ
                    if popcount(blockers) == 1:
                        if blockers & enemy_non_king:
                            enemy_pins += sign * 1.0
                        elif blockers & own_occ:
                            disc_align += sign * 1.0

    # Cross-side derived terms
    # 1. Exchanging when ahead in material
    exchange_ahead = 0.0
    if abs(mat_cp_diff) >= 150:
        w_non_pawn = popcount(wn | wb | wr | wq)
        b_non_pawn = popcount(bn | bb | br | bq)
        if mat_cp_diff > 0:
            exchange_ahead = float(max(0, 14 - (w_non_pawn + b_non_pawn)))
        else:
            exchange_ahead = -float(max(0, 14 - (w_non_pawn + b_non_pawn)))

    # 2. Overprotection: central pawns/pieces defended >= 2 times
    for sq, cnt in w_defend_counts.items():
        if cnt >= 2 and (bb_squares[sq] & EXTENDED_CENTER):
            overprot += 1.0
    for sq, cnt in b_defend_counts.items():
        if cnt >= 2 and (bb_squares[sq] & EXTENDED_CENTER):
            overprot -= 1.0

    # 3. Prophylaxis & Restraint: control of enemy pawn break squares
    # Enemy pawns on 2nd/3rd rank looking to push onto 4th/5th
    w_ctrl_enemy_breaks = popcount(w_piece_att & (RANK_MASKS[4] | RANK_MASKS[5]) & CENTRAL_FILES)
    b_ctrl_enemy_breaks = popcount(b_piece_att & (RANK_MASKS[2] | RANK_MASKS[3]) & CENTRAL_FILES)
    prophylaxis = 0.5 * (w_ctrl_enemy_breaks - b_ctrl_enemy_breaks)

    # 4. Space advantage
    w_safe_space = popcount(w_piece_att & WHITE_HALF & ~b_pawn_att)
    b_safe_space = popcount(b_piece_att & BLACK_HALF & ~w_pawn_att)
    space_adv = 0.35 * (w_safe_space - b_safe_space) + 0.5 * (side_space_raw[chess.WHITE] - side_space_raw[chess.BLACK])

    # 5. Outpost holes (enemy squares on ranks 5-6 for White, 3-4 for Black not defended by enemy pawns and attacked by own)
    w_holes = popcount((RANK_MASKS[4] | RANK_MASKS[5]) & CENTRAL_FILES & ~b_pawn_att & w_piece_att)
    b_holes = popcount((RANK_MASKS[2] | RANK_MASKS[3]) & CENTRAL_FILES & ~w_pawn_att & b_piece_att)
    holes = 0.5 * (w_holes - b_holes)

    # 6. Two weaknesses: enemy has weaknesses on both wings while side has space/rook activity
    if side_wing_weak[chess.BLACK][0] and side_wing_weak[chess.BLACK][1] and (space_adv > 0 or side_active_rooks[chess.WHITE] >= 1):
        two_weak += 1.0
    if side_wing_weak[chess.WHITE][0] and side_wing_weak[chess.WHITE][1] and (space_adv < 0 or side_active_rooks[chess.BLACK] >= 1):
        two_weak -= 1.0

    # 7. Concrete dynamism (Watson): high mobility + activity compensating static flaws
    mob_diff = (side_mob[chess.WHITE] - side_mob[chess.BLACK]) * 0.25
    flaw_comp = 0.0
    if side_flaws[chess.WHITE] > side_flaws[chess.BLACK] and mob_diff > 1.0:
        flaw_comp += 0.5
    elif side_flaws[chess.BLACK] > side_flaws[chess.WHITE] and mob_diff < -1.0:
        flaw_comp -= 0.5
    dynamism = mob_diff + flaw_comp

    # 8. Bishops vs Knights openness
    b_vs_n_open = ((popcount(wb) - popcount(wn)) - (popcount(bb) - popcount(bn))) * openness

    # Assemble fixed-order vector (same structural features in MG and EG; learned weights separate MG/EG importance)
    vec = [
        float(d_pawn),
        float(d_knight),
        float(d_bishop),
        float(d_rook),
        float(d_queen),
        float(pst_diff),
        float(center_ctrl),
        float(lead_dev),
        float(rook_open),
        float(rook_semi),
        float(rook_dbl),
        float(rook_7th),
        float(pass_rank),
        float(pass_prot),
        float(pass_conn),
        float(pass_free),
        float(exchange_ahead),
        float(king_cent),
        float(enemy_pins),
        float(disc_align),
        float(chain_links),
        float(chain_base_press),
        float(prophylaxis),
        float(overprot),
        float(blockade),
        float(doubled),
        float(isolated),
        float(iqp),
        float(two_bishops),
        float(two_weak),
        float(hanging),
        float(dynamism),
        float(flank_storm),
        float(fianchetto),
        float(bad_active_b),
        float(outpost_n),
        float(rim_n),
        float(b_vs_n_open),
        float(backward),
        float(majorities),
        float(space_adv),
        float(holes),
        float(initiative),
        float(k_shield),
        float(k_open_files),
        float(k_att_press),
    ]
    return vec, vec, phase


def score_from_weights(
    mg_vec: list[float],
    eg_vec: list[float],
    phase: float,
    weights_data: dict[str, Any],
) -> float:
    """Evaluate tapered linear weights + optional Watson MLP residual in pure Python (White POV cp)."""
    mg_w = weights_data.get("mg_vec")
    eg_w = weights_data.get("eg_vec")
    if mg_w is None or eg_w is None:
        compile_weights(weights_data)
        mg_w = weights_data["mg_vec"]
        eg_w = weights_data["eg_vec"]

    mg_dot = 0.0
    eg_dot = 0.0
    for i in range(NUM_FEATURES):
        mg_dot += mg_vec[i] * mg_w[i]
        eg_dot += eg_vec[i] * eg_w[i]

    score = mg_dot * (1.0 - phase) + eg_dot * phase

    if weights_data.get("mlp_active"):
        mlp = weights_data["mlp"]
        w1 = mlp["w1"]
        b1 = mlp["b1"]
        w2 = mlp["w2"]
        b2 = mlp["b2"]
        scale_cp = mlp["scale_cp"]
        x_norm = [((1.0 - phase) * mg_vec[i] + phase * eg_vec[i]) / FEATURE_SCALES[i] for i in range(NUM_FEATURES)]
        mlp_out = b2
        for h in range(len(w2)):
            acc = b1[h]
            row = w1[h]
            for i in range(NUM_FEATURES):
                acc += row[i] * x_norm[i]
            mlp_out += w2[h] * _silu(acc)
        score += scale_cp * math.tanh(mlp_out)

    return score


def top_active_elements(
    board: chess.Board,
    weights_data: dict[str, Any],
    top_k: int = 4,
    pov_color: bool | None = None,
) -> tuple[float, list[dict[str, Any]]]:
    """Return (white_cp, top_k contributing theory elements from pov_color POV)."""
    mg_vec, eg_vec, phase = extract_features(board)
    total_white_cp = score_from_weights(mg_vec, eg_vec, phase, weights_data)
    mg_w = weights_data.get("mg_vec") or DEFAULT_MG_WEIGHTS
    eg_w = weights_data.get("eg_vec") or DEFAULT_EG_WEIGHTS

    target_color = board.turn if pov_color is None else pov_color
    stm_sign = 1.0 if target_color == chess.WHITE else -1.0
    contribs: list[dict[str, Any]] = []
    for i, name in enumerate(FEATURE_NAMES):
        if name.startswith("mat_") or name == "pst_positional":
            continue
        val_cp = stm_sign * (
            (1.0 - phase) * mg_vec[i] * mg_w[i] + phase * eg_vec[i] * eg_w[i]
        )
        if abs(val_cp) < 0.25:
            continue
        fw, label = FEATURE_FRAMEWORKS[name]
        contribs.append({
            "name": name,
            "framework": fw,
            "label": label,
            "cp": round(val_cp, 1),
        })
    contribs.sort(key=lambda c: abs(c["cp"]), reverse=True)
    return total_white_cp, contribs[:top_k]
