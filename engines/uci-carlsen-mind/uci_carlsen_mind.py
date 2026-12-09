"""uci_carlsen_mind: Pure Carlsen-mined, zero-LLM, self-improving UCI chess engine.

Built 100% from mined Magnus Carlsen game heuristics (Bracket A clean-win
heuristics, Bracket B blunder-induction pressure + live opponent clock pressure,
and Bracket C equal-eval root tie-breakers). Completely separate from
uci_natural_theory with zero textbook priors.

Hard rules:
- Zero torch import at startup or during search (uci/isready < 500ms).
- Zero LLM, zero Stockfish, zero Leela, zero opening book, zero tablebase.
- Zero fallback moves: never plays an unsearched fallback on search failure.
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
from typing import Any, TextIO

ENGINE_DIR = Path(__file__).resolve().parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

ENGINE_BASE_NAME = "uci_carlsen_mind"
ENGINE_AUTHOR = "Marvin / Carlsen Mind"

VERSION_PATH = ENGINE_DIR / "VERSION"
DEFAULT_WEIGHTS_PATH = ENGINE_DIR / "weights.json"
DEFAULT_REPLAY_PATH = ENGINE_DIR / "replay_buffer.jsonl"
TRAINER_SCRIPT = ENGINE_DIR / "torch_trainer.py"

MATE_SCORE = 100_000
MATE_BOUND = MATE_SCORE - 512
INF = MATE_SCORE * 2
MAX_PLY = 96
QS_CAP = 18
BRACKET_C_WINDOW_CP = 30

TT_EXACT, TT_LOWER, TT_UPPER = 0, 1, 2

_LMR = [[0] * 64 for _ in range(64)]
for _d in range(1, 64):
    for _m in range(1, 64):
        _LMR[_d][_m] = int(0.5 + math.log(_d) * math.log(_m) / 2.1)

_INITIALIZED = False
chess: Any = None
json: Any = None
base64: Any = None
subprocess: Any = None
uuid: Any = None
DEFAULT_MG_WEIGHTS: Any = None
compile_weights: Any = None
default_weights_dict: Any = None
extract_features: Any = None
load_weights: Any = None
score_from_weights: Any = None
score_root_tiebreaker: Any = None
top_active_principles: Any = None
_HAS_PRIVATE_ATTACKERS = False


def read_version() -> str:
    try:
        if VERSION_PATH.exists():
            raw = VERSION_PATH.read_text(encoding="utf-8").strip()
            if raw:
                return raw
    except OSError:
        pass
    return "v0.1"


class SearchTimeout(Exception):
    pass


class EngineConfig:
    def __init__(self) -> None:
        self.hash_mb: int = 64
        self.auto_train: bool = True
        self.weights_path: Path = DEFAULT_WEIGHTS_PATH
        self.replay_path: Path = DEFAULT_REPLAY_PATH
        self.thinking_file: Path | None = None
        self.draw_contempt: int = 24


class SearchState:
    def __init__(self) -> None:
        self.board = None
        self.nodes: int = 0
        self.stop_time: float = 0.0
        self.allow_stop: bool = False
        self.best_root = None
        self.root_score: int = 0
        self.depth_reached: int = 0
        self.opp_time_ratio: float = 1.0
        self.root_color: bool = True
        self.root_candidates: dict[str, int] = {}
        self.killers = [[None, None] for _ in range(MAX_PLY + QS_CAP)]
        self.history = [[0] * 64 for _ in range(12)]


class WeightStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.mtime: float = -1.0
        self.version: str = read_version()
        self.data: dict[str, Any] = {}

    def ensure_and_reload(self, force: bool = False) -> None:
        _init_engine()
        self.version = read_version()
        if not self.path.exists():
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps(default_weights_dict(), indent=2), encoding="utf-8")
            except OSError:
                pass
        try:
            st = self.path.stat()
            if force or not self.data or st.st_mtime != self.mtime:
                self.data = compile_weights(load_weights(self.path))
                self.mtime = st.st_mtime
                EVAL_CACHE.clear()
        except OSError:
            if not self.data:
                self.data = compile_weights(default_weights_dict())


STATE = SearchState()
TT: dict[int, tuple[int, int, int, Any]] = {}
EVAL_CACHE: dict[tuple[int, int], int] = {}
WEIGHTS = WeightStore(DEFAULT_WEIGHTS_PATH)
CFG = EngineConfig()
PV_VALS: dict[int, int] = {}


def _init_engine() -> None:
    global _INITIALIZED, chess, json, base64, subprocess, uuid
    global DEFAULT_MG_WEIGHTS, compile_weights, default_weights_dict
    global extract_features, load_weights, score_from_weights
    global score_root_tiebreaker, top_active_principles, _HAS_PRIVATE_ATTACKERS
    if _INITIALIZED:
        return
    import base64 as _b64
    import json as _json
    import subprocess as _sp
    import uuid as _uuid
    import chess as _chess
    import chess.polyglot  # noqa: F401
    from carlsen_features import (
        DEFAULT_MG_WEIGHTS as _DMG,
        compile_weights as _cw,
        default_weights_dict as _dwd,
        extract_features as _ef,
        load_weights as _lw,
        score_from_weights as _sfw,
        score_root_tiebreaker as _srt,
        top_active_principles as _tap,
    )

    base64 = _b64
    json = _json
    subprocess = _sp
    uuid = _uuid
    chess = _chess
    DEFAULT_MG_WEIGHTS = _DMG
    compile_weights = _cw
    default_weights_dict = _dwd
    extract_features = _ef
    load_weights = _lw
    score_from_weights = _sfw
    score_root_tiebreaker = _srt
    top_active_principles = _tap
    _HAS_PRIVATE_ATTACKERS = hasattr(chess.Board, "_attackers_mask")
    if STATE.board is None:
        STATE.board = chess.Board()
    PV_VALS.update({
        chess.PAWN: 100,
        chess.KNIGHT: 312,
        chess.BISHOP: 326,
        chess.ROOK: 500,
        chess.QUEEN: 925,
        chess.KING: 20_000,
    })
    _INITIALIZED = True


def _sync_piece_values() -> None:
    mg_vec = WEIGHTS.data.get("mg_vec") or DEFAULT_MG_WEIGHTS
    PV_VALS[chess.PAWN] = max(60, int(round(mg_vec[0])))
    PV_VALS[chess.KNIGHT] = max(200, int(round(mg_vec[1])))
    PV_VALS[chess.BISHOP] = max(210, int(round(mg_vec[2])))
    PV_VALS[chess.ROOK] = max(350, int(round(mg_vec[3])))
    PV_VALS[chess.QUEEN] = max(650, int(round(mg_vec[4])))


def _ascii_clean(text: str) -> str:
    cleaned = (
        (text or "")
        .replace("\u2014", " - ")
        .replace("\u2013", "-")
        .replace("\r", " ")
        .replace("\n", " ")
    )
    return cleaned.encode("ascii", errors="replace").decode("ascii").strip()


def _write_thinking_file(path: Path | None, text: str) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError:
        pass


def pos_key(board: chess.Board) -> int:
    return chess.polyglot.zobrist_hash(board)


def _ratio_bucket(ratio: float) -> int:
    return int(round(max(0.1, min(2.0, ratio)) * 10.0))


def evaluate(board: chess.Board) -> int:
    """Return side-to-move centipawn evaluation using pure Carlsen weights."""
    key = (pos_key(board), _ratio_bucket(STATE.opp_time_ratio) * (1 if STATE.root_color else -1))
    cached = EVAL_CACHE.get(key)
    if cached is None:
        mg_vec, eg_vec, phase = extract_features(
            board, opponent_time_ratio=STATE.opp_time_ratio, clock_adv_color=STATE.root_color
        )
        white_cp = int(round(score_from_weights(mg_vec, eg_vec, phase, WEIGHTS.data)))
        if len(EVAL_CACHE) > 250_000:
            EVAL_CACHE.clear()
        EVAL_CACHE[key] = white_cp
        cached = white_cp
    return cached if board.turn == chess.WHITE else -cached


def draw_score(board: chess.Board) -> int:
    mat = 0
    for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        mat += PV_VALS[pt] * (
            chess.popcount(board.pieces_mask(pt, chess.WHITE))
            - chess.popcount(board.pieces_mask(pt, chess.BLACK))
        )
    stm_mat = mat if board.turn == chess.WHITE else -mat
    contempt = CFG.draw_contempt
    if stm_mat >= 100:
        return -contempt
    if stm_mat <= -120:
        return contempt
    return -max(0, contempt // 2)


def static_exchange(board: chess.Board, move: chess.Move) -> int:
    to_sq = move.to_square
    if board.is_en_passant(move):
        first_gain = PV_VALS[chess.PAWN]
    else:
        victim = board.piece_type_at(to_sq)
        first_gain = PV_VALS[victim] if victim else 0
    attacker_pt = board.piece_type_at(move.from_square)
    if attacker_pt is None:
        return 0
    if not _HAS_PRIVATE_ATTACKERS:
        if board.attackers_mask(not board.turn, to_sq):
            return first_gain - PV_VALS[attacker_pt]
        return first_gain

    occ = board.occupied & ~chess.BB_SQUARES[move.from_square]
    gains = [first_gain]
    side = not board.turn
    victim_val = PV_VALS[attacker_pt]
    while True:
        attackers = board._attackers_mask(side, to_sq, occ) & occ
        if not attackers:
            break
        lva_sq = None
        lva_val = None
        for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING):
            subset = attackers & board.pieces_mask(pt, side)
            if subset:
                lva_sq = chess.lsb(subset)
                lva_val = PV_VALS[pt]
                break
        if lva_sq is None or lva_val is None:
            break
        gains.append(victim_val - gains[-1])
        if max(-gains[-2], gains[-1]) < 0:
            break
        victim_val = lva_val
        occ &= ~chess.BB_SQUARES[lva_sq]
        side = not side
    for i in range(len(gains) - 1, 0, -1):
        gains[i - 1] = -max(-gains[i - 1], gains[i])
    return gains[0]


def mvv_lva(board: chess.Board, move: chess.Move) -> int:
    if board.is_en_passant(move):
        victim_val = PV_VALS[chess.PAWN]
    else:
        victim = board.piece_type_at(move.to_square)
        victim_val = PV_VALS[victim] if victim else 0
    attacker = board.piece_type_at(move.from_square)
    return victim_val * 16 - (PV_VALS[attacker] if attacker else 0) // 16


def piece_history_idx(piece: chess.Piece) -> int:
    return piece.piece_type - 1 + (0 if piece.color == chess.WHITE else 6)


def order_moves(
    board: chess.Board,
    moves: list[chess.Move],
    ply: int,
    tt_move: chess.Move | None,
) -> list[chess.Move]:
    killers = STATE.killers[ply] if ply < len(STATE.killers) else [None, None]

    def score(move: chess.Move) -> int:
        if move == tt_move:
            return 1_000_000_000
        if board.is_capture(move):
            base = mvv_lva(board, move)
            victim = PV_VALS[chess.PAWN] if board.is_en_passant(move) else PV_VALS[board.piece_type_at(move.to_square) or chess.PAWN]
            attacker = PV_VALS[board.piece_type_at(move.from_square) or chess.PAWN]
            if victim >= attacker or static_exchange(board, move) >= 0:
                return 10_000_000 + base
            return -10_000_000 + base
        if move.promotion == chess.QUEEN:
            return 9_000_000
        if move == killers[0]:
            return 8_000_000
        if move == killers[1]:
            return 7_900_000
        piece = board.piece_at(move.from_square)
        return STATE.history[piece_history_idx(piece)][move.to_square] if piece else 0

    return sorted(moves, key=score, reverse=True)


def check_time() -> None:
    if STATE.allow_stop and STATE.stop_time and (STATE.nodes & 255) == 0:
        if time.time() >= STATE.stop_time:
            raise SearchTimeout


def non_pawn_material(board: chess.Board, color: bool) -> int:
    total = 0
    for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        total += PV_VALS[pt] * chess.popcount(board.pieces_mask(pt, color))
    return total


def quiescence(board: chess.Board, alpha: int, beta: int, ply: int, qdepth: int = 0) -> int:
    STATE.nodes += 1
    check_time()
    in_check = board.is_check()
    if not in_check:
        stand = evaluate(board)
        if stand >= beta:
            return stand
        if stand > alpha:
            alpha = stand
        if qdepth >= QS_CAP:
            return alpha
        moves = [
            m
            for m in board.legal_moves
            if board.is_capture(m) or m.promotion == chess.QUEEN
        ]
    else:
        if qdepth >= QS_CAP:
            return evaluate(board)
        moves = list(board.legal_moves)
        if not moves:
            return -MATE_SCORE + ply

    best = alpha if not in_check else -INF
    for move in order_moves(board, moves, min(ply, len(STATE.killers) - 1), None):
        if not in_check and board.is_capture(move):
            victim = PV_VALS[chess.PAWN] if board.is_en_passant(move) else PV_VALS[board.piece_type_at(move.to_square) or chess.PAWN]
            if stand + victim + 200 <= alpha:
                continue
            attacker = PV_VALS[board.piece_type_at(move.from_square) or chess.PAWN]
            if victim < attacker and static_exchange(board, move) < 0:
                continue
        board.push(move)
        try:
            score = -quiescence(board, -beta, -alpha, ply + 1, qdepth + 1)
        finally:
            board.pop()
        if score > best:
            best = score
        if score > alpha:
            alpha = score
        if alpha >= beta:
            break
    return best


def alpha_beta(
    board: chess.Board,
    depth: int,
    alpha: int,
    beta: int,
    ply: int,
    allow_null: bool = True,
) -> int:
    STATE.nodes += 1
    check_time()

    if ply > 0:
        if board.is_repetition(2) or board.halfmove_clock >= 100 or board.is_insufficient_material():
            return draw_score(board)

    in_check = board.is_check()
    if depth <= 0 and not in_check:
        return quiescence(board, alpha, beta, ply)
    if depth <= 0:
        depth = 1

    if ply >= MAX_PLY:
        return evaluate(board)

    orig_alpha = alpha
    key = pos_key(board)
    entry = TT.get(key)
    tt_move: chess.Move | None = None
    if entry is not None:
        tt_depth, tt_score, tt_flag, tt_move = entry
        if tt_depth >= depth:
            adj_score = tt_score
            if adj_score > MATE_BOUND:
                adj_score -= ply
            elif adj_score < -MATE_BOUND:
                adj_score += ply
            if tt_flag == TT_EXACT:
                return adj_score
            if tt_flag == TT_LOWER and adj_score >= beta:
                return adj_score
            if tt_flag == TT_UPPER and adj_score <= alpha:
                return adj_score

    # Null-move pruning
    if (
        allow_null
        and not in_check
        and depth >= 3
        and beta < MATE_BOUND
        and non_pawn_material(board, board.turn) > 0
    ):
        r = 3 if depth >= 6 else 2
        board.push(chess.Move.null())
        try:
            null_score = -alpha_beta(board, depth - 1 - r, -beta, -beta + 1, ply + 1, allow_null=False)
        finally:
            board.pop()
        if null_score >= beta:
            return null_score

    moves = list(board.legal_moves)
    if not moves:
        return (-MATE_SCORE + ply) if in_check else draw_score(board)

    moves = order_moves(board, moves, ply, tt_move)
    best_score = -INF
    best_move: chess.Move | None = None

    for move_idx, move in enumerate(moves):
        is_cap = board.is_capture(move)
        is_promo = move.promotion is not None
        board.push(move)
        gives_check = board.is_check()
        ext = 1 if gives_check and depth <= 4 else 0
        new_depth = depth - 1 + ext

        try:
            if move_idx == 0:
                score = -alpha_beta(board, new_depth, -beta, -alpha, ply + 1)
            else:
                reduced = 0
                if (
                    depth >= 3
                    and move_idx >= 3
                    and not in_check
                    and not gives_check
                    and not is_cap
                    and not is_promo
                ):
                    reduced = _LMR[min(63, depth)][min(63, move_idx)]
                    reduced = max(0, min(reduced, max(0, new_depth - 1)))

                score = -alpha_beta(board, new_depth - reduced, -alpha - 1, -alpha, ply + 1)
                if reduced > 0 and score > alpha:
                    score = -alpha_beta(board, new_depth, -alpha - 1, -alpha, ply + 1)
                if alpha < score < beta:
                    score = -alpha_beta(board, new_depth, -beta, -alpha, ply + 1)
        finally:
            board.pop()

        if score > best_score:
            best_score = score
            best_move = move
        if score > alpha:
            alpha = score
        if alpha >= beta:
            if not is_cap and not is_promo and ply < len(STATE.killers):
                killers = STATE.killers[ply]
                if killers[0] != move:
                    killers[1] = killers[0]
                    killers[0] = move
                piece = board.piece_at(move.from_square)
                if piece:
                    STATE.history[piece_history_idx(piece)][move.to_square] += depth * depth
            break

    store_score = best_score
    if store_score > MATE_BOUND:
        store_score += ply
    elif store_score < -MATE_BOUND:
        store_score -= ply
    if best_score >= beta:
        flag = TT_LOWER
    elif best_score <= orig_alpha:
        flag = TT_UPPER
    else:
        flag = TT_EXACT

    max_tt_entries = max(100_000, CFG.hash_mb * 15_000)
    if len(TT) > max_tt_entries:
        TT.clear()
    TT[key] = (depth, store_score, flag, best_move)
    return best_score


def search_root(
    board: chess.Board,
    depth: int,
    alpha: int,
    beta: int,
) -> tuple[int, chess.Move | None, dict[str, int]]:
    """Search root moves and retain exact scores for moves within Bracket C window."""
    key = pos_key(board)
    entry = TT.get(key)
    tt_move = entry[3] if entry else None
    prefer = STATE.best_root or tt_move
    moves = order_moves(board, list(board.legal_moves), 0, prefer)

    best_score = -INF
    best_move: chess.Move | None = None
    cand_scores: dict[str, int] = {}

    for i, move in enumerate(moves):
        board.push(move)
        gives_check = board.is_check()
        ext = 1 if gives_check and depth <= 4 else 0
        try:
            if i == 0:
                score = -alpha_beta(board, depth - 1 + ext, -beta, -alpha, 1)
            else:
                # Use slightly widened lower bound (alpha - BRACKET_C_WINDOW_CP) on early root moves
                # so moves within <= 30 cp of the best score get accurate multi-candidate scores!
                probe_alpha = max(-INF + 1, alpha - BRACKET_C_WINDOW_CP - 2) if i < 6 else alpha
                score = -alpha_beta(board, depth - 1 + ext, -probe_alpha - 1, -probe_alpha, 1)
                if score > probe_alpha:
                    score = -alpha_beta(board, depth - 1 + ext, -beta, -probe_alpha, 1)
        finally:
            board.pop()

        cand_scores[move.uci()] = score
        if score > best_score:
            best_score = score
            best_move = move
        if score > alpha:
            alpha = score
        if alpha >= beta:
            break

    if best_move is not None:
        TT[key] = (depth, best_score, TT_EXACT if best_score < beta else TT_LOWER, best_move)
    return best_score, best_move, cand_scores


def _apply_bracket_c_tiebreaker(
    board: chess.Board,
    best_move: chess.Move,
    best_score: int,
    cand_scores: dict[str, int],
) -> tuple[chess.Move, int, str]:
    """Apply Carlsen Bracket C tie-breaker ONLY among root moves within <= 30 cp of best."""
    if abs(best_score) > MATE_BOUND or len(cand_scores) <= 1:
        return best_move, best_score, "Bracket C: single dominant line"

    near_equal: list[tuple[chess.Move, int]] = []
    for uci_str, sc in cand_scores.items():
        if best_score - sc <= BRACKET_C_WINDOW_CP:
            mv = chess.Move.from_uci(uci_str)
            if mv in board.legal_moves:
                near_equal.append((mv, sc))

    if len(near_equal) <= 1:
        return best_move, best_score, "Bracket C: no rival within 30cp"

    ranked: list[tuple[float, chess.Move, int, float, list[str]]] = []
    for mv, sc in near_equal:
        tb_cp, fired = score_root_tiebreaker(board, mv, STATE.opp_time_ratio, WEIGHTS.data)
        ranked.append((sc + tb_cp, mv, sc, tb_cp, fired))
    ranked.sort(key=lambda item: item[0], reverse=True)

    _, winner_mv, winner_sc, winner_tb, winner_fired = ranked[0]
    best_san = board.san(best_move)
    win_san = board.san(winner_mv)
    fired_txt = ", ".join(winner_fired) if winner_fired else "neutral"

    if winner_mv != best_move:
        note = (
            f"Bracket C FIRED: {win_san} ({winner_sc:+d}cp, tb {winner_tb:+.1f}cp) "
            f"over {best_san} ({best_score:+d}cp) [{fired_txt}]"
        )
        return winner_mv, winner_sc, note

    rival_san = board.san(ranked[1][1])
    note = (
        f"Bracket C confirmed: {win_san} (tb {winner_tb:+.1f}cp) "
        f"vs {rival_san} [{fired_txt}]"
    )
    return winner_mv, winner_sc, note


def extract_pv(board: chess.Board, root_move: chess.Move | None, max_len: int = 8) -> list[str]:
    if root_move is None or root_move not in board.legal_moves:
        return []
    pv = [root_move.uci()]
    test_board = board.copy(stack=False)
    test_board.push(root_move)
    seen = {pos_key(board), pos_key(test_board)}
    for _ in range(max_len - 1):
        entry = TT.get(pos_key(test_board))
        if entry is None or entry[3] is None:
            break
        mv = entry[3]
        if mv not in test_board.legal_moves:
            break
        pv.append(mv.uci())
        test_board.push(mv)
        k = pos_key(test_board)
        if k in seen:
            break
        seen.add(k)
    return pv


def pick_move(
    board: chess.Board,
    movetime_ms: int | None,
    depth_limit: int | None,
    emit_fn,
    opp_time_ratio: float = 1.0,
) -> tuple[chess.Move | None, int, str]:
    WEIGHTS.ensure_and_reload(force=False)
    _sync_piece_values()
    STATE.opp_time_ratio = max(0.1, min(2.0, float(opp_time_ratio)))
    STATE.root_color = board.turn

    legal = list(board.legal_moves)
    if not legal:
        return None, 0, "ERROR: no legal moves in position"

    ver = WEIGHTS.version
    if len(legal) == 1:
        only = legal[0]
        score = evaluate(board)
        _, elems = top_active_principles(board, WEIGHTS.data, top_k=4, opponent_time_ratio=STATE.opp_time_ratio)
        summary = ", ".join(f"{e['label']} ({e['cp']:+.0f}cp)" for e in elems) or "Forced move"
        emit_fn(f"info depth 1 score cp {score} nodes 1 time 0 nps 1 pv {only.uci()}")
        emit_fn(f"info string carlsen {ver}: forced {only.uci()} | {summary}")
        return only, score, f"Forced move: {only.uci()}. Carlsen Mind {ver}: {summary}"

    STATE.nodes = 0
    STATE.best_root = None
    STATE.root_score = 0
    STATE.depth_reached = 0
    STATE.root_candidates = {}
    STATE.allow_stop = False
    STATE.killers = [[None, None] for _ in range(MAX_PLY + QS_CAP)]

    budget_s = None
    if movetime_ms is not None:
        budget_s = max(0.05, (movetime_ms / 1000.0) * 0.90)
        STATE.stop_time = time.time() + budget_s
    else:
        STATE.stop_time = 0.0

    start = time.time()
    max_depth = depth_limit or 64
    window = 45
    last_score = 0

    depth = 1
    while depth <= max_depth:
        STATE.allow_stop = depth > 1
        alpha = last_score - window if depth >= 3 else -INF
        beta = last_score + window if depth >= 3 else INF
        try:
            score, move, cands = search_root(board, depth, alpha, beta)
            if move is not None and (score <= alpha or score >= beta):
                score, move, cands = search_root(board, depth, -INF, INF)
        except SearchTimeout:
            break
        if move is not None:
            STATE.best_root = move
            STATE.root_score = score
            STATE.depth_reached = depth
            STATE.root_candidates = cands
            last_score = score
        elapsed = max(0.001, time.time() - start)
        nps = int(STATE.nodes / elapsed)
        pv_list = extract_pv(board, STATE.best_root)
        pv_str = " ".join(pv_list) if pv_list else (STATE.best_root.uci() if STATE.best_root else "")
        emit_fn(
            f"info depth {depth} score cp {STATE.root_score} nodes {STATE.nodes} "
            f"time {int(elapsed * 1000)} nps {nps} pv {pv_str}"
        )
        if abs(STATE.root_score) > MATE_BOUND:
            break
        if budget_s is not None and depth >= 2 and elapsed >= budget_s * 0.55:
            break
        depth += 1

    if STATE.best_root is None or STATE.best_root not in legal:
        return None, 0, "ERROR: search completed without a valid searched move"

    chosen, chosen_score, bc_note = _apply_bracket_c_tiebreaker(
        board, STATE.best_root, STATE.root_score, STATE.root_candidates
    )

    post_board = board.copy(stack=False)
    post_board.push(chosen)
    _, elems = top_active_principles(
        post_board,
        WEIGHTS.data,
        top_k=4,
        pov_color=board.turn,
        opponent_time_ratio=STATE.opp_time_ratio,
    )
    elem_txt = ", ".join(f"{e['label']} [{e['bracket']}] ({e['cp']:+.1f}cp)" for e in elems)
    if not elem_txt:
        elem_txt = "Balanced Carlsen grind equilibrium"

    games_tr = int(WEIGHTS.data.get("games_trained", 0))
    pre_tr = int(WEIGHTS.data.get("pretrain_games", 0))
    carlsen_line = (
        f"carlsen {ver} (pretrain={pre_tr}, self={games_tr}, d{STATE.depth_reached}, "
        f"{chosen_score:+d}cp): {elem_txt} | {bc_note}"
    )
    emit_fn(f"info string {_ascii_clean(carlsen_line)}")

    san_move = board.san(chosen)
    thinking_text = (
        f"uci_carlsen_mind {ver} (pretrain_games={pre_tr}, self_games={games_tr}, opp_clock_ratio={STATE.opp_time_ratio:.2f})\n"
        f"Move: {san_move} ({chosen.uci()}) | Depth {STATE.depth_reached} | "
        f"Eval {chosen_score:+d}cp | Nodes {STATE.nodes}\n"
        f"Carlsen Principles: {elem_txt}\n"
        f"{bc_note}\n"
    )
    return chosen, chosen_score, thinking_text


def _parse_position(tokens: list[str]) -> chess.Board:
    idx = 1
    if idx < len(tokens) and tokens[idx] == "startpos":
        board = chess.Board()
        idx += 1
    elif idx < len(tokens) and tokens[idx] == "fen":
        idx += 1
        fen_parts: list[str] = []
        while idx < len(tokens) and tokens[idx] != "moves":
            fen_parts.append(tokens[idx])
            idx += 1
        board = chess.Board(" ".join(fen_parts)) if fen_parts else chess.Board()
    else:
        return chess.Board()

    if idx < len(tokens) and tokens[idx] == "moves":
        for uci in tokens[idx + 1 :]:
            mv = chess.Move.from_uci(uci)
            if mv in board.legal_moves:
                board.push(mv)
    return board


def _parse_setoption(line: str) -> tuple[str, str] | None:
    tokens = line.split()
    try:
        name_idx = tokens.index("name")
    except ValueError:
        return None
    if "value" in tokens[name_idx + 1 :]:
        val_idx = tokens.index("value", name_idx + 1)
        opt_name = " ".join(tokens[name_idx + 1 : val_idx]).strip().lower()
        opt_val = " ".join(tokens[val_idx + 1 :]).strip()
    else:
        opt_name = " ".join(tokens[name_idx + 1 :]).strip().lower()
        opt_val = ""
    return opt_name, opt_val


def _outcome_from_result_str(res: str) -> tuple[str, float] | None:
    norm = res.strip().lower()
    if norm in ("white", "1-0", "w"):
        return "1-0", 1.0
    if norm in ("black", "0-1", "b"):
        return "0-1", 0.0
    if norm in ("draw", "1/2-1/2", "d"):
        return "1/2-1/2", 0.5
    return None


def _flush_game_trace(
    trace: list[dict[str, Any]],
    game_id: str,
    result_str: str,
    outcome_white: float,
    replay_path: Path,
    weights_path: Path,
    auto_train: bool,
    spawn_train: bool = True,
) -> bool:
    if not trace:
        return False
    payload = {
        "game_id": game_id,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "result": result_str,
        "outcome_white": outcome_white,
        "positions": trace,
    }
    try:
        replay_path.parent.mkdir(parents=True, exist_ok=True)
        with replay_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload) + "\n")
    except OSError:
        return False

    if auto_train and spawn_train and TRAINER_SCRIPT.exists():
        try:
            subprocess.Popen(
                [
                    sys.executable,
                    str(TRAINER_SCRIPT),
                    "--train",
                    "--weights",
                    str(weights_path),
                    "--replay",
                    str(replay_path),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError:
            pass
    return True


def run_uci_loop(
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout

    def emit(msg: str, *, flush: bool = False) -> None:
        out_stream.write(msg + "\n")
        if flush:
            out_stream.flush()

    game_id = f"cm-{os.getpid()}-{int(time.time() * 1000)}"
    game_trace: list[dict[str, Any]] = []
    game_flushed = False

    while True:
        raw_line = in_stream.readline()
        if raw_line == "":
            break
        line = raw_line.strip()
        if not line:
            continue

        tokens = line.split()
        cmd = tokens[0].lower()

        if cmd == "uci":
            ver = read_version()
            emit(f"id name {ENGINE_BASE_NAME} {ver}")
            emit(f"id author {ENGINE_AUTHOR}")
            emit(f"option name Hash type spin default {CFG.hash_mb} min 1 max 512")
            emit(f"option name AutoTrain type check default {'true' if CFG.auto_train else 'false'}")
            emit(f"option name WeightsPath type string default {CFG.weights_path}")
            emit(f"option name ReplayBufferPath type string default {CFG.replay_path}")
            emit(f"option name ThinkingFile type string default {CFG.thinking_file or ''}")
            emit(f"option name DrawContempt type spin default {CFG.draw_contempt} min 0 max 100")
            emit("uciok", flush=True)

        elif cmd == "isready":
            _init_engine()
            WEIGHTS.ensure_and_reload(force=False)
            emit("readyok", flush=True)

        elif cmd == "setoption":
            _init_engine()
            parsed = _parse_setoption(line)
            if parsed is None:
                continue
            opt_name, opt_val = parsed
            if opt_name == "hash":
                try:
                    CFG.hash_mb = max(1, min(512, int(opt_val)))
                except ValueError:
                    pass
            elif opt_name == "autotrain":
                CFG.auto_train = opt_val.lower() in ("true", "1", "yes", "on")
            elif opt_name == "weightspath" and opt_val:
                CFG.weights_path = Path(opt_val)
                WEIGHTS.path = CFG.weights_path
                WEIGHTS.ensure_and_reload(force=True)
            elif opt_name == "replaybufferpath" and opt_val:
                CFG.replay_path = Path(opt_val)
            elif opt_name == "thinkingfile":
                CFG.thinking_file = Path(opt_val) if opt_val else None
            elif opt_name == "drawcontempt":
                try:
                    CFG.draw_contempt = max(0, min(100, int(opt_val)))
                except ValueError:
                    pass

        elif cmd == "ucinewgame":
            _init_engine()
            TT.clear()
            EVAL_CACHE.clear()
            STATE.board = chess.Board()
            STATE.history = [[0] * 64 for _ in range(12)]
            game_id = f"cm-{uuid.uuid4().hex[:10]}"
            game_trace = []
            game_flushed = False
            WEIGHTS.ensure_and_reload(force=False)

        elif cmd == "position":
            _init_engine()
            board = _parse_position(tokens)
            STATE.board = board
            if not game_flushed and game_trace and board.is_game_over(claim_draw=True):
                outcome = board.outcome(claim_draw=True)
                if outcome is not None:
                    res_str = outcome.result()
                    out_w = 1.0 if outcome.winner is chess.WHITE else (0.0 if outcome.winner is chess.BLACK else 0.5)
                    if _flush_game_trace(
                        game_trace, game_id, res_str, out_w,
                        CFG.replay_path, CFG.weights_path, CFG.auto_train,
                    ):
                        game_flushed = True
                        emit(f"info string auto-recorded terminal result {res_str}", flush=True)

        elif cmd == "recordresult":
            if len(tokens) >= 2 and not game_flushed and game_trace:
                parsed_res = _outcome_from_result_str(tokens[1])
                if parsed_res is not None:
                    res_str, out_w = parsed_res
                    if _flush_game_trace(
                        game_trace, game_id, res_str, out_w,
                        CFG.replay_path, CFG.weights_path, CFG.auto_train,
                    ):
                        game_flushed = True
                        emit(f"info string recorded result {res_str} ({len(game_trace)} positions)", flush=True)

        elif cmd == "go":
            _init_engine()
            if STATE.board.is_game_over() or not any(STATE.board.legal_moves):
                err_msg = "ERROR: no legal moves in position"
                _write_thinking_file(CFG.thinking_file, err_msg + "\n")
                emit(f"info string {err_msg}")
                emit("bestmove 0000", flush=True)
                continue

            movetime_ms: int | None = None
            depth_limit: int | None = None
            wtime = btime = winc = binc = movestogo = None
            i = 1
            while i < len(tokens):
                tok = tokens[i].lower()
                if tok in ("movetime", "depth", "wtime", "btime", "winc", "binc", "movestogo") and i + 1 < len(tokens):
                    try:
                        val = int(tokens[i + 1])
                    except ValueError:
                        i += 2
                        continue
                    if tok == "movetime":
                        movetime_ms = val
                    elif tok == "depth":
                        depth_limit = val
                    elif tok == "wtime":
                        wtime = val
                    elif tok == "btime":
                        btime = val
                    elif tok == "winc":
                        winc = val
                    elif tok == "binc":
                        binc = val
                    elif tok == "movestogo":
                        movestogo = val
                    i += 2
                    continue
                if tok == "infinite":
                    depth_limit = depth_limit or 10
                i += 1

            opp_time_ratio = 1.0
            if wtime is not None and btime is not None:
                own_time = wtime if STATE.board.turn == chess.WHITE else btime
                opp_time = btime if STATE.board.turn == chess.WHITE else wtime
                opp_time_ratio = max(0.1, min(2.0, float(opp_time) / float(max(1, own_time))))

            if movetime_ms is None and (wtime is not None or btime is not None):
                own_time = wtime if STATE.board.turn == chess.WHITE else btime
                own_inc = (winc or 0) if STATE.board.turn == chess.WHITE else (binc or 0)
                if own_time is not None:
                    mtg = max(12, movestogo or 26)
                    movetime_ms = max(100, min(int(own_time / mtg + own_inc * 0.75), max(100, own_time // 2), 15_000))

            if movetime_ms is None and depth_limit is None:
                movetime_ms = 1500

            chosen, score_stm, thinking_text = pick_move(
                STATE.board, movetime_ms, depth_limit, emit, opp_time_ratio=opp_time_ratio
            )
            if chosen is None:
                _write_thinking_file(CFG.thinking_file, thinking_text + "\n")
                emit(f"info string {_ascii_clean(thinking_text)}")
                emit("bestmove 0000", flush=True)
                continue

            # Record position into in-memory trace
            mg_vec, eg_vec, phase = extract_features(STATE.board, opponent_time_ratio=opp_time_ratio)
            search_cp_white = float(score_stm if STATE.board.turn == chess.WHITE else -score_stm)
            game_trace.append({
                "ply": STATE.board.ply() + 1,
                "side": "white" if STATE.board.turn == chess.WHITE else "black",
                "phase": round(phase, 4),
                "opp_time_ratio": round(opp_time_ratio, 3),
                "search_cp_white": round(search_cp_white, 1),
                "mg": [round(x, 4) for x in mg_vec],
                "eg": [round(x, 4) for x in eg_vec],
            })

            # Check if our move just ended the game
            post_board = STATE.board.copy(stack=False)
            post_board.push(chosen)
            if not game_flushed and post_board.is_game_over(claim_draw=True):
                outcome = post_board.outcome(claim_draw=True)
                if outcome is not None:
                    res_str = outcome.result()
                    out_w = 1.0 if outcome.winner is chess.WHITE else (0.0 if outcome.winner is chess.BLACK else 0.5)
                    if _flush_game_trace(
                        game_trace, game_id, res_str, out_w,
                        CFG.replay_path, CFG.weights_path, CFG.auto_train,
                    ):
                        game_flushed = True

            _write_thinking_file(CFG.thinking_file, thinking_text)
            b64_trace = base64.b64encode(thinking_text.encode("utf-8")).decode("ascii")
            emit(f"info string THINKING_B64 {b64_trace}")
            lines_t = [ln for ln in thinking_text.splitlines() if ln.strip()]
            comment_line = " | ".join(lines_t[-2:]) if len(lines_t) >= 2 else (lines_t[-1] if lines_t else "")
            emit(f"info string COMMENT {_ascii_clean(comment_line)}")
            emit(f"bestmove {chosen.uci()}", flush=True)

        elif cmd == "stop":
            STATE.stop_time = time.time()

        elif cmd == "quit":
            break

    return 0


if __name__ == "__main__":
    raise SystemExit(run_uci_loop())
