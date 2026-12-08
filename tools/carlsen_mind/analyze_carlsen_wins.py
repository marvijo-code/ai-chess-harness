"""Analyze Magnus Carlsen games into Bracket A (clean heuristics), Bracket B (blunder induction), and Bracket C (tie-breakers)."""
from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import chess
import chess.engine
import chess.pgn

from chess_features import (
    NAMED_TIEBREAKERS,
    binomial_z_score,
    count_capture_tension,
    describe_candidate_move,
    detect_bracket_a_heuristics,
    detect_bracket_b_causes,
    extract_tiebreakers,
    is_endgame,
    legal_mobility_for_side,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = Path(r"C:\dev\chess-harness-codex\out\carlsen-mind\corpus\carlsen_all.jsonl")
DEFAULT_OUT_DIR = Path(r"C:\dev\chess-harness-codex\out\carlsen-mind\batches")
DEFAULT_SF_PATH = Path(r"C:\dev\chess-harness-codex\out\sf19\stockfish\stockfish-windows-x86-64-universal.exe")
DEFAULT_MERGE_DIR = REPO_ROOT / "engines" / "uci-carlsen-mind"

EVAL_COMMENT_RE = re.compile(r"\[%eval\s+([#+-]?[\d.]+)\]")
CLK_COMMENT_RE = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")

BRACKET_A_DESCRIPTIONS: dict[str, str] = {
    "prophylactic_king_pawn_nudge": "Quiet wing-pawn or king safety nudge (h3/a3/Kh1) before committing.",
    "endgame_king_activation": "Activate king toward center/4th-5th rank early in simplified endgames.",
    "flank_pawn_probe": "Push flank pawn (a/b/g/h) to gain space, fix targets, or test opponent shell.",
    "space_gain_central_clamp": "Claim central space or anchor minor piece in extended center.",
    "piece_coordination_regroup": "Reposition rook to open/7th file or regroup minor piece to harmonious square.",
    "queen_keep_complexity": "Decline equal queen trade to preserve winning chances and opponent burden.",
    "queen_trade_simplification": "Trade queens once ahead (>= +40 cp) to steer into clean technical conversion.",
    "minor_piece_imbalance_trade": "Trade minor pieces asymmetrically (B for N or N for B) to create imbalance.",
    "pawn_structure_micro_damage": "Inflict isolated/doubled pawn flaw on opponent structure.",
    "move_order_flexibility_delay_castle": "Delay castling while developing to keep king/rook options flexible.",
    "move_order_flexibility_keep_tension": "Preserve capture tension rather than releasing prematurely.",
}

BRACKET_B_DESCRIPTIONS: dict[str, str] = {
    "long_equal_endgame_grind": "Ground >= 12 plies in equal (|eval| <= 80 cp) endgame until opponent cracked.",
    "multi_threat_overload": "Presented >= 2 simultaneous targets/threats right before opponent blundered.",
    "unresolved_tension_patience": "Maintained capture tension >= 3 plies until opponent mis-resolved it.",
    "time_pressure_squeeze": "Opponent blundered under low clock or severe clock deficit.",
    "king_safety_anxiety": "Focused pressure near airy/weakened enemy king with queens on.",
    "mobility_bind_squeeze": "Squeezed opponent legal moves downward over prior 4+ plies.",
    "quiet_waiting_impatience": "Played quiet non-forcing improving move right before opponent overextended.",
    "asymmetric_imbalance_complexity": "Maintained asymmetric piece/bishop imbalance where calculation erred.",
}


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def atomic_write_json(path: Path, data: Any) -> None:
    atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=True) + "\n")


def parse_eval_cp(comment: str, carlsen_color: chess.Color) -> int | None:
    m = EVAL_COMMENT_RE.search(comment or "")
    if not m:
        return None
    raw = m.group(1).strip()
    if raw.startswith("#"):
        num_str = raw[1:]
        try:
            mate_in = int(num_str)
        except ValueError:
            return None
        # Positive mate_in means White delivers mate; negative means Black delivers mate
        white_cp = (10000 - min(99, abs(mate_in)) * 10) if mate_in >= 0 else (-10000 + min(99, abs(mate_in)) * 10)
        return white_cp if carlsen_color == chess.WHITE else -white_cp
    try:
        pawns = float(raw)
    except ValueError:
        return None
    cp = int(round(pawns * 100.0))
    return cp if carlsen_color == chess.WHITE else -cp


def parse_clk_sec(comment: str) -> float | None:
    m = CLK_COMMENT_RE.search(comment or "")
    if not m:
        return None
    hh, mm, ss = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return hh * 3600.0 + mm * 60.0 + ss


def score_to_carlsen_cp(score: chess.engine.PovScore, carlsen_color: chess.Color) -> int:
    pov = score.pov(carlsen_color)
    val = pov.score(mate_score=10000)
    if val is None:
        return 0
    return int(val)


def evaluate_game_positions(
    record: dict[str, Any],
    engine: chess.engine.SimpleEngine | None,
    nodes: int,
    multipv: int,
) -> dict[str, Any]:
    carlsen_color = chess.WHITE if record["carlsen_color"] == "white" else chess.BLACK
    game = chess.pgn.read_game(io.StringIO(record["pgn"]))
    if game is None:
        return {"game_id": record["game_id"], "error": "pgn_parse_failed"}

    moves: list[chess.Move] = []
    comments: list[str] = []
    node = game
    while node.variations:
        nxt = node.variation(0)
        moves.append(nxt.move)
        comments.append(nxt.comment or "")
        node = nxt

    total_plies = len(moves)
    if total_plies < 4:
        return {"game_id": record["game_id"], "error": "too_short"}

    # Check if embedded Lichess evals cover the game
    embedded_evals: list[int | None] = [20 if carlsen_color == chess.WHITE else -20]
    for c in comments:
        embedded_evals.append(parse_eval_cp(c, carlsen_color))
    valid_embedded = sum(1 for v in embedded_evals[1:] if v is not None)
    use_embedded = record.get("has_evals") and valid_embedded >= max(4, int(0.70 * total_plies))

    board = game.board()
    boards: list[chess.Board] = [board.copy(stack=False)]
    san_list: list[str] = []
    is_capture_list: list[bool] = []
    is_check_list: list[bool] = []
    is_pawn_break_list: list[bool] = []

    for mv in moves:
        san_list.append(board.san(mv))
        is_cap = board.is_capture(mv)
        pt = board.piece_type_at(mv.from_square)
        is_capture_list.append(is_cap)
        board.push(mv)
        is_chk = board.is_check()
        is_check_list.append(is_chk)
        is_pawn_break_list.append(pt == chess.PAWN and is_cap)
        boards.append(board.copy(stack=False))

    evals: list[int] = [0] * (total_plies + 1)
    multipv_by_ply: dict[int, list[tuple[str, int]]] = {}
    eval_source = "embedded" if use_embedded else "stockfish19"

    if use_embedded:
        last_cp = embedded_evals[0] or 0
        evals[0] = last_cp
        for idx in range(1, total_plies + 1):
            val = embedded_evals[idx]
            if val is not None:
                last_cp = val
            evals[idx] = last_cp
    else:
        if engine is None:
            return {"game_id": record["game_id"], "error": "no_engine_for_unevaluated_game"}
        limit = chess.engine.Limit(nodes=nodes)
        for idx, b in enumerate(boards):
            if b.is_game_over(claim_draw=False):
                outcome = b.outcome(claim_draw=False)
                if outcome is None or outcome.winner is None:
                    evals[idx] = 0
                elif outcome.winner == carlsen_color:
                    evals[idx] = 10000
                else:
                    evals[idx] = -10000
                continue
            need_multi = (idx < total_plies) and (b.turn == carlsen_color) and (multipv > 1)
            mpv = min(multipv, b.legal_moves.count()) if need_multi else 1
            infos = engine.analyse(b, limit, multipv=max(1, mpv))
            if not isinstance(infos, list):
                infos = [infos]
            best_cp = score_to_carlsen_cp(infos[0]["score"], carlsen_color)
            evals[idx] = best_cp
            if need_multi:
                cands: list[tuple[str, int]] = []
                for inf in infos:
                    pv = inf.get("pv")
                    if pv:
                        cands.append((pv[0].uci(), score_to_carlsen_cp(inf["score"], carlsen_color)))
                if cands:
                    multipv_by_ply[idx] = cands

    # Clocks per side indexed at ply (after move idx)
    opp_clocks: list[float | None] = [None] * total_plies
    carlsen_clocks: list[float | None] = [None] * total_plies
    last_carlsen_clk: float | None = None
    last_opp_clk: float | None = None
    for idx in range(total_plies):
        clk = parse_clk_sec(comments[idx])
        mover_is_carlsen = boards[idx].turn == carlsen_color
        if clk is not None:
            if mover_is_carlsen:
                last_carlsen_clk = clk
            else:
                last_opp_clk = clk
        carlsen_clocks[idx] = last_carlsen_clk
        opp_clocks[idx] = last_opp_clk

    # Determine sustained winning cutoff ply (first ply >= +200 cp that never drops below +100 cp afterward)
    cutoff_ply = total_plies
    for idx in range(1, total_plies + 1):
        if evals[idx] >= 200:
            min_future = min(evals[idx:])
            if min_future >= 100:
                cutoff_ply = idx
                break

    # Scan for opponent >= 150 cp blunder from playable position before/at reaching winning advantage
    blunder_ply: int | None = None
    blunder_drop_cp: int = 0
    for idx in range(min(cutoff_ply, total_plies)):
        if boards[idx].turn != carlsen_color:
            e_before = evals[idx]
            e_after = evals[idx + 1]
            drop = e_after - e_before
            playable = (e_before < 200) and (e_before >= -350 or e_after >= 0)
            if playable and drop >= 150:
                blunder_ply = idx
                blunder_drop_cp = drop
                break

    carlsen_res = record["carlsen_result"]
    if carlsen_res == "win":
        bracket = "B_blunder_induced" if blunder_ply is not None else "A_clean_heuristic"
    else:
        bracket = "non_win"

    # Build ply state series for Bracket B context & non-win baseline windows
    state_series: list[dict[str, Any]] = []
    consec_eq_eg = 0
    for idx in range(total_plies):
        b = boards[idx]
        eg = is_endgame(b)
        if eg and abs(evals[idx]) <= 80:
            consec_eq_eg += 1
        else:
            consec_eq_eg = 0
        state_series.append(
            {
                "board": b,
                "eval_cp": evals[idx],
                "capture_tension": count_capture_tension(b),
                "opp_mobility": legal_mobility_for_side(b, not carlsen_color),
                "consec_equal_endgame_plies": consec_eq_eg,
                "mover_is_carlsen": b.turn == carlsen_color,
                "is_capture": is_capture_list[idx],
                "is_check": is_check_list[idx],
                "is_pawn_break": is_pawn_break_list[idx],
            }
        )

    # Bracket A extraction
    # For clean wins: scan Carlsen moves up to cutoff_ply; for non-wins: scan Carlsen moves in playable phase (up to cutoff_ply or ply 80)
    a_events: list[dict[str, Any]] = []
    a_game_features: set[str] = set()
    scan_limit = cutoff_ply if carlsen_res == "win" else min(total_plies, 80)
    for idx in range(scan_limit):
        if boards[idx].turn == carlsen_color:
            feats = detect_bracket_a_heuristics(
                boards[idx],
                moves[idx],
                boards[idx + 1],
                carlsen_color,
                evals[idx],
                evals[idx + 1],
                idx,
            )
            for f in feats:
                a_game_features.add(f)
                a_events.append(
                    {
                        "feature": f,
                        "move_num": (idx // 2) + 1,
                        "san": san_list[idx],
                    }
                )

    # Bracket B extraction
    b_causes: list[str] = []
    b_sample: dict[str, Any] | None = None
    if carlsen_res == "win" and blunder_ply is not None:
        win_start = max(0, blunder_ply - 9)
        window = state_series[win_start : blunder_ply + 1]
        opp_clk = opp_clocks[blunder_ply]
        if opp_clk is None and blunder_ply > 0:
            opp_clk = opp_clocks[blunder_ply - 1]
        car_clk = carlsen_clocks[blunder_ply - 1] if blunder_ply > 0 else carlsen_clocks[0]
        b_causes = detect_bracket_b_causes(window, carlsen_color, opp_clk, car_clk, record.get("time_class", "unknown"))
        b_sample = {
            "date": record["date"],
            "opponent": record["opponent"],
            "move_num": (blunder_ply // 2) + 1,
            "san": san_list[blunder_ply],
            "drop_cp": blunder_drop_cp,
            "eval_before": evals[blunder_ply],
            "eval_after": evals[blunder_ply + 1],
        }
    # Non-win Bracket B baseline check: sample playable late-middlegame/endgame opponent response windows
    non_win_b_features: set[str] = set()
    if carlsen_res != "win" and total_plies >= 20:
        # Probe up to 3 representative opponent turns (e.g., 40%, 65%, 85% of game) in playable positions
        probe_indices = sorted(
            {
                min(total_plies - 1, max(8, int(total_plies * frac)))
                for frac in (0.4, 0.65, 0.85)
            }
        )
        for pidx in probe_indices:
            if boards[pidx].turn == carlsen_color and pidx + 1 < total_plies:
                pidx += 1
            if boards[pidx].turn != carlsen_color and abs(evals[pidx]) <= 200:
                wstart = max(0, pidx - 9)
                opp_clk = opp_clocks[pidx]
                if opp_clk is None and pidx > 0:
                    opp_clk = opp_clocks[pidx - 1]
                car_clk = carlsen_clocks[pidx - 1] if pidx > 0 else None
                for c in detect_bracket_b_causes(
                    state_series[wstart : pidx + 1],
                    carlsen_color,
                    opp_clk,
                    car_clk,
                    record.get("time_class", "unknown"),
                ):
                    non_win_b_features.add(c)

    # Bracket C extraction (MultiPV=3 positions where |eval(A) - eval(B)| <= 30 cp)
    c_named_events: list[dict[str, Any]] = []
    c_open_events: list[dict[str, Any]] = []
    for idx, cands in multipv_by_ply.items():
        chosen_uci = moves[idx].uci()
        chosen_cp = None
        for uci_s, cp_v in cands:
            if uci_s == chosen_uci:
                chosen_cp = cp_v
                break
        if chosen_cp is None or chosen_cp < -150:
            continue
        tags_chosen = describe_candidate_move(boards[idx], moves[idx], carlsen_color, idx)
        for other_uci, other_cp in cands:
            if other_uci == chosen_uci:
                continue
            if abs(chosen_cp - other_cp) <= 30:
                other_move = chess.Move.from_uci(other_uci)
                tags_other = describe_candidate_move(boards[idx], other_move, carlsen_color, idx)
                named_ev, open_ev = extract_tiebreakers(tags_chosen, tags_other)
                other_san = boards[idx].san(other_move)
                mv_num = (idx // 2) + 1
                for key, direction in named_ev:
                    c_named_events.append(
                        {
                            "key": key,
                            "dir": direction,
                            "move_num": mv_num,
                            "san": san_list[idx],
                            "other_san": other_san,
                        }
                    )
                for key, direction in open_ev:
                    c_open_events.append(
                        {
                            "key": key,
                            "dir": direction,
                            "move_num": mv_num,
                            "san": san_list[idx],
                            "other_san": other_san,
                        }
                    )

    return {
        "game_id": record["game_id"],
        "date": record["date"],
        "year": record.get("year"),
        "era": record["era"],
        "source": record["source"],
        "time_class": record["time_class"],
        "opponent": record["opponent"],
        "carlsen_color": record["carlsen_color"],
        "carlsen_result": carlsen_res,
        "plies": total_plies,
        "eval_source": eval_source,
        "bracket": bracket,
        "cutoff_ply": cutoff_ply,
        "blunder_ply": blunder_ply,
        "blunder_drop_cp": blunder_drop_cp,
        "bracket_a_features": sorted(a_game_features),
        "bracket_a_events": a_events,
        "bracket_b_causes": b_causes,
        "bracket_b_sample": b_sample,
        "non_win_b_features": sorted(non_win_b_features),
        "bracket_c_named": c_named_events,
        "bracket_c_open": c_open_events,
        "multipv_positions": len(multipv_by_ply),
    }


def _worker_loop(
    task_queue: mp.Queue,
    result_queue: mp.Queue,
    sf_path: str,
    nodes: int,
    multipv: int,
) -> None:
    engine: chess.engine.SimpleEngine | None = None
    try:
        if sf_path and Path(sf_path).exists():
            engine = chess.engine.SimpleEngine.popen_uci(sf_path)
            engine.configure({"Threads": 1, "Hash": 64})
        while True:
            item = task_queue.get()
            if item is None:
                break
            try:
                res = evaluate_game_positions(item, engine, nodes, multipv)
            except Exception as exc:
                res = {"game_id": item.get("game_id", "?"), "error": str(exc)}
            result_queue.put(res)
    finally:
        if engine is not None:
            try:
                engine.quit()
            except Exception:
                pass


def format_sample_cite(s: dict[str, Any]) -> str:
    extra = f" (vs {s['other_san']})" if "other_san" in s else ""
    drop = f" [-{s['drop_cp']}cp]" if "drop_cp" in s else ""
    return f"{s['date']} vs {s['opponent']} #{s['move_num']} {s['san']}{extra}{drop}"


def aggregate_batch(
    results: list[dict[str, Any]],
    batch_name: str,
    meta: dict[str, Any],
) -> dict[str, Any]:
    valid = [r for r in results if "error" not in r]
    wins = [r for r in valid if r["carlsen_result"] == "win"]
    draws = [r for r in valid if r["carlsen_result"] == "draw"]
    losses = [r for r in valid if r["carlsen_result"] == "loss"]
    non_wins = draws + losses

    bracket_a_wins = [r for r in wins if r["bracket"] == "A_clean_heuristic"]
    bracket_b_wins = [r for r in wins if r["bracket"] == "B_blunder_induced"]

    n_valid = len(valid)
    n_wins = len(wins)
    n_non_wins = len(non_wins)
    baseline_win_rate = (n_wins / n_valid) if n_valid else 0.0

    # --- Bracket A ranking ---
    a_all_win_counts: Counter[str] = Counter()
    a_clean_win_counts: Counter[str] = Counter()
    a_non_win_counts: Counter[str] = Counter()
    a_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in wins:
        seen = set(r.get("bracket_a_features", []))
        is_clean = r["bracket"] == "A_clean_heuristic"
        ev_by_feat: dict[str, dict[str, Any]] = {}
        for ev in r.get("bracket_a_events", []):
            ev_by_feat.setdefault(ev["feature"], ev)
        for f in seen:
            a_all_win_counts[f] += 1
            if is_clean:
                a_clean_win_counts[f] += 1
                if len(a_samples[f]) < 3 and f in ev_by_feat:
                    a_samples[f].append(
                        {
                            "date": r["date"],
                            "opponent": r["opponent"],
                            "move_num": ev_by_feat[f]["move_num"],
                            "san": ev_by_feat[f]["san"],
                        }
                    )
            elif len(a_samples[f]) < 3 and f in ev_by_feat:
                a_samples[f].append(
                    {
                        "date": r["date"],
                        "opponent": r["opponent"],
                        "move_num": ev_by_feat[f]["move_num"],
                        "san": ev_by_feat[f]["san"],
                    }
                )

    for r in non_wins:
        for f in set(r.get("bracket_a_features", [])):
            a_non_win_counts[f] += 1

    bracket_a_table: list[dict[str, Any]] = []
    all_a_keys = set(a_all_win_counts) | set(BRACKET_A_DESCRIPTIONS)
    for feat in all_a_keys:
        wc = a_all_win_counts[feat]
        cwc = a_clean_win_counts[feat]
        nwc = a_non_win_counts[feat]
        win_pct = round(100.0 * wc / max(1, n_wins), 1)
        clean_pct = round(100.0 * cwc / max(1, len(bracket_a_wins)), 1) if bracket_a_wins else 0.0
        non_win_pct = round(100.0 * nwc / max(1, n_non_wins), 1) if n_non_wins else 0.0
        lift_ratio = round(((wc + 0.5) / max(1, n_wins + 1)) / ((nwc + 0.5) / max(1, n_non_wins + 1)), 2)
        total_with_feat = wc + nwc
        feat_win_rate = (wc / total_with_feat) if total_with_feat else baseline_win_rate
        win_rate_pp_lift = round(100.0 * (feat_win_rate - baseline_win_rate), 1)
        bracket_a_table.append(
            {
                "heuristic": feat,
                "description": BRACKET_A_DESCRIPTIONS.get(feat, feat),
                "clean_win_count": cwc,
                "clean_win_pct": clean_pct,
                "win_count": wc,
                "win_pct": win_pct,
                "non_win_count": nwc,
                "non_win_pct": non_win_pct,
                "lift_vs_non_wins": lift_ratio,
                "win_rate_pp_lift": win_rate_pp_lift,
                "samples": a_samples.get(feat, []),
            }
        )
    bracket_a_table.sort(key=lambda x: (x["clean_win_count"], x["lift_vs_non_wins"], x["win_count"]), reverse=True)

    # --- Bracket B ranking ---
    b_win_counts: Counter[str] = Counter()
    b_non_win_counts: Counter[str] = Counter()
    b_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in bracket_b_wins:
        samp = r.get("bracket_b_sample")
        for c in set(r.get("bracket_b_causes", [])):
            b_win_counts[c] += 1
            if samp and len(b_samples[c]) < 3:
                b_samples[c].append(samp)

    for r in non_wins:
        for c in set(r.get("non_win_b_features", [])):
            b_non_win_counts[c] += 1

    bracket_b_table: list[dict[str, Any]] = []
    all_b_keys = set(b_win_counts) | set(BRACKET_B_DESCRIPTIONS)
    for cause in all_b_keys:
        wc = b_win_counts[cause]
        nwc = b_non_win_counts[cause]
        b_pct = round(100.0 * wc / max(1, len(bracket_b_wins)), 1) if bracket_b_wins else 0.0
        win_pct = round(100.0 * wc / max(1, n_wins), 1)
        non_win_pct = round(100.0 * nwc / max(1, n_non_wins), 1) if n_non_wins else 0.0
        lift_ratio = round(((wc + 0.5) / max(1, len(bracket_b_wins) + 1)) / ((nwc + 0.5) / max(1, n_non_wins + 1)), 2)
        bracket_b_table.append(
            {
                "cause": cause,
                "description": BRACKET_B_DESCRIPTIONS.get(cause, cause),
                "count": wc,
                "pct_of_blunder_wins": b_pct,
                "pct_of_all_wins": win_pct,
                "non_win_count": nwc,
                "non_win_pct": non_win_pct,
                "lift_vs_non_wins": lift_ratio,
                "samples": b_samples.get(cause, []),
            }
        )
    bracket_b_table.sort(key=lambda x: (x["count"], x["lift_vs_non_wins"]), reverse=True)

    # --- Bracket C ranking (named + open-ended) ---
    named_desc_map = {k: desc for k, _a, _b, desc in NAMED_TIEBREAKERS}
    c_stats: dict[str, dict[str, Any]] = {}

    def ensure_c(key: str, kind: str) -> dict[str, Any]:
        if key not in c_stats:
            c_stats[key] = {
                "key": key,
                "kind": kind,
                "pos": 0,
                "neg": 0,
                "pos_wins": 0,
                "neg_wins": 0,
                "samples_pos": [],
                "samples_neg": [],
            }
        return c_stats[key]

    for r in valid:
        is_win = r["carlsen_result"] == "win"
        for kind, field_name in (("named", "bracket_c_named"), ("open", "bracket_c_open")):
            for ev in r.get(field_name, []):
                entry = ensure_c(ev["key"], kind)
                samp = {
                    "date": r["date"],
                    "opponent": r["opponent"],
                    "move_num": ev["move_num"],
                    "san": ev["san"],
                    "other_san": ev["other_san"],
                }
                if ev["dir"] > 0:
                    entry["pos"] += 1
                    if is_win:
                        entry["pos_wins"] += 1
                    if len(entry["samples_pos"]) < 3:
                        entry["samples_pos"].append(samp)
                else:
                    entry["neg"] += 1
                    if is_win:
                        entry["neg_wins"] += 1
                    if len(entry["samples_neg"]) < 3:
                        entry["samples_neg"].append(samp)

    bracket_c_named_table: list[dict[str, Any]] = []
    bracket_c_open_table: list[dict[str, Any]] = []

    for key, st in c_stats.items():
        pos, neg = st["pos"], st["neg"]
        total = pos + neg
        if total == 0:
            continue
        if st["kind"] == "named":
            # Keep the canonical A-vs-B orientation for named rules
            pref_count = pos
            opp_count = neg
            pref_rate = pref_count / total
            z = binomial_z_score(pref_count, total)
            wr_chosen = (st["pos_wins"] / pref_count) if pref_count else baseline_win_rate
            wr_other = (st["neg_wins"] / opp_count) if opp_count else baseline_win_rate
            wr_lift = round(100.0 * (wr_chosen - baseline_win_rate), 1)
            row = {
                "tiebreaker": key,
                "description": named_desc_map.get(key, key),
                "count": pref_count,
                "against_count": opp_count,
                "total_opportunities": total,
                "preference_rate": round(100.0 * pref_rate, 1),
                "z_score": round(z, 2),
                "win_rate_lift_pp": wr_lift,
                "win_rate_when_chosen_pct": round(100.0 * wr_chosen, 1),
                "samples": st["samples_pos"],
            }
            bracket_c_named_table.append(row)
        else:
            # For open discovery, orient toward the majority choice so preference_rate >= 50%
            if pos >= neg:
                oriented_key = key
                pref_count, opp_count = pos, neg
                pref_wins = st["pos_wins"]
                samples = st["samples_pos"]
            else:
                parts = key.split("_vs_", 1)
                oriented_key = f"{parts[1]}_vs_{parts[0]}" if len(parts) == 2 else key
                pref_count, opp_count = neg, pos
                pref_wins = st["neg_wins"]
                samples = st["samples_neg"]
            if total < 5:
                continue
            pref_rate = pref_count / total
            z = binomial_z_score(pref_count, total)
            wr_chosen = (pref_wins / pref_count) if pref_count else baseline_win_rate
            wr_lift = round(100.0 * (wr_chosen - baseline_win_rate), 1)
            row = {
                "tiebreaker": oriented_key,
                "description": f"Open-discovered: {oriented_key.replace('_', ' ')}",
                "count": pref_count,
                "against_count": opp_count,
                "total_opportunities": total,
                "preference_rate": round(100.0 * pref_rate, 1),
                "z_score": round(z, 2),
                "win_rate_lift_pp": wr_lift,
                "win_rate_when_chosen_pct": round(100.0 * wr_chosen, 1),
                "samples": samples,
            }
            bracket_c_open_table.append(row)

    bracket_c_named_table.sort(key=lambda x: (x["z_score"], x["count"], x["preference_rate"]), reverse=True)
    bracket_c_open_table.sort(key=lambda x: (x["z_score"], x["count"], x["preference_rate"]), reverse=True)

    dated_valid = sorted((r for r in valid if r.get("date")), key=lambda r: r["date"])
    earliest = dated_valid[0] if dated_valid else None
    latest = dated_valid[-1] if dated_valid else None
    multipv_pos_total = sum(r.get("multipv_positions", 0) for r in valid)

    return {
        "batch_name": batch_name,
        "meta": meta,
        "summary": {
            "total_games_analyzed": n_valid,
            "errors": len(results) - n_valid,
            "wins": n_wins,
            "draws": len(draws),
            "losses": len(losses),
            "win_rate_pct": round(100.0 * baseline_win_rate, 1),
            "bracket_a_clean_wins": len(bracket_a_wins),
            "bracket_a_pct_of_wins": round(100.0 * len(bracket_a_wins) / max(1, n_wins), 1),
            "bracket_b_blunder_wins": len(bracket_b_wins),
            "bracket_b_pct_of_wins": round(100.0 * len(bracket_b_wins) / max(1, n_wins), 1),
            "multipv_positions_analyzed": multipv_pos_total,
            "date_range": {
                "earliest": earliest["date"] if earliest else None,
                "latest": latest["date"] if latest else None,
            },
            "earliest_game": (
                {
                    "date": earliest["date"],
                    "opponent": earliest["opponent"],
                    "carlsen_color": earliest["carlsen_color"],
                    "carlsen_result": earliest["carlsen_result"],
                    "plies": earliest["plies"],
                    "bracket": earliest["bracket"],
                }
                if earliest
                else None
            ),
        },
        "bracket_a_heuristics": bracket_a_table,
        "bracket_b_blunder_causes": bracket_b_table,
        "bracket_c_named_tiebreakers": bracket_c_named_table,
        "bracket_c_open_tiebreakers": bracket_c_open_table[:20],
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines: list[str] = []
    lines.append(f"# Carlsen Mind Batch Report: {report['batch_name']}")
    lines.append("")
    lines.append("## Summary")
    lines.append(f"- Games analyzed: {s['total_games_analyzed']} (Wins: {s['wins']}, Draws: {s['draws']}, Losses: {s['losses']}, Win rate: {s['win_rate_pct']}%)")
    lines.append(f"- Date range: {s['date_range']['earliest']} to {s['date_range']['latest']}")
    if s.get("earliest_game"):
        eg = s["earliest_game"]
        lines.append(f"- Earliest game: {eg['date']} vs {eg['opponent']} ({eg['carlsen_color']}, {eg['carlsen_result']}, {eg['plies']} plies)")
    lines.append(f"- Bracket A (Clean Heuristic Wins, no opponent >= 150 cp cliff before >= +200 cp): {s['bracket_a_clean_wins']} ({s['bracket_a_pct_of_wins']}% of wins)")
    lines.append(f"- Bracket B (Blunder-Induced Wins, opponent dropped >= 150 cp): {s['bracket_b_blunder_wins']} ({s['bracket_b_pct_of_wins']}% of wins)")
    lines.append(f"- MultiPV=3 positions scanned: {s['multipv_positions_analyzed']}")
    lines.append("")

    lines.append("## Bracket A - Clean Heuristic Wins (No Opponent Blunder >= 150 cp)")
    lines.append("| Heuristic | Clean Wins | % Clean Wins | All Wins | % All Wins | Lift vs Non-Wins | Win-Rate Lift (pp) | Sample Game |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for row in report["bracket_a_heuristics"]:
        sample = format_sample_cite(row["samples"][0]) if row["samples"] else "-"
        lines.append(
            f"| {row['heuristic']} | {row['clean_win_count']} | {row['clean_win_pct']}% | "
            f"{row['win_count']} | {row['win_pct']}% | {row['lift_vs_non_wins']}x | {row['win_rate_pp_lift']:+.1f} | {sample} |"
        )
    lines.append("")

    lines.append("## Bracket B - Blunder-Induction Wins (Why Opponent Cracked)")
    lines.append("| Cause | Blunder Wins | % Blunder Wins | % All Wins | Lift vs Non-Wins | Sample Blunder |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for row in report["bracket_b_blunder_causes"]:
        sample = format_sample_cite(row["samples"][0]) if row["samples"] else "-"
        lines.append(
            f"| {row['cause']} | {row['count']} | {row['pct_of_blunder_wins']}% | "
            f"{row['pct_of_all_wins']}% | {row['lift_vs_non_wins']}x | {sample} |"
        )
    lines.append("")

    lines.append("## Bracket C - Unexpected Carlsen Tie-Breakers (|eval(A) - eval(B)| <= 30 cp)")
    lines.append("### Named Tie-Breakers")
    lines.append("| Tie-Breaker | Chosen | Against | Pref Rate | Z-Score | Win-Rate Lift (pp) | Sample |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for row in report["bracket_c_named_tiebreakers"]:
        sample = format_sample_cite(row["samples"][0]) if row["samples"] else "-"
        lines.append(
            f"| {row['tiebreaker']} | {row['count']} | {row['against_count']} | "
            f"{row['preference_rate']}% | {row['z_score']:+.2f} | {row['win_rate_lift_pp']:+.1f} | {sample} |"
        )
    lines.append("")

    if report.get("bracket_c_open_tiebreakers"):
        lines.append("### Open-Ended Discovered Tie-Breakers (Top 15 by Z-Score)")
        lines.append("| Tie-Breaker | Chosen | Against | Pref Rate | Z-Score | Win-Rate Lift (pp) | Sample |")
        lines.append("|---|---:|---:|---:|---:|---:|---|")
        for row in report["bracket_c_open_tiebreakers"][:15]:
            sample = format_sample_cite(row["samples"][0]) if row["samples"] else "-"
            lines.append(
                f"| {row['tiebreaker']} | {row['count']} | {row['against_count']} | "
                f"{row['preference_rate']}% | {row['z_score']:+.2f} | {row['win_rate_lift_pp']:+.1f} | {sample} |"
            )
        lines.append("")

    return "\n".join(lines)


def merge_batch_caches(out_dir: Path, merge_out_dir: Path) -> int:
    cache_dir = out_dir / "cache"
    game_records: dict[str, dict[str, Any]] = {}
    if cache_dir.exists():
        for path in sorted(cache_dir.glob("*.games.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                gid = rec.get("game_id")
                if gid:
                    game_records[gid] = rec

    if not game_records:
        # Fallback: inspect batch_*.json metadata if no cache files
        batch_files = sorted(out_dir.glob("batch_*.json"))
        print(f"[merge] Found {len(batch_files)} batch JSONs but 0 cached per-game JSONLs in {cache_dir}")
        return 1

    all_results = list(game_records.values())
    merged = aggregate_batch(
        all_results,
        batch_name="merged_all_batches",
        meta={"source_cache_files": [p.name for p in sorted(cache_dir.glob("*.games.jsonl"))]},
    )
    merge_out_dir.mkdir(parents=True, exist_ok=True)
    stats_path = merge_out_dir / "principles_stats.json"
    md_path = merge_out_dir / "CARLSEN_PRINCIPLES.md"
    atomic_write_json(stats_path, merged)
    atomic_write_text(md_path, render_markdown_report(merged))
    print(f"[merge] Merged {len(all_results)} unique games -> {stats_path} and {md_path}")
    return 0


def load_corpus_filtered(
    corpus_path: Path,
    era: str | None,
    source: str | None,
    max_games: int | None,
    min_games_chronological: int = 0,
) -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    with corpus_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            all_rows.append(json.loads(line))

    era_set = {e.strip() for e in era.split(",") if e.strip()} if era and era != "all" else None
    source_set = {s.strip() for s in source.split(",") if s.strip()} if source and source != "all" else None

    filtered: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for r in all_rows:
        if era_set and r.get("era") not in era_set:
            continue
        if source_set and r.get("source") not in source_set:
            continue
        filtered.append(r)
        seen_ids.add(r["game_id"])

    if min_games_chronological > 0 and len(filtered) < min_games_chronological:
        target = max_games if max_games else min_games_chronological
        for r in all_rows:
            if len(filtered) >= target:
                break
            if r["game_id"] in seen_ids:
                continue
            if source_set and r.get("source") not in source_set:
                continue
            filtered.append(r)
            seen_ids.add(r["game_id"])

    if max_games is not None and max_games > 0:
        filtered = filtered[:max_games]
    return filtered


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Carlsen corpus into Brackets A, B, and C.")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--era", type=str, default=None, help="Comma-separated eras or 'all'")
    parser.add_argument("--source", type=str, default=None, help="Comma-separated sources or 'all'")
    parser.add_argument("--max-games", type=int, default=None)
    parser.add_argument(
        "--min-games-chronological",
        type=int,
        default=0,
        help="If filtered set has fewer than N games, fill chronologically up to --max-games",
    )
    parser.add_argument("--batch-name", type=str, default="batch_01_childhood")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--sf-path", type=Path, default=DEFAULT_SF_PATH)
    parser.add_argument("--nodes", type=int, default=12000)
    parser.add_argument("--multipv", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--merge-batches", action="store_true")
    parser.add_argument("--merge-out-dir", type=Path, default=DEFAULT_MERGE_DIR)
    args = parser.parse_args()

    if args.merge_batches:
        return merge_batch_caches(args.out_dir, args.merge_out_dir)

    games = load_corpus_filtered(
        args.corpus,
        args.era,
        args.source,
        args.max_games,
        min_games_chronological=args.min_games_chronological,
    )
    print(f"[analyze] Loaded {len(games)} games for {args.batch_name} (era={args.era}, source={args.source})", flush=True)

    cache_path = args.out_dir / "cache" / f"{args.batch_name}.games.jsonl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached_by_id: dict[str, dict[str, Any]] = {}
    if args.resume and cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if "error" not in rec and rec.get("game_id"):
                cached_by_id[rec["game_id"]] = rec
        print(f"[analyze] Resuming with {len(cached_by_id)} cached games from {cache_path}", flush=True)

    todo = [g for g in games if g["game_id"] not in cached_by_id]
    results_by_id: dict[str, dict[str, Any]] = dict(cached_by_id)

    t0 = time.monotonic()
    if todo:
        n_workers = max(1, min(args.workers, len(todo)))
        ctx = mp.get_context("spawn")
        task_q: mp.Queue = ctx.Queue()
        res_q: mp.Queue = ctx.Queue()
        for g in todo:
            task_q.put(g)
        for _ in range(n_workers):
            task_q.put(None)

        procs = [
            ctx.Process(
                target=_worker_loop,
                args=(task_q, res_q, str(args.sf_path), args.nodes, args.multipv),
            )
            for _ in range(n_workers)
        ]
        for p in procs:
            p.start()

        cache_mode = "a" if args.resume and cache_path.exists() else "w"
        completed = 0
        with cache_path.open(cache_mode, encoding="utf-8") as cfh:
            while completed < len(todo):
                res = res_q.get()
                completed += 1
                gid = res.get("game_id", f"unknown_{completed}")
                results_by_id[gid] = res
                cfh.write(json.dumps(res, ensure_ascii=True) + "\n")
                if completed % 15 == 0 or completed == len(todo):
                    cfh.flush()
                    elapsed = time.monotonic() - t0
                    rate = completed / max(0.1, elapsed)
                    print(
                        f"[analyze]   {completed}/{len(todo)} analyzed in {elapsed:.1f}s ({rate:.2f} games/s)",
                        flush=True,
                    )

        for p in procs:
            p.join(timeout=15)
            if p.is_alive():
                p.terminate()

    ordered_results = [results_by_id[g["game_id"]] for g in games if g["game_id"] in results_by_id]
    report = aggregate_batch(
        ordered_results,
        batch_name=args.batch_name,
        meta={
            "corpus": str(args.corpus),
            "era": args.era,
            "source": args.source,
            "max_games": args.max_games,
            "nodes": args.nodes,
            "multipv": args.multipv,
            "workers": args.workers,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        },
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_out = args.out_dir / f"{args.batch_name}.json"
    md_out = args.out_dir / f"{args.batch_name}.md"
    atomic_write_json(json_out, report)
    atomic_write_text(md_out, render_markdown_report(report))

    s = report["summary"]
    print(
        f"[analyze] Done -> {json_out} and {md_out}\n"
        f"[analyze] Analyzed={s['total_games_analyzed']} Wins={s['wins']} Draws={s['draws']} Losses={s['losses']} "
        f"| Bracket A={s['bracket_a_clean_wins']} ({s['bracket_a_pct_of_wins']}%) "
        f"| Bracket B={s['bracket_b_blunder_wins']} ({s['bracket_b_pct_of_wins']}%)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
