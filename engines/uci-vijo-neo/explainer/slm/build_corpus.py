#!/usr/bin/env python3
"""Grounded corpus generator for Wave 4b uci-vijo-neo tiny Chess Explainer SLM.

Takes EXPLAIN_FACTS schema v1 JSON records (from JSONL, from PGN/FEN via the C++
extract_facts_cli linked against src/explain_facts.cpp, or balanced motif-rich
generation) and produces diverse, crisp 1-2 sentence natural English explanations
(<= 45 words) strictly grounded in EXPLAIN_FACTS.

Every example is checked by validate_fidelity.validate_explanation() before emission.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

from validate_fidelity import (
    CANONICAL_POSITIONAL_TAGS,
    CANONICAL_TACTICAL_TAGS,
    format_facts_prompt,
    validate_explanation,
)

SLM_DIR = Path(__file__).resolve().parent
DEFAULT_EXTRACT_CLI = SLM_DIR / "cpp" / "bin" / "extract_facts_cli"


# Curated motif-rich FEN + move seeds covering all 11 tactical tags, all 9 positional
# tags, openings, endgames, runner-up comparisons, and mate threats. All are real legal
# positions that extract_facts_cli can also verify directly against src/explain_facts.cpp.
MOTIF_SEED_FENS: list[tuple[str, str, int, list[str], str | None, int]] = [
    # Openings & central control
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "e2e4", 32, ["e2e4", "e7e5", "g1f3"], "d2d4", 8),
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "d2d4", 30, ["d2d4", "d7d5", "c2c4"], "e2e4", 4),
    ("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", "c7c5", -18, ["c7c5", "g1f3", "d7d6"], "e7e5", 10),
    ("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2", "g1f3", 28, ["g1f3", "b8c6", "f1b5"], "b1c3", 14),
    # Castling & king safety
    ("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", "e1g1", 44, ["e1g1", "e8g8", "c2c3"], "d2d3", 24),
    ("r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 6 8", "e1c1", 52, ["e1c1", "e8g8", "h2h3"], "e1g1", 18),
    # Fork + check
    ("r1bqkb1r/pppp1ppp/2n2n2/2N1p3/4P3/8/PPPP1PPP/R1BQKBNR w KQkq - 2 5", "c5d7", 185, ["c5d7", "f6d7", "d2d4"], "d2d4", 120),
    ("r2qk2r/ppp2ppp/2n2n2/2N1p3/4P3/8/PPPP1PPP/R1BQK2R w KQkq - 0 8", "c5b7", 145, ["c5b7", "d8e7"], "d2d3", 85),
    ("r3k2r/ppp2ppp/8/2N5/8/8/PPP2PPP/R3K2R w KQkq - 0 1", "c5d7", 95, ["c5d7", "e8d7"], "e1g1", 40),
    ("r1b1k2r/ppp2ppp/8/2N5/8/8/PPP2PPP/4K2R w Kkq - 0 1", "c5a6", 120, ["c5a6", "b7a6"], "e1g1", 55),
    # Royal knight fork
    ("r3k3/ppp2ppp/8/2N5/8/8/PPP2PPP/4K3 w - - 0 1", "c5e6", 110, ["c5e6", "f7e6"], "c5b7", 45),
    ("r3k2r/pp3ppp/8/2N5/8/8/PPP2PPP/4K2R w Kkq - 0 1", "c5d7", 130, ["c5d7", "e8d7"], "e1g1", 65),
    ("r1bqk2r/ppp2ppp/2n5/2N5/8/8/PPP2PPP/4K2R w Kkq - 0 1", "c5b7", 160, ["c5b7", "c8b7"], "e1g1", 80),
    # Check and checkmate
    ("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1", "e1e8", 29999, ["e1e8"], "g1f1", 9900),
    ("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "h5f7", 29999, ["h5f7"], "h5e2", 9900),
    # Checkmate threat
    ("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "f3b3", 90, ["f3b3", "d8e7"], "d2d3", 45),
    ("6k1/5ppp/8/8/8/8/5PPP/3QR1K1 w - - 0 1", "d1d7", 420, ["d1d7", "g7g6", "e1e8"], "e1e8", 35),
    # Pin
    ("r1bqk1nr/pppp1ppp/2n5/4p3/1b2P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 4 4", "f1b5", 45, ["f1b5", "g8f6", "e1g1"], "d2d3", 22),
    ("4k3/4r3/8/8/8/8/4R3/4K3 w - - 0 1", "e2e7", 50, ["e2e7", "e8e7"], "e1f2", 20),
    ("4k3/3n4/8/8/8/8/8/2B1K3 w - - 0 1", "c1a3", 60, ["c1a3", "e8d8"], "e1d2", 25),
    # Skewer
    ("4k3/8/8/8/8/8/4q3/R3K3 w - - 0 1", "a1a8", 310, ["a1a8", "e8d7"], "e1e2", 40),
    ("6k1/8/6q1/8/8/8/8/R5K1 w - - 0 1", "a1a8", 480, ["a1a8", "g8h7"], "g1f2", 390),
    # Discovered attack
    ("4k3/8/8/8/4B3/8/4R3/4K3 w - - 0 1", "e4c6", 290, ["e4c6", "e8d8"], "e4f5", 80),
    ("r3k3/8/8/8/4N3/8/4R3/4K3 w - - 0 1", "e4d6", 340, ["e4d6", "e8d7"], "e4f6", 110),
    # Promotion
    ("8/4P1k1/8/8/8/8/8/4K3 w - - 0 1", "e7e8q", 890, ["e7e8q", "g7f6"], "e1f2", 420),
    ("7k/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q", 910, ["a7a8q", "h8g7"], "e1d2", 450),
    # Passed pawn push
    ("4k3/8/8/4P3/8/8/8/4K3 w - - 0 1", "e5e6", 260, ["e5e6", "e8e7"], "e1e2", 75),
    ("8/p5k1/8/1P6/8/8/6P1/6K1 w - - 0 1", "b5b6", 210, ["b5b6", "a7b6"], "g1f2", 60),
    # Rook open file and 7th rank
    ("3r2k1/pp3ppp/8/8/8/8/PP3PPP/R5K1 w - - 0 1", "a1e1", 55, ["a1e1", "g8f8"], "a1c1", 20),
    ("3r2k1/pp3ppp/8/8/8/8/PP3PPP/4R1K1 w - - 0 1", "e1e7", 145, ["e1e7", "d8b8"], "e1e2", 90),
    # Endgame king activity
    ("8/8/3k4/8/8/8/5P2/6K1 w - - 0 1", "g1f1", 40, ["g1f1", "d6e5", "f1e2"], "f2f3", 18),
    ("8/5pk1/8/4P3/8/8/8/5K2 w - - 0 1", "f1e2", 65, ["f1e2", "g7g6", "e2e3"], "f1g1", 35),
    # Simplification ahead
    ("4k3/pp3ppp/8/3q4/3Q4/8/PP3PPP/R3K3 w - - 0 1", "d4d5", 520, ["d4d5", "e8e7"], "d4e3", 120),
    # Defends threat
    ("4k3/8/8/8/8/2n5/8/R3K3 w - - 0 1", "a1c1", 30, ["a1c1", "c3d5"], "e1d2", 290),
    # Bishop pair
    ("r1bqk2r/pppp1ppp/2n2n2/4p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 4 4", "c1g5", 42, ["c1g5", "f8e7"], "d2d3", 16),
    # Sacrifice
    ("r1bq1rk1/ppp2ppp/2n2n2/3pp3/1bB1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7", "c4f7", 180, ["c4f7", "g8f7", "f3g5"], "c4b3", 95),
]


def _tag_phrases_single(tag: str, facts: dict[str, Any], rng: random.Random) -> str:
    ks = [str(s) for s in (facts.get("key_squares") or [])]
    if tag == "checkmate":
        return rng.choice(
            [
                "delivers checkmate",
                "finishes the game with immediate checkmate",
                "mates the king on the spot",
            ]
        )
    if tag == "checkmate_threat":
        return rng.choice(
            [
                "creates an immediate checkmate threat",
                "sets up a mating net",
                "threatens checkmate on the next move",
            ]
        )
    if tag == "check":
        if len(ks) >= 3:
            return rng.choice(
                [
                    f"gives check to the king on {ks[2]}",
                    "delivers check with tempo",
                    "forces a response with check",
                ]
            )
        return rng.choice(["gives check", "delivers check with tempo", "checks the opposing king"])
    if tag == "fork":
        if len(ks) >= 4:
            return rng.choice(
                [
                    f"forks targets on {ks[2]} and {ks[3]}",
                    f"hits both {ks[2]} and {ks[3]} with a fork",
                    "forks two valuable targets at once",
                ]
            )
        return rng.choice(["forks multiple targets", "creates a decisive fork"])
    if tag == "pin":
        if len(ks) >= 4:
            return rng.choice(
                [
                    f"pins the piece on {ks[2]} along the line to {ks[3]}",
                    f"creates a pin against {ks[2]}",
                    "creates a strong pin",
                ]
            )
        return rng.choice(["creates a pin", "pins an enemy piece along the line"])
    if tag == "skewer":
        if len(ks) >= 4:
            return rng.choice(
                [
                    f"skewers {ks[2]} to expose {ks[3]}",
                    f"creates a skewer through {ks[2]} onto {ks[3]}",
                    "creates a winning skewer",
                ]
            )
        return rng.choice(["creates a skewer", "skewers the opposing pieces"])
    if tag == "discovered_attack":
        if len(ks) >= 4:
            return rng.choice(
                [
                    f"uncovers a discovered attack from {ks[2]} toward {ks[3]}",
                    f"opens a discovered attack on {ks[3]}",
                    "uncovers a dangerous discovered attack",
                ]
            )
        return rng.choice(["uncovers a discovered attack", "triggers a discovered attack"])
    if tag == "sacrifice":
        return rng.choice(
            [
                "sacrifices material for a strong initiative",
                "offers a tactical sacrifice with clear compensation",
                "sacrifices material to keep the attack going",
            ]
        )
    if tag == "capture_win":
        return rng.choice(
            [
                "wins material cleanly",
                "makes a winning capture",
                "captures material profitably",
            ]
        )
    if tag == "promotion":
        to_sq = ks[1] if len(ks) >= 2 else ""
        if to_sq:
            return rng.choice(
                [
                    f"promotes the pawn on {to_sq}",
                    "completes a decisive pawn promotion",
                ]
            )
        return "promotes the pawn"
    if tag == "defends_threat":
        if len(ks) >= 3:
            return rng.choice(
                [
                    f"defends the threat against {ks[2]}",
                    f"neutralizes the opponent threat near {ks[2]}",
                    "parries the immediate threat",
                ]
            )
        return rng.choice(["defends an opponent threat", "parries the immediate threat", "stops the threat"])
    if tag == "castling":
        return rng.choice(
            [
                "castles for king safety",
                "castles to shelter the king",
                "gets the king safe by castling",
            ]
        )
    if tag == "king_safety_improve":
        return rng.choice(
            [
                "improves king safety",
                "shelters the king more securely",
                "reduces danger around the king",
            ]
        )
    if tag == "passed_pawn_push":
        to_sq = ks[1] if len(ks) >= 2 else ""
        if to_sq:
            return rng.choice(
                [
                    f"pushes the passed pawn to {to_sq}",
                    "advances a dangerous passed pawn",
                ]
            )
        return "advances a passed pawn"
    if tag == "rook_open_file":
        to_sq = ks[1] if len(ks) >= 2 else ""
        if to_sq:
            return rng.choice(
                [
                    f"claims the open file on {to_sq}",
                    "places the rook on an open file",
                ]
            )
        return "takes an open file"
    if tag == "rook_7th_rank":
        to_sq = ks[1] if len(ks) >= 2 else ""
        if to_sq:
            return rng.choice(
                [
                    f"invades the seventh rank on {to_sq}",
                    "lands on the 7th rank for active pressure",
                ]
            )
        return "invades the seventh rank"
    if tag == "bishop_pair":
        return rng.choice(
            [
                "uses the bishop pair effectively",
                "keeps the bishop pair advantage",
                "secures the bishop pair",
            ]
        )
    if tag == "central_control":
        to_sq = ks[1] if len(ks) >= 2 else ""
        if to_sq and to_sq in ("d4", "e4", "d5", "e5"):
            return rng.choice(
                [
                    f"claims the center on {to_sq}",
                    f"boosts central control from {to_sq}",
                    "fights for the center",
                ]
            )
        return rng.choice(["boosts central control", "controls the center", "fights for the center"])
    if tag == "endgame_king_activity":
        to_sq = ks[1] if len(ks) >= 2 else ""
        if to_sq:
            return rng.choice(
                [
                    f"activates the king toward {to_sq}",
                    "improves endgame king activity",
                ]
            )
        return "activates the king in the endgame"
    if tag == "simplification_ahead":
        return rng.choice(
            [
                "simplifies while ahead",
                "trades down cleanly with a winning edge",
                "liquidates to convert the advantage",
            ]
        )
    return "improves piece coordination"


def generate_grounded_explanation(facts: dict[str, Any], rng: random.Random) -> str:
    """Synthesize a crisp, natural 1-2 sentence explanation strictly grounded in EXPLAIN_FACTS."""
    mv = str(facts.get("move_san") or "0000")
    if mv == "0000":
        return str(facts.get("plain_template") or "No legal move available.")

    tac = [str(t) for t in (facts.get("tactical_tags") or [])]
    pos = [str(t) for t in (facts.get("positional_tags") or [])]
    pv = [str(x) for x in (facts.get("pv_san") or []) if str(x)]
    mate_in = facts.get("mate_in")
    score_cp = facts.get("score_cp")
    ru = facts.get("runner_up") if isinstance(facts.get("runner_up"), dict) else None
    ks = [str(s) for s in (facts.get("key_squares") or [])]

    if "checkmate" in tac:
        s1 = f"{mv} {_tag_phrases_single('checkmate', facts, rng)}."
        return s1

    # Select up to 2 distinct non-redundant motif tags (tactical first, then positional).
    chosen_tags: list[str] = []
    priority_tac = [
        "check",
        "checkmate_threat",
        "promotion",
        "sacrifice",
        "fork",
        "discovered_attack",
        "pin",
        "skewer",
        "defends_threat",
        "capture_win",
    ]
    for t in priority_tac:
        if t in tac and len(chosen_tags) < 2:
            chosen_tags.append(t)
    for p_tag in pos:
        if len(chosen_tags) >= 2:
            break
        if p_tag == "king_safety_improve" and "castling" in chosen_tags:
            continue
        chosen_tags.append(p_tag)

    # First sentence: primary move and main reason(s).
    if not chosen_tags:
        to_sq = ks[1] if len(ks) >= 2 else ""
        if to_sq:
            s1 = rng.choice(
                [
                    f"{mv} improves piece placement on {to_sq}.",
                    f"{mv} steps smoothly to {to_sq} to keep the position solid.",
                    f"{mv} is the cleanest choice, placing the piece on {to_sq}.",
                ]
            )
        else:
            s1 = rng.choice(
                [
                    f"{mv} is the strongest practical choice here.",
                    f"{mv} keeps the position well coordinated.",
                ]
            )
    elif len(chosen_tags) == 1:
        p1 = _tag_phrases_single(chosen_tags[0], facts, rng)
        s1 = rng.choice(
            [
                f"{mv} {p1}.",
                f"Playing {mv} {p1}.",
            ]
        )
    else:
        p1 = _tag_phrases_single(chosen_tags[0], facts, rng)
        p2 = _tag_phrases_single(chosen_tags[1], facts, rng)
        s1 = f"{mv} {p1} and {p2}."

    # Optional second sentence: mate score, runner-up margin, or short PV continuation.
    s2 = ""
    if mate_in is not None:
        mi = int(mate_in)
        if mi > 0:
            s2 = rng.choice(
                [
                    f"It forces mate in {mi}.",
                    f"The engine sees a forced mate in {mi}.",
                ]
            )
        elif mi < 0:
            s2 = f"It tries to resist a forced mate in {abs(mi)}."
    elif ru is not None and ru.get("move_san") and rng.random() < 0.72:
        ru_mv = str(ru["move_san"])
        mg = int(ru.get("margin_cp", 0))
        if mg >= 150:
            s2 = rng.choice(
                [
                    f"It outperforms {ru_mv} by +{mg} cp.",
                    f"That scores +{mg} cp ahead of {ru_mv}.",
                ]
            )
        elif mg > 0:
            s2 = rng.choice(
                [
                    f"It edges out {ru_mv} by +{mg} cp.",
                    f"The engine prefers it over {ru_mv} by +{mg} cp.",
                ]
            )
        elif mg == 0:
            s2 = f"It scores evenly with {ru_mv}."
        else:
            s2 = f"It stays close to {ru_mv} ({mg} cp)."
    elif len(pv) >= 3 and rng.random() < 0.55:
        s2 = rng.choice(
            [
                f"The main line continues {pv[1]} {pv[2]}.",
                f"Play can follow {pv[1]} and {pv[2]}.",
            ]
        )
    elif score_cp is not None and abs(int(score_cp)) >= 100 and rng.random() < 0.35:
        sc = int(score_cp)
        sign = "+" if sc >= 0 else ""
        s2 = f"Evaluation stands at {sign}{sc} cp."

    candidate = f"{s1} {s2}".strip() if s2 else s1
    ok, _ = validate_explanation(facts, candidate)
    if ok:
        return candidate
    return str(facts.get("plain_template") or f"{mv} is the selected move.")


def synthesize_balanced_facts(count: int, seed: int = 42) -> list[dict[str, Any]]:
    """Generate diverse, schema-valid EXPLAIN_FACTS records covering all 20 tags."""
    rng = random.Random(seed)
    files = "abcdefgh"
    ranks = "12345678"

    def rand_sq(exclude: set[str] | None = None) -> str:
        ex = exclude or set()
        for _ in range(32):
            sq = rng.choice(files) + rng.choice(ranks)
            if sq not in ex:
                return sq
        return "e4"

    records: list[dict[str, Any]] = []
    all_tags = list(CANONICAL_TACTICAL_TAGS) + list(CANONICAL_POSITIONAL_TAGS) + ["quiet_opening", "mate_forced"]

    for idx in range(count):
        focus = all_tags[idx % len(all_tags)]
        tac: list[str] = []
        pos: list[str] = []
        mate_in: int | None = None
        score_cp: int | None = rng.randint(-120, 480)

        from_sq = rand_sq()
        to_sq = rand_sq({from_sq})
        piece = rng.choice(["N", "B", "R", "Q", ""])
        if focus == "castling":
            move_san = rng.choice(["O-O", "O-O-O"])
            move_uci = "e1g1" if move_san == "O-O" else "e1c1"
            from_sq, to_sq = move_uci[:2], move_uci[2:4]
            pos = ["castling", "king_safety_improve"]
            score_cp = rng.randint(15, 120)
        elif focus == "promotion":
            f_ch = rng.choice(files)
            from_sq, to_sq = f"{f_ch}7", f"{f_ch}8"
            promo = rng.choice(["Q", "R"])
            move_san = f"{to_sq}={promo}"
            move_uci = f"{from_sq}{to_sq}{promo.lower()}"
            tac = ["promotion"]
            score_cp = rng.randint(500, 950)
        elif focus == "passed_pawn_push":
            f_ch = rng.choice(files)
            r_num = rng.choice([5, 6])
            from_sq, to_sq = f"{f_ch}{r_num}", f"{f_ch}{r_num + 1}"
            move_san = to_sq
            move_uci = f"{from_sq}{to_sq}"
            pos = ["passed_pawn_push"]
            score_cp = rng.randint(80, 340)
        elif focus == "rook_open_file":
            f_ch = rng.choice(files)
            from_sq = f"{f_ch}1"
            to_sq = f"{f_ch}{rng.choice([2, 3, 4, 5, 6])}"
            move_san = f"R{to_sq}"
            move_uci = f"{from_sq}{to_sq}"
            pos = ["rook_open_file"]
            score_cp = rng.randint(30, 180)
        elif focus == "rook_7th_rank":
            f_ch = rng.choice(files)
            from_sq = f"{f_ch}1"
            to_sq = f"{f_ch}7"
            move_san = f"R{to_sq}"
            move_uci = f"{from_sq}{to_sq}"
            pos = ["rook_7th_rank"]
            if rng.random() < 0.4:
                pos.append("rook_open_file")
            score_cp = rng.randint(90, 290)
        elif focus == "central_control":
            to_sq = rng.choice(["d4", "e4", "d5", "e5"])
            from_sq = rand_sq({to_sq})
            piece = rng.choice(["", "N", "B"])
            move_san = f"{piece}{to_sq}"
            move_uci = f"{from_sq}{to_sq}"
            pos = ["central_control"]
            score_cp = rng.randint(10, 95)
        elif focus == "endgame_king_activity":
            to_sq = rng.choice(["d4", "e4", "d5", "e5", "f4", "c4", "e3", "d3"])
            from_sq = rand_sq({to_sq})
            move_san = f"K{to_sq}"
            move_uci = f"{from_sq}{to_sq}"
            pos = ["endgame_king_activity"]
            score_cp = rng.randint(15, 220)
        elif focus == "bishop_pair":
            move_san = f"B{to_sq}"
            move_uci = f"{from_sq}{to_sq}"
            pos = ["bishop_pair"]
            score_cp = rng.randint(25, 140)
        elif focus == "simplification_ahead":
            piece = rng.choice(["Q", "R", "B", "N"])
            move_san = f"{piece}x{to_sq}"
            move_uci = f"{from_sq}{to_sq}"
            pos = ["simplification_ahead"]
            score_cp = rng.randint(220, 620)
        elif focus == "checkmate":
            piece = rng.choice(["Q", "R", "N", "B"])
            move_san = f"{piece}{to_sq}#"
            move_uci = f"{from_sq}{to_sq}"
            tac = ["check", "checkmate"]
            mate_in = 1
            score_cp = None
        elif focus == "mate_forced":
            piece = rng.choice(["Q", "R", "N", "B"])
            is_check = rng.random() < 0.7
            move_san = f"{piece}{to_sq}{'+' if is_check else ''}"
            move_uci = f"{from_sq}{to_sq}"
            tac = (["check"] if is_check else []) + ["checkmate_threat"]
            mate_in = rng.randint(2, 5)
            score_cp = None
        elif focus == "quiet_opening":
            to_sq = rng.choice(["f3", "c3", "f6", "c6", "c4", "b5", "e2", "d3", "e3"])
            from_sq = rand_sq({to_sq})
            piece = rng.choice(["N", "B", ""])
            move_san = f"{piece}{to_sq}"
            move_uci = f"{from_sq}{to_sq}"
            score_cp = rng.randint(-20, 55)
        else:
            is_cap = focus in ("capture_win", "sacrifice") and rng.random() < 0.8
            is_chk = focus == "check" or (focus in ("fork", "discovered_attack", "sacrifice") and rng.random() < 0.35)
            p_let = piece if piece else ("N" if focus == "fork" else "B" if focus in ("pin", "skewer") else "R")
            move_san = f"{p_let}{'x' if is_cap else ''}{to_sq}{'+' if is_chk else ''}"
            move_uci = f"{from_sq}{to_sq}"
            if is_chk and focus != "check":
                tac.append("check")
            if focus in CANONICAL_TACTICAL_TAGS:
                tac.append(focus)
            elif focus in CANONICAL_POSITIONAL_TAGS:
                pos.append(focus)
            if focus == "checkmate_threat" and rng.random() < 0.4:
                mate_in = rng.randint(2, 4)
                score_cp = None

        key_squares = [from_sq, to_sq]
        used = {from_sq, to_sq}
        extra_needed = 2 if any(t in tac for t in ("fork", "pin", "skewer", "discovered_attack")) else (1 if any(t in tac for t in ("check", "defends_threat")) else 0)
        for _ in range(extra_needed):
            sq = rand_sq(used)
            used.add(sq)
            key_squares.append(sq)

        pv_san = [move_san]
        if "checkmate" not in tac:
            for _ in range(rng.randint(1, 3)):
                p_sq = rand_sq()
                p_piece = rng.choice(["", "N", "B", "R", "Q", "K"])
                pv_san.append(f"{p_piece}{p_sq}")

        runner_up = None
        if rng.random() < 0.8:
            ru_sq = rand_sq({to_sq})
            ru_piece = rng.choice(["", "N", "B", "R", "Q"])
            ru_san = f"{ru_piece}{ru_sq}"
            if ru_san != move_san:
                runner_up = {
                    "move_san": ru_san,
                    "margin_cp": rng.randint(5, 420),
                }

        plain = f"{move_san} is the selected move."
        if "checkmate" in tac:
            plain = f"{move_san} delivers checkmate."
        elif runner_up is not None:
            plain = f"{move_san} is preferred (+{runner_up['margin_cp']} cp over {runner_up['move_san']})."

        records.append(
            {
                "version": 1,
                "move_uci": move_uci,
                "move_san": move_san,
                "score_cp": score_cp,
                "mate_in": mate_in,
                "pv_san": pv_san,
                "tactical_tags": tac,
                "positional_tags": pos,
                "key_squares": key_squares,
                "runner_up": runner_up,
                "plain_template": plain,
            }
        )
    return records


def extract_facts_via_cli(
    extract_cli: Path,
    *,
    pgn_path: Path | None = None,
    fens_path: Path | None = None,
    selfplay_count: int = 0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run C++ extract_facts_cli linked against src/explain_facts.cpp."""
    if not extract_cli.is_file():
        raise FileNotFoundError(f"extract_facts_cli not found at {extract_cli}")

    cmd = [str(extract_cli), "--seed", str(seed)]
    if pgn_path is not None:
        cmd.extend(["--pgn", str(pgn_path)])
    if fens_path is not None:
        cmd.extend(["--fens", str(fens_path)])
    if selfplay_count > 0:
        cmd.extend(["--selfplay", str(selfplay_count)])

    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    rows: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("info string EXPLAIN_FACTS "):
            line = line[len("info string EXPLAIN_FACTS ") :]
        rows.append(json.loads(line))
    return rows


def build_corpus(
    *,
    out_path: Path,
    target_count: int = 50000,
    facts_jsonl: Path | None = None,
    pgn_path: Path | None = None,
    fens_path: Path | None = None,
    extract_cli: Path = DEFAULT_EXTRACT_CLI,
    selfplay_fraction: float = 0.65,
    seed: int = 42,
    strict: bool = True,
) -> dict[str, Any]:
    rng = random.Random(seed)
    facts_pool: list[dict[str, Any]] = []
    sources: dict[str, int] = {}

    if facts_jsonl is not None and facts_jsonl.is_file():
        loaded = 0
        with facts_jsonl.open("r", encoding="utf-8") as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                if ln.startswith("info string EXPLAIN_FACTS "):
                    ln = ln[len("info string EXPLAIN_FACTS ") :]
                obj = json.loads(ln)
                facts_pool.append(obj.get("facts") if isinstance(obj.get("facts"), dict) else obj)
                loaded += 1
        sources["facts_jsonl"] = loaded

    if pgn_path is not None and pgn_path.is_file() and extract_cli.is_file():
        pgn_rows = extract_facts_via_cli(extract_cli, pgn_path=pgn_path, seed=seed)
        facts_pool.extend(pgn_rows)
        sources["pgn_cli"] = len(pgn_rows)

    if fens_path is not None and fens_path.is_file() and extract_cli.is_file():
        fen_rows = extract_facts_via_cli(extract_cli, fens_path=fens_path, seed=seed)
        facts_pool.extend(fen_rows)
        sources["fens_cli"] = len(fen_rows)

    remaining = max(0, target_count - len(facts_pool))
    if remaining > 0 and extract_cli.is_file() and selfplay_fraction > 0.0:
        sp_target = int(remaining * min(1.0, max(0.0, selfplay_fraction)))
        if sp_target > 0:
            sp_rows = extract_facts_via_cli(extract_cli, selfplay_count=sp_target, seed=seed)
            facts_pool.extend(sp_rows)
            sources["selfplay_cli"] = len(sp_rows)

    remaining = max(0, target_count - len(facts_pool))
    if remaining > 0:
        syn_rows = synthesize_balanced_facts(remaining, seed=seed + 17)
        facts_pool.extend(syn_rows)
        sources["balanced_motif_synth"] = len(syn_rows)

    rng.shuffle(facts_pool)
    if target_count > 0 and len(facts_pool) > target_count:
        facts_pool = facts_pool[:target_count]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    passed = 0
    tag_counts: dict[str, int] = {}

    with out_path.open("w", encoding="utf-8") as out_fh:
        for facts in facts_pool:
            expl = generate_grounded_explanation(facts, rng)
            ok, reasons = validate_explanation(facts, expl)
            if not ok:
                if strict:
                    expl = str(facts.get("plain_template") or f"{facts.get('move_san', '0000')} is the selected move.")
                    ok, reasons = validate_explanation(facts, expl)
                    if not ok:
                        continue
            if ok:
                passed += 1
            prompt = format_facts_prompt(facts)
            row = {
                "prompt": prompt,
                "explanation": expl,
                "facts": facts,
            }
            out_fh.write(json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n")
            written += 1
            for t in (facts.get("tactical_tags") or []) + (facts.get("positional_tags") or []):
                tag_counts[str(t)] = tag_counts.get(str(t), 0) + 1

    return {
        "ok": written > 0 and (passed / max(1, written)) >= 0.98,
        "out_path": str(out_path),
        "written": written,
        "passed": passed,
        "pass_rate": passed / max(1, written),
        "sources": sources,
        "tag_coverage": len(tag_counts),
        "tag_counts": dict(sorted(tag_counts.items())),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build grounded EXPLAIN_FACTS -> English explanation corpus")
    p.add_argument("--out", type=Path, required=True, help="Output JSONL path")
    p.add_argument("--count", type=int, default=50000, help="Target number of examples (default: 50000)")
    p.add_argument("--facts-jsonl", type=Path, default=None, help="Existing EXPLAIN_FACTS JSONL input")
    p.add_argument("--pgn", type=Path, default=None, help="Optional PGN file to extract facts via extract_facts_cli")
    p.add_argument("--fens", type=Path, default=None, help="Optional FEN list file to extract facts via extract_facts_cli")
    p.add_argument("--extract-cli", type=Path, default=DEFAULT_EXTRACT_CLI, help="Path to C++ extract_facts_cli binary")
    p.add_argument("--selfplay-fraction", type=float, default=0.65, help="Fraction from C++ selfplay when CLI exists")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--no-strict", action="store_true", help="Do not filter out non-conforming rows")
    args = p.parse_args(argv)

    summary = build_corpus(
        out_path=args.out,
        target_count=args.count,
        facts_jsonl=args.facts_jsonl,
        pgn_path=args.pgn,
        fens_path=args.fens,
        extract_cli=args.extract_cli,
        selfplay_fraction=args.selfplay_fraction,
        seed=args.seed,
        strict=not args.no_strict,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
