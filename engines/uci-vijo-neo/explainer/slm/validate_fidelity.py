#!/usr/bin/env python3
"""Factual fidelity validator for Wave 4b EXPLAIN_FACTS -> English explanations.

Checks every generated explanation strictly against the read-only EXPLAIN_FACTS v1
JSON payload:
  - Plain ASCII only, no em/en dashes, non-empty, 1-2 sentences, <= 45 words.
  - Every mentioned algebraic square (a1-h8) exists in EXPLAIN_FACTS.
  - Every mentioned SAN move exists in move_san, pv_san, or runner_up.move_san.
  - Every tactical/positional claim is backed by tactical_tags / positional_tags.
  - Every numeric centipawn or mate-in-N claim matches score_cp / runner_up / mate_in.

On any failure, safe_explanation() falls back deterministically to plain_template.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

CANONICAL_TACTICAL_TAGS = (
    "check",
    "checkmate",
    "checkmate_threat",
    "capture_win",
    "sacrifice",
    "fork",
    "pin",
    "skewer",
    "discovered_attack",
    "promotion",
    "defends_threat",
)

CANONICAL_POSITIONAL_TAGS = (
    "castling",
    "king_safety_improve",
    "passed_pawn_push",
    "rook_open_file",
    "rook_7th_rank",
    "bishop_pair",
    "central_control",
    "endgame_king_activity",
    "simplification_ahead",
)

SQUARE_RE = re.compile(r"\b([a-h][1-8])\b")
SQUARE_INSIDE_RE = re.compile(r"([a-h][1-8])")

# Matches standard SAN tokens (castling, piece moves, pawn captures/promotions, pawn pushes).
SAN_MOVE_RE = re.compile(
    r"(?<![A-Za-z0-9_])("
    r"O-O-O[+#]?|"
    r"O-O[+#]?|"
    r"[KQRBN][a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?|"
    r"[a-h]x[a-h][1-8](?:=[QRBN])?[+#]?|"
    r"[a-h][18]=[QRBN][+#]?"
    r")(?![A-Za-z0-9_])"
)

CP_RE = re.compile(r"([+-]?\d+)\s*cp\b", re.IGNORECASE)
MATE_IN_RE = re.compile(r"\bmate\s+in\s+(\d+)\b", re.IGNORECASE)

# Map (compiled_regex, allowed_tags_or_predicate_name, description)
TACTICAL_CLAIM_RULES: list[tuple[re.Pattern[str], set[str], str]] = [
    (
        re.compile(r"\b(?:delivers?\s+checkmate|is\s+checkmate|immediate\s+checkmate|mates?\s+the\s+king)\b", re.I),
        {"checkmate"},
        "checkmate",
    ),
    (
        re.compile(r"\b(?:threatens?\s+checkmate|mate\s+threat|threatens?\s+mate|forced\s+mate|mating\s+net|mating\s+attack)\b", re.I),
        {"checkmate_threat", "checkmate"},
        "checkmate_threat",
    ),
    (re.compile(r"\b(?:forks?|forking)\b", re.I), {"fork"}, "fork"),
    (re.compile(r"\b(?:pins?|pinned|pinning)\b", re.I), {"pin"}, "pin"),
    (re.compile(r"\b(?:skewers?|skewering)\b", re.I), {"skewer"}, "skewer"),
    (
        re.compile(r"\b(?:discovered\s+attack|discovered\s+check|uncovers?\s+an?\s+(?:attack|discovered))\b", re.I),
        {"discovered_attack"},
        "discovered_attack",
    ),
    (re.compile(r"\b(?:sacrifices?|sacrificing)\b", re.I), {"sacrifice"}, "sacrifice"),
    (re.compile(r"\b(?:promotes?|promotion|queening)\b", re.I), {"promotion"}, "promotion"),
    (
        re.compile(r"\b(?:gives?\s+check|with\s+check|delivers?\s+check|checks?\s+the|checking\s+the)\b", re.I),
        {"check", "checkmate"},
        "check",
    ),
    (
        re.compile(r"\b(?:defends?\s+(?:an?|the)\s+(?:opponent\s+)?threat|parries?|neutralizes?|stops?\s+the\s+threat|meets?\s+the\s+threat|prevents?\s+the\s+threat)\b", re.I),
        {"defends_threat"},
        "defends_threat",
    ),
    (
        re.compile(r"\b(?:wins?\s+material|winning\s+capture|material\s+gain|profitable\s+capture|captures?\s+material)\b", re.I),
        {"capture_win"},
        "capture_win",
    ),
]

POSITIONAL_CLAIM_RULES: list[tuple[re.Pattern[str], set[str], str]] = [
    (re.compile(r"\b(?:castles?|castling)\b", re.I), {"castling"}, "castling"),
    (
        re.compile(r"\b(?:king\s+safety|shelters?\s+the\s+king|safer\s+king|tucks?\s+the\s+king|protects?\s+the\s+king)\b", re.I),
        {"king_safety_improve", "castling"},
        "king_safety_improve",
    ),
    (re.compile(r"\b(?:passed\s+pawn|passer)\b", re.I), {"passed_pawn_push"}, "passed_pawn_push"),
    (re.compile(r"\b(?:open\s+file)\b", re.I), {"rook_open_file"}, "rook_open_file"),
    (re.compile(r"\b(?:seventh\s+rank|7th\s+rank)\b", re.I), {"rook_7th_rank"}, "rook_7th_rank"),
    (re.compile(r"\b(?:bishop\s+pair)\b", re.I), {"bishop_pair"}, "bishop_pair"),
    (
        re.compile(r"\b(?:central\s+control|controls?\s+the\s+center|claims?\s+the\s+center|fights?\s+for\s+the\s+center|center\s+squares?)\b", re.I),
        {"central_control"},
        "central_control",
    ),
    (
        re.compile(r"\b(?:endgame\s+king|king\s+activity|activates?\s+the\s+king|centralizes?\s+the\s+king)\b", re.I),
        {"endgame_king_activity"},
        "endgame_king_activity",
    ),
    (
        re.compile(r"\b(?:simplifies|simplifying|trades?\s+down|liquidates?)\b", re.I),
        {"simplification_ahead"},
        "simplification_ahead",
    ),
]


def strip_san_suffix(san: str) -> str:
    return san.rstrip("+#!?")


def format_facts_prompt(facts: dict[str, Any]) -> str:
    """Deterministic compact ASCII conditioning prompt shared by Python and C++."""
    move_san = str(facts.get("move_san") or "0000")
    score_cp = facts.get("score_cp")
    mate_in = facts.get("mate_in")
    sc_str = "none" if score_cp is None else str(int(score_cp))
    mt_str = "none" if mate_in is None else str(int(mate_in))

    pv_list = [str(x) for x in (facts.get("pv_san") or [])[:4] if str(x)]
    pv_str = ",".join(pv_list) if pv_list else "none"

    tac_list = [str(x) for x in (facts.get("tactical_tags") or []) if str(x)]
    tac_str = ",".join(tac_list) if tac_list else "none"

    pos_list = [str(x) for x in (facts.get("positional_tags") or []) if str(x)]
    pos_str = ",".join(pos_list) if pos_list else "none"

    sq_list = [str(x) for x in (facts.get("key_squares") or [])[:8] if str(x)]
    sq_str = ",".join(sq_list) if sq_list else "none"

    ru = facts.get("runner_up")
    if isinstance(ru, dict) and ru.get("move_san"):
        margin = int(ru.get("margin_cp", 0))
        sign = "+" if margin >= 0 else ""
        ru_str = f"{ru['move_san']}:{sign}{margin}"
    else:
        ru_str = "none"

    return (
        f"mv={move_san} sc={sc_str} mt={mt_str} "
        f"pv={pv_str} tac={tac_str} pos={pos_str} sq={sq_str} ru={ru_str}"
    )


def allowed_grounding_sets(facts: dict[str, Any]) -> tuple[set[str], set[str]]:
    """Extract allowed squares and allowed SAN moves from EXPLAIN_FACTS."""
    squares: set[str] = set()
    sans: set[str] = set()

    def _add_san(raw: Any) -> None:
        if not raw:
            return
        s = str(raw).strip()
        if not s or s == "0000":
            return
        sans.add(s)
        sans.add(strip_san_suffix(s))
        for m in SQUARE_INSIDE_RE.findall(s):
            squares.add(m)

    move_uci = str(facts.get("move_uci") or "")
    if len(move_uci) >= 4 and move_uci != "0000":
        for sq in (move_uci[0:2], move_uci[2:4]):
            if SQUARE_RE.fullmatch(sq):
                squares.add(sq)

    for sq in facts.get("key_squares") or []:
        s = str(sq).strip()
        if SQUARE_RE.fullmatch(s):
            squares.add(s)

    _add_san(facts.get("move_san"))
    for pv_m in facts.get("pv_san") or []:
        _add_san(pv_m)

    ru = facts.get("runner_up")
    if isinstance(ru, dict):
        _add_san(ru.get("move_san"))

    return squares, sans


def validate_explanation(
    facts: dict[str, Any],
    explanation: str,
    max_words: int = 45,
) -> tuple[bool, list[str]]:
    """Validate an explanation string strictly against EXPLAIN_FACTS v1."""
    reasons: list[str] = []
    if not isinstance(explanation, str):
        return False, ["not_a_string"]

    text = explanation.strip()
    if not text:
        return False, ["empty_explanation"]

    if "\u2014" in text or "\u2013" in text:
        reasons.append("non_ascii_dash")
    if any(ord(ch) < 32 or ord(ch) >= 127 for ch in text):
        reasons.append("non_ascii_or_control_char")

    words = text.split()
    if len(words) > max_words:
        reasons.append(f"too_long_words:{len(words)}>{max_words}")

    # Sentence count check (ignore decimal points or ellipses; count terminal punctuation).
    sentence_ends = re.findall(r"[.!?](?:\s|$)", text)
    if len(sentence_ends) > 2:
        reasons.append(f"too_many_sentences:{len(sentence_ends)}")

    allowed_squares, allowed_sans = allowed_grounding_sets(facts)
    move_san = str(facts.get("move_san") or "")
    move_san_bare = strip_san_suffix(move_san)
    if move_san and move_san != "0000":
        if move_san not in text and move_san_bare not in text:
            reasons.append(f"missing_chosen_move:{move_san}")

    # 1. Check all piece/castle/capture SAN moves mentioned in text.
    for match in SAN_MOVE_RE.finditer(text):
        tok = match.group(1)
        if tok not in allowed_sans and strip_san_suffix(tok) not in allowed_sans:
            reasons.append(f"unsupported_san:{tok}")

    # 2. Check all standalone squares (a1-h8) mentioned in text.
    for match in SQUARE_RE.finditer(text):
        sq = match.group(1)
        if sq not in allowed_squares:
            reasons.append(f"unsupported_square:{sq}")

    # 3. Check tactical and positional claims against canonical tags.
    tac_tags = {str(t) for t in (facts.get("tactical_tags") or [])}
    pos_tags = {str(t) for t in (facts.get("positional_tags") or [])}
    mate_in = facts.get("mate_in")

    for pattern, required_tags, label in TACTICAL_CLAIM_RULES:
        if pattern.search(text):
            if label == "checkmate_threat" and mate_in is not None and int(mate_in) > 0:
                continue
            if label == "checkmate" and mate_in is not None and int(mate_in) == 1:
                continue
            if not (tac_tags & required_tags):
                reasons.append(f"unsupported_tactical_claim:{label}")

    for pattern, required_tags, label in POSITIONAL_CLAIM_RULES:
        if pattern.search(text):
            if not (pos_tags & required_tags):
                reasons.append(f"unsupported_positional_claim:{label}")

    # 4. Check numeric centipawn and mate-in-N claims.
    allowed_cp_vals: set[int] = set()
    if facts.get("score_cp") is not None:
        sc = int(facts["score_cp"])
        allowed_cp_vals.update({sc, -sc, abs(sc)})
    ru = facts.get("runner_up")
    if isinstance(ru, dict) and ru.get("margin_cp") is not None:
        mg = int(ru["margin_cp"])
        allowed_cp_vals.update({mg, -mg, abs(mg)})

    for m in CP_RE.finditer(text):
        val = int(m.group(1))
        if val not in allowed_cp_vals and abs(val) not in allowed_cp_vals:
            reasons.append(f"unsupported_cp:{val}")

    for m in MATE_IN_RE.finditer(text):
        claimed_n = int(m.group(1))
        if mate_in is None or abs(int(mate_in)) != claimed_n:
            reasons.append(f"unsupported_mate_in:{claimed_n}")

    return len(reasons) == 0, reasons


def safe_explanation(facts: dict[str, Any], explanation: str, max_words: int = 45) -> tuple[str, bool, list[str]]:
    """Return (final_text, passed_validation, reasons); falls back to plain_template."""
    ok, reasons = validate_explanation(facts, explanation, max_words=max_words)
    if ok:
        return explanation.strip(), True, []
    fallback = str(facts.get("plain_template") or "").strip()
    if not fallback:
        mv = str(facts.get("move_san") or "0000")
        fallback = f"{mv} is the selected move."
    return fallback, False, reasons


def run_synthetic_hallucination_tests() -> dict[str, Any]:
    """Verify that synthetic bad squares, moves, tags, and numbers are all rejected."""
    sample_facts = {
        "version": 1,
        "move_uci": "e2e4",
        "move_san": "e4",
        "score_cp": 35,
        "mate_in": None,
        "pv_san": ["e4", "e5", "Nf3"],
        "tactical_tags": [],
        "positional_tags": ["central_control"],
        "key_squares": ["e2", "e4"],
        "runner_up": {"move_san": "d4", "margin_cp": 12},
        "plain_template": "e4 boosts central control (+12 cp over d4).",
    }

    bad_cases = [
        ("bad_square", "e4 controls the center and targets h7."),
        ("bad_san_move", "e4 controls the center and beats Bc4 by +12 cp."),
        ("bad_tactical_fork", "e4 forks enemy pieces on e4 and e2."),
        ("bad_tactical_pin", "e4 creates a pin in the center."),
        ("bad_positional_castle", "e4 castles to improve king safety."),
        ("bad_cp_number", "e4 boosts central control (+250 cp over d4)."),
        ("bad_mate_claim", "e4 threatens checkmate in 3 moves."),
        ("missing_move", "This move claims central control (+12 cp over d4)."),
        ("em_dash", "e4 claims central control \u2014 +12 cp over d4."),
    ]

    caught = 0
    details: list[dict[str, Any]] = []
    for name, bad_text in bad_cases:
        final_txt, passed, reasons = safe_explanation(sample_facts, bad_text)
        fallback_ok = final_txt == sample_facts["plain_template"]
        is_caught = (not passed) and fallback_ok
        if is_caught:
            caught += 1
        details.append(
            {
                "case": name,
                "caught": is_caught,
                "reasons": reasons,
                "fallback_used": fallback_ok,
            }
        )

    return {
        "total": len(bad_cases),
        "caught": caught,
        "catch_rate": caught / max(1, len(bad_cases)),
        "all_caught": caught == len(bad_cases),
        "details": details,
    }


def evaluate_jsonl(path: Path, limit: int = 0) -> dict[str, Any]:
    total = 0
    passed = 0
    failure_samples: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            facts = row.get("facts") if isinstance(row.get("facts"), dict) else row
            expl = row.get("explanation") or row.get("prediction") or facts.get("plain_template") or ""
            ok, reasons = validate_explanation(facts, expl)
            total += 1
            if ok:
                passed += 1
            elif len(failure_samples) < 10:
                failure_samples.append({"index": total - 1, "explanation": expl, "reasons": reasons})
            if limit > 0 and total >= limit:
                break
    return {
        "total": total,
        "passed": passed,
        "pass_rate": (passed / total) if total > 0 else 0.0,
        "meets_98_gate": total > 0 and (passed / total) >= 0.98,
        "failure_samples": failure_samples,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Validate factual fidelity of chess move explanations against EXPLAIN_FACTS")
    p.add_argument("--jsonl", type=Path, default=None, help="JSONL file with {facts, explanation} rows")
    p.add_argument("--limit", type=int, default=0, help="Max rows to evaluate (0 = all)")
    p.add_argument("--self-test", action="store_true", help="Run synthetic hallucination rejection tests")
    p.add_argument("--min-pass-rate", type=float, default=0.98, help="Minimum pass rate gate (default: 0.98)")
    args = p.parse_args(argv)

    out: dict[str, Any] = {"ok": True}
    if args.jsonl is not None:
        res = evaluate_jsonl(args.jsonl, limit=args.limit)
        out["eval"] = res
        if res["total"] == 0 or res["pass_rate"] < args.min_pass_rate:
            out["ok"] = False

    if args.self_test or args.jsonl is None:
        ht = run_synthetic_hallucination_tests()
        out["hallucination_tests"] = ht
        if not ht["all_caught"]:
            out["ok"] = False

    print(json.dumps(out, indent=2))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
