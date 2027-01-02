#!/usr/bin/env python3
"""Head-to-head UCI match runner for uci-vijo-neo evaluation benchmarks.

Supports:
  - Fixed time controls (base+inc, e.g. 10+0.1, 60+0)
  - Fixed movetime per move (--a-movetime-ms / --b-movetime-ms)
  - Fixed depth for opponent (e.g. Stockfish 19 --b-depth 8)
  - Alternating colors across diverse openings from tools/vijo_op_openings.txt
  - Up to 2 concurrent games (respecting CPU budget with nice -n 19, Threads=1)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Optional

import chess


@dataclass
class EngineSpec:
    name: str
    path: str
    hash_mb: int = 32
    threads: int = 1
    depth: Optional[int] = None
    movetime_ms: Optional[int] = None
    base_ms: Optional[int] = None
    inc_ms: int = 0
    extra_options: tuple[tuple[str, str], ...] = ()


class UciProc:
    def __init__(self, spec: EngineSpec, nice_level: int = 19) -> None:
        self.spec = spec
        cmd = ["nice", "-n", str(nice_level), spec.path] if nice_level > 0 else [spec.path]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._send("uci")
        self._wait_for("uciok")
        self._send(f"setoption name Hash value {spec.hash_mb}")
        self._send(f"setoption name Threads value {spec.threads}")
        for k, v in spec.extra_options:
            self._send(f"setoption name {k} value {v}")
        self._send("isready")
        self._wait_for("readyok")

    def _send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _wait_for(self, token: str, timeout_s: float = 30.0) -> list[str]:
        assert self.proc.stdout is not None
        lines: list[str] = []
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                break
            s = line.strip()
            lines.append(s)
            if s == token or s.startswith(token + " "):
                return lines
        raise TimeoutError(f"{self.spec.name} timed out waiting for {token}")

    def new_game(self) -> None:
        self._send("ucinewgame")
        self._send("isready")
        self._wait_for("readyok")

    def search(self, fen: str, moves_uci: list[str], wtime_ms: int, btime_ms: int, winc_ms: int, binc_ms: int) -> tuple[str, int]:
        pos_cmd = f"position fen {fen}"
        if moves_uci:
            pos_cmd += " moves " + " ".join(moves_uci)
        self._send(pos_cmd)

        if self.spec.depth is not None:
            go_cmd = f"go depth {self.spec.depth}"
        elif self.spec.movetime_ms is not None:
            go_cmd = f"go movetime {self.spec.movetime_ms}"
        else:
            go_cmd = f"go wtime {max(1, wtime_ms)} btime {max(1, btime_ms)} winc {winc_ms} binc {binc_ms}"

        t0 = time.monotonic()
        self._send(go_cmd)
        lines = self._wait_for("bestmove", timeout_s=120.0)
        elapsed_ms = int(round((time.monotonic() - t0) * 1000.0))
        best = "0000"
        for ln in reversed(lines):
            if ln.startswith("bestmove "):
                parts = ln.split()
                if len(parts) >= 2:
                    best = parts[1]
                break
        return best, elapsed_ms

    def close(self) -> None:
        try:
            self._send("quit")
            self.proc.wait(timeout=3.0)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def load_openings(path: str, count: int) -> list[tuple[str, str]]:
    """Return list of (opening_name, start_fen)."""
    openings: list[tuple[str, str]] = []
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "|" not in line:
                    continue
                name, san_str = [p.strip() for p in line.split("|", 1)]
                b = chess.Board()
                ok = True
                for tok in san_str.split():
                    try:
                        b.push_san(tok)
                    except Exception:
                        ok = False
                        break
                if ok:
                    openings.append((name, b.fen()))
    if not openings:
        openings.append(("Startpos", chess.STARTING_FEN))
    out: list[tuple[str, str]] = []
    for i in range(count):
        out.append(openings[i % len(openings)])
    return out


def play_single_game(
    game_num: int,
    opening_name: str,
    start_fen: str,
    a_is_white: bool,
    spec_a: EngineSpec,
    spec_b: EngineSpec,
    max_plies: int,
    nice_level: int,
) -> dict:
    white_spec = spec_a if a_is_white else spec_b
    black_spec = spec_b if a_is_white else spec_a

    eng_w = UciProc(white_spec, nice_level=nice_level)
    eng_b = UciProc(black_spec, nice_level=nice_level)
    try:
        eng_w.new_game()
        eng_b.new_game()
        board = chess.Board(start_fen)
        moves_uci: list[str] = []

        wtime = white_spec.base_ms if white_spec.base_ms is not None else 60000
        btime = black_spec.base_ms if black_spec.base_ms is not None else 60000
        winc = white_spec.inc_ms
        binc = black_spec.inc_ms

        result = "1/2-1/2"
        reason = "max_plies"
        illegal = False
        flagged = False

        for _ in range(max_plies):
            if board.is_game_over(claim_draw=True):
                result = board.result(claim_draw=True)
                reason = board.outcome(claim_draw=True).termination.name.lower() if board.outcome(claim_draw=True) else "game_over"
                break

            is_white_turn = board.turn == chess.WHITE
            eng = eng_w if is_white_turn else eng_b
            spec = white_spec if is_white_turn else black_spec

            best, elapsed_ms = eng.search(start_fen, moves_uci, wtime, btime, winc, binc)

            if spec.base_ms is not None and spec.depth is None and spec.movetime_ms is None:
                if is_white_turn:
                    wtime -= elapsed_ms
                    if wtime < -250:
                        result = "0-1"
                        reason = f"timeout_{white_spec.name}"
                        flagged = True
                        break
                    wtime = max(1, wtime) + winc
                else:
                    btime -= elapsed_ms
                    if btime < -250:
                        result = "1-0"
                        reason = f"timeout_{black_spec.name}"
                        flagged = True
                        break
                    btime = max(1, btime) + binc

            try:
                mv = chess.Move.from_uci(best)
                if mv not in board.legal_moves:
                    raise ValueError(f"illegal move {best}")
            except Exception:
                result = "0-1" if is_white_turn else "1-0"
                reason = f"illegal_{spec.name}_{best}"
                illegal = True
                break

            board.push(mv)
            moves_uci.append(best)

        if result == "1/2-1/2" and board.is_game_over(claim_draw=True):
            result = board.result(claim_draw=True)
            out = board.outcome(claim_draw=True)
            reason = out.termination.name.lower() if out else "draw"

        # Score from Engine A perspective
        if result == "1-0":
            score_a = 1.0 if a_is_white else 0.0
        elif result == "0-1":
            score_a = 0.0 if a_is_white else 1.0
        else:
            score_a = 0.5

        return {
            "game": game_num,
            "opening": opening_name,
            "a_color": "W" if a_is_white else "B",
            "result": result,
            "score_a": score_a,
            "plies": len(moves_uci),
            "reason": reason,
            "illegal": illegal,
            "flagged": flagged,
        }
    finally:
        eng_w.close()
        eng_b.close()


def parse_tc(tc_str: str) -> tuple[int, int]:
    if "+" in tc_str:
        b, inc = tc_str.split("+", 1)
        return int(round(float(b) * 1000.0)), int(round(float(inc) * 1000.0))
    return int(round(float(tc_str) * 1000.0)), 0


def elo_from_score(score: float, n: int) -> tuple[float, float]:
    # Clamp slightly for 0% or 100%
    p = max(0.01, min(0.99, score))
    elo = -400.0 * math.log10(1.0 / p - 1.0)
    # Approximate standard error
    se = math.sqrt(max(1e-6, p * (1.0 - p) / max(1, n)))
    elo_hi = -400.0 * math.log10(1.0 / min(0.995, p + 1.96 * se) - 1.0)
    elo_lo = -400.0 * math.log10(1.0 / max(0.005, p - 1.96 * se) - 1.0)
    return elo, 0.5 * (elo_hi - elo_lo)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run UCI head-to-head match.")
    ap.add_argument("--a-name", default="v0.4.0")
    ap.add_argument("--a-path", required=True)
    ap.add_argument("--b-name", default="v0.3.0")
    ap.add_argument("--b-path", required=True)
    ap.add_argument("--games", type=int, default=16)
    ap.add_argument("--tc", default="10+0.1", help="Time control base+inc in seconds (e.g. 10+0.1, 60+0)")
    ap.add_argument("--a-movetime-ms", type=int, default=0)
    ap.add_argument("--b-movetime-ms", type=int, default=0)
    ap.add_argument("--a-depth", type=int, default=0)
    ap.add_argument("--b-depth", type=int, default=0)
    ap.add_argument("--hash-mb", type=int, default=32)
    ap.add_argument("--max-plies", type=int, default=260)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--openings", default="tools/vijo_op_openings.txt")
    ap.add_argument("--a-opt", action="append", default=[], help="Extra UCI option for A as Name=Value")
    ap.add_argument("--b-opt", action="append", default=[], help="Extra UCI option for B as Name=Value")
    ap.add_argument("--nice", type=int, default=19)
    args = ap.parse_args()

    def parse_opts(items: list[str]) -> tuple[tuple[str, str], ...]:
        out: list[tuple[str, str]] = []
        for item in items:
            if "=" in item:
                k, v = item.split("=", 1)
                out.append((k.strip(), v.strip()))
        return tuple(out)

    base_ms, inc_ms = parse_tc(args.tc)

    spec_a = EngineSpec(
        name=args.a_name,
        path=args.a_path,
        hash_mb=args.hash_mb,
        threads=1,
        depth=args.a_depth if args.a_depth > 0 else None,
        movetime_ms=args.a_movetime_ms if args.a_movetime_ms > 0 else None,
        base_ms=None if (args.a_depth > 0 or args.a_movetime_ms > 0) else base_ms,
        inc_ms=inc_ms,
        extra_options=parse_opts(args.a_opt),
    )
    spec_b = EngineSpec(
        name=args.b_name,
        path=args.b_path,
        hash_mb=args.hash_mb,
        threads=1,
        depth=args.b_depth if args.b_depth > 0 else None,
        movetime_ms=args.b_movetime_ms if args.b_movetime_ms > 0 else None,
        base_ms=None if (args.b_depth > 0 or args.b_movetime_ms > 0) else base_ms,
        inc_ms=inc_ms,
        extra_options=parse_opts(args.b_opt),
    )

    pairs = (args.games + 1) // 2
    openings = load_openings(args.openings, pairs)

    jobs: list[tuple[int, str, str, bool]] = []
    for g in range(args.games):
        op_name, fen = openings[g // 2]
        a_is_white = (g % 2 == 0)
        jobs.append((g + 1, op_name, fen, a_is_white))

    t0 = time.monotonic()
    conc = max(1, min(args.concurrency, 2))
    results: list[dict] = []

    print(
        f"Match: {spec_a.name} vs {spec_b.name} | games={args.games} tc={args.tc} "
        f"a_mt={args.a_movetime_ms} b_depth={args.b_depth} conc={conc}",
        flush=True,
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        futs = [
            ex.submit(play_single_game, gn, on, fen, aw, spec_a, spec_b, args.max_plies, args.nice)
            for (gn, on, fen, aw) in jobs
        ]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            w = sum(1 for x in results if x["score_a"] == 1.0)
            d = sum(1 for x in results if x["score_a"] == 0.5)
            l = sum(1 for x in results if x["score_a"] == 0.0)
            pts = w + 0.5 * d
            print(
                f"  G{r['game']:02d} ({r['a_color']} | {r['opening'][:24]:<24}) "
                f"res={r['result']:<7} a_pts={r['score_a']:.1f} plies={r['plies']:3d} "
                f"reason={r['reason']} | running {pts:.1f}/{len(results)} (+{w} ={d} -{l})",
                flush=True,
            )

    w = sum(1 for x in results if x["score_a"] == 1.0)
    d = sum(1 for x in results if x["score_a"] == 0.5)
    l = sum(1 for x in results if x["score_a"] == 0.0)
    pts = w + 0.5 * d
    pct = 100.0 * pts / max(1, len(results))
    elo, ci = elo_from_score(pts / max(1, len(results)), len(results))
    illegals = sum(1 for x in results if x["illegal"])
    flags = sum(1 for x in results if x["flagged"])
    dt = time.monotonic() - t0

    print(
        f"\nFINAL {spec_a.name} vs {spec_b.name}: {pts:.1f}/{len(results)} ({pct:.1f}%) "
        f"+{w} ={d} -{l} | Elo {elo:+.1f} (+/- {ci:.1f}) | illegals={illegals} flags={flags} | {dt:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
