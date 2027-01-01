#!/usr/bin/env python3
"""Collects judged game trails for gate G1. Stockfish is only the offline judge.

A trail is STEPS positions of one side, two plies apart, from one game that starts with random moves.
For every position, every legal move gets the judge's score and its punishing line. The "pass" move
(0000) is judged too: its line is what the opponent threatens.
Usage: collect_trails.py SF19 OUT.jsonl SEED TRAILS SECONDS
"""
import json, random, sys, time
import chess, chess.engine

SF, OUT, SEED, TRAILS, LIMIT_S = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
STEPS, JUDGE = 5, chess.engine.Limit(depth=10)


def value(i):
    return i["score"].relative.score(mate_score=30000)


def judge(eng, b):
    out = {}
    for m in list(b.legal_moves) + ([] if b.is_check() else [chess.Move.null()]):
        c = b.copy(stack=False); c.push(m)
        if c.is_game_over():
            out[m.uci()] = (30000 if c.is_checkmate() else 0, "")
        elif c.is_valid():
            i = eng.analyse(c, JUDGE)
            out[m.uci()] = (-value(i), " ".join(p.uci() for p in i.get("pv", [])[:12]))
    return out


def opening(eng, rnd):
    while True:
        b = chess.Board()
        for _ in range(8):
            b.push(rnd.choice(list(b.legal_moves)))
            if b.is_game_over():
                break
        if not b.is_game_over() and abs(value(eng.analyse(b, JUDGE))) < 80:
            return b


def main():
    eng = chess.engine.SimpleEngine.popen_uci(SF); eng.configure({"Threads": 1, "Hash": 16})
    rnd, end, n = random.Random(SEED), time.time() + LIMIT_S, 0
    with open(OUT, "w", encoding="utf-8") as f:
        while n < TRAILS and time.time() < end:
            b = opening(eng, rnd)
            stop = rnd.choice([12, 18, 24, 30, 38, 50])
            while len(b.move_stack) < stop and not b.is_game_over():
                infos = eng.analyse(b, chess.engine.Limit(nodes=4000), multipv=3)
                b.push(rnd.choice([i["pv"][0] for i in infos if value(i) > value(infos[0]) - 40]))
            steps = []
            while len(steps) < STEPS and not b.is_game_over():
                J = judge(eng, b)
                steps.append({"fen": b.fen(), "moves": J})
                real = {m: v for m, v in J.items() if m != "0000"}
                best = max(v[0] for v in real.values())
                m = rnd.choice(sorted(m for m, v in real.items() if v[0] > best - 60))
                b.push_uci(m)
                if not real[m][1]:
                    break
                b.push_uci(real[m][1].split()[0])
                steps[-1]["played"] = [m, real[m][1].split()[0]]
            if len(steps) >= 2:
                f.write(json.dumps({"seed": SEED, "trail": n, "steps": steps}) + "\n"); f.flush()
                n += 1
    eng.quit()
    print(f"{OUT}: {n} trails")


main()
