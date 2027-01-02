#!/usr/bin/env python3
"""Gate G2: share of chosen moves that are 1.5 pawns or more worse than the best, on judged trails.

Each engine plays every position of every trail (new game per trail) with a fixed node budget. The
judge's score of the chosen move comes from collect_trails.py, so engines never see the judge.
Usage: pick_quality.py FILES -- BINARY NODES [Option=value ...] [-- BINARY NODES ...]
"""
import json, random, resource, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor


def play(spec, trails):
    binary, nodes, opts = spec[0], int(spec[1]), [o.split("=") for o in spec[2:]]
    p = subprocess.Popen(["nice", "-n", "19", binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    say = lambda s: (p.stdin.write(s + "\n"), p.stdin.flush())
    for o, v in opts:
        say(f"setoption name {o} value {v}")
    loss, used = [], 0
    for t in trails:
        say("ucinewgame")
        for s in t["steps"]:
            say(f"position fen {s['fen']}"); say(f"go nodes {nodes}")
            n = 0
            while True:
                w = p.stdout.readline().split()
                if "nodes" in w:
                    n = int(w[w.index("nodes") + 1])
                if w and w[0] == "bestmove":
                    break
            used += n
            J = {m: v[0] for m, v in s["moves"].items() if m != "0000"}
            loss.append(max(J.values()) - J[w[1]])
    say("quit"); p.wait()
    return loss, used


def main():
    parts, cur = [], []
    for a in sys.argv[1:] + ["--"]:
        if a == "--":
            parts.append(cur); cur = []
        else:
            cur.append(a)
    trails = [json.loads(l) for f in parts[0] for l in open(f, encoding="utf-8")]
    with ThreadPoolExecutor(2) as pool:
        res = list(pool.map(lambda s: play(s, trails), parts[1:]))
    rnd, n = random.Random(1), len(res[0][0])
    for spec, (loss, used) in zip(parts[1:], res):
        bad = [x >= 150 for x in loss]
        diff = [b - (x >= 150) for b, x in zip(bad, res[0][0])]
        k = [len(t["steps"]) for t in trails]                 # resample whole trails: positions in one are related
        cut, i = [], 0
        for m in k:
            cut.append(sum(diff[i:i + m])); i += m
        boot = sorted(sum(rnd.choices(cut, k=len(cut))) / n for _ in range(2000))
        print(f"{spec[0].split('/')[-1]} {' '.join(spec[1:])}: positions {n}, mistakes {sum(bad)} = {100 * sum(bad) / n:.1f}%, "
              f"mean loss {sum(min(x, 1000) for x in loss) / n:.0f} cp, nodes/move {used / n:.0f}, "
              f"mistakes vs first {100 * sum(diff) / n:+.1f} ({100 * boot[50]:+.1f} to {100 * boot[1949]:+.1f})")


main()
