#!/usr/bin/env python3
"""Gate G3: a match between two engines with equal processor time per move on unseen openings.

Each engine gets a fixed node budget, so the load on a shared machine cannot change a move. The
processor time per move is measured from the system and printed, to show that the budgets are equal.
Openings are random moves that the OLD engine calls balanced; each is played twice, colours swapped.
Rule, fixed before play: look after every 20 games from 8 on; stop when the likelihood of superiority
is 99% or more (win) or 1% or less (loss); at most 200 games.
Usage: reason_match.py OUT.pgn SEED GAMES NEW NODES "Opt=v ..." OLD NODES "Opt=v ..."
"""
import math, os, random, sys, threading, time
import chess, chess.engine, chess.pgn

OUT, SEED, GAMES = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
SPEC = [(sys.argv[i], int(sys.argv[i + 1]), dict(o.split("=") for o in sys.argv[i + 2].split())) for i in (4, 7)]
TICK = os.sysconf("SC_CLK_TCK")
lock, score, cpu, moves, done = threading.Lock(), [], [0.0, 0.0], [0, 0], []


def start(spec):
    e = chess.engine.SimpleEngine.popen_uci(["nice", "-n", "19", spec[0]], timeout=60)
    if spec[2]:
        e.configure(spec[2])
    return e


def used(e):
    f = open(f"/proc/{e.transport.get_pid()}/stat").read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / TICK


def opening(e, seed):
    rnd = random.Random(seed)
    while True:
        b = chess.Board()
        for _ in range(8):
            b.push(rnd.choice(list(b.legal_moves)))
            if b.is_game_over():
                break
        else:
            i = e.analyse(b, chess.engine.Limit(nodes=30000), game=object())
            if abs(i["score"].white().score(mate_score=30000)) < 50:
                return b


def play(es, start_board, new_is_white, tag):
    b, scores = start_board.copy(), []
    result = None
    while result is None:
        if b.is_game_over(claim_draw=True):
            result = b.result(claim_draw=True); break
        side = 0 if (b.turn == chess.WHITE) == new_is_white else 1
        r = es[side].play(b, chess.engine.Limit(nodes=SPEC[side][1]), game=tag, info=chess.engine.INFO_SCORE)
        assert r.move in b.legal_moves, (b.fen(), r.move)
        s = r.info["score"].white().score(mate_score=30000) if "score" in r.info else 0
        scores.append(s); b.push(r.move); moves[side] += 1
        last = scores[-6:]
        if len(last) == 6 and (min(last) > 1000 or max(last) < -1000):      # both engines agree for 3 moves each
            result = "1-0" if last[0] > 0 else "0-1"
        elif len(b.move_stack) > 160 and max(map(abs, scores[-16:])) < 15 or len(b.move_stack) > 400:
            result = "1/2-1/2"
    g = chess.pgn.Game.from_board(b)
    g.headers.update({"White": "new" if new_is_white else "old", "Black": "old" if new_is_white else "new", "Result": result, "Round": str(tag)})
    with lock, open(OUT, "a", encoding="utf-8") as f:
        print(g, end="\n\n", file=f)
    w = {"1-0": 1, "0-1": 0}.get(result, 0.5)
    return w if new_is_white else 1 - w


def los():
    w, l = sum(s == 1 for s in score), sum(s == 0 for s in score)
    return 0.5 * (1 + math.erf((w - l) / math.sqrt(2 * (w + l)))) if w + l else 0.5


def worker(k, n):
    es = [start(s) for s in SPEC]
    for pair in range(k, GAMES // 2, n):
        if done:
            break
        b = opening(es[1], SEED * 1000 + pair)
        for white in (True, False):
            c0 = [used(e) for e in es]
            s = play(es, b, white, (pair, white))
            with lock:
                score.append(s)
                for i, e in enumerate(es):
                    cpu[i] += used(e) - c0[i]
                if len(score) % 20 == 0 or len(score) == 8:
                    show()
                    if "NOSTOP" not in os.environ and not .01 < los() < .99:
                        done.append(1)
    for e in es:
        e.quit()


def show():
    w, d, l = (sum(s == x for s in score) for x in (1, .5, 0))
    p = (w + d / 2) / len(score)
    elo = -400 * math.log10(1 / p - 1) if 0 < p < 1 else float("inf") * (1 if p else -1)
    print(f"{len(score)} games: {w} wins {d} draws {l} losses, {100 * p:.1f}%, Elo {elo:+.0f}, LOS {100 * los():.1f}%, "
          f"CPU ms per move new {1000 * cpu[0] / max(moves[0], 1):.1f} old {1000 * cpu[1] / max(moves[1], 1):.1f}", flush=True)


ts = [threading.Thread(target=worker, args=(k, 2)) for k in range(2)]
[t.start() for t in ts]; [t.join() for t in ts]
print("FINAL", end=" "); show()
