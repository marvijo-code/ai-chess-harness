#!/usr/bin/env python3
"""Pilot: can the REASON a move fails be reused, instead of searching again?

Stockfish 19 is only the judge here, nothing of it goes into the engine.
Reason = the squares and lines the punishing line needs, up to the moment material is won.
A  siblings: another move that does not disturb the reason should fail too.
B  cousins:  two quiet plies later the same move should still fail, if the reason is undisturbed.
Baselines: share of bad moves among all moves (A), and "it was bad two plies ago" without a reason check (B).
Gate, set before the run: precision 97% or more AND half of all bad moves covered.
"""
import json, multiprocessing as mp, random, sys, time
import chess, chess.engine

SF, OPENINGS, LIMIT_S = sys.argv[1], sys.argv[2], float(sys.argv[3])
VAL = {1: 100, 2: 320, 3: 330, 4: 500, 5: 900, 6: 0}
JUDGE = chess.engine.Limit(depth=10)
BAD = 150


def material(b, side):
    return sum(VAL[p.piece_type] * (1 if p.color == side else -1) for p in b.piece_map().values())


def judge(eng, b):
    """{move: (score for the mover, punishing line)}"""
    out = {}
    for m in b.legal_moves:
        c = b.copy(stack=False); c.push(m)
        if c.is_game_over():
            out[m] = (30000 if c.is_checkmate() else 0, [])
            continue
        i = eng.analyse(c, JUDGE)
        out[m] = (-i["score"].relative.score(mate_score=30000), i.get("pv", []))
    return out


def reason(b, m, pv):
    """(line squares, punisher target squares) or None when the line wins no material."""
    side = b.turn
    c = b.copy(stack=False); base = material(c, side) ; c.push(m)
    squares, targets = set(), set()
    for k, r in enumerate(pv[:9]):
        if not c.is_legal(r):
            return None
        squares |= {r.from_square, r.to_square} | set(chess.SquareSet(chess.between(r.from_square, r.to_square)))
        if c.turn != side:
            targets.add(r.to_square)
        c.push(r)
        if c.turn == side:
            continue                       # judge only after our own answer
        if material(c, side) <= base - 100:
            return squares, targets
    return None


def guard(b, side, targets):
    return [(int(b.attackers_mask(side, t)), int(b.attackers_mask(not side, t))) for t in sorted(targets)]


def work(job):
    seed, lines, end = job
    rnd, rows = random.Random(seed), []
    eng = chess.engine.SimpleEngine.popen_uci(SF); eng.configure({"Threads": 1, "Hash": 16})
    A = dict(pred=0, right=0, bad=0, moves=0, covered=0, explained=0)
    B = dict(pred=0, right=0, base=0, base_right=0, bad=0, covered=0, base_covered=0)
    n = 0
    for line in lines:
        b = chess.Board()
        for s in line.partition("|")[2].split():
            b.push_san(s)
        stop = rnd.choice([14, 20, 26, 32, 40])
        while len(b.move_stack) < stop and not b.is_game_over():     # natural positions, some variety
            infos = eng.analyse(b, chess.engine.Limit(nodes=4000), multipv=3)
            top = infos[0]["score"].relative.score(mate_score=30000)
            ok = [i["pv"][0] for i in infos if i["score"].relative.score(mate_score=30000) > top - 40]
            b.push(rnd.choice(ok))
        if b.is_game_over() or b.is_check():
            continue
        if time.time() > end:
            break
        n += 1
        side, J = b.turn, judge(eng, b)
        best = max(v[0] for v in J.values())
        bad = {m for m, v in J.items() if v[0] <= best - BAD}
        A["moves"] += len(J); A["bad"] += len(bad)
        why = {m: r for m in bad if (r := reason(b, m, J[m][1]))}
        A["explained"] += len(why)
        # A: greedy, each bad move is either predicted by an earlier reason or searched and adds its own
        open_, known = sorted(J, key=lambda m: m.uci()), []
        rnd.shuffle(open_)
        for m in open_:
            c = b.copy(stack=False); c.push(m)
            hit = False
            if not b.is_capture(m) and not c.is_check() and not m.promotion and not b.is_castling(m):
                for sq, tg, g in known:
                    if m.from_square not in sq and m.to_square not in sq and guard(c, side, tg) == g:
                        hit = True
                        break
            if hit:
                A["pred"] += 1; A["right"] += m in bad; A["covered"] += m in bad
            elif m in why:
                sq, tg = why[m]
                if m.from_square not in sq and m.to_square not in sq:     # the punishment does not need this move
                    known.append((sq, tg, guard(c, side, tg)))
        # B: two plies later, along two different good continuations
        good = sorted((m for m in J if J[m][0] > best - 60), key=lambda m: -J[m][0])[:2]
        for a in good:
            if not J[a][1]:
                continue
            d = b.copy(stack=False); d.push(a); reply = J[a][1][0]; d.push(reply)
            if d.is_game_over() or d.is_check():
                continue
            JD = judge(eng, d); top = max(v[0] for v in JD.values())
            badD = {m for m, v in JD.items() if v[0] <= top - BAD}
            B["bad"] += len(badD)
            touched = {a.from_square, a.to_square, reply.from_square, reply.to_square}
            for m in bad:
                if m not in JD or b.piece_at(m.from_square) != d.piece_at(m.from_square):
                    continue
                B["base"] += 1; B["base_right"] += m in badD; B["base_covered"] += m in badD
                if m in why:
                    sq, tg = why[m]
                    b1 = b.copy(stack=False); b1.push(m); d1 = d.copy(stack=False); d1.push(m)
                    if not touched & (sq | {m.from_square, m.to_square}) and guard(b1, side, tg) == guard(d1, side, tg):
                        B["pred"] += 1; B["right"] += m in badD; B["covered"] += m in badD
    eng.quit()
    return n, A, B


if __name__ == "__main__":
    lines = [l for l in open(OPENINGS, encoding="utf-8").read().splitlines() if l.strip() and l[0] != "#"]
    end, procs = time.time() + LIMIT_S, 2
    with mp.Pool(procs) as pool:
        out = pool.map(work, [(s, (lines[s::procs]) * 3, end) for s in range(procs)])
    A = {k: sum(o[1][k] for o in out) for k in out[0][1]}; B = {k: sum(o[2][k] for o in out) for k in out[0][2]}
    pct = lambda a, b: round(100 * a / b, 1) if b else None
    print(json.dumps({"positions": sum(o[0] for o in out), "A": A, "B": B,
        "A_precision": pct(A["right"], A["pred"]), "A_base_rate_bad": pct(A["bad"], A["moves"]),
        "A_bad_covered": pct(A["covered"], A["bad"]), "bad_with_material_reason": pct(A["explained"], A["bad"]),
        "B_precision": pct(B["right"], B["pred"]), "B_precision_without_reason": pct(B["base_right"], B["base"]),
        "B_bad_covered": pct(B["covered"], B["bad"]), "B_covered_without_reason": pct(B["base_covered"], B["bad"])}, indent=1))
