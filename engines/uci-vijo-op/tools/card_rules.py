#!/usr/bin/env python3
"""Gate G1: how many bad moves can cards answer without a new question, and how often are they right?

The judged trails come from collect_trails.py. At each position the store holds the cards from the
earlier positions of the same game. First "pass" is asked, then the moves, the moves that disturb the
pass card first. A move that a card already answers is predicted bad and is not asked. Any other move
is asked and gives a new card. Only positions after the first one of a trail are counted.
Usage: card_rules.py [--show N] [--set name=value ...] FILES
"""
import json, sys
from collections import Counter
import chess

VAL = [0, 100, 320, 330, 500, 900, 0]
P = dict(line=4, slack=150, slack_age=200, threat=1.0, age=1, sib=0, passc=1, see=1, bad=150, seeslack=120, own=0, cap=1, lazy=1, chk=1, trust=0)
popc = lambda x: bin(x).count("1")
BETWEEN = [[int(chess.SquareSet(chess.between(a, b))) for b in range(64)] for a in range(64)]


def material(b, side):
    return sum(VAL[k] * (popc(b.pieces_mask(k, side)) - popc(b.pieces_mask(k, not side))) for k in range(1, 6))


def see(b, m):
    """Static exchange value of a move for the mover."""
    to, side = m.to_square, b.turn
    got = VAL[b.piece_type_at(to) or 0] or (100 if b.is_en_passant(m) else 0)
    occ = b.occupied & ~(1 << m.from_square) | 1 << to
    on = VAL[m.promotion or b.piece_type_at(m.from_square)] or 20000
    if m.promotion:
        got += on - 100
    gains, side = [got], not side
    while True:
        att = b.attackers_mask(side, to, occ) & occ & ~(1 << to)
        if not att:
            break
        for k in range(1, 7):
            s = att & b.pieces_mask(k, side)
            if s:
                break
        gains.append(on - gains[-1]); on = VAL[k] or 20000
        occ &= ~(s & -s); side = not side
    for i in range(len(gains) - 1, 0, -1):
        gains[i - 1] = -max(-gains[i - 1], gains[i])
    return gains[0]


def chances(b, side):
    """Enemy pieces that side attacks with profit: {square: profit}. Static, no moves are tried."""
    out = {}
    for t in chess.scan_forward(b.occupied_co[not side] & ~b.kings):
        att = b.attackers_mask(side, t)
        if not att:
            continue
        v, kinds = VAL[b.piece_type_at(t)], [b.piece_type_at(s) for s in chess.scan_forward(att)]
        low = min(VAL[k] or 20000 for k in kinds)
        g = v if not b.attackers_mask(not side, t) else v - low
        if g > 0:
            out[t] = g
    for s in chess.scan_forward(b.pieces_mask(1, side)):
        r = chess.square_rank(s) if side else 7 - chess.square_rank(s)
        if r >= 5:
            out[s] = {5: 100, 6: 400}[r]
    return out


class Card:
    """What must stay true in the position after the move (opponent to move) for the line to work."""
    def __init__(self, c, side, score, line, ask, age, base, P):
        self.score, self.line, self.ask, self.born, self.side = score, line, ask, age, side
        self.mat = material(c, side)
        self.answers = set()
        mask, targets, d = 0, 0, c.copy(stack=False)
        for i, u in enumerate(line):
            r = chess.Move.from_uci(u)
            if d.turn == side and not P["own"]:
                self.answers.add(u)
            else:
                mask |= 1 << r.from_square | 1 << r.to_square | BETWEEN[r.from_square][r.to_square]
            if d.turn != side:
                targets |= 1 << r.to_square
            d.push(r)
            if i % 2 == 1 and (i + 1 >= P["line"] or material(d, side) <= base - 100):
                break
        if abs(score) > 20000:
            k = c.king(side); mask |= 1 << k; targets |= chess.BB_KING_ATTACKS[k]
        self.mask, self.targets = mask, [(t, c.attackers_mask(side, t), c.attackers_mask(not side, t)) for t in chess.scan_forward(targets)]
        self.need = [c.pieces_mask(k, s) & mask for s in (True, False) for k in range(1, 7)]

    def holds(self, c):
        if P["trust"]:
            return True                       # ablation: believe the card without checking it
        m, n = self.mask, self.need
        bb = (c.pawns, c.knights, c.bishops, c.rooks, c.queens, c.kings)
        for j, s in enumerate((True, False)):
            o = c.occupied_co[s] & m
            for k in range(6):
                if bb[k] & o != n[j * 6 + k]:
                    return False
        for t, d, a in self.targets:
            if P["lazy"] and popc(c.attackers_mask(self.side, t)) <= popc(d) and popc(a) <= popc(c.attackers_mask(not self.side, t)):
                continue
            if c.attackers_mask(self.side, t) & ~d or a & ~c.attackers_mask(not self.side, t):
                return False
        return True


def run(trail, P, log):
    store = []
    for age, s in enumerate(trail["steps"]):
        b = chess.Board(s["fen"]); side = b.turn
        J = {u: v for u, v in s["moves"].items() if u != "0000"}
        top = max(v[0] for v in J.values()); bad = {u for u, v in J.items() if v[0] <= top - P["bad"]}
        base, before = material(b, side), chances(b, side)
        after, info = {}, {}
        for u in J:
            m = chess.Move.from_uci(u); c = b.copy(stack=False); x = see(b, m); c.push(m)
            now = chances(c, side)
            new = max([g for t, g in now.items() if g > before.get(t, 0)], default=0)
            after[u] = c; info[u] = (x, new, c.is_check(), b.is_capture(m) or bool(m.promotion))
        pas = None
        if "0000" in s["moves"] and P["passc"]:
            c = b.copy(stack=False); c.push(chess.Move.null())
            v, l = s["moves"]["0000"]; pas = Card(c, side, v, l.split(), "0000", age, base, P); store.append(pas)
        free = {u: bool(pas) and u not in pas.answers and pas.holds(after[u]) for u in J}
        order = sorted(J, key=lambda u: (-(info[u][0] > 0) * info[u][0], free[u], -info[u][1], u))
        best = -99999
        for u in order:
            x, new, chk, cap = info[u]; c = after[u]; hit = None
            if best > -99999 and not (chk and not (P['chk'] and x < 0)):
                gain = max(x, 0) + P["threat"] * new
                if P["see"] and x < 0 and pas and (P['cap'] or not cap) and pas.score + x + new + P["seeslack"] <= best - P["bad"]:
                    hit = "exchange"
                for q in ([pas] if pas else []) + store[::-1] if not hit else ():
                    old = q.born != age
                    if old and not (P["age"] and (q.ask == u)) or not old and q is not pas and not (P["sib"] and q.ask[:2] == u[:2] and not q.mask >> chess.parse_square(q.ask[2:4]) & 1):
                        continue
                    v = q.score + gain + (P["slack_age"] if old else P["slack"])
                    if v <= best - P["bad"] and (old or u not in q.answers) and q.holds(c):
                        hit = "time" if old else "pass" if q.ask == "0000" else "sibling"
                        break
            if age:
                log["moves"] += 1; log["bad"] += u in bad
            if hit:
                if age:
                    log[hit] += 1; log[hit + "_right"] += u in bad
                    if u not in bad:
                        log.setdefault("wrong", []).append((s["fen"], u, J[u], top, hit, (q.ask, q.score, q.line) if hit != "exchange" else (x, new, pas.score, pas.line)))
                continue
            if age and u in bad:
                log["miss: " + ("check" if chk else "exchange capture" if cap and x < 0 else "capture" if cap else "exchange" if x < 0 else "no pass card" if not pas else
                    "pass disturbed" if not free[u] else "pass card fine" if pas.score > top - 150 else "pass: slack or new threat")] += 1
            best = max(best, J[u][0])
            if J[u][1]:
                store.append(Card(c, side, J[u][0], J[u][1].split(), u, age, base, P))
        log["positions"] += age > 0


def main():
    args, files, show = sys.argv[1:], [], 0
    while args:
        a = args.pop(0)
        if a == "--show": show = int(args.pop(0))
        elif a == "--set": k, v = args.pop(0).split("="); P[k] = float(v)
        else: files.append(a)
    log = Counter()
    for f in files:
        for l in open(f, encoding="utf-8"):
            run(json.loads(l), P, log)
    wrong = log.pop("wrong", [])
    kinds = ("pass", "sibling", "time", "exchange")
    pred, right = sum(log[k] for k in kinds), sum(log[k + "_right"] for k in kinds)
    print({k: v for k, v in P.items()})
    print(f"positions {log['positions']} moves {log['moves']} bad {log['bad']} ({100*log['bad']/log['moves']:.1f}%)")
    print(f"ALL: right {right}/{pred} = {100*right/max(pred,1):.1f}%  covered {right}/{log['bad']} = {100*right/log['bad']:.1f}%")
    for k in kinds:
        if log[k]: print(f"  {k}: right {log[k+'_right']}/{log[k]} = {100*log[k+'_right']/log[k]:.1f}%  covered {100*log[k+'_right']/log['bad']:.1f}%")
    if show:
        print({k: round(100 * v / log["bad"], 1) for k, v in log.most_common() if k.startswith("miss")})
    for w in wrong[:: max(1, len(wrong) // show)][:show] if show else []:
        print(w)


main()
