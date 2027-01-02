#!/usr/bin/env python3
"""Checks that every COMMENT sentence of the engine is true, with a second, independent chess library.

Plays self-play games, reads the sentence after each move and replays its claims with python-chess:
the named move is the one played, every line in the text is legal, "mate" is mate, the material count
is right, named pieces stand on the named squares, and blocks, guards and captures really happen.
Usage: check_comments.py BINARY GAMES NODES SEED
"""
import random, re, subprocess, sys
import chess

BIN, GAMES, NODES, SEED = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
PTS = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}


def pts(b, side):
    return sum(PTS[p.piece_type] * (1 if p.color == side else -1) for p in b.piece_map().values())


def run(b, sans):
    c = b.copy(stack=False)
    for s in sans.split():
        c.push_san(s)                       # raises when the move is not legal here
    return c


def check(b, move, text):
    """Returns the kind of sentence, or raises AssertionError."""
    name = b.san(move); side = b.turn
    after = b.copy(stack=False); after.push(move)
    if text == f"{name} is mate.":
        assert after.is_checkmate(); return "mate"
    if m := re.fullmatch(r"(\S+) forces mate: (.+)\.", text):
        assert m[1] == name and m[2].split()[0] == name and run(b, m[2]).is_checkmate(); return "forces mate"
    if m := re.fullmatch(r"(\S+) wins (\d+) points? of material: (.+)\.", text):
        assert m[1] == name and m[3].split()[0] == name
        assert pts(run(b, m[3]), side) - pts(b, side) == int(m[2]); return "wins"
    if m := re.fullmatch(r"(\S+) answers the threat (\S+), (.+): it (.+)\.", text):
        assert m[1] == name
        idle = b.copy(stack=False); idle.push(chess.Move.null())
        hit = idle.parse_san(m[2])
        if m[3] == "mate":
            assert run(idle, m[2]).is_checkmate()
        elif x := re.fullmatch(r"mate after (.+)", m[3]):
            assert run(idle, x[1]).is_checkmate()
        else:
            x = re.fullmatch(r"a loss of (\d+) points? of material after (.+)", m[3])
            assert x and pts(run(idle, x[2]), side) - pts(idle, side) == -int(x[1])
        how = m[4]
        if x := re.fullmatch(r"takes the (\w+) on (\w\d)", how):
            sq = chess.parse_square(x[2]); assert move.to_square == sq and chess.piece_name(b.piece_type_at(sq)) == x[1] and hit.from_square == sq
        elif x := re.fullmatch(r"moves the (\w+) away from (\w\d)", how):
            sq = chess.parse_square(x[2]); assert move.from_square == sq and chess.piece_name(b.piece_type_at(sq)) == x[1] and hit.to_square == sq
        elif x := re.fullmatch(r"blocks on (\w\d)", how):
            sq = chess.parse_square(x[1]); assert move.to_square == sq and sq in chess.SquareSet(chess.between(hit.from_square, hit.to_square))
        else:
            x = re.fullmatch(r"guards (\w\d)", how); assert x
            assert move.to_square in after.attackers(side, chess.parse_square(x[1]))
        return "threat"
    if m := re.fullmatch(r"(\S+) is better than (\S+), which fails: (.+)\.", text):
        assert m[1] == name and m[2] != name
        other = b.copy(stack=False); other.push_san(m[2])
        if x := re.fullmatch(r"(.+) is mate", m[3]):
            assert run(other, x[1]).is_checkmate()
        else:
            x = re.fullmatch(r"(.+) costs (\d+) points? of material", m[3])
            assert x and pts(run(other, x[1]), side) - pts(other, side) == -int(x[2])
        return "better than"
    if m := re.fullmatch(r"(\S+): no card shows anything wrong with it, the expected answer is (\S+)\.", text):
        assert m[1] == name; after.parse_san(m[2]); return "nothing wrong"
    assert text == f"{name}: no card shows anything wrong with it."
    return "nothing wrong"


def main():
    p = subprocess.Popen(["nice", "-n", "19", BIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    say = lambda s: (p.stdin.write(s + "\n"), p.stdin.flush())
    kinds, false, moves, rnd, example = {}, 0, 0, random.Random(SEED), {}
    for g in range(GAMES):
        b = chess.Board(); say("ucinewgame")
        for _ in range(6):
            b.push(rnd.choice(list(b.legal_moves)))
        while not b.is_game_over(claim_draw=True) and len(b.move_stack) < 240:
            say("position startpos moves " + " ".join(m.uci() for m in b.move_stack)); say(f"go nodes {NODES}")
            text = None
            while True:
                l = p.stdout.readline(); assert l, "engine stopped"
                if l.startswith("info string COMMENT "): text = l[20:].strip()
                if l.startswith("bestmove"): break
            m = chess.Move.from_uci(l.split()[1]); assert m in b.legal_moves, (b.fen(), l)
            assert text, "no sentence"
            try:
                k = check(b, m, text); kinds[k] = kinds.get(k, 0) + 1; example.setdefault(k, (b.fen(), text))
                if rnd.random() < .05: example[k] = (b.fen(), text)
            except (AssertionError, ValueError) as e:
                false += 1; print("FALSE", b.fen(), m, text, repr(e))
            b.push(m); moves += 1
    say("quit"); p.wait()
    print(f"{GAMES} self-play games, {moves} moves, no crash, no illegal move; {moves - false} true sentences, {false} false; {kinds}")
    for k, v in example.items(): print(f"  {k}: {v[0]} | {v[1]}")
    sys.exit(false > 0)


main()
