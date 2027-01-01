# uci-vijo-op: the reason engine

Owner brief, 2 Jan 2027: "no man, this shouldn't be live a fork of SF19, it's a new engine. create a new way of developing a totally new engine". Earlier: "don't reinvent the wheel by just creating another node searching chess engine", "use as few resources as possible", "explain its moves without using an LLM".

Not allowed: code, nets, evaluations or training data from Stockfish or Leela inside the engine. Stockfish 19 is the opponent and may judge offline tests, nothing more.

## The idea
A normal engine tries a move, finds out that it loses, forgets why, and finds out again in thousands of nearly equal positions.

The reason engine keeps the WHY as a card and works from cards:

1. **Ask, do not count.** The unit of work is a question: "what is wrong with this move?"
2. **Keep the reason.** The answer is a card: the squares and lines the punishment needs, who guards the squares where it lands, what it wins, how deep it was proven, and the punishing line.
3. **Reuse instead of search.** In a later position, if nothing on the card was disturbed, the move is answered without search.
4. **Repair.** Only moves that disturb a card can cure it, so those are tried first. Candidate moves come from cards, not from a list of all legal moves.
5. **Spend where it matters.** The next question is the one that can still change the chosen move.
6. **Explain for free.** The card IS the explanation: "Nd5 fails: it leaves f2, and Qxf2 is mate."

## The new way of developing it
Grow it from its own mistakes, not from hand tuning:
1. Play. 2. Find the move that lost the game with the engine's own longer thinking. 3. Ask which card was missing or wrong. 4. Add or fix one card rule. 5. Keep it only if it wins on openings it has never seen. Every kept rule has a name, the game that caused it, and its measured gain.

## Measured so far (reason_pilot.py, 66 positions, Stockfish 19 depth 10 as judge, bad = 1.5 pawns or more worse)
| Test | Right when it speaks | Bad moves covered |
| --- | ---: | ---: |
| Same move two plies later, reason undisturbed | 98.4% (478 of 486) | 16.5% |
| Same move two plies later, no reason check | 81.7% (1798 of 2201) | 62.2% |
| Other move in the same position, reason undisturbed | 87.6% (645 of 736) | 42.1% |
| Chance level for the row above (share of all moves that are bad) | 62.1% | - |

The gate set before the run was 97% right AND 50% covered. **No row passes both.** Reuse over time is reliable but reaches too few moves. Reuse between moves of one position reaches more but is wrong 1 time in 8, so it may order moves, not skip them.

## Related earlier work
Berliner's causality facility (1970s), the Soviet "method of analogies" (1970s) and clause learning in logic solvers share parts of the idea (from memory, not yet checked against the papers). A short web search on 2 Jan found no chess engine built on it. That is not proof that none exists: do not claim "first ever".

## Gates
- **G1 reuse:** on new positions (other openings, other random seed), 97% or more right and 50% or more of bad moves covered, any mix of cards. One tuning set, one sealed test set, the test set is read once.
- **G2 work saved:** same chosen-move quality as v0.1.1 (share of 1.5 pawn mistakes, judged offline) with at most half the positions looked at.
- **G3 strength:** beats v0.1.1 at equal CPU time per move on unseen openings, likelihood of superiority 99%, 8 to 200 games, rule fixed before play.
- G1 fails: say so, and G2 may still run with cards used for ordering and candidate choice only. G2 and G3 both fail: the idea is dead as an engine, report it plainly and stop. No moving of gates.
- Only a G3 winner goes on the live ladder as v0.2.0.

## Honest limits
Beating full Stockfish 19 at equal cost is very unlikely. What this can show: the same strength from far fewer positions, with true reasons for every move.
