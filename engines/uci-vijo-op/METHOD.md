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

# Results, 2 Jan 2027 (version 0.2.0-dev)

Raw numbers and commands: `~/vijo-op/reasons/RESULTS.md` on t3-dev-8gb. Scripts: `tools/`.

| Gate | Result | Numbers |
| --- | --- | --- |
| G1 reuse | passed as written | sealed set, read once, rules frozen before: 98.0% right (7115 of 7257), 56.9% of bad moves covered (7115 of 12501) |
| G2 work saved | **failed** | 2,000 new positions: 7.2% mistakes at 10,000 positions per move, v0.1.1 makes 4.3% at 20,000 |
| G3 strength | **failed** | equal processor time, new openings: 0 wins, 1 draw, 9 losses, likelihood of superiority 0.1% |

By the rule above, G2 and G3 both failed, so the idea is dead as an engine in this form. Nothing goes live.

## What G1 really says
- 31.5 of the 56.9 points covered come from counting the exchange on the landing square. Every classic engine has that.
- The pass question ("what happens if we do nothing?", asked once per position) adds 22.8 points, 97.5% right.
- Remembering a reason over time, the heart of the idea, adds 2.6 points, 95.9% right. Alone it covered 24.6% on the tuning set.
- 69.2% of all moves in the sealed set were bad. Guessing "bad" each time is right that often.
- The lines on the G1 cards came from the judge (Stockfish 19, offline). Cards from our own small checks are less reliable, and that was not measured.

## What each part gained (G2 positions, mistakes at 10,000 positions per move, lower is better)
| Engine | Mistakes | Mean loss, hundredths of a pawn |
| --- | ---: | ---: |
| v0.1.1 at 20,000 | 4.3% | 31 |
| v0.1.1 at 10,000 | 6.2% | 38 |
| v0.1.1 at 5,000 | 7.4% | 44 |
| reasons, everything on | 7.2% | 43 |
| without Threat | 8.0% | 45 |
| without Repair | 8.3% | 46 |
| without Reuse | 7.8% | 44 |
| without Exchange | 6.7% | 37 |
| without Agenda | 7.5% | 42 |
| without Persist | 7.6% | 44 |
| exchange only, no real cards | 8.2% | 47 |
| no cards at all | 10.1% | 52 |

One part changes the result by about one point, which is close to the noise for a single row.

The pass card and the time card on top of the exchange count (not a gate):
- Full cards against exchange only, 200 games on new openings, both at 14,500 positions per move: 90 wins, 62 draws, 48 losses, 60.5%.
  That is about +74 Elo (95% range +34 to +116), at slightly less processor time per move (23.9 against 26.1 ms).
- On the G2 positions the same comparison gives 0.9 points fewer mistakes, but that alone is not certain (95% range 0.1 more to 2.1 fewer).
- Exchange only against v0.1.1 at equal processor time: 0 wins, 1 draw, 9 losses, the same as with full cards.

So the cards help this engine, but by far less than the gap to v0.1.1.

## What was built, and what it is not
- The first agenda kept a tree of open questions and followed the move that could still change the choice. It stayed at 12 to 16% mistakes on
  the tuning positions, and more positions did not help. It is in the history of this branch (commit 140d8b3), not in the code.
- The second agenda asks the same questions again, one ply deeper each round. It is the one measured above. Inside a question, a few
  moves proposed by cards are tried with a narrow window. That is a selective alpha-beta check with cards in front of it, and its depth grows with
  the rounds. So it is closer to a classic engine than the idea wanted, and it is still weaker than one.
- It reuses from v0.1.1: board, moves, exchange count, hand-written evaluation, hash table and the table of late-move reductions.

## Why it lost (a guess, not measured)
The same reason rarely returns in exactly the same shape, so a card saves few questions. And each card costs work: building it, matching it and asking what
happens if we do nothing. A hash table and move history give a classic engine most of the same benefit for less.

## What did work
The sentences. In 20 self-play games a second chess library replayed all 1,957 sentences and found none false (`tools/check_comments.py`).
Example: `cxd4 answers the threat dxc5, a loss of 1 point of material after dxc5 a6: it takes the pawn on d4.`
The sentence only needs a chosen move, its expected line and the threat, so v0.1.1 could use it too. That has not been tried.
