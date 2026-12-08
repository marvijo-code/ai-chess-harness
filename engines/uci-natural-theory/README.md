# uci_natural_theory

Zero-LLM, self-improving UCI chess engine grounded in classical and modern chess theory.

## Theoretical Frameworks Encoded (`theory_features.py`)

Every position is mapped to 46 tapered Middlegame (MG) / Endgame (EG) bitboard features plus continuous game phase across five frameworks:

1. **Nimzowitsch (*My System* Part I - 9 Elements):** Center & Development, Open/Semi-open Files & Doubled Rooks, 7th & 8th Ranks, Passed Pawns (rank-scaled, protected, connected, free path), Exchanging ahead in material, Endgame King Centralization, Pins on enemy pieces, Discovered Attack Alignment, Pawn Chains (links & base pressure).
2. **Nimzowitsch (*My System* Part II & *Chess Praxis*):** Prophylaxis & Break Restraint, Overprotection, Blockade (knight/bishop on stop square), Doubled Pawns, Isolated Pawns & IQP, Two Bishops scaled by openness, Two Weaknesses, Hanging Pawns.
3. **John Watson (*Secrets of Modern Chess Strategy*):** Concrete Dynamism vs Static Flaws, Modern Flank Pawn Play, Modern Fianchetto Long Diagonal, Active vs Bad Bishop, Contemporary Outpost vs Sidelined Rim Knight, Bishops vs Knights openness scaling, Active Prophylaxis & Initiative.
4. **Jeremy Silman (*How to Reassess Your Chess* - 8 Imbalances):** Superior Minor Piece, Pawn Structure (backward, doubled, isolated, IQP, passed, chains, hanging, wing majorities), Space Advantage, Material, Key Files & Outposts/Holes, Lead in Development, Initiative, King Safety (pawn shield, open files near king, attacker ring pressure).
5. **Tapered MG/EG + Watson Interaction MLP:** Pure-Python inference loads `weights.json` without importing `torch`, keeping `uci` and `isready` startup under 500ms.

## Search & UCI Architecture (`uci_natural_theory.py`)

- Iterative-deepening Principal Variation Search (PVS) alpha-beta with aspiration windows
- Zobrist Transposition Table, Quiescence Search with SEE capture pruning, MVV-LVA, Killer moves, History heuristic, Late Move Reductions (LMR), and Null-Move Pruning (NMP)
- Live `info depth ... score cp ... nodes ... nps ... pv ...`, `info string theory ...`, `info string THINKING_B64 ...`, `info string COMMENT ...`, and `ThinkingFile` support
- Zero LLM, zero Stockfish, zero Leela, zero opening book, zero tablebase, zero fallback moves
- Records played positions in memory and flushes game traces to `replay_buffer.jsonl` on `recordresult <white|black|draw>` or terminal board detection

## PyTorch Self-Improvement (`torch_trainer.py`)

- `NaturalTheoryNet` (`torch.nn.Module`): learnable MG/EG linear weights + 2-layer `SiLU` + `Tanh` bounded Watson interaction MLP
- Optimizer: `torch.optim.AdamW` with `clip_grad_norm_`
- Combined loss:
  1. Texel Sigmoid BCE + MSE Outcome Loss (`sigmoid(eval / K)` vs `z in {0.0, 0.5, 1.0}`)
  2. TD(lambda) Bootstrapping `SmoothL1Loss` along each game trajectory
  3. L2 Anchor Regularization toward classical chess priors
- Atomically saves `weights.json` (for zero-torch UCI inference), `weights.pt`, and appends metrics to `training_log.jsonl`

## Usage

```bash
# UCI launcher (Windows / Linux)
engines\uci-natural-theory\uci-natural-theory.cmd
./engines/uci-natural-theory/uci-natural-theory.sh

# Train weights manually from replay_buffer.jsonl
python engines/uci-natural-theory/torch_trainer.py --train

# Run self-improving calibration tournament
python tools/run_natural_theory_tournament.py --games-per-pair 2 --movetime-ms 250 --out-dir out/uci-natural-theory-tournament
```
