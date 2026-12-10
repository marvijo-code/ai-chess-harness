# uci_carlsen_mind

Standalone, **100% pure Carlsen-mined, zero-LLM, self-improving UCI chess engine**.
Completely separate from `uci_natural_theory` with **zero textbook priors** (no Nimzowitsch, Watson, or Silman rules).

## Architecture

- **Pure Carlsen Features (`carlsen_features.py`):** Pure Python (`python-chess`, zero `torch` import at startup or search):
  - Learned MG/EG material base (`mat_pawn`..`mat_queen`).
  - **Bracket A (Clean-Win Carlsen Heuristics):** queen trade simplification, queen keep complexity, prophylactic king/pawn nudge, endgame king activation, piece coordination and regroup, flank pawn probe, minor piece imbalance, opponent pawn micro-damage, central space clamp, keep capture tension, castling flexibility.
  - **Bracket B (Blunder-Induction Pressure Features):** unresolved tension patience, quiet waiting squeeze, asymmetric imbalance complexity, enemy king safety anxiety, mobility bind squeeze, multi-threat overload, equal endgame grind, and live `clock_pressure_complexity` modulated by opponent remaining time ratio from UCI `go wtime/btime`.
  - **Bracket C (Equal-Move Root Tie-Breaker):** `score_root_tiebreaker()` governs root move selection ONLY among candidate moves within `<= 30 cp` of the best alpha-beta score (`castle_now_vs_delay_castle`, `knight_dev_vs_bishop_dev`, `trade_into_minor_imbalance`, `quiet_prophylaxis_vs_developing`, `keep_tension_vs_capture`, `regroup_retreat_vs_forward_commit`, `centralize_rook_vs_pawn_push`, `accept_pawn_flaw_for_activity`).
  - Pure-Python 2-layer `SiLU` + `Tanh` residual interaction MLP exported in `weights.json`.
- **UCI Engine (`uci_carlsen_mind.py`):**
  - Reports `id name uci_carlsen_mind <VERSION>` from `VERSION` and hot-reloads `weights.json` + `VERSION` on `ucinewgame`.
  - Iterative-deepening PVS alpha-beta, aspiration windows, transposition table, quiescence with SEE, MVV-LVA, killers, history, LMR, null-move pruning, and Bracket C equal-move root tie-breaker.
  - Zero LLM, zero Stockfish, zero Leela, zero opening book, zero tablebase, zero fallback moves, `<500ms` `uci`/`isready`.
  - Emits `info string carlsen <VERSION> ...`, `info string THINKING_B64 ...`, `info string COMMENT ...`, and atomically flushes live `ThinkingFile` snapshots after each completed iterative-deepening depth `>= 2` for `marvijo.com/ai-chess`.
- **PyTorch Trainer (`torch_trainer.py`):**
  - `--pretrain-carlsen`: Pre-trains linear weights, residual MLP, and Bracket C tie-breakers stratified across all 5 completed Carlsen career batches (`batch_01_childhood`, `batch_02_rising_gm`, `batch_03_lichess`, `batch_04_peak_wcc_otb`, `batch_05_modern_otb`: 10,125 games, 362,827 MultiPV=3 positions).
  - `--train`: Incremental online self-improvement on `replay_buffer.jsonl` after every played game using `AdamW`, gradient clipping, Texel sigmoid BCE+MSE loss, TD(lambda) `SmoothL1Loss`, and L2 Carlsen-prior anchor.
- **Tracked Training State & Version Bumping (`bump_version.py`):**
  - `training_state.json` (compact live/latest snapshot with standings, Stockfish depth `ladder`, `tournaments_history`, `tournament_wins`, compact games with `moves_san`, and per-game PyTorch progression) and `training_history.jsonl` (append-only per-cycle ledger) live in tracked repo files so training can be understood and reconstructed without gitignored `out/` files.
  - `bump_version.py` increments `VERSION`, appends to `weights.json` `wisdom_changelog`, updates `CARLSEN_PRINCIPLES.md` header and tracked training version metadata, and optionally commits/pushes ONLY `engines/uci-carlsen-mind/{VERSION,weights.json,CARLSEN_PRINCIPLES.md,principles_stats.json,training_log.jsonl,training_state.json,training_history.jsonl}` (plus `engines/uci-natural-theory/{weights.json,training_log.jsonl}` when Natural Theory trained in the cycle).

## Usage

```powershell
# Pre-train from mined Carlsen corpus
python engines/uci-carlsen-mind/torch_trainer.py --pretrain-carlsen

# Run UCI engine
engines\uci-carlsen-mind\uci-carlsen-mind.cmd

# Run continuous self-improving tournament (local safe mode)
python tools/run_carlsen_mind_forever.py --max-tournaments 1 --games-per-pair 2 --movetime-ms 250 --no-relay

# Bump version after wisdom improves
python engines/uci-carlsen-mind/bump_version.py --bump minor --reason "PyTorch pretrain + calibration"
```
