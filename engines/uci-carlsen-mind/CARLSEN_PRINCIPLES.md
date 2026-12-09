# Carlsen Mind Batch Report: merged_batch01_batch03

> Engine Version: `v0.2` | Updated: `2026-12-09T00:30:42Z` | Last Bump: PyTorch pretrain (900 Carlsen games, 7190 positions) + Cycle 1 calibration (1.0/6, drew SF19 D1 in 139 plies and Playbook-chess, cumulative PyTorch loss delta -0.1513)

## Summary
- Games analyzed: 2648 (Wins: 1767, Draws: 268, Losses: 613, Win rate: 66.7%)
- Date range: 2001.01.05 to 2026.11.25
- Earliest game: 2001.01.05 vs Edvardsen,R (black, draw, 46 plies)
- Bracket A (Clean Heuristic Wins, no opponent >= 150 cp cliff before >= +200 cp): 321 (18.2% of wins)
- Bracket B (Blunder-Induced Wins, opponent dropped >= 150 cp): 1446 (81.8% of wins)
- MultiPV=3 positions scanned: 13477

## Bracket A - Clean Heuristic Wins (No Opponent Blunder >= 150 cp)
| Heuristic | Clean Wins | % Clean Wins | All Wins | % All Wins | Lift vs Non-Wins | Win-Rate Lift (pp) | Sample Game |
|---|---:|---:|---:|---:|---:|---:|---|
| move_order_flexibility_keep_tension | 317 | 98.8% | 1745 | 98.8% | 1.0x | -0.1 | 2001.01.07 vs Fant,G #3 Nc3 |
| space_gain_central_clamp | 311 | 96.9% | 1713 | 96.9% | 0.99x | -0.2 | 2001.01.07 vs Fant,G #1 e4 |
| piece_coordination_regroup | 214 | 66.7% | 1314 | 74.4% | 0.85x | -3.6 | 2001.01.07 vs Fant,G #15 Be3 |
| flank_pawn_probe | 162 | 50.5% | 987 | 55.9% | 0.87x | -3.3 | 2001.01.07 vs Fant,G #12 h4 |
| prophylactic_king_pawn_nudge | 155 | 48.3% | 928 | 52.5% | 0.84x | -3.9 | 2001.01.07 vs Fant,G #5 a3 |
| minor_piece_imbalance_trade | 112 | 34.9% | 688 | 38.9% | 0.79x | -5.5 | 2001.01.07 vs Fant,G #10 Bxf5 |
| move_order_flexibility_delay_castle | 96 | 29.9% | 556 | 31.5% | 0.83x | -4.3 | 2001.01.07 vs Fant,G #15 Be3 |
| pawn_structure_micro_damage | 90 | 28.0% | 620 | 35.1% | 0.81x | -4.9 | 2001.04.07 vs Hagberg,Oivind #34 Qxe4+ |
| endgame_king_activation | 51 | 15.9% | 460 | 26.0% | 0.6x | -12.0 | 2001.04.12 vs Aarefjord,Christian #37 Kf8 |
| queen_keep_complexity | 25 | 7.8% | 156 | 8.8% | 0.88x | -2.8 | 2002.??.?? vs Gulbrandsen,Gustav #13 Qc2 |
| queen_trade_simplification | 20 | 6.2% | 109 | 6.2% | 1.08x | +1.8 | 2002.04.15 vs Royset,P #29 Qxf8+ |

## Bracket B - Blunder-Induction Wins (Why Opponent Cracked)
| Cause | Blunder Wins | % Blunder Wins | % All Wins | Lift vs Non-Wins | Sample Blunder |
|---|---:|---:|---:|---:|---|
| unresolved_tension_patience | 1403 | 97.0% | 79.4% | 1.14x | 2001.01.07 vs Fant,G #21 Rg4 [-264cp] |
| quiet_waiting_impatience | 1169 | 80.8% | 66.2% | 1.08x | 2001.01.07 vs Fant,G #21 Rg4 [-264cp] |
| asymmetric_imbalance_complexity | 629 | 43.5% | 35.6% | 0.82x | 2001.01.07 vs Fant,G #21 Rg4 [-264cp] |
| time_pressure_squeeze | 381 | 26.3% | 21.6% | 0.71x | 2018.01.18 vs Amirreza_p #26 Rxa2 [-5275cp] |
| mobility_bind_squeeze | 257 | 17.8% | 14.5% | 0.49x | 2001.08.12 vs Flaata,A #26 Rf7 [-391cp] |
| king_safety_anxiety | 213 | 14.7% | 12.1% | 0.49x | 2001.01.07 vs Fant,G #21 Rg4 [-264cp] |
| multi_threat_overload | 174 | 12.0% | 9.8% | 0.63x | 2001.01.07 vs Fant,G #21 Rg4 [-264cp] |
| long_equal_endgame_grind | 51 | 3.5% | 2.9% | 0.2x | 2004.10.01 vs Smeets,J #36 Kg2 [-247cp] |

## Bracket C - Unexpected Carlsen Tie-Breakers (|eval(A) - eval(B)| <= 30 cp)
### Named Tie-Breakers
| Tie-Breaker | Chosen | Against | Pref Rate | Z-Score | Win-Rate Lift (pp) | Sample |
|---|---:|---:|---:|---:|---:|---|
| castle_now_vs_delay_castle | 834 | 210 | 79.9% | +19.31 | -26.9 | 2001.01.05 vs Edvardsen,R #9 O-O (vs Bb4) |
| knight_dev_vs_bishop_dev | 148 | 92 | 61.7% | +3.61 | -29.6 | 2001.01.05 vs Edvardsen,R #7 Nbd7 (vs Bb4) |
| trade_into_minor_imbalance | 137 | 101 | 57.6% | +2.33 | -31.0 | 2001.01.08 vs Nilssen,J #13 Bxd4 (vs Qd2) |
| king_activity_vs_pawn_push | 56 | 40 | 58.3% | +1.63 | -38.2 | 2001.01.08 vs Tallaksen,G #29 Ke7 (vs f5) |
| trade_queens_vs_keep_queens | 47 | 33 | 58.8% | +1.57 | -47.6 | 2001.01.08 vs Tallaksen,G #19 Qxd3 (vs Qe7) |
| accept_pawn_flaw_for_activity | 274 | 241 | 53.2% | +1.45 | -32.8 | 2001.01.08 vs Nilssen,J #10 cxb5 (vs Bd3) |
| king_activity_vs_pawn_grab | 10 | 22 | 31.2% | -2.12 | -46.7 | 2002.01.09 vs Hansen,TR #52 Kh5 (vs Nxh4) |
| keep_queens_vs_trade_queens | 66 | 94 | 41.2% | -2.21 | -24.3 | 2001.09.27 vs Indrebo,Kyrre #23 Rxc6 (vs Qxe5) |
| centralize_rook_vs_pawn_push | 58 | 102 | 36.2% | -3.48 | -28.8 | 2001.04.07 vs Hagberg,Oivind #27 Rd6 (vs c6) |
| regroup_retreat_vs_forward_commit | 171 | 255 | 40.1% | -4.07 | -28.7 | 2001.01.08 vs Tallaksen,G #14 Nd7 (vs Qe7) |
| flank_pawn_probe_vs_central | 148 | 290 | 33.8% | -6.79 | -31.6 | 2001.04.07 vs Hagberg,Oivind #4 g6 (vs c5) |
| quiet_prophylaxis_vs_developing | 79 | 200 | 28.3% | -7.24 | -16.1 | 2001.01.07 vs Fant,G #5 a3 (vs Bd2) |
| keep_tension_vs_capture | 473 | 913 | 34.1% | -11.82 | -25.5 | 2001.01.08 vs Nilssen,J #5 Nb5 (vs Nxc6) |
| delay_castle_vs_castle_now | 105 | 417 | 20.1% | -13.66 | -26.7 | 2001.04.12 vs Aarefjord,Christian #9 Bf6 (vs O-O) |

### Open-Ended Discovered Tie-Breakers (Top 15 by Z-Score)
| Tie-Breaker | Chosen | Against | Pref Rate | Z-Score | Win-Rate Lift (pp) | Sample |
|---|---:|---:|---:|---:|---:|---|
| resolves_tension_vs_keep_tension | 913 | 473 | 65.9% | +11.82 | -31.4 | 2001.01.05 vs Edvardsen,R #6 Bxd3 (vs Bg6) |
| forward_commit_vs_flank_pawn_push | 532 | 268 | 66.5% | +9.33 | -27.1 | 2001.01.09 vs Grubert,C #10 Bg4 (vs h6) |
| castle_now_vs_forward_commit | 149 | 33 | 81.9% | +8.60 | -25.1 | 2001.01.05 vs Edvardsen,R #9 O-O (vs Bb4) |
| forward_commit_vs_quiet_prophylaxis | 314 | 134 | 70.1% | +8.50 | -28.2 | 2001.01.09 vs Grubert,C #10 Bg4 (vs h6) |
| resolves_tension_vs_flank_pawn_push | 184 | 66 | 73.6% | +7.46 | -35.2 | 2001.01.08 vs Tallaksen,G #8 Nxe4 (vs b6) |
| castle_now_vs_central_pawn_push | 121 | 32 | 79.1% | +7.20 | -29.5 | 2001.01.09 vs Grubert,C #7 O-O (vs c6) |
| knight_dev_vs_flank_pawn_push | 163 | 59 | 73.4% | +6.98 | -28.1 | 2001.01.06 vs Brameld,A #11 Nbd2 (vs a4) |
| central_pawn_push_vs_flank_pawn_push | 290 | 148 | 66.2% | +6.79 | -27.4 | 2001.01.05 vs Edvardsen,R #2 d5 (vs g6) |
| castle_now_vs_flank_pawn_push | 85 | 18 | 82.5% | +6.60 | -29.1 | 2001.01.05 vs Edvardsen,R #9 O-O (vs h6) |
| knight_dev_vs_quiet_prophylaxis | 106 | 34 | 75.7% | +6.09 | -32.8 | 2001.01.12 vs Moen,A #9 Nbd2 (vs h3) |
| resolves_tension_vs_quiet_prophylaxis | 92 | 26 | 78.0% | +6.08 | -42.8 | 2001.01.07 vs Fant,G #10 Bxf5 (vs a4) |
| resolves_tension_vs_centralize_rook | 131 | 55 | 70.4% | +5.57 | -28.6 | 2001.01.08 vs Tallaksen,G #21 bxc5 (vs Rd8) |
| resolves_tension_vs_forward_commit | 329 | 201 | 62.1% | +5.56 | -29.6 | 2001.01.05 vs Edvardsen,R #20 Bxb2 (vs Ng4) |
| central_pawn_push_vs_quiet_prophylaxis | 175 | 93 | 65.3% | +5.01 | -28.4 | 2001.01.05 vs Edvardsen,R #2 d5 (vs g6) |
| castle_now_vs_bishop_dev | 46 | 10 | 82.1% | +4.81 | -25.4 | 2001.04.08 vs Sollid,Stein #6 O-O (vs Bg5) |
