# Carlsen Mind Batch Report: merged_4_eras_childhood_rising_peak_lichess

> Engine Version: `v0.4` | Updated: `2026-12-10T13:32:41Z` | Last Bump: Tactical search and fast bitboard eval upgrade (fixed fail-low Bracket C blunder override, ~2x NPS, depth 3-5) + 4-era Carlsen distillation (6976 games, 214692 MultiPV=3) + 1799-game PyTorch pretrain (loss 0.748116 -> 0.742166) + 3.5/6 calibration (beat uci_natural_theory 1.5-0.5 and Playbook-chess 1.5-0.5, drew SF19 D1)

## Summary
- Games analyzed: 6976 (Wins: 3830, Draws: 1878, Losses: 1268, Win rate: 54.9%)
- Date range: 2001.01.05 to 2026.11.25
- Earliest game: 2001.01.05 vs Edvardsen,R (black, draw, 46 plies)
- Bracket A (Clean Heuristic Wins, no opponent >= 150 cp cliff before >= +200 cp): 1236 (32.3% of wins)
- Bracket B (Blunder-Induced Wins, opponent dropped >= 150 cp): 2594 (67.7% of wins)
- MultiPV=3 positions scanned: 214692

## 4-Era Career Breakdown (Completed Batches 1-4)
| Era | Batch | Games | W / D / L | Win Rate | Clean Wins (A) | Blunder Wins (B) | MultiPV=3 Positions | Date Range |
|---|---|---:|---|---:|---:|---:|---:|---|
| Childhood OTB (2000-2004) | `batch_01_childhood` | 339 | 134 / 114 / 91 | 39.5% | 53 | 81 | 13477 | 2001.01.05 to 2004.12.30 |
| Rising GM OTB (2005-2009) | `batch_02_rising_gm` | 837 | 326 / 364 / 147 | 38.9% | 160 | 166 | 37956 | 2005.01.01 to 2009.12.15 |
| Peak WCC OTB (2010-2022) | `batch_04_peak_wcc_otb` | 3491 | 1737 / 1246 / 508 | 49.8% | 755 | 982 | 163259 | 2010.01.16 to 2022.12.30 |
| Lichess Online (2018-2026) | `batch_03_lichess` | 2309 | 1633 / 154 / 522 | 70.7% | 268 | 1365 | 0 | 2018.01.18 to 2026.11.25 |

## Bracket A - Clean Heuristic Wins (No Opponent Blunder >= 150 cp)
| Heuristic | Clean Wins | % Clean Wins | All Wins | % All Wins | Lift vs Non-Wins | Win-Rate Lift (pp) | Sample Game |
|---|---:|---:|---:|---:|---:|---:|---|
| move_order_flexibility_keep_tension | 1227 | 99.3% | 3797 | 99.1% | 1.0x | -0.0 | 2001.01.07 vs Fant,G #3 Nc3 |
| space_gain_central_clamp | 1224 | 99.0% | 3766 | 98.3% | 0.99x | -0.1 | 2001.01.07 vs Fant,G #1 e4 |
| piece_coordination_regroup | 965 | 78.1% | 3046 | 79.5% | 0.89x | -3.0 | 2001.01.07 vs Fant,G #15 Be3 |
| flank_pawn_probe | 849 | 68.7% | 2518 | 65.7% | 0.92x | -2.1 | 2001.01.07 vs Fant,G #12 h4 |
| prophylactic_king_pawn_nudge | 746 | 60.4% | 2295 | 59.9% | 0.89x | -3.0 | 2001.01.07 vs Fant,G #5 a3 |
| move_order_flexibility_delay_castle | 567 | 45.9% | 1576 | 41.1% | 0.87x | -3.6 | 2001.01.07 vs Fant,G #15 Be3 |
| minor_piece_imbalance_trade | 500 | 40.5% | 1564 | 40.8% | 0.81x | -5.1 | 2001.01.07 vs Fant,G #10 Bxf5 |
| pawn_structure_micro_damage | 470 | 38.0% | 1515 | 39.6% | 0.83x | -4.7 | 2001.04.07 vs Hagberg,Oivind #34 Qxe4+ |
| endgame_king_activation | 335 | 27.1% | 1122 | 29.3% | 0.63x | -11.4 | 2001.04.12 vs Aarefjord,Christian #37 Kf8 |
| queen_keep_complexity | 157 | 12.7% | 463 | 12.1% | 0.88x | -3.3 | 2002.??.?? vs Gulbrandsen,Gustav #13 Qc2 |
| queen_trade_simplification | 84 | 6.8% | 250 | 6.5% | 1.63x | +11.6 | 2002.04.15 vs Royset,P #29 Qxf8+ |

## Bracket B - Blunder-Induction Wins (Why Opponent Cracked)
| Cause | Blunder Wins | % Blunder Wins | % All Wins | Lift vs Non-Wins | Sample Blunder |
|---|---:|---:|---:|---:|---|
| unresolved_tension_patience | 2523 | 97.3% | 65.9% | 1.04x | 2001.01.07 vs Fant,G #21 Rg4 [-264cp] |
| quiet_waiting_impatience | 2073 | 79.9% | 54.1% | 0.92x | 2001.01.07 vs Fant,G #21 Rg4 [-264cp] |
| asymmetric_imbalance_complexity | 1227 | 47.3% | 32.0% | 0.74x | 2001.01.07 vs Fant,G #21 Rg4 [-264cp] |
| king_safety_anxiety | 495 | 19.1% | 12.9% | 0.49x | 2001.01.07 vs Fant,G #21 Rg4 [-264cp] |
| mobility_bind_squeeze | 443 | 17.1% | 11.6% | 0.36x | 2001.08.12 vs Flaata,A #26 Rf7 [-391cp] |
| time_pressure_squeeze | 381 | 14.7% | 9.9% | 1.42x | 2018.01.18 vs Amirreza_p #26 Rxa2 [-5275cp] |
| multi_threat_overload | 362 | 14.0% | 9.5% | 0.62x | 2001.01.07 vs Fant,G #21 Rg4 [-264cp] |
| long_equal_endgame_grind | 84 | 3.2% | 2.2% | 0.1x | 2004.10.01 vs Smeets,J #36 Kg2 [-247cp] |

## Bracket C - Unexpected Carlsen Tie-Breakers (|eval(A) - eval(B)| <= 30 cp)
### Named Tie-Breakers
| Tie-Breaker | Chosen | Against | Pref Rate | Z-Score | Win-Rate Lift (pp) | Sample |
|---|---:|---:|---:|---:|---:|---|
| castle_now_vs_delay_castle | 11482 | 3624 | 76.0% | +63.93 | -8.7 | 2001.01.05 vs Edvardsen,R #9 O-O (vs Bb4) |
| accept_pawn_flaw_for_activity | 4361 | 3128 | 58.2% | +14.25 | -9.1 | 2001.01.08 vs Nilssen,J #10 cxb5 (vs Bd3) |
| knight_dev_vs_bishop_dev | 2195 | 1385 | 61.3% | +13.54 | -6.2 | 2001.01.05 vs Edvardsen,R #7 Nbd7 (vs Bb4) |
| trade_queens_vs_keep_queens | 816 | 367 | 69.0% | +13.05 | -18.4 | 2001.01.08 vs Tallaksen,G #19 Qxd3 (vs Qe7) |
| trade_into_minor_imbalance | 1767 | 1292 | 57.8% | +8.59 | -11.0 | 2001.01.08 vs Nilssen,J #13 Bxd4 (vs Qd2) |
| king_activity_vs_pawn_push | 1429 | 1247 | 53.4% | +3.52 | -15.4 | 2001.01.08 vs Tallaksen,G #29 Ke7 (vs f5) |
| centralize_rook_vs_pawn_push | 960 | 1309 | 42.3% | -7.33 | -10.1 | 2001.04.07 vs Hagberg,Oivind #27 Rd6 (vs c6) |
| regroup_retreat_vs_forward_commit | 3371 | 4402 | 43.4% | -11.69 | -13.4 | 2001.01.08 vs Tallaksen,G #14 Nd7 (vs Qe7) |
| king_activity_vs_pawn_grab | 127 | 622 | 17.0% | -18.09 | -13.2 | 2002.01.09 vs Hansen,TR #52 Kh5 (vs Nxh4) |
| keep_queens_vs_trade_queens | 734 | 1632 | 31.0% | -18.46 | -14.8 | 2001.09.27 vs Indrebo,Kyrre #23 Rxc6 (vs Qxe5) |
| flank_pawn_probe_vs_central | 2235 | 3734 | 37.4% | -19.40 | -8.4 | 2001.04.07 vs Hagberg,Oivind #4 g6 (vs c5) |
| quiet_prophylaxis_vs_developing | 1283 | 2970 | 30.2% | -25.87 | -10.7 | 2001.01.07 vs Fant,G #5 a3 (vs Bd2) |
| delay_castle_vs_castle_now | 1812 | 5741 | 24.0% | -45.21 | -8.7 | 2001.04.12 vs Aarefjord,Christian #9 Bf6 (vs O-O) |
| keep_tension_vs_capture | 6217 | 14426 | 30.1% | -57.14 | -8.3 | 2001.01.08 vs Nilssen,J #5 Nb5 (vs Nxc6) |

### Open-Ended Discovered Tie-Breakers (Top 15 by Z-Score)
| Tie-Breaker | Chosen | Against | Pref Rate | Z-Score | Win-Rate Lift (pp) | Sample |
|---|---:|---:|---:|---:|---:|---|
| resolves_tension_vs_keep_tension | 14426 | 6217 | 69.9% | +57.14 | -13.1 | 2001.01.05 vs Edvardsen,R #6 Bxd3 (vs Bg6) |
| resolves_tension_vs_forward_commit | 5108 | 2542 | 66.8% | +29.34 | -10.7 | 2001.01.05 vs Edvardsen,R #20 Bxb2 (vs Ng4) |
| castle_now_vs_forward_commit | 2167 | 641 | 77.2% | +28.80 | -9.3 | 2001.01.05 vs Edvardsen,R #9 O-O (vs Bb4) |
| resolves_tension_vs_flank_pawn_push | 2552 | 872 | 74.5% | +28.71 | -13.8 | 2001.01.08 vs Tallaksen,G #8 Nxe4 (vs b6) |
| forward_commit_vs_flank_pawn_push | 7687 | 4527 | 62.9% | +28.59 | -8.8 | 2001.01.09 vs Grubert,C #10 Bg4 (vs h6) |
| knight_dev_vs_flank_pawn_push | 2449 | 886 | 73.4% | +27.07 | -8.3 | 2001.01.06 vs Brameld,A #11 Nbd2 (vs a4) |
| forward_commit_vs_quiet_prophylaxis | 4612 | 2433 | 65.5% | +25.96 | -8.7 | 2001.01.09 vs Grubert,C #10 Bg4 (vs h6) |
| castle_now_vs_flank_pawn_push | 1292 | 300 | 81.2% | +24.86 | -7.7 | 2001.01.05 vs Edvardsen,R #9 O-O (vs h6) |
| resolves_tension_vs_centralize_rook | 2004 | 723 | 73.5% | +24.53 | -15.1 | 2001.01.08 vs Tallaksen,G #21 bxc5 (vs Rd8) |
| resolves_tension_vs_quiet_prophylaxis | 1277 | 354 | 78.3% | +22.85 | -13.2 | 2001.01.07 vs Fant,G #10 Bxf5 (vs a4) |
| resolves_tension_vs_retreat_regroup | 2682 | 1275 | 67.8% | +22.37 | -13.6 | 2001.01.05 vs Edvardsen,R #6 Bxd3 (vs Bg6) |
| knight_dev_vs_quiet_prophylaxis | 1731 | 668 | 72.2% | +21.70 | -7.7 | 2001.01.12 vs Moen,A #9 Nbd2 (vs h3) |
| central_pawn_push_vs_flank_pawn_push | 3734 | 2235 | 62.6% | +19.40 | -6.6 | 2001.01.05 vs Edvardsen,R #2 d5 (vs g6) |
| castle_now_vs_central_pawn_push | 1415 | 557 | 71.8% | +19.32 | -9.2 | 2001.01.09 vs Grubert,C #7 O-O (vs c6) |
| resolves_tension_vs_king_activity | 792 | 188 | 80.8% | +19.29 | -23.2 | 2001.04.19 vs Caoili,A #34 Bxd7 (vs Kf2) |
