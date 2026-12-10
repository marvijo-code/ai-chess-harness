# Carlsen Mind Batch Report: merged_5_eras_100pct_career

> Engine Version: `v0.5` | Updated: `2026-12-10T13:57:11Z` | Last Bump: 100% 5-era Carlsen distillation (10125 games, 362827 MultiPV=3) + 2199-game 5-era PyTorch pretrain (loss 0.773546 -> 0.766630) + live depth>=2 atomic ThinkingFile flush + 4.5/6 Rank #1 champion calibration (1538.6 Elo, 2-0 uci_natural_theory, 2-0 Playbook-chess, drew SF19 D1)

## Summary
- Games analyzed: 10125 (Wins: 5918, Draws: 2497, Losses: 1710, Win rate: 58.4%)
- Date range: 2001.01.05 to 2026.11.25
- Earliest game: 2001.01.05 vs Edvardsen,R (black, draw, 46 plies)
- Bracket A (Clean Heuristic Wins, no opponent >= 150 cp cliff before >= +200 cp): 2089 (35.3% of wins)
- Bracket B (Blunder-Induced Wins, opponent dropped >= 150 cp): 3829 (64.7% of wins)
- MultiPV=3 positions scanned: 362827

## 5-Era Career Breakdown (100% Complete - Batches 1-5)
| Era | Batch | Games | W / D / L | Win Rate | Clean Wins (A) | Blunder Wins (B) | MultiPV=3 Positions | Date Range |
|---|---|---:|---|---:|---:|---:|---:|---|
| Childhood OTB (2000-2004) | `batch_01_childhood` | 339 | 134 / 114 / 91 | 39.5% | 53 | 81 | 13477 | 2001.01.05 to 2004.12.30 |
| Rising GM OTB (2005-2009) | `batch_02_rising_gm` | 837 | 326 / 364 / 147 | 38.9% | 160 | 166 | 37956 | 2005.01.01 to 2009.12.15 |
| Peak WCC OTB (2010-2022) | `batch_04_peak_wcc_otb` | 3491 | 1737 / 1246 / 508 | 49.8% | 755 | 982 | 163259 | 2010.01.16 to 2022.12.30 |
| Modern OTB (2023-2026) | `batch_05_modern_otb` | 3149 | 2088 / 619 / 442 | 66.3% | 853 | 1235 | 148135 | 2023.01.03 to 2026.07.02 |
| Lichess Online (2018-2026) | `batch_03_lichess` | 2309 | 1633 / 154 / 522 | 70.7% | 268 | 1365 | 0 | 2018.01.18 to 2026.11.25 |

## Bracket A - Clean Heuristic Wins (No Opponent Blunder >= 150 cp)
| Heuristic | Clean Wins | % Clean Wins | All Wins | % All Wins | Lift vs Non-Wins | Win-Rate Lift (pp) | Sample Game |
|---|---:|---:|---:|---:|---:|---:|---|
| move_order_flexibility_keep_tension | 2071 | 99.1% | 5866 | 99.1% | 1.0x | +0.0 | 2005.01.03 vs Shirov,A #3 Bb5 |
| space_gain_central_clamp | 2066 | 98.9% | 5824 | 98.4% | 0.99x | -0.2 | 2005.01.03 vs Shirov,A #1 e4 |
| piece_coordination_regroup | 1656 | 79.3% | 4733 | 80.0% | 0.89x | -3.0 | 2005.01.03 vs Shirov,A #21 Bf4 |
| flank_pawn_probe | 1455 | 69.7% | 4010 | 67.8% | 0.93x | -1.9 | 2010.01.18 vs Van Wely,L #30 g5 |
| prophylactic_king_pawn_nudge | 1275 | 61.0% | 3592 | 60.7% | 0.89x | -2.7 | 2005.01.03 vs Shirov,A #9 h3 |
| move_order_flexibility_delay_castle | 978 | 46.8% | 2591 | 43.8% | 0.9x | -2.5 | 2005.01.03 vs Shirov,A #4 Ba4 |
| minor_piece_imbalance_trade | 880 | 42.1% | 2487 | 42.0% | 0.85x | -4.1 | 2010.01.18 vs Van Wely,L #20 Nxf4 |
| pawn_structure_micro_damage | 780 | 37.3% | 2371 | 40.1% | 0.83x | -4.7 | 2010.01.17 vs Smeets,J #18 axb4 |
| endgame_king_activation | 576 | 27.6% | 1760 | 29.7% | 0.63x | -11.6 | 2001.04.12 vs Aarefjord,Christian #37 Kf8 |
| queen_keep_complexity | 248 | 11.9% | 715 | 12.1% | 0.89x | -2.9 | 2010.01.18 vs Van Wely,L #18 Rd8 |
| queen_trade_simplification | 144 | 6.9% | 386 | 6.5% | 1.62x | +11.1 | 2002.04.15 vs Royset,P #29 Qxf8+ |

## Bracket B - Blunder-Induction Wins (Why Opponent Cracked)
| Cause | Blunder Wins | % Blunder Wins | % All Wins | Lift vs Non-Wins | Sample Blunder |
|---|---:|---:|---:|---:|---|
| unresolved_tension_patience | 3722 | 97.2% | 62.9% | 1.03x | 2005.01.03 vs Shirov,A #33 Bg7 [-192cp] |
| quiet_waiting_impatience | 3046 | 79.6% | 51.5% | 0.91x | 2005.01.03 vs Shirov,A #33 Bg7 [-192cp] |
| asymmetric_imbalance_complexity | 1851 | 48.3% | 31.3% | 0.75x | 2005.01.03 vs Shirov,A #33 Bg7 [-192cp] |
| king_safety_anxiety | 778 | 20.3% | 13.1% | 0.5x | 2005.01.03 vs Shirov,A #33 Bg7 [-192cp] |
| mobility_bind_squeeze | 687 | 17.9% | 11.6% | 0.38x | 2001.08.12 vs Flaata,A #26 Rf7 [-391cp] |
| multi_threat_overload | 554 | 14.5% | 9.4% | 0.64x | 2005.01.03 vs Shirov,A #33 Bg7 [-192cp] |
| time_pressure_squeeze | 381 | 10.0% | 6.4% | 1.29x | 2018.01.18 vs Amirreza_p #26 Rxa2 [-5275cp] |
| long_equal_endgame_grind | 132 | 3.4% | 2.2% | 0.1x | 2004.10.01 vs Smeets,J #36 Kg2 [-247cp] |

## Bracket C - Unexpected Carlsen Tie-Breakers (|eval(A) - eval(B)| <= 30 cp)
### Named Tie-Breakers
| Tie-Breaker | Chosen | Against | Pref Rate | Z-Score | Win-Rate Lift (pp) | Sample |
|---|---:|---:|---:|---:|---:|---|
| castle_now_vs_delay_castle | 18636 | 5896 | 76.0% | +81.34 | -4.9 | 2005.01.01 vs Johannessen,LE #4 O-O (vs d6) |
| accept_pawn_flaw_for_activity | 7242 | 5084 | 58.8% | +19.44 | -5.9 | 2005.01.01 vs Johannessen,LE #15 bxc6 (vs Nf8) |
| trade_queens_vs_keep_queens | 1336 | 569 | 70.1% | +17.57 | -14.9 | 2005.01.02 vs Stefanova,A #33 Qxb5 (vs Qc5+) |
| knight_dev_vs_bishop_dev | 3653 | 2424 | 60.1% | +15.77 | -3.7 | 2005.01.03 vs Shirov,A #2 Nf3 (vs Bc4) |
| trade_into_minor_imbalance | 2872 | 2094 | 57.8% | +11.04 | -6.2 | 2005.01.05 vs Khalifman,A #8 Bxc6 (vs d4) |
| king_activity_vs_pawn_push | 2359 | 2041 | 53.6% | +4.79 | -12.9 | 2001.01.08 vs Tallaksen,G #29 Ke7 (vs f5) |
| centralize_rook_vs_pawn_push | 1484 | 2124 | 41.1% | -10.65 | -7.8 | 2005.01.03 vs Shirov,A #6 Re1 (vs d3) |
| regroup_retreat_vs_forward_commit | 5541 | 7413 | 42.8% | -16.45 | -10.5 | 2010.01.18 vs Van Wely,L #13 Bf8 (vs Bb4) |
| flank_pawn_probe_vs_central | 3783 | 6020 | 38.6% | -22.59 | -3.2 | 2005.01.02 vs Stefanova,A #9 a5 (vs e6) |
| king_activity_vs_pawn_grab | 219 | 1061 | 17.1% | -23.53 | -9.1 | 2002.01.09 vs Hansen,TR #52 Kh5 (vs Nxh4) |
| keep_queens_vs_trade_queens | 1138 | 2672 | 29.9% | -24.85 | -10.1 | 2010.01.19 vs Short,N #31 Qc1 (vs Qxg7+) |
| quiet_prophylaxis_vs_developing | 2128 | 4565 | 31.8% | -29.79 | -6.3 | 2010.01.19 vs Short,N #5 h3 (vs Be2) |
| delay_castle_vs_castle_now | 2948 | 9318 | 24.0% | -57.52 | -6.3 | 2010.01.18 vs Van Wely,L #7 c6 (vs O-O) |
| keep_tension_vs_capture | 10045 | 23909 | 29.6% | -75.24 | -5.2 | 2005.01.01 vs Johannessen,LE #7 Nc6 (vs exd4) |

### Open-Ended Discovered Tie-Breakers (Top 15 by Z-Score)
| Tie-Breaker | Chosen | Against | Pref Rate | Z-Score | Win-Rate Lift (pp) | Sample |
|---|---:|---:|---:|---:|---:|---|
| resolves_tension_vs_keep_tension | 23909 | 10045 | 70.4% | +75.24 | -9.3 | 2005.01.02 vs Stefanova,A #5 cxd4 (vs e6) |
| resolves_tension_vs_forward_commit | 8610 | 4131 | 67.6% | +39.68 | -6.4 | 2005.01.02 vs Stefanova,A #33 Qxb5 (vs Qc5+) |
| resolves_tension_vs_flank_pawn_push | 4163 | 1447 | 74.2% | +36.26 | -9.6 | 2005.01.02 vs Stefanova,A #5 cxd4 (vs h6) |
| castle_now_vs_forward_commit | 3504 | 1072 | 76.6% | +35.95 | -5.7 | 2005.01.02 vs Stefanova,A #15 O-O (vs Nh5) |
| forward_commit_vs_flank_pawn_push | 12160 | 7705 | 61.2% | +31.61 | -5.1 | 2005.01.01 vs Johannessen,LE #25 Be5 (vs h5) |
| resolves_tension_vs_centralize_rook | 3227 | 1157 | 73.6% | +31.26 | -12.1 | 2010.01.18 vs Van Wely,L #33 Bxd4 (vs Rd8) |
| knight_dev_vs_flank_pawn_push | 3779 | 1541 | 71.0% | +30.68 | -5.3 | 2005.01.03 vs Shirov,A #11 Nbd2 (vs a4) |
| castle_now_vs_flank_pawn_push | 2050 | 508 | 80.1% | +30.49 | -3.9 | 2005.01.02 vs Stefanova,A #15 O-O (vs b6) |
| resolves_tension_vs_retreat_regroup | 4361 | 1987 | 68.7% | +29.80 | -10.0 | 2005.01.01 vs Johannessen,LE #15 bxc6 (vs Nf8) |
| forward_commit_vs_quiet_prophylaxis | 7194 | 4058 | 63.9% | +29.56 | -5.5 | 2005.01.01 vs Johannessen,LE #17 Ne6 (vs Kh8) |
| resolves_tension_vs_quiet_prophylaxis | 2074 | 571 | 78.4% | +29.22 | -9.1 | 2005.01.02 vs Stefanova,A #5 cxd4 (vs h6) |
| castle_now_vs_central_pawn_push | 2346 | 892 | 72.5% | +25.55 | -4.4 | 2005.01.01 vs Johannessen,LE #4 O-O (vs d6) |
| resolves_tension_vs_king_activity | 1326 | 321 | 80.5% | +24.76 | -18.6 | 2005.01.02 vs Stefanova,A #63 Rxh2+ (vs Ke6) |
| knight_dev_vs_quiet_prophylaxis | 2606 | 1104 | 70.2% | +24.66 | -5.1 | 2005.01.01 vs Johannessen,LE #17 Ne6 (vs Kh8) |
| castle_now_vs_quiet_prophylaxis | 1059 | 230 | 82.2% | +23.09 | -4.7 | 2010.01.18 vs Van Wely,L #8 O-O (vs h6) |
