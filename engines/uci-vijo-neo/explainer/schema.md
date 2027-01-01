# EXPLAIN_FACTS Schema (`v1`)

Versioned compact JSON payload emitted post-search by `uci-vijo-neo` (both the tactical alpha-beta core and the Transformer + PUCT engine) over UCI as:

```text
info string EXPLAIN_FACTS <compact-single-line-json>
```

Consumers include the `marvijo.com/ai-chess` viewer and the Wave 4b tiny Small Language Model (SLM). Zero search-node overhead: extraction runs once after root search finishes, with a target latency under `1.0 ms` per move (typical `< 0.05 ms`).

## Encoding Rules

- UTF-8 plain ASCII only. No em dash (U+2014) or en dash (U+2013); use ASCII hyphen (`-`).
- Single line, compact JSON (no pretty-printing whitespace, no trailing commas).
- All strings are standard JSON-escaped (no unescaped quotes, backslashes, or control characters).
- All emitted moves (`move_uci`, `move_san`, `pv_san`, `runner_up.move_san`) are legal in the root position or along the verified PV line.
- Scores are always from the **side-to-move** point of view at the root position.

## Top-Level Fields

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `version` | integer | yes | Schema version. Currently `1`. |
| `move_uci` | string | yes | Chosen best move in UCI notation (e.g. `"e2e4"`, `"e7e8q"`), or `"0000"` if none. |
| `move_san` | string | yes | Chosen best move in Standard Algebraic Notation (e.g. `"Nf3"`, `"O-O"`, `"exd8=Q+"`, `"Qh7#"`). |
| `score_cp` | integer or `null` | yes | Centipawn score from side-to-move POV, or `null` when `mate_in` is non-null. |
| `mate_in` | integer or `null` | yes | Moves to checkmate (`> 0`: side to move mates in N moves; `< 0`: side to move gets mated in `abs(N)` moves), or `null` for non-mate scores. |
| `wdl` | `[int, int, int]` | optional | Permille win/draw/loss tuple `[w, d, l]` (`0..1000`). Omitted when not supplied by the search context. |
| `policy_prob` | number | optional | Transformer/PUCT prior probability for the chosen move in `[0.0, 1.0]`. Omitted when unavailable or non-finite. |
| `pv_san` | `string[]` | yes | Principal variation in SAN, up to 6 plies, starting with `move_san`. Stops cleanly at the first illegal/empty entry. |
| `tactical_tags` | `string[]` | yes | Sorted/ordered list of detected tactical tags from the canonical v1 enum below. Empty array `[]` if none apply. |
| `positional_tags` | `string[]` | yes | Ordered list of detected positional tags from the canonical v1 enum below. Empty array `[]` if none apply. |
| `key_squares` | `string[]` | yes | Deduplicated algebraic squares (`"a1"`..`"h8"`, capped at 8) starting with `from` and `to`, plus motif target squares (forked/pinned/skewered/discovered targets, checked king, threatened friendly square) for attention grounding. |
| `runner_up` | object or `null` | yes | Best alternative root move comparison `{ "move_san": string, "margin_cp": int }`, or `null` when no runner-up is supplied. `margin_cp` is `best_score - runner_up_score` (capped safely for mate scores). |
| `plain_template` | string | yes | One-sentence deterministic grounded ASCII fallback summary ending in `.`, generated without any LLM. |

## Canonical Tag Enums (`v1`)

### Tactical Tags (`tactical_tags`)

1. `check` - Move delivers check to the enemy king.
2. `checkmate` - Move delivers immediate checkmate (also emits `check`).
3. `checkmate_threat` - Move is not immediate checkmate, yet creates a mate-in-1 threat (verified via null move) or carries a forced mate score.
4. `capture_win` - Capture with strictly positive Static Exchange Evaluation (`SEE > 0`).
5. `sacrifice` - Materially losing capture (`SEE < 0`) or hanging non-king quiet move where search evaluation stays non-negative (`score >= 0`, not immediate checkmate).
6. `fork` - Moved piece (non-king) attacks at least two distinct valuable enemy targets (king, or undefended / higher-value non-pawn pieces), and the forking piece is safe enough or gives check.
7. `pin` - Move creates a new pin by a sliding piece (bishop, rook, or queen) holding an enemy piece against the enemy king or a higher-value enemy piece (`>= rook`).
8. `skewer` - Move creates a new skewer by a sliding piece hitting a more valuable enemy piece (`king`, `queen`, or `rook`) with a less valuable non-pawn enemy piece directly behind it on the same ray.
9. `discovered_attack` - Vacating the `from` square uncovers a sliding attack from a friendly bishop, rook, or queen onto an enemy king or undefended / higher-value non-pawn piece.
10. `promotion` - Pawn reaches the back rank and promotes.
11. `defends_threat` - Move neutralizes an immediate opponent tactical threat (mate-in-1 or a winning capture worth `>= 150` cp) that existed before the move.

### Positional Tags (`positional_tags`)

1. `castling` - Move is kingside or queenside castling.
2. `king_safety_improve` - Move reduces king danger (castling, stronger pawn shield, or fewer enemy attacks on the king ring).
3. `passed_pawn_push` - Pawn move leaves the pawn with no opposing pawns ahead on its file or adjacent files.
4. `rook_open_file` - Rook move lands on a file with no pawns of either side.
5. `rook_7th_rank` - Rook move lands on the side's 7th relative rank (rank 7 for White, rank 2 for Black).
6. `bishop_pair` - Move gains the bishop pair against fewer than two enemy bishops, or moves a bishop while maintaining an opposite-color bishop pair.
7. `central_control` - Move occupies a core center square (`d4`, `e4`, `d5`, `e5`) or strictly increases central square attacks.
8. `endgame_king_activity` - In an endgame (no queens or low non-pawn material), non-castling king move moves closer to the center or advances up the board in low-material endings.
9. `simplification_ahead` - Safe capture (`SEE >= -50`) of an enemy piece (`>= knight`) while materially ahead or holding a winning search score.

## Examples

### Tactical Core (no Transformer metadata)

```text
info string EXPLAIN_FACTS {"version":1,"move_uci":"c5c7","move_san":"Nc7+","score_cp":420,"mate_in":null,"pv_san":["Nc7+","Kd8","Nxa8"],"tactical_tags":["check","fork"],"positional_tags":[],"key_squares":["c5","c7","e8","a8"],"runner_up":{"move_san":"d4","margin_cp":310},"plain_template":"Nc7+ gives check and forks targets on e8 and a8 (+310 cp over d4)."}
```

### Transformer + PUCT Engine (with `wdl` and `policy_prob`)

```text
info string EXPLAIN_FACTS {"version":1,"move_uci":"e1g1","move_san":"O-O","score_cp":48,"mate_in":null,"wdl":[290,610,100],"policy_prob":0.642,"pv_san":["O-O","O-O","Re1"],"tactical_tags":[],"positional_tags":["castling","king_safety_improve"],"key_squares":["e1","g1"],"runner_up":{"move_san":"d3","margin_cp":26},"plain_template":"O-O castles to improve king safety (+26 cp over d3)."}
```

## Wave 4b SLM Grounding Contract

- The Wave 4b tiny SLM MUST treat `move_san`, `score_cp`, `mate_in`, `pv_san`, `tactical_tags`, `positional_tags`, `key_squares`, and `runner_up` as read-only ground truth.
- Any square, piece, move, or tactic not supported by these fields must not be asserted.
- If the SLM times out or fails validation, render `plain_template` directly.
