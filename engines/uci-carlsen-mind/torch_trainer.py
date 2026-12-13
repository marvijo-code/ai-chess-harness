"""PyTorch pre-trainer and online self-improvement trainer for uci_carlsen_mind.

Two modes:
1. --pretrain-carlsen: Pre-trains initial linear MG/EG weights, 2-layer SiLU+Tanh
   residual interaction MLP, and Bracket C equal-move tie-breaker weights directly
   from our real mined Carlsen games (batch_01_childhood + batch_03_lichess + any
   completed batch_*.games.jsonl joined with carlsen_all.jsonl PGNs).
2. --train: Incremental online self-improvement on replay_buffer.jsonl after every
   played tournament game using AdamW, gradient clipping, Texel sigmoid BCE+MSE
   loss, TD(lambda) SmoothL1Loss, and L2 anchor regularization toward the Carlsen
   prior.

Exports updated weights atomically to weights.json so uci_carlsen_mind never
imports torch at startup or during search.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import io
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import torch
import torch.nn as nn
import torch.nn.functional as F

ENGINE_DIR = Path(__file__).resolve().parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from carlsen_features import (  # noqa: E402
    DEFAULT_EG_WEIGHTS,
    DEFAULT_MG_WEIGHTS,
    DEFAULT_MLP_HIDDEN,
    DEFAULT_TIEBREAKER_WEIGHTS,
    FEATURE_NAMES,
    FEATURE_SCALES,
    NUM_FEATURES,
    NUM_TIEBREAKERS,
    POS_CLAMP_CP,
    TIEBREAKER_NAMES,
    default_weights_dict,
    extract_features,
    load_weights,
    read_engine_version,
)

DEFAULT_WEIGHTS_PATH = ENGINE_DIR / "weights.json"
DEFAULT_PT_PATH = ENGINE_DIR / "weights.pt"
DEFAULT_REPLAY_PATH = ENGINE_DIR / "replay_buffer.jsonl"
DEFAULT_LOG_PATH = ENGINE_DIR / "training_log.jsonl"
DEFAULT_STATS_PATH = ENGINE_DIR / "principles_stats.json"
DEFAULT_BATCHES_DIR = Path(r"C:\dev\chess-harness-codex\out\carlsen-mind\batches")
DEFAULT_CORPUS_PATH = Path(r"C:\dev\chess-harness-codex\out\carlsen-mind\corpus\carlsen_all.jsonl")

CPU_DISABLED_REASON = "cpu_training_disabled_use_colab_gpu"

EVAL_COMMENT_RE = re.compile(r"\[%eval\s+([#+-]?[\d.]+)\]")
CLK_COMMENT_RE = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")


def _resolve_device(allow_cpu: bool = False) -> tuple[torch.device | None, str]:
    """Return CUDA GPU device when available; refuse CPU unless allow_cpu=True."""
    if torch.cuda.is_available():
        try:
            gpu_name = str(torch.cuda.get_device_name(0))
        except Exception:
            gpu_name = "cuda:0"
        return torch.device("cuda"), gpu_name
    if allow_cpu:
        return torch.device("cpu"), "cpu"
    return None, ""


def _sigmoid_scalar(x: float) -> float:
    x = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def _open_text_maybe_gz(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def _extract_carlsen_record_worker(
    args: tuple[str, str, int, float, float],
) -> tuple[list[list[float]], list[list[float]], list[float], list[float], list[float]] | None:
    """Parse one Carlsen PGN record into sampled (mg, eg, phase, outcome, td) rows."""
    pgn_txt, res_str, positions_per_game, texel_k, td_lambda = args
    if not pgn_txt:
        return None
    if res_str == "1-0":
        z = 1.0
    elif res_str == "0-1":
        z = 0.0
    else:
        z = 0.5

    game = chess.pgn.read_game(io.StringIO(pgn_txt))
    if game is None:
        return None

    board = game.board()
    plies_data: list[tuple[chess.Board, float | None, float]] = []
    w_clk = 180.0
    b_clk = 180.0
    node = game
    ply_i = 0
    while node.variations:
        nxt = node.variation(0)
        clk = _parse_clk_sec(nxt.comment or "")
        if clk is not None:
            if board.turn == chess.WHITE:
                w_clk = max(1.0, clk)
            else:
                b_clk = max(1.0, clk)
        ev = _parse_eval_white_cp(nxt.comment or "")
        board.push(nxt.move)
        ply_i += 1
        if ply_i >= 10 and not board.is_game_over():
            own_c = w_clk if board.turn == chess.WHITE else b_clk
            opp_c = b_clk if board.turn == chess.WHITE else w_clk
            ratio = max(0.1, min(2.0, opp_c / max(1.0, own_c)))
            plies_data.append((board.copy(stack=False), ev, ratio))
        node = nxt

    if len(plies_data) < 3:
        return None

    n = len(plies_data)
    if n <= positions_per_game:
        sampled = plies_data
    else:
        stride = (n - 1) / float(positions_per_game - 1)
        sampled = [plies_data[int(round(k * stride))] for k in range(positions_per_game)]

    m = len(sampled)
    eval_probs: list[float] = []
    for _, ev_cp, _ in sampled:
        if ev_cp is not None:
            p_ev = _sigmoid_scalar(ev_cp / texel_k)
        else:
            p_ev = z
        eval_probs.append(p_ev)

    g_vals = [0.0] * m
    g_vals[m - 1] = z
    for t in range(m - 2, -1, -1):
        g_vals[t] = (1.0 - td_lambda) * eval_probs[t + 1] + td_lambda * g_vals[t + 1]

    mg_rows: list[list[float]] = []
    eg_rows: list[list[float]] = []
    phases: list[float] = []
    outcomes: list[float] = []
    td_targets: list[float] = []
    for t, (b_snap, _, ratio) in enumerate(sampled):
        mg_v, eg_v, ph = extract_features(b_snap, opponent_time_ratio=ratio)
        mg_rows.append(mg_v)
        eg_rows.append(eg_v)
        phases.append(ph)
        outcomes.append(z)
        td_targets.append(g_vals[t])
    return mg_rows, eg_rows, phases, outcomes, td_targets


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    path.write_text(text, encoding="utf-8")
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        pass


class CarlsenMindNet(nn.Module):
    """Tapered MG/EG Carlsen weights + 2-layer SiLU/Tanh residual MLP + Bracket C tie-breakers."""

    def __init__(
        self,
        init_mg: list[float],
        init_eg: list[float],
        init_tb: list[float],
        prior_mg: list[float] | None = None,
        prior_eg: list[float] | None = None,
        hidden: int = DEFAULT_MLP_HIDDEN,
        scale_cp: float = 24.0,
        texel_k: float = 400.0,
    ) -> None:
        super().__init__()
        self.mg_weights = nn.Parameter(torch.tensor(init_mg, dtype=torch.float32))
        self.eg_weights = nn.Parameter(torch.tensor(init_eg, dtype=torch.float32))
        self.tb_weights = nn.Parameter(torch.tensor(init_tb, dtype=torch.float32))
        self.mlp_fc1 = nn.Linear(NUM_FEATURES, hidden)
        self.mlp_fc2 = nn.Linear(hidden, 1)
        self.scale_cp = float(scale_cp)
        self.texel_k = float(texel_k)

        nn.init.normal_(self.mlp_fc1.weight, mean=0.0, std=0.04)
        nn.init.zeros_(self.mlp_fc1.bias)
        nn.init.zeros_(self.mlp_fc2.weight)
        nn.init.zeros_(self.mlp_fc2.bias)

        self.register_buffer("scales", torch.tensor(FEATURE_SCALES, dtype=torch.float32))
        self.register_buffer(
            "prior_mg",
            torch.tensor(prior_mg if prior_mg is not None else DEFAULT_MG_WEIGHTS, dtype=torch.float32),
        )
        self.register_buffer(
            "prior_eg",
            torch.tensor(prior_eg if prior_eg is not None else DEFAULT_EG_WEIGHTS, dtype=torch.float32),
        )

    def forward(
        self,
        mg_feat: torch.Tensor,
        eg_feat: torch.Tensor,
        phase: torch.Tensor,
    ) -> torch.Tensor:
        mat_mg = torch.sum(mg_feat[:, :5] * self.mg_weights[:5], dim=-1)
        mat_eg = torch.sum(eg_feat[:, :5] * self.eg_weights[:5], dim=-1)
        material_cp = (1.0 - phase) * mat_mg + phase * mat_eg

        pos_mg = torch.sum(mg_feat[:, 5:] * self.mg_weights[5:], dim=-1)
        pos_eg = torch.sum(eg_feat[:, 5:] * self.eg_weights[5:], dim=-1)
        pos_cp = (1.0 - phase) * pos_mg + phase * pos_eg

        blended = ((1.0 - phase).unsqueeze(-1) * mg_feat + phase.unsqueeze(-1) * eg_feat) / self.scales
        h = F.silu(self.mlp_fc1(blended))
        residual_cp = self.scale_cp * torch.tanh(self.mlp_fc2(h).squeeze(-1))
        clamped_pos = POS_CLAMP_CP * torch.tanh((pos_cp + residual_cp) / POS_CLAMP_CP)
        return material_cp + clamped_pos


_NON_NEGATIVE_FEATURES = {
    "prophylactic_king_pawn_nudge",
    "endgame_king_activation",
    "piece_coordination_regroup",
    "minor_piece_imbalance_trade",
    "pawn_structure_micro_damage",
    "space_gain_central_clamp",
    "king_safety_anxiety",
    "mobility_bind_squeeze",
    "multi_threat_overload",
    "long_equal_endgame_grind",
}


def _clamp_weights(model: CarlsenMindNet) -> None:
    """Keep material within +/-8% of base and positional weights bounded & directionally sane."""
    with torch.no_grad():
        for idx in range(5):
            p_mg = float(DEFAULT_MG_WEIGHTS[idx])
            p_eg = float(DEFAULT_EG_WEIGHTS[idx])
            model.mg_weights[idx].clamp_(p_mg * 0.92, p_mg * 1.08)
            model.eg_weights[idx].clamp_(p_eg * 0.92, p_eg * 1.08)
        for idx in range(5, NUM_FEATURES):
            name = FEATURE_NAMES[idx]
            cap = max(3.5, min(28.0, 44.0 / max(1.0, float(FEATURE_SCALES[idx]))))
            lo = 0.0 if name in _NON_NEGATIVE_FEATURES else -cap
            model.mg_weights[idx].clamp_(lo, cap)
            model.eg_weights[idx].clamp_(lo, cap)
        model.tb_weights.clamp_(-10.0, 10.0)


def _parse_eval_white_cp(comment: str) -> float | None:
    m = EVAL_COMMENT_RE.search(comment or "")
    if not m:
        return None
    raw = m.group(1).strip()
    if raw.startswith("#"):
        try:
            mate = int(raw[1:])
        except ValueError:
            return None
        return 2000.0 if mate >= 0 else -2000.0
    try:
        return max(-2000.0, min(2000.0, float(raw) * 100.0))
    except ValueError:
        return None


def _parse_clk_sec(comment: str) -> float | None:
    m = CLK_COMMENT_RE.search(comment or "")
    if not m:
        return None
    return int(m.group(1)) * 3600.0 + int(m.group(2)) * 60.0 + float(m.group(3))


def _load_mined_batch_game_ids(
    batches_dir: Path,
    include_batches: list[str] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Return ({game_id: batch_stem}, used_files) across completed batch cache JSONLs."""
    cache_dir = batches_dir / "cache"
    id_to_batch: dict[str, str] = {}
    used_files: list[str] = []
    if not cache_dir.exists():
        return id_to_batch, used_files
    include_set = {b.strip() for b in include_batches if b.strip()} if include_batches else None
    for p in sorted(cache_dir.glob("batch_*.games.jsonl")):
        stem = p.name.replace(".games.jsonl", "")
        if include_set is not None and stem not in include_set:
            continue
        if p.stat().st_size == 0:
            continue
        count_in_file = 0
        try:
            with p.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except ValueError:
                        # Gracefully skip any half-written line if another worker is active
                        continue
                    gid = obj.get("game_id")
                    if gid and "error" not in obj:
                        id_to_batch[str(gid)] = stem
                        count_in_file += 1
        except OSError:
            continue
        if count_in_file > 0:
            used_files.append(p.name)
    return id_to_batch, used_files


def _load_bracket_c_supervision(stats_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (target_pref_probs, sample_weights) for the 8 Bracket C tie-breakers."""
    probs = [0.5] * NUM_TIEBREAKERS
    counts = [0.0] * NUM_TIEBREAKERS
    if stats_path.exists():
        try:
            data = json.loads(stats_path.read_text(encoding="utf-8"))
            by_key = {row.get("tiebreaker"): row for row in data.get("bracket_c_named_tiebreakers", [])}
            for idx, name in enumerate(TIEBREAKER_NAMES):
                row = by_key.get(name)
                if not row:
                    continue
                chosen = float(row.get("count", 0))
                against = float(row.get("against_count", 0))
                tot = chosen + against
                if tot >= 5.0:
                    probs[idx] = max(0.05, min(0.95, chosen / tot))
                    counts[idx] = min(1.0, tot / 250.0)
        except (OSError, ValueError):
            pass
    return torch.tensor(probs, dtype=torch.float32), torch.tensor(counts, dtype=torch.float32)


def build_carlsen_pretrain_tensors(
    batches_dir: Path = DEFAULT_BATCHES_DIR,
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    max_games: int = 0,
    positions_per_game: int = 10,
    texel_k: float = 400.0,
    td_lambda: float = 0.70,
    include_batches: list[str] | None = None,
    require_mined_batches: bool = False,
    workers: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Extract real Carlsen positions across all imported career eras.

    When max_games <= 0, uses all available games in corpus_path.
    When require_mined_batches is False (default for Colab GPU joint training),
    all records in carlsen_all.jsonl(.gz) are imported even before local batch
    Stockfish analysis finishes.
    """
    id_to_batch, used_files = _load_mined_batch_game_ids(batches_dir, include_batches=include_batches)
    if not corpus_path.exists() or (require_mined_batches and not id_to_batch):
        empty = torch.zeros((0, NUM_FEATURES), dtype=torch.float32)
        empty1 = torch.zeros((0,), dtype=torch.float32)
        return empty, empty, empty1, empty1, empty1, {"games_used": 0, "used_files": used_files}

    # Group corpus records by career era for stratified 5-era sampling or full import
    by_bucket: dict[str, list[dict[str, Any]]] = {
        "peak_wcc_2010_2022": [],
        "modern_2023_2026": [],
        "rising_gm_2005_2009": [],
        "childhood_2000_2004": [],
        "lichess": [],
        "other": [],
    }
    total_corpus_records = 0
    with _open_text_maybe_gz(corpus_path) as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            total_corpus_records += 1
            gid = str(rec.get("game_id", ""))
            batch_stem = id_to_batch.get(gid)
            if require_mined_batches and batch_stem is None:
                continue
            batch_stem_s = batch_stem or ""
            era = str(rec.get("era", ""))
            source = str(rec.get("source", ""))
            if "batch_03" in batch_stem_s or source.startswith("lichess"):
                by_bucket["lichess"].append(rec)
            elif "batch_05" in batch_stem_s or era == "modern_2023_2026":
                by_bucket["modern_2023_2026"].append(rec)
            elif "batch_04" in batch_stem_s or era == "peak_wcc_2010_2022":
                by_bucket["peak_wcc_2010_2022"].append(rec)
            elif "batch_02" in batch_stem_s or era == "rising_gm_2005_2009":
                by_bucket["rising_gm_2005_2009"].append(rec)
            elif "batch_01" in batch_stem_s or era == "childhood_2000_2004":
                by_bucket["childhood_2000_2004"].append(rec)
            else:
                by_bucket["other"].append(rec)

    total_eligible = sum(len(v) for v in by_bucket.values())
    selected_records: list[dict[str, Any]] = []
    era_counts_selected: dict[str, int] = {}

    if max_games <= 0 or max_games >= total_eligible:
        for bucket_name, pool in by_bucket.items():
            selected_records.extend(pool)
            era_counts_selected[bucket_name] = len(pool)
    else:
        # Stratified 5-era quotas across career games
        target_ratios = [
            ("peak_wcc_2010_2022", 0.32),
            ("modern_2023_2026", 0.29),
            ("lichess", 0.17),
            ("rising_gm_2005_2009", 0.13),
            ("childhood_2000_2004", 0.09),
            ("other", 0.00),
        ]
        chosen_ids: set[str] = set()
        for bucket_name, frac in target_ratios:
            pool = by_bucket[bucket_name]
            if not pool or frac <= 0.0:
                era_counts_selected[bucket_name] = 0
                continue
            quota = min(len(pool), max(1, int(round(max_games * frac))))
            step = max(1, len(pool) // quota)
            picked = pool[::step][:quota]
            selected_records.extend(picked)
            for r in picked:
                chosen_ids.add(str(r.get("game_id", "")))
            era_counts_selected[bucket_name] = len(picked)

        # Top up any remaining budget evenly across all 5 career eras
        if len(selected_records) < max_games:
            for bucket_name in (
                "peak_wcc_2010_2022",
                "modern_2023_2026",
                "rising_gm_2005_2009",
                "lichess",
                "childhood_2000_2004",
                "other",
            ):
                if len(selected_records) >= max_games:
                    break
                rem = max_games - len(selected_records)
                avail = [r for r in by_bucket[bucket_name] if str(r.get("game_id", "")) not in chosen_ids]
                if not avail:
                    continue
                step = max(1, len(avail) // max(1, rem))
                extra = avail[::step][:rem]
                selected_records.extend(extra)
                for r in extra:
                    chosen_ids.add(str(r.get("game_id", "")))
                era_counts_selected[bucket_name] = era_counts_selected.get(bucket_name, 0) + len(extra)

    mg_rows: list[list[float]] = []
    eg_rows: list[list[float]] = []
    phases: list[float] = []
    outcomes: list[float] = []
    td_targets: list[float] = []
    games_parsed = 0

    work_items = [
        (
            str(rec.get("pgn") or ""),
            str(rec.get("result", "1/2-1/2")),
            positions_per_game,
            texel_k,
            td_lambda,
        )
        for rec in selected_records
        if rec.get("pgn")
    ]

    effective_workers = workers if workers > 0 else min(8, max(1, (os.cpu_count() or 2) - 1))
    use_pool = effective_workers > 1 and len(work_items) >= 200
    results_iter: Any
    if use_pool:
        try:
            with ProcessPoolExecutor(max_workers=effective_workers) as pool:
                for item in pool.map(_extract_carlsen_record_worker, work_items, chunksize=64):
                    if item is None:
                        continue
                    games_parsed += 1
                    r_mg, r_eg, r_ph, r_out, r_td = item
                    mg_rows.extend(r_mg)
                    eg_rows.extend(r_eg)
                    phases.extend(r_ph)
                    outcomes.extend(r_out)
                    td_targets.extend(r_td)
        except Exception:
            use_pool = False

    if not use_pool:
        for w_args in work_items:
            item = _extract_carlsen_record_worker(w_args)
            if item is None:
                continue
            games_parsed += 1
            r_mg, r_eg, r_ph, r_out, r_td = item
            mg_rows.extend(r_mg)
            eg_rows.extend(r_eg)
            phases.extend(r_ph)
            outcomes.extend(r_out)
            td_targets.extend(r_td)

    if not mg_rows:
        empty = torch.zeros((0, NUM_FEATURES), dtype=torch.float32)
        empty1 = torch.zeros((0,), dtype=torch.float32)
        return empty, empty, empty1, empty1, empty1, {"games_used": 0, "used_files": used_files}

    return (
        torch.tensor(mg_rows, dtype=torch.float32),
        torch.tensor(eg_rows, dtype=torch.float32),
        torch.tensor(phases, dtype=torch.float32),
        torch.tensor(outcomes, dtype=torch.float32),
        torch.tensor(td_targets, dtype=torch.float32),
        {
            "games_used": games_parsed,
            "positions": len(mg_rows),
            "used_files": used_files,
            "total_corpus_records": total_corpus_records,
            "total_mined_ids_available": len(id_to_batch),
            "era_counts_selected": era_counts_selected,
        },
    )


def load_replay_games(replay_path: Path, max_games: int = 0) -> list[dict[str, Any]]:
    if not replay_path.exists():
        return []
    games: list[dict[str, Any]] = []
    try:
        lines = replay_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("positions"), list) and obj["positions"]:
            games.append(obj)
    if max_games > 0 and len(games) > max_games:
        games = games[-max_games:]
    return games


def _outcome_white(game: dict[str, Any]) -> float:
    if "outcome_white" in game:
        return float(game["outcome_white"])
    res = str(game.get("result", "1/2-1/2"))
    if res == "1-0":
        return 1.0
    if res == "0-1":
        return 0.0
    return 0.5


def build_replay_tensors(
    games: list[dict[str, Any]],
    texel_k: float = 400.0,
    td_lambda: float = 0.70,
    gamma: float = 0.99,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mg_rows: list[list[float]] = []
    eg_rows: list[list[float]] = []
    phases: list[float] = []
    outcomes: list[float] = []
    td_targets: list[float] = []

    for game in games:
        z = _outcome_white(game)
        positions = game["positions"]
        search_probs: list[float] = []
        valid_positions: list[dict[str, Any]] = []
        for pos in positions:
            mg = pos.get("mg")
            eg = pos.get("eg")
            if not isinstance(mg, list) or len(mg) != NUM_FEATURES:
                continue
            if not isinstance(eg, list) or len(eg) != NUM_FEATURES:
                eg = mg
            cp = float(pos.get("search_cp_white", 0.0))
            cp_clamped = max(-2000.0, min(2000.0, cp))
            v_s = _sigmoid_scalar(cp_clamped / texel_k)
            search_probs.append(v_s)
            valid_positions.append({"mg": mg, "eg": eg, "phase": float(pos.get("phase", 0.0))})

        m = len(valid_positions)
        if m == 0:
            continue
        g_vals = [0.0] * m
        g_vals[m - 1] = z
        for t in range(m - 2, -1, -1):
            next_v = search_probs[t + 1]
            g_vals[t] = (1.0 - td_lambda) * next_v + td_lambda * (gamma * g_vals[t + 1] + (1.0 - gamma) * z)

        for t, pos in enumerate(valid_positions):
            mg_rows.append([float(x) for x in pos["mg"]])
            eg_rows.append([float(x) for x in pos["eg"]])
            phases.append(float(pos["phase"]))
            outcomes.append(z)
            td_targets.append(g_vals[t])

    if not mg_rows:
        empty = torch.zeros((0, NUM_FEATURES), dtype=torch.float32)
        empty1 = torch.zeros((0,), dtype=torch.float32)
        return empty, empty, empty1, empty1, empty1

    return (
        torch.tensor(mg_rows, dtype=torch.float32),
        torch.tensor(eg_rows, dtype=torch.float32),
        torch.tensor(phases, dtype=torch.float32),
        torch.tensor(outcomes, dtype=torch.float32),
        torch.tensor(td_targets, dtype=torch.float32),
    )


def _compute_loss(
    model: CarlsenMindNet,
    mg_t: torch.Tensor,
    eg_t: torch.Tensor,
    phase_t: torch.Tensor,
    outcome_t: torch.Tensor,
    td_t: torch.Tensor,
    huber: nn.SmoothL1Loss,
    anchor_coeff: float,
    tb_probs: torch.Tensor | None = None,
    tb_weights_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    pred_cp = model(mg_t, eg_t, phase_t)
    pred_prob = torch.sigmoid(pred_cp / model.texel_k).clamp(1e-5, 1.0 - 1e-5)

    texel_bce = F.binary_cross_entropy(pred_prob, outcome_t)
    texel_mse = F.mse_loss(pred_prob, outcome_t)
    texel_loss = 0.5 * texel_bce + 0.5 * texel_mse
    td_loss = huber(pred_prob, td_t)

    tb_loss = torch.tensor(0.0, dtype=torch.float32, device=mg_t.device)
    if tb_probs is not None and tb_weights_mask is not None and float(tb_weights_mask.sum().item()) > 0.0:
        pred_tb_prob = torch.sigmoid(model.tb_weights / 6.0).clamp(1e-5, 1.0 - 1e-5)
        per_tb = F.binary_cross_entropy(pred_tb_prob, tb_probs, reduction="none")
        tb_loss = torch.sum(per_tb * tb_weights_mask) / torch.sum(tb_weights_mask)

    denom_mg = torch.abs(model.prior_mg) + 15.0
    denom_eg = torch.abs(model.prior_eg) + 15.0
    anchor_linear = (
        torch.mean(((model.mg_weights - model.prior_mg) / denom_mg) ** 2)
        + torch.mean(((model.eg_weights - model.prior_eg) / denom_eg) ** 2)
    )
    anchor_mlp = torch.mean(model.mlp_fc1.weight ** 2) + torch.mean(model.mlp_fc2.weight ** 2)
    anchor_loss = anchor_coeff * (anchor_linear + 0.1 * anchor_mlp)

    total = texel_loss + 0.65 * td_loss + 0.25 * tb_loss + anchor_loss
    return total, {
        "total": float(total.item()),
        "texel": float(texel_loss.item()),
        "td": float(td_loss.item()),
        "tb": float(tb_loss.item()),
        "anchor": float(anchor_loss.item()),
    }


def _export_model(
    model: CarlsenMindNet,
    cur: dict[str, Any],
    mg_init: list[float],
    eg_init: list[float],
    mode: str,
    games_trained: int,
    pretrain_games: int,
    positions_count: int,
    steps_run: int,
    parts_before: dict[str, float],
    parts_after: dict[str, float],
    weights_path: Path,
    pt_path: Path,
    log_path: Path,
    device_name: str = "cuda",
    gpu_name: str = "",
    extra_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    model_cpu = model.to("cpu")
    new_mg = [round(float(x), 4) for x in model_cpu.mg_weights.detach().tolist()]
    new_eg = [round(float(x), 4) for x in model_cpu.eg_weights.detach().tolist()]
    new_tb = [round(float(x), 4) for x in model_cpu.tb_weights.detach().tolist()]

    deltas: list[dict[str, Any]] = []
    for i, name in enumerate(FEATURE_NAMES):
        dmg = round(new_mg[i] - mg_init[i], 4)
        deg = round(new_eg[i] - eg_init[i], 4)
        mag = max(abs(dmg), abs(deg))
        if mag > 1e-4:
            deltas.append({"feature": name, "delta_mg": dmg, "delta_eg": deg, "max_abs": round(mag, 4)})
    deltas.sort(key=lambda d: d["max_abs"], reverse=True)

    ver = read_engine_version(weights_path.parent / "VERSION")
    total_steps = int(cur.get("train_steps", 0)) + steps_run
    updated_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    updated_payload = {
        "version": ver,
        "games_trained": games_trained,
        "pretrain_games": pretrain_games,
        "total_games": int(pretrain_games) + int(games_trained),
        "train_steps": total_steps,
        "positions_trained": positions_count,
        "texel_k": model_cpu.texel_k,
        "device": device_name,
        "gpu_name": gpu_name,
        "updated_at": updated_at,
        "feature_names": list(FEATURE_NAMES),
        "mg_weights": {name: new_mg[i] for i, name in enumerate(FEATURE_NAMES)},
        "eg_weights": {name: new_eg[i] for i, name in enumerate(FEATURE_NAMES)},
        "tiebreaker_weights": {name: new_tb[i] for i, name in enumerate(TIEBREAKER_NAMES)},
        "mlp": {
            "enabled": True,
            "hidden": model_cpu.mlp_fc1.out_features,
            "scale_cp": model_cpu.scale_cp,
            "w1": [[round(float(v), 6) for v in row] for row in model_cpu.mlp_fc1.weight.detach().tolist()],
            "b1": [round(float(v), 6) for v in model_cpu.mlp_fc1.bias.detach().tolist()],
            "w2": [round(float(v), 6) for v in model_cpu.mlp_fc2.weight.detach().view(-1).tolist()],
            "b2": round(float(model_cpu.mlp_fc2.bias.detach().view(-1)[0].item()), 6),
        },
        "loss_before": round(parts_before["total"], 6),
        "loss_after": round(parts_after["total"], 6),
        "loss_before_raw": float(parts_before["total"]),
        "loss_after_raw": float(parts_after["total"]),
        "loss_parts_before": {k: round(v, 6) for k, v in parts_before.items()},
        "loss_parts_after": {k: round(v, 6) for k, v in parts_after.items()},
        "top_weight_deltas": deltas[:10],
        "wisdom_changelog": cur.get("wisdom_changelog", []),
    }
    if extra_fields:
        updated_payload.update(extra_fields)

    _atomic_write_text(weights_path, json.dumps(updated_payload, indent=2) + "\n")
    pt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": ver,
            "mode": mode,
            "device": device_name,
            "gpu_name": gpu_name,
            "model_state_dict": model_cpu.state_dict(),
            "games_trained": games_trained,
            "pretrain_games": pretrain_games,
            "train_steps": total_steps,
            "loss_before": parts_before["total"],
            "loss_after": parts_after["total"],
        },
        pt_path,
    )

    log_entry = {
        "timestamp": updated_at,
        "mode": mode,
        "version": ver,
        "device": device_name,
        "gpu_name": gpu_name,
        "kept": True,
        "pretrain_games": pretrain_games,
        "games_trained": games_trained,
        "total_games": int(pretrain_games) + int(games_trained),
        "positions": positions_count,
        "epochs": steps_run,
        "loss_before": updated_payload["loss_before"],
        "loss_after": updated_payload["loss_after"],
        "loss_before_raw": float(parts_before["total"]),
        "loss_after_raw": float(parts_after["total"]),
        "loss_delta": round(updated_payload["loss_after"] - updated_payload["loss_before"], 6),
        "top_weight_deltas": deltas[:6],
    }
    if extra_fields:
        for k in (
            "joint_loss_before",
            "joint_loss_after",
            "joint_loss_before_raw",
            "joint_loss_after_raw",
            "carlsen_loss_before",
            "carlsen_loss_after",
            "replay_positions",
            "carlsen_positions",
        ):
            if k in extra_fields:
                log_entry[k] = extra_fields[k]

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(log_entry) + "\n")

    out = {
        "trained": True,
        "kept": True,
        "mode": mode,
        "version": ver,
        "device": device_name,
        "gpu_name": gpu_name,
        "pretrain_games": pretrain_games,
        "games_trained": games_trained,
        "total_games": int(pretrain_games) + int(games_trained),
        "positions": positions_count,
        "epochs": steps_run,
        "loss_before": updated_payload["loss_before"],
        "loss_after": updated_payload["loss_after"],
        "loss_before_raw": float(parts_before["total"]),
        "loss_after_raw": float(parts_after["total"]),
        "loss_delta": log_entry["loss_delta"],
        "top_weight_deltas": deltas[:6],
    }
    if extra_fields:
        out.update(extra_fields)
    return out


def pretrain_from_carlsen(
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    pt_path: Path = DEFAULT_PT_PATH,
    log_path: Path = DEFAULT_LOG_PATH,
    batches_dir: Path = DEFAULT_BATCHES_DIR,
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    stats_path: Path = DEFAULT_STATS_PATH,
    max_games: int = 0,
    positions_per_game: int = 10,
    epochs: int = 400,
    lr_linear: float = 0.8,
    lr_mlp: float = 0.02,
    anchor_coeff: float = 0.03,
    include_batches: list[str] | None = None,
    require_mined_batches: bool = False,
    allow_cpu: bool = False,
    require_improvement: bool = True,
) -> dict[str, Any]:
    """Pre-train uci_carlsen_mind directly from imported Carlsen games + Bracket C stats on CUDA GPU."""
    device, gpu_name = _resolve_device(allow_cpu=allow_cpu)
    if device is None:
        return {
            "trained": False,
            "kept": False,
            "reason": CPU_DISABLED_REASON,
            "device": "cpu",
            "gpu_name": "",
        }

    existing = load_weights(weights_path) if weights_path.exists() else {}
    cur = default_weights_dict(stats_path)
    if existing.get("wisdom_changelog"):
        cur["wisdom_changelog"] = existing["wisdom_changelog"]
    texel_k = float(cur.get("texel_k", 400.0))
    mg_init = [float(cur["mg_weights"][n]) for n in FEATURE_NAMES]
    eg_init = [float(cur["eg_weights"][n]) for n in FEATURE_NAMES]
    tb_init = [float(cur["tiebreaker_weights"][n]) for n in TIEBREAKER_NAMES]

    mg_t, eg_t, phase_t, outcome_t, td_t, meta = build_carlsen_pretrain_tensors(
        batches_dir=batches_dir,
        corpus_path=corpus_path,
        max_games=max_games,
        positions_per_game=positions_per_game,
        texel_k=texel_k,
        include_batches=include_batches,
        require_mined_batches=require_mined_batches,
    )
    if mg_t.shape[0] == 0:
        return {"trained": False, "kept": False, "reason": "no_carlsen_positions", "meta": meta}

    tb_probs, tb_mask = _load_bracket_c_supervision(stats_path)
    torch.manual_seed(42)
    model = CarlsenMindNet(
        init_mg=mg_init,
        init_eg=eg_init,
        init_tb=tb_init,
        hidden=DEFAULT_MLP_HIDDEN,
        scale_cp=24.0,
        texel_k=texel_k,
    ).to(device)
    mg_t = mg_t.to(device)
    eg_t = eg_t.to(device)
    phase_t = phase_t.to(device)
    outcome_t = outcome_t.to(device)
    td_t = td_t.to(device)
    tb_probs = tb_probs.to(device)
    tb_mask = tb_mask.to(device)
    huber = nn.SmoothL1Loss(beta=0.05)

    with torch.no_grad():
        _, parts_before = _compute_loss(
            model, mg_t, eg_t, phase_t, outcome_t, td_t, huber, anchor_coeff, tb_probs, tb_mask
        )

    best_loss = float(parts_before["total"])
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    total_epochs = max(1, epochs)
    optimizer = torch.optim.AdamW(
        [
            {"params": [model.mg_weights, model.eg_weights], "lr": lr_linear, "weight_decay": 0.0},
            {"params": [model.tb_weights], "lr": 0.4, "weight_decay": 0.0},
            {"params": list(model.mlp_fc1.parameters()) + list(model.mlp_fc2.parameters()), "lr": lr_mlp, "weight_decay": 1e-4},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1e-4)

    steps_run = 0
    for _ in range(total_epochs):
        optimizer.zero_grad()
        loss_t, _ = _compute_loss(
            model, mg_t, eg_t, phase_t, outcome_t, td_t, huber, anchor_coeff, tb_probs, tb_mask
        )
        loss_t.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        _clamp_weights(model)
        scheduler.step()
        steps_run += 1
        with torch.no_grad():
            cur_loss_t, _ = _compute_loss(
                model, mg_t, eg_t, phase_t, outcome_t, td_t, huber, anchor_coeff, tb_probs, tb_mask
            )
            cur_val = float(cur_loss_t.item())
            if cur_val < best_loss:
                best_loss = cur_val
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    with torch.no_grad():
        _, parts_after = _compute_loss(
            model, mg_t, eg_t, phase_t, outcome_t, td_t, huber, anchor_coeff, tb_probs, tb_mask
        )

    if require_improvement and not (parts_after["total"] < parts_before["total"]):
        return {
            "trained": True,
            "kept": False,
            "reason": "loss_not_improved",
            "mode": "pretrain_carlsen",
            "device": str(device),
            "gpu_name": gpu_name,
            "pretrain_games": int(meta["games_used"]),
            "positions": int(mg_t.shape[0]),
            "epochs": steps_run,
            "loss_before": round(parts_before["total"], 6),
            "loss_after": round(parts_after["total"], 6),
            "loss_before_raw": float(parts_before["total"]),
            "loss_after_raw": float(parts_after["total"]),
            "meta": meta,
        }

    res = _export_model(
        model=model,
        cur=cur,
        mg_init=mg_init,
        eg_init=eg_init,
        mode="pretrain_carlsen",
        games_trained=0,
        pretrain_games=int(meta["games_used"]),
        positions_count=int(mg_t.shape[0]),
        steps_run=steps_run,
        parts_before=parts_before,
        parts_after=parts_after,
        weights_path=weights_path,
        pt_path=pt_path,
        log_path=log_path,
        device_name=str(device),
        gpu_name=gpu_name,
    )
    res["meta"] = meta
    return res


def train_weights(
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    pt_path: Path = DEFAULT_PT_PATH,
    replay_path: Path = DEFAULT_REPLAY_PATH,
    log_path: Path = DEFAULT_LOG_PATH,
    stats_path: Path = DEFAULT_STATS_PATH,
    epochs: int = 400,
    lr_linear: float = 0.5,
    lr_mlp: float = 0.02,
    anchor_coeff: float = 0.05,
    max_games: int = 0,
    allow_cpu: bool = False,
    require_improvement: bool = True,
) -> dict[str, Any]:
    """Incremental GPU self-improvement on all played tournament games."""
    cur = load_weights(weights_path)
    device, gpu_name = _resolve_device(allow_cpu=allow_cpu)
    if device is None:
        return {
            "trained": False,
            "kept": False,
            "reason": CPU_DISABLED_REASON,
            "device": "cpu",
            "gpu_name": "",
            "version": cur["version"],
        }

    prev_games_trained = int(cur.get("games_trained", 0))
    prev_pretrain_games = int(cur.get("pretrain_games", 0))
    games = load_replay_games(replay_path, max_games=max_games)
    if not games:
        if not weights_path.exists():
            _atomic_write_text(weights_path, json.dumps(cur, indent=2) + "\n")
        return {
            "trained": False,
            "kept": False,
            "reason": "no_replay_games",
            "device": str(device),
            "gpu_name": gpu_name,
            "games_in_buffer": 0,
            "version": cur["version"],
        }

    texel_k = float(cur.get("texel_k", 400.0))
    mg_init = [float(cur["mg_weights"][n]) for n in FEATURE_NAMES]
    eg_init = [float(cur["eg_weights"][n]) for n in FEATURE_NAMES]
    tb_init = [float(cur["tiebreaker_weights"][n]) for n in TIEBREAKER_NAMES]
    mlp_cfg = cur.get("mlp") or default_weights_dict()["mlp"]
    hidden = int(mlp_cfg.get("hidden", DEFAULT_MLP_HIDDEN))
    scale_cp = float(mlp_cfg.get("scale_cp", 24.0))

    model = CarlsenMindNet(
        init_mg=mg_init,
        init_eg=eg_init,
        init_tb=tb_init,
        prior_mg=DEFAULT_MG_WEIGHTS,
        prior_eg=DEFAULT_EG_WEIGHTS,
        hidden=hidden,
        scale_cp=scale_cp,
        texel_k=texel_k,
    )
    with torch.no_grad():
        if len(mlp_cfg.get("w1", [])) == hidden:
            model.mlp_fc1.weight.copy_(torch.tensor(mlp_cfg["w1"], dtype=torch.float32))
            model.mlp_fc1.bias.copy_(torch.tensor(mlp_cfg["b1"], dtype=torch.float32))
            model.mlp_fc2.weight.copy_(torch.tensor(mlp_cfg["w2"], dtype=torch.float32).view(1, hidden))
            model.mlp_fc2.bias.copy_(torch.tensor([float(mlp_cfg.get("b2", 0.0))], dtype=torch.float32))

    mg_t, eg_t, phase_t, outcome_t, td_t = build_replay_tensors(games, texel_k=texel_k)
    if mg_t.shape[0] == 0:
        return {
            "trained": False,
            "kept": False,
            "reason": "no_valid_positions",
            "device": str(device),
            "gpu_name": gpu_name,
            "games_in_buffer": len(games),
            "version": cur["version"],
        }

    tb_probs, tb_mask = _load_bracket_c_supervision(stats_path)
    model = model.to(device)
    mg_t = mg_t.to(device)
    eg_t = eg_t.to(device)
    phase_t = phase_t.to(device)
    outcome_t = outcome_t.to(device)
    td_t = td_t.to(device)
    tb_probs = tb_probs.to(device)
    tb_mask = tb_mask.to(device)
    huber = nn.SmoothL1Loss(beta=0.05)

    with torch.no_grad():
        _, parts_before = _compute_loss(
            model, mg_t, eg_t, phase_t, outcome_t, td_t, huber, anchor_coeff, tb_probs, tb_mask
        )

    best_loss = float(parts_before["total"])
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    with torch.no_grad():
        b2_abs = abs(float(model.mlp_fc2.bias.view(-1)[0].item()))
        w1_max = float(model.mlp_fc1.weight.abs().max().item())
        if b2_abs > 3.5 or w1_max < 0.005:
            nn.init.normal_(model.mlp_fc1.weight, mean=0.0, std=0.08)
            nn.init.zeros_(model.mlp_fc1.bias)
            nn.init.normal_(model.mlp_fc2.weight, mean=0.0, std=0.05)
            nn.init.zeros_(model.mlp_fc2.bias)

    total_epochs = max(1, epochs)
    optimizer = torch.optim.AdamW(
        [
            {"params": [model.mg_weights, model.eg_weights], "lr": lr_linear, "weight_decay": 0.0},
            {"params": [model.tb_weights], "lr": 0.25, "weight_decay": 0.0},
            {"params": list(model.mlp_fc1.parameters()) + list(model.mlp_fc2.parameters()), "lr": lr_mlp, "weight_decay": 1e-4},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1e-4)

    steps_run = 0
    for _ in range(total_epochs):
        optimizer.zero_grad()
        loss_t, _ = _compute_loss(
            model, mg_t, eg_t, phase_t, outcome_t, td_t, huber, anchor_coeff, tb_probs, tb_mask
        )
        loss_t.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        _clamp_weights(model)
        scheduler.step()
        steps_run += 1
        with torch.no_grad():
            cur_loss_t, _ = _compute_loss(
                model, mg_t, eg_t, phase_t, outcome_t, td_t, huber, anchor_coeff, tb_probs, tb_mask
            )
            cur_val = float(cur_loss_t.item())
            if cur_val < best_loss:
                best_loss = cur_val
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    with torch.no_grad():
        _, parts_after = _compute_loss(
            model, mg_t, eg_t, phase_t, outcome_t, td_t, huber, anchor_coeff, tb_probs, tb_mask
        )

    games_count = len(games)
    improved = parts_after["total"] < parts_before["total"]
    games_ok = games_count >= prev_games_trained
    kept = (improved and games_ok) if require_improvement else True

    if not kept:
        reject_reason = "games_count_decreased" if not games_ok else "loss_not_improved"
        return {
            "trained": True,
            "kept": False,
            "reason": reject_reason,
            "mode": "online_self_improve",
            "version": cur["version"],
            "device": str(device),
            "gpu_name": gpu_name,
            "pretrain_games": prev_pretrain_games,
            "games_trained": games_count,
            "prev_games_trained": prev_games_trained,
            "positions": int(mg_t.shape[0]),
            "epochs": steps_run,
            "loss_before": round(parts_before["total"], 6),
            "loss_after": round(parts_after["total"], 6),
            "loss_before_raw": float(parts_before["total"]),
            "loss_after_raw": float(parts_after["total"]),
            "loss_delta": round(parts_after["total"] - parts_before["total"], 6),
        }

    return _export_model(
        model=model,
        cur=cur,
        mg_init=mg_init,
        eg_init=eg_init,
        mode="online_self_improve",
        games_trained=games_count,
        pretrain_games=prev_pretrain_games,
        positions_count=int(mg_t.shape[0]),
        steps_run=steps_run,
        parts_before=parts_before,
        parts_after=parts_after,
        weights_path=weights_path,
        pt_path=pt_path,
        log_path=log_path,
        device_name=str(device),
        gpu_name=gpu_name,
    )


def train_joint_colab(
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    pt_path: Path = DEFAULT_PT_PATH,
    replay_path: Path = DEFAULT_REPLAY_PATH,
    log_path: Path = DEFAULT_LOG_PATH,
    stats_path: Path = DEFAULT_STATS_PATH,
    batches_dir: Path = DEFAULT_BATCHES_DIR,
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    max_carlsen_games: int = 0,
    max_replay_games: int = 0,
    positions_per_game: int = 10,
    epochs: int = 450,
    lr_linear: float = 0.8,
    lr_mlp: float = 0.025,
    anchor_coeff: float = 0.03,
    replay_weight: float = 0.5,
    allow_cpu: bool = False,
    require_improvement: bool = True,
) -> dict[str, Any]:
    """Joint Colab GPU training over ALL imported Carlsen games + ALL played tournament games.

    Evaluates the unmodified incoming weights.json on both replay and imported
    Carlsen tensors before any step, trains on CUDA GPU with CosineAnnealingLR
    and best-epoch checkpointing, and overwrites live weights ONLY if the trained
    model achieves strictly lower loss with equal or greater game counts.
    """
    cur = load_weights(weights_path)
    device, gpu_name = _resolve_device(allow_cpu=allow_cpu)
    if device is None:
        return {
            "trained": False,
            "kept": False,
            "reason": CPU_DISABLED_REASON,
            "device": "cpu",
            "gpu_name": "",
            "version": cur["version"],
        }

    prev_games_trained = int(cur.get("games_trained", 0))
    prev_pretrain_games = int(cur.get("pretrain_games", 0))
    prev_total_games = prev_games_trained + prev_pretrain_games

    texel_k = float(cur.get("texel_k", 400.0))
    mg_init = [float(cur["mg_weights"][n]) for n in FEATURE_NAMES]
    eg_init = [float(cur["eg_weights"][n]) for n in FEATURE_NAMES]
    tb_init = [float(cur["tiebreaker_weights"][n]) for n in TIEBREAKER_NAMES]
    mlp_cfg = cur.get("mlp") or default_weights_dict()["mlp"]
    hidden = int(mlp_cfg.get("hidden", DEFAULT_MLP_HIDDEN))
    scale_cp = float(mlp_cfg.get("scale_cp", 24.0))

    replay_games = load_replay_games(replay_path, max_games=max_replay_games)
    r_mg, r_eg, r_ph, r_out, r_td = build_replay_tensors(replay_games, texel_k=texel_k)
    has_replay = int(r_mg.shape[0]) > 0

    c_mg, c_eg, c_ph, c_out, c_td, corpus_meta = build_carlsen_pretrain_tensors(
        batches_dir=batches_dir,
        corpus_path=corpus_path,
        max_games=max_carlsen_games,
        positions_per_game=positions_per_game,
        texel_k=texel_k,
        require_mined_batches=False,
    )
    has_carlsen = int(c_mg.shape[0]) > 0

    if not has_replay and not has_carlsen:
        return {
            "trained": False,
            "kept": False,
            "reason": "no_training_positions",
            "device": str(device),
            "gpu_name": gpu_name,
            "version": cur["version"],
            "meta": corpus_meta,
        }

    model = CarlsenMindNet(
        init_mg=mg_init,
        init_eg=eg_init,
        init_tb=tb_init,
        prior_mg=DEFAULT_MG_WEIGHTS,
        prior_eg=DEFAULT_EG_WEIGHTS,
        hidden=hidden,
        scale_cp=scale_cp,
        texel_k=texel_k,
    )
    with torch.no_grad():
        if len(mlp_cfg.get("w1", [])) == hidden:
            model.mlp_fc1.weight.copy_(torch.tensor(mlp_cfg["w1"], dtype=torch.float32))
            model.mlp_fc1.bias.copy_(torch.tensor(mlp_cfg["b1"], dtype=torch.float32))
            model.mlp_fc2.weight.copy_(torch.tensor(mlp_cfg["w2"], dtype=torch.float32).view(1, hidden))
            model.mlp_fc2.bias.copy_(torch.tensor([float(mlp_cfg.get("b2", 0.0))], dtype=torch.float32))

    tb_probs, tb_mask = _load_bracket_c_supervision(stats_path)
    model = model.to(device)
    tb_probs = tb_probs.to(device)
    tb_mask = tb_mask.to(device)
    huber = nn.SmoothL1Loss(beta=0.05)

    if has_replay:
        r_mg = r_mg.to(device)
        r_eg = r_eg.to(device)
        r_ph = r_ph.to(device)
        r_out = r_out.to(device)
        r_td = r_td.to(device)
    if has_carlsen:
        c_mg = c_mg.to(device)
        c_eg = c_eg.to(device)
        c_ph = c_ph.to(device)
        c_out = c_out.to(device)
        c_td = c_td.to(device)

    rw = max(0.05, min(0.95, float(replay_weight)))

    def _eval_joint() -> tuple[torch.Tensor, float, dict[str, float] | None, dict[str, float] | None]:
        r_parts: dict[str, float] | None = None
        c_parts: dict[str, float] | None = None
        r_loss_t: torch.Tensor | None = None
        c_loss_t: torch.Tensor | None = None
        if has_replay:
            r_loss_t, r_parts = _compute_loss(
                model, r_mg, r_eg, r_ph, r_out, r_td, huber, anchor_coeff, tb_probs, tb_mask
            )
        if has_carlsen:
            c_loss_t, c_parts = _compute_loss(
                model, c_mg, c_eg, c_ph, c_out, c_td, huber, anchor_coeff, tb_probs, tb_mask
            )
        if r_loss_t is not None and c_loss_t is not None:
            joint_t = rw * r_loss_t + (1.0 - rw) * c_loss_t
        elif r_loss_t is not None:
            joint_t = r_loss_t
        else:
            assert c_loss_t is not None
            joint_t = c_loss_t
        return joint_t, float(joint_t.item()), r_parts, c_parts

    with torch.no_grad():
        _, baseline_joint, baseline_replay_parts, baseline_carlsen_parts = _eval_joint()

    baseline_replay_total = float(baseline_replay_parts["total"]) if baseline_replay_parts else baseline_joint
    best_joint = baseline_joint
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Un-saturate collapsed MLP branch (e.g. |b2| > 3.5 -> tanh saturation) while keeping linear weights
    with torch.no_grad():
        b2_abs = abs(float(model.mlp_fc2.bias.view(-1)[0].item()))
        w1_max = float(model.mlp_fc1.weight.abs().max().item())
        if b2_abs > 3.5 or w1_max < 0.005:
            torch.manual_seed(42)
            nn.init.normal_(model.mlp_fc1.weight, mean=0.0, std=0.08)
            nn.init.zeros_(model.mlp_fc1.bias)
            nn.init.normal_(model.mlp_fc2.weight, mean=0.0, std=0.05)
            nn.init.zeros_(model.mlp_fc2.bias)

    total_epochs = max(1, epochs)
    optimizer = torch.optim.AdamW(
        [
            {"params": [model.mg_weights, model.eg_weights], "lr": lr_linear, "weight_decay": 0.0},
            {"params": [model.tb_weights], "lr": 0.35, "weight_decay": 0.0},
            {"params": list(model.mlp_fc1.parameters()) + list(model.mlp_fc2.parameters()), "lr": lr_mlp, "weight_decay": 1e-4},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1e-4)

    steps_run = 0
    for _ in range(total_epochs):
        optimizer.zero_grad()
        joint_t, _, _, _ = _eval_joint()
        joint_t.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        _clamp_weights(model)
        scheduler.step()
        steps_run += 1
        with torch.no_grad():
            _, cur_joint, cur_r_parts, _ = _eval_joint()
            replay_ok = (not has_replay) or (cur_r_parts is not None and cur_r_parts["total"] < baseline_replay_total)
            if cur_joint < best_joint and replay_ok:
                best_joint = cur_joint
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    with torch.no_grad():
        _, after_joint, after_replay_parts, after_carlsen_parts = _eval_joint()

    replay_games_count = len(replay_games) if has_replay else prev_games_trained
    carlsen_games_count = int(corpus_meta.get("games_used", 0)) if has_carlsen else prev_pretrain_games
    total_games = replay_games_count + carlsen_games_count

    improved_joint = after_joint < baseline_joint
    improved_replay = (
        (after_replay_parts is not None and baseline_replay_parts is not None and after_replay_parts["total"] < baseline_replay_parts["total"])
        if has_replay
        else True
    )
    games_ok = (replay_games_count >= prev_games_trained) and (total_games >= prev_total_games)
    kept = (improved_joint and improved_replay and games_ok) if require_improvement else True

    primary_before = baseline_replay_parts if baseline_replay_parts is not None else (baseline_carlsen_parts or {"total": baseline_joint})
    primary_after = after_replay_parts if after_replay_parts is not None else (after_carlsen_parts or {"total": after_joint})
    total_positions = int(r_mg.shape[0]) + int(c_mg.shape[0])

    extra_fields: dict[str, Any] = {
        "joint_loss_before": round(baseline_joint, 6),
        "joint_loss_after": round(after_joint, 6),
        "joint_loss_before_raw": float(baseline_joint),
        "joint_loss_after_raw": float(after_joint),
        "joint_loss_delta": round(after_joint - baseline_joint, 6),
        "replay_positions": int(r_mg.shape[0]),
        "carlsen_positions": int(c_mg.shape[0]),
    }
    if baseline_carlsen_parts is not None and after_carlsen_parts is not None:
        extra_fields["carlsen_loss_before"] = round(baseline_carlsen_parts["total"], 6)
        extra_fields["carlsen_loss_after"] = round(after_carlsen_parts["total"], 6)
        extra_fields["carlsen_loss_delta"] = round(after_carlsen_parts["total"] - baseline_carlsen_parts["total"], 6)

    if not kept:
        if not games_ok:
            reject_reason = "games_count_decreased"
        elif not improved_replay:
            reject_reason = "replay_loss_not_improved"
        else:
            reject_reason = "joint_loss_not_improved"
        return {
            "trained": True,
            "kept": False,
            "reason": reject_reason,
            "mode": "colab_joint_gpu",
            "version": cur["version"],
            "device": str(device),
            "gpu_name": gpu_name,
            "pretrain_games": carlsen_games_count,
            "prev_pretrain_games": prev_pretrain_games,
            "games_trained": replay_games_count,
            "prev_games_trained": prev_games_trained,
            "total_games": total_games,
            "positions": total_positions,
            "epochs": steps_run,
            "loss_before": round(primary_before["total"], 6),
            "loss_after": round(primary_after["total"], 6),
            "loss_before_raw": float(primary_before["total"]),
            "loss_after_raw": float(primary_after["total"]),
            "loss_delta": round(primary_after["total"] - primary_before["total"], 6),
            **extra_fields,
            "meta": corpus_meta,
        }

    res = _export_model(
        model=model,
        cur=cur,
        mg_init=mg_init,
        eg_init=eg_init,
        mode="colab_joint_gpu",
        games_trained=replay_games_count,
        pretrain_games=carlsen_games_count,
        positions_count=total_positions,
        steps_run=steps_run,
        parts_before=primary_before,
        parts_after=primary_after,
        weights_path=weights_path,
        pt_path=pt_path,
        log_path=log_path,
        device_name=str(device),
        gpu_name=gpu_name,
        extra_fields=extra_fields,
    )
    res["prev_games_trained"] = prev_games_trained
    res["prev_pretrain_games"] = prev_pretrain_games
    res["meta"] = corpus_meta
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PyTorch GPU trainer and self-improver for uci_carlsen_mind")
    parser.add_argument("--pretrain-carlsen", action="store_true", help="Pre-train from imported Carlsen games on GPU")
    parser.add_argument("--joint-train", action="store_true", help="Joint GPU training over all imported Carlsen games + all played replay games")
    parser.add_argument("--train", action="store_true", help="Online GPU self-improvement on replay_buffer.jsonl")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH)
    parser.add_argument("--pt", type=Path, default=DEFAULT_PT_PATH)
    parser.add_argument("--replay", type=Path, default=DEFAULT_REPLAY_PATH)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--stats", type=Path, default=DEFAULT_STATS_PATH)
    parser.add_argument("--batches-dir", type=Path, default=DEFAULT_BATCHES_DIR)
    parser.add_argument(
        "--include-batches",
        type=str,
        default=None,
        help="Optional comma-separated batch stems (e.g. batch_01_childhood,batch_02_rising_gm,batch_03_lichess,batch_04_peak_wcc_otb,batch_05_modern_otb)",
    )
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    parser.add_argument("--max-games", type=int, default=0, help="Max games (0 = all available games)")
    parser.add_argument("--positions-per-game", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr-linear", type=float, default=None)
    parser.add_argument("--lr-mlp", type=float, default=None)
    parser.add_argument("--anchor", type=float, default=None)
    parser.add_argument("--replay-weight", type=float, default=0.5)
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Explicitly allow CPU fallback (disabled by default so training runs on Colab GPU)",
    )
    parser.add_argument("--no-require-improvement", action="store_true", help="Write weights even if loss did not drop")
    args = parser.parse_args(argv)

    if args.joint_train:
        result = train_joint_colab(
            weights_path=args.weights,
            pt_path=args.pt,
            replay_path=args.replay,
            log_path=args.log,
            stats_path=args.stats,
            batches_dir=args.batches_dir,
            corpus_path=args.corpus,
            max_carlsen_games=args.max_games,
            max_replay_games=0,
            positions_per_game=args.positions_per_game,
            epochs=args.epochs if args.epochs is not None else 450,
            lr_linear=args.lr_linear if args.lr_linear is not None else 0.8,
            lr_mlp=args.lr_mlp if args.lr_mlp is not None else 0.025,
            anchor_coeff=args.anchor if args.anchor is not None else 0.03,
            replay_weight=args.replay_weight,
            allow_cpu=args.allow_cpu,
            require_improvement=not args.no_require_improvement,
        )
        print(json.dumps(result, indent=2))
        return 2 if result.get("reason") == CPU_DISABLED_REASON else 0

    if args.pretrain_carlsen:
        inc_list = [s.strip() for s in args.include_batches.split(",") if s.strip()] if args.include_batches else None
        result = pretrain_from_carlsen(
            weights_path=args.weights,
            pt_path=args.pt,
            log_path=args.log,
            batches_dir=args.batches_dir,
            corpus_path=args.corpus,
            stats_path=args.stats,
            max_games=args.max_games,
            positions_per_game=args.positions_per_game,
            epochs=args.epochs if args.epochs is not None else 400,
            lr_linear=args.lr_linear if args.lr_linear is not None else 0.8,
            lr_mlp=args.lr_mlp if args.lr_mlp is not None else 0.02,
            anchor_coeff=args.anchor if args.anchor is not None else 0.03,
            include_batches=inc_list,
            allow_cpu=args.allow_cpu,
            require_improvement=not args.no_require_improvement,
        )
        print(json.dumps(result, indent=2))
        return 2 if result.get("reason") == CPU_DISABLED_REASON else 0

    result = train_weights(
        weights_path=args.weights,
        pt_path=args.pt,
        replay_path=args.replay,
        log_path=args.log,
        stats_path=args.stats,
        epochs=args.epochs if args.epochs is not None else 400,
        lr_linear=args.lr_linear if args.lr_linear is not None else 0.5,
        lr_mlp=args.lr_mlp if args.lr_mlp is not None else 0.02,
        anchor_coeff=args.anchor if args.anchor is not None else 0.05,
        max_games=args.max_games,
        allow_cpu=args.allow_cpu,
        require_improvement=not args.no_require_improvement,
    )
    print(json.dumps(result, indent=2))
    return 2 if result.get("reason") == CPU_DISABLED_REASON else 0


if __name__ == "__main__":
    raise SystemExit(main())
