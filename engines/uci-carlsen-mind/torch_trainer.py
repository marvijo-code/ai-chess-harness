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
import io
import json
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

EVAL_COMMENT_RE = re.compile(r"\[%eval\s+([#+-]?[\d.]+)\]")
CLK_COMMENT_RE = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")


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
        mg_dot = torch.sum(mg_feat * self.mg_weights, dim=-1)
        eg_dot = torch.sum(eg_feat * self.eg_weights, dim=-1)
        linear_cp = (1.0 - phase) * mg_dot + phase * eg_dot

        blended = ((1.0 - phase).unsqueeze(-1) * mg_feat + phase.unsqueeze(-1) * eg_feat) / self.scales
        h = F.silu(self.mlp_fc1(blended))
        residual_cp = self.scale_cp * torch.tanh(self.mlp_fc2(h).squeeze(-1))
        return linear_cp + residual_cp


def _clamp_weights(model: CarlsenMindNet) -> None:
    """Keep material within +/-15% of base and positional weights bounded by feature scale."""
    with torch.no_grad():
        for idx in range(5):
            p_mg = float(DEFAULT_MG_WEIGHTS[idx])
            p_eg = float(DEFAULT_EG_WEIGHTS[idx])
            model.mg_weights[idx].clamp_(p_mg * 0.85, p_mg * 1.15)
            model.eg_weights[idx].clamp_(p_eg * 0.85, p_eg * 1.15)
        for idx in range(5, NUM_FEATURES):
            # Cap each non-material weight inversely by its feature scale so no single
            # positional heuristic can outweigh a whole minor piece (~300 cp)
            cap = max(4.0, min(35.0, 55.0 / max(1.0, float(FEATURE_SCALES[idx]))))
            model.mg_weights[idx].clamp_(-cap, cap)
            model.eg_weights[idx].clamp_(-cap, cap)
        model.tb_weights.clamp_(-14.0, 14.0)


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


def _load_mined_batch_game_ids(batches_dir: Path) -> tuple[set[str], list[str]]:
    cache_dir = batches_dir / "cache"
    ids: set[str] = set()
    used_files: list[str] = []
    if not cache_dir.exists():
        return ids, used_files
    for p in sorted(cache_dir.glob("batch_*.games.jsonl")):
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
                        ids.add(str(gid))
                        count_in_file += 1
        except OSError:
            continue
        if count_in_file > 0:
            used_files.append(p.name)
    return ids, used_files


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
    max_games: int = 900,
    positions_per_game: int = 8,
    texel_k: float = 400.0,
    td_lambda: float = 0.70,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Extract real Carlsen positions from mined batch caches joined with corpus PGNs."""
    mined_ids, used_files = _load_mined_batch_game_ids(batches_dir)
    if not corpus_path.exists() or not mined_ids:
        empty = torch.zeros((0, NUM_FEATURES), dtype=torch.float32)
        empty1 = torch.zeros((0,), dtype=torch.float32)
        return empty, empty, empty1, empty1, empty1, {"games_used": 0, "used_files": used_files}

    # Select balanced sample across mined batches (include childhood classical + lichess games)
    selected_records: list[dict[str, Any]] = []
    childhood_records: list[dict[str, Any]] = []
    other_records: list[dict[str, Any]] = []

    with corpus_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            gid = str(rec.get("game_id", ""))
            if gid not in mined_ids:
                continue
            if rec.get("era") == "childhood_2000_2004":
                childhood_records.append(rec)
            else:
                other_records.append(rec)

    # Keep all childhood games up to half budget, fill rest evenly from other mined games
    c_cap = min(len(childhood_records), max_games // 2)
    selected_records.extend(childhood_records[:c_cap])
    rem = max(0, max_games - len(selected_records))
    if rem > 0 and other_records:
        step = max(1, len(other_records) // rem)
        selected_records.extend(other_records[::step][:rem])

    mg_rows: list[list[float]] = []
    eg_rows: list[list[float]] = []
    phases: list[float] = []
    outcomes: list[float] = []
    td_targets: list[float] = []
    games_parsed = 0

    for rec in selected_records:
        pgn_txt = rec.get("pgn")
        if not pgn_txt:
            continue
        res_str = str(rec.get("result", "1/2-1/2"))
        if res_str == "1-0":
            z = 1.0
        elif res_str == "0-1":
            z = 0.0
        else:
            z = 0.5

        game = chess.pgn.read_game(io.StringIO(pgn_txt))
        if game is None:
            continue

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
            continue

        games_parsed += 1
        # Evenly sample up to positions_per_game plies along the trajectory
        n = len(plies_data)
        if n <= positions_per_game:
            sampled = plies_data
        else:
            stride = (n - 1) / float(positions_per_game - 1)
            sampled = [plies_data[int(round(k * stride))] for k in range(positions_per_game)]

        # Build TD(lambda) targets along sampled trajectory
        m = len(sampled)
        eval_probs: list[float] = []
        for _, ev_cp, _ in sampled:
            if ev_cp is not None:
                p_ev = float(torch.sigmoid(torch.tensor(ev_cp / texel_k)).item())
            else:
                p_ev = z
            eval_probs.append(p_ev)

        g_vals = [0.0] * m
        g_vals[m - 1] = z
        for t in range(m - 2, -1, -1):
            g_vals[t] = (1.0 - td_lambda) * eval_probs[t + 1] + td_lambda * g_vals[t + 1]

        for t, (b_snap, _, ratio) in enumerate(sampled):
            mg_v, eg_v, ph = extract_features(b_snap, opponent_time_ratio=ratio)
            mg_rows.append(mg_v)
            eg_rows.append(eg_v)
            phases.append(ph)
            outcomes.append(z)
            td_targets.append(g_vals[t])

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
            "total_mined_ids_available": len(mined_ids),
        },
    )


def load_replay_games(replay_path: Path, max_games: int = 200) -> list[dict[str, Any]]:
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
            v_s = float(torch.sigmoid(torch.tensor(cp_clamped / texel_k)).item())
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

    tb_loss = torch.tensor(0.0, dtype=torch.float32)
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
) -> dict[str, Any]:
    new_mg = [round(float(x), 4) for x in model.mg_weights.detach().tolist()]
    new_eg = [round(float(x), 4) for x in model.eg_weights.detach().tolist()]
    new_tb = [round(float(x), 4) for x in model.tb_weights.detach().tolist()]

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
        "train_steps": total_steps,
        "positions_trained": positions_count,
        "texel_k": model.texel_k,
        "updated_at": updated_at,
        "feature_names": list(FEATURE_NAMES),
        "mg_weights": {name: new_mg[i] for i, name in enumerate(FEATURE_NAMES)},
        "eg_weights": {name: new_eg[i] for i, name in enumerate(FEATURE_NAMES)},
        "tiebreaker_weights": {name: new_tb[i] for i, name in enumerate(TIEBREAKER_NAMES)},
        "mlp": {
            "enabled": True,
            "hidden": model.mlp_fc1.out_features,
            "scale_cp": model.scale_cp,
            "w1": [[round(float(v), 6) for v in row] for row in model.mlp_fc1.weight.detach().tolist()],
            "b1": [round(float(v), 6) for v in model.mlp_fc1.bias.detach().tolist()],
            "w2": [round(float(v), 6) for v in model.mlp_fc2.weight.detach().view(-1).tolist()],
            "b2": round(float(model.mlp_fc2.bias.detach().view(-1)[0].item()), 6),
        },
        "loss_before": round(parts_before["total"], 6),
        "loss_after": round(parts_after["total"], 6),
        "loss_parts_before": {k: round(v, 6) for k, v in parts_before.items()},
        "loss_parts_after": {k: round(v, 6) for k, v in parts_after.items()},
        "top_weight_deltas": deltas[:10],
        "wisdom_changelog": cur.get("wisdom_changelog", []),
    }

    _atomic_write_text(weights_path, json.dumps(updated_payload, indent=2) + "\n")
    pt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": ver,
            "mode": mode,
            "model_state_dict": model.state_dict(),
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
        "pretrain_games": pretrain_games,
        "games_trained": games_trained,
        "positions": positions_count,
        "epochs": steps_run,
        "loss_before": updated_payload["loss_before"],
        "loss_after": updated_payload["loss_after"],
        "loss_delta": round(updated_payload["loss_after"] - updated_payload["loss_before"], 6),
        "top_weight_deltas": deltas[:6],
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(log_entry) + "\n")

    return {
        "trained": True,
        "mode": mode,
        "version": ver,
        "pretrain_games": pretrain_games,
        "games_trained": games_trained,
        "positions": positions_count,
        "epochs": steps_run,
        "loss_before": updated_payload["loss_before"],
        "loss_after": updated_payload["loss_after"],
        "loss_delta": log_entry["loss_delta"],
        "top_weight_deltas": deltas[:6],
    }


def pretrain_from_carlsen(
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    pt_path: Path = DEFAULT_PT_PATH,
    log_path: Path = DEFAULT_LOG_PATH,
    batches_dir: Path = DEFAULT_BATCHES_DIR,
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    stats_path: Path = DEFAULT_STATS_PATH,
    max_games: int = 900,
    positions_per_game: int = 8,
    epochs: int = 60,
    lr_linear: float = 1.2,
    lr_mlp: float = 0.02,
    anchor_coeff: float = 0.04,
) -> dict[str, Any]:
    """Pre-train uci_carlsen_mind directly from real mined Carlsen games + Bracket C stats."""
    cur = default_weights_dict(stats_path)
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
    )
    if mg_t.shape[0] == 0:
        return {"trained": False, "reason": "no_carlsen_positions", "meta": meta}

    tb_probs, tb_mask = _load_bracket_c_supervision(stats_path)
    torch.manual_seed(42)
    model = CarlsenMindNet(
        init_mg=mg_init,
        init_eg=eg_init,
        init_tb=tb_init,
        hidden=DEFAULT_MLP_HIDDEN,
        scale_cp=24.0,
        texel_k=texel_k,
    )
    huber = nn.SmoothL1Loss(beta=0.05)

    with torch.no_grad():
        _, parts_before = _compute_loss(
            model, mg_t, eg_t, phase_t, outcome_t, td_t, huber, anchor_coeff, tb_probs, tb_mask
        )

    optimizer = torch.optim.AdamW(
        [
            {"params": [model.mg_weights, model.eg_weights], "lr": lr_linear, "weight_decay": 0.0},
            {"params": [model.tb_weights], "lr": 0.4, "weight_decay": 0.0},
            {"params": list(model.mlp_fc1.parameters()) + list(model.mlp_fc2.parameters()), "lr": lr_mlp, "weight_decay": 1e-4},
        ]
    )

    steps_run = 0
    for _ in range(max(1, epochs)):
        optimizer.zero_grad()
        loss_t, _ = _compute_loss(
            model, mg_t, eg_t, phase_t, outcome_t, td_t, huber, anchor_coeff, tb_probs, tb_mask
        )
        loss_t.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        _clamp_weights(model)
        steps_run += 1

    with torch.no_grad():
        _, parts_after = _compute_loss(
            model, mg_t, eg_t, phase_t, outcome_t, td_t, huber, anchor_coeff, tb_probs, tb_mask
        )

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
    )
    res["meta"] = meta
    return res


def train_weights(
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    pt_path: Path = DEFAULT_PT_PATH,
    replay_path: Path = DEFAULT_REPLAY_PATH,
    log_path: Path = DEFAULT_LOG_PATH,
    stats_path: Path = DEFAULT_STATS_PATH,
    epochs: int = 20,
    lr_linear: float = 0.25,
    lr_mlp: float = 0.01,
    anchor_coeff: float = 0.12,
    max_games: int = 200,
) -> dict[str, Any]:
    """Incremental online self-improvement on played tournament games."""
    cur = load_weights(weights_path)
    games = load_replay_games(replay_path, max_games=max_games)
    if not games:
        if not weights_path.exists():
            _atomic_write_text(weights_path, json.dumps(cur, indent=2) + "\n")
        return {
            "trained": False,
            "reason": "no_replay_games",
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
        prior_mg=mg_init,
        prior_eg=eg_init,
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
            "reason": "no_valid_positions",
            "games_in_buffer": len(games),
            "version": cur["version"],
        }

    tb_probs, tb_mask = _load_bracket_c_supervision(stats_path)
    huber = nn.SmoothL1Loss(beta=0.05)

    with torch.no_grad():
        _, parts_before = _compute_loss(
            model, mg_t, eg_t, phase_t, outcome_t, td_t, huber, anchor_coeff, tb_probs, tb_mask
        )

    # 1. Material + positional weights use modest lr so single games never cause wild swings
    optimizer = torch.optim.AdamW(
        [
            {"params": [model.mg_weights, model.eg_weights], "lr": lr_linear, "weight_decay": 0.0},
            {"params": [model.tb_weights], "lr": 0.15, "weight_decay": 0.0},
            {"params": list(model.mlp_fc1.parameters()) + list(model.mlp_fc2.parameters()), "lr": lr_mlp, "weight_decay": 1e-4},
        ]
    )

    steps_run = 0
    for _ in range(max(1, epochs)):
        optimizer.zero_grad()
        loss_t, _ = _compute_loss(
            model, mg_t, eg_t, phase_t, outcome_t, td_t, huber, anchor_coeff, tb_probs, tb_mask
        )
        loss_t.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        _clamp_weights(model)
        steps_run += 1

    with torch.no_grad():
        _, parts_after = _compute_loss(
            model, mg_t, eg_t, phase_t, outcome_t, td_t, huber, anchor_coeff, tb_probs, tb_mask
        )

    return _export_model(
        model=model,
        cur=cur,
        mg_init=mg_init,
        eg_init=eg_init,
        mode="online_self_improve",
        games_trained=len(games),
        pretrain_games=int(cur.get("pretrain_games", 0)),
        positions_count=int(mg_t.shape[0]),
        steps_run=steps_run,
        parts_before=parts_before,
        parts_after=parts_after,
        weights_path=weights_path,
        pt_path=pt_path,
        log_path=log_path,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PyTorch pre-trainer and self-improver for uci_carlsen_mind")
    parser.add_argument("--pretrain-carlsen", action="store_true", help="Pre-train from mined Carlsen batches")
    parser.add_argument("--train", action="store_true", help="Online self-improvement on replay_buffer.jsonl")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH)
    parser.add_argument("--pt", type=Path, default=DEFAULT_PT_PATH)
    parser.add_argument("--replay", type=Path, default=DEFAULT_REPLAY_PATH)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--stats", type=Path, default=DEFAULT_STATS_PATH)
    parser.add_argument("--batches-dir", type=Path, default=DEFAULT_BATCHES_DIR)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    parser.add_argument("--max-games", type=int, default=900)
    parser.add_argument("--positions-per-game", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr-linear", type=float, default=None)
    parser.add_argument("--lr-mlp", type=float, default=None)
    parser.add_argument("--anchor", type=float, default=None)
    args = parser.parse_args(argv)

    if args.pretrain_carlsen:
        result = pretrain_from_carlsen(
            weights_path=args.weights,
            pt_path=args.pt,
            log_path=args.log,
            batches_dir=args.batches_dir,
            corpus_path=args.corpus,
            stats_path=args.stats,
            max_games=args.max_games,
            positions_per_game=args.positions_per_game,
            epochs=args.epochs if args.epochs is not None else 60,
            lr_linear=args.lr_linear if args.lr_linear is not None else 1.2,
            lr_mlp=args.lr_mlp if args.lr_mlp is not None else 0.02,
            anchor_coeff=args.anchor if args.anchor is not None else 0.04,
        )
        print(json.dumps(result, indent=2))
        return 0

    result = train_weights(
        weights_path=args.weights,
        pt_path=args.pt,
        replay_path=args.replay,
        log_path=args.log,
        stats_path=args.stats,
        epochs=args.epochs if args.epochs is not None else 20,
        lr_linear=args.lr_linear if args.lr_linear is not None else 0.25,
        lr_mlp=args.lr_mlp if args.lr_mlp is not None else 0.01,
        anchor_coeff=args.anchor if args.anchor is not None else 0.12,
        max_games=min(200, args.max_games),
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
