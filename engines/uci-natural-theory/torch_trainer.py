"""PyTorch self-improvement trainer for uci_natural_theory.

Trains tapered MG/EG feature weights and a residual 2-layer Watson interaction
MLP from played game trajectories in replay_buffer.jsonl using AdamW, gradient
clipping, Texel sigmoid outcome loss, TD(lambda) SmoothL1Loss bootstrapping, and
L2 anchor regularization toward the classical chess prior.

Exports updated weights atomically to weights.json so the UCI engine never needs
to import torch at startup or during search.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ENGINE_DIR = Path(__file__).resolve().parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from theory_features import (  # noqa: E402
    DEFAULT_EG_WEIGHTS,
    DEFAULT_MG_WEIGHTS,
    DEFAULT_MLP_HIDDEN,
    FEATURE_NAMES,
    FEATURE_SCALES,
    NUM_FEATURES,
    default_weights_dict,
    load_weights,
)

DEFAULT_WEIGHTS_PATH = ENGINE_DIR / "weights.json"
DEFAULT_PT_PATH = ENGINE_DIR / "weights.pt"
DEFAULT_REPLAY_PATH = ENGINE_DIR / "replay_buffer.jsonl"
DEFAULT_LOG_PATH = ENGINE_DIR / "training_log.jsonl"

CPU_DISABLED_REASON = "cpu_training_disabled_use_colab_gpu"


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


class NaturalTheoryNet(nn.Module):
    """Tapered MG/EG linear evaluation + bounded Watson Rule-Independence MLP."""

    def __init__(
        self,
        init_mg: list[float],
        init_eg: list[float],
        hidden: int = DEFAULT_MLP_HIDDEN,
        scale_cp: float = 25.0,
        texel_k: float = 400.0,
    ) -> None:
        super().__init__()
        self.mg_weights = nn.Parameter(torch.tensor(init_mg, dtype=torch.float32))
        self.eg_weights = nn.Parameter(torch.tensor(init_eg, dtype=torch.float32))
        self.mlp_fc1 = nn.Linear(NUM_FEATURES, hidden)
        self.mlp_fc2 = nn.Linear(hidden, 1)
        self.scale_cp = float(scale_cp)
        self.texel_k = float(texel_k)

        nn.init.normal_(self.mlp_fc1.weight, mean=0.0, std=0.04)
        nn.init.zeros_(self.mlp_fc1.bias)
        nn.init.zeros_(self.mlp_fc2.weight)
        nn.init.zeros_(self.mlp_fc2.bias)

        self.register_buffer("scales", torch.tensor(FEATURE_SCALES, dtype=torch.float32))
        self.register_buffer("prior_mg", torch.tensor(DEFAULT_MG_WEIGHTS, dtype=torch.float32))
        self.register_buffer("prior_eg", torch.tensor(DEFAULT_EG_WEIGHTS, dtype=torch.float32))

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


def build_training_tensors(
    games: list[dict[str, Any]],
    texel_k: float = 400.0,
    td_lambda: float = 0.70,
    gamma: float = 0.99,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build batched tensors and TD(lambda) targets across all game trajectories."""
    mg_rows: list[list[float]] = []
    eg_rows: list[list[float]] = []
    phases: list[float] = []
    outcomes: list[float] = []
    td_targets: list[float] = []

    for game in games:
        z = _outcome_white(game)
        positions = game["positions"]
        n = len(positions)
        if n == 0:
            continue

        # Search probabilities from engine's own search_cp_white along trajectory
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


def _clamp_weights(model: NaturalTheoryNet) -> None:
    """Keep material within +/-20% of classical prior and positional weights bounded."""
    with torch.no_grad():
        for idx in range(5):  # mat_pawn .. mat_queen
            p_mg = float(model.prior_mg[idx].item())
            p_eg = float(model.prior_eg[idx].item())
            model.mg_weights[idx].clamp_(p_mg * 0.80, p_mg * 1.20)
            model.eg_weights[idx].clamp_(p_eg * 0.80, p_eg * 1.20)
        for idx in range(5, NUM_FEATURES):
            model.mg_weights[idx].clamp_(-160.0, 160.0)
            model.eg_weights[idx].clamp_(-160.0, 160.0)


def _compute_loss(
    model: NaturalTheoryNet,
    mg_t: torch.Tensor,
    eg_t: torch.Tensor,
    phase_t: torch.Tensor,
    outcome_t: torch.Tensor,
    td_t: torch.Tensor,
    huber: nn.SmoothL1Loss,
    anchor_coeff: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    pred_cp = model(mg_t, eg_t, phase_t)
    pred_prob = torch.sigmoid(pred_cp / model.texel_k).clamp(1e-5, 1.0 - 1e-5)

    texel_bce = F.binary_cross_entropy(pred_prob, outcome_t)
    texel_mse = F.mse_loss(pred_prob, outcome_t)
    texel_loss = 0.5 * texel_bce + 0.5 * texel_mse

    td_loss = huber(pred_prob, td_t)

    # Prior anchor scaled by abs(prior) + 15.0 so material and positional priors normalize fairly
    denom_mg = torch.abs(model.prior_mg) + 15.0
    denom_eg = torch.abs(model.prior_eg) + 15.0
    anchor_linear = (
        torch.mean(((model.mg_weights - model.prior_mg) / denom_mg) ** 2)
        + torch.mean(((model.eg_weights - model.prior_eg) / denom_eg) ** 2)
    )
    anchor_mlp = torch.mean(model.mlp_fc1.weight ** 2) + torch.mean(model.mlp_fc2.weight ** 2)
    anchor_loss = anchor_coeff * (anchor_linear + 0.1 * anchor_mlp)

    total = texel_loss + 0.65 * td_loss + anchor_loss
    return total, {
        "total": float(total.item()),
        "texel": float(texel_loss.item()),
        "td": float(td_loss.item()),
        "anchor": float(anchor_loss.item()),
    }


def train_weights(
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    pt_path: Path = DEFAULT_PT_PATH,
    replay_path: Path = DEFAULT_REPLAY_PATH,
    log_path: Path = DEFAULT_LOG_PATH,
    epochs: int = 400,
    lr_linear: float = 0.9,
    lr_mlp: float = 0.015,
    anchor_coeff: float = 0.05,
    max_games: int = 0,
    allow_cpu: bool = False,
    require_improvement: bool = True,
) -> dict[str, Any]:
    """Run one PyTorch GPU self-improvement pass and atomically save weights.json if improved."""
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
    games = load_replay_games(replay_path, max_games=max_games)
    if not games:
        if not weights_path.exists():
            _atomic_write_text(weights_path, json.dumps(cur, indent=2))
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
    mlp_cfg = cur.get("mlp") or default_weights_dict()["mlp"]
    hidden = int(mlp_cfg.get("hidden", DEFAULT_MLP_HIDDEN))
    scale_cp = float(mlp_cfg.get("scale_cp", 25.0))

    model = NaturalTheoryNet(
        init_mg=mg_init,
        init_eg=eg_init,
        hidden=hidden,
        scale_cp=scale_cp,
        texel_k=texel_k,
    )
    # Restore existing MLP weights when dimensions match
    with torch.no_grad():
        if len(mlp_cfg.get("w1", [])) == hidden:
            model.mlp_fc1.weight.copy_(torch.tensor(mlp_cfg["w1"], dtype=torch.float32))
            model.mlp_fc1.bias.copy_(torch.tensor(mlp_cfg["b1"], dtype=torch.float32))
            model.mlp_fc2.weight.copy_(torch.tensor(mlp_cfg["w2"], dtype=torch.float32).view(1, hidden))
            model.mlp_fc2.bias.copy_(torch.tensor([float(mlp_cfg.get("b2", 0.0))], dtype=torch.float32))

    mg_t, eg_t, phase_t, outcome_t, td_t = build_training_tensors(games, texel_k=texel_k)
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

    model = model.to(device)
    mg_t = mg_t.to(device)
    eg_t = eg_t.to(device)
    phase_t = phase_t.to(device)
    outcome_t = outcome_t.to(device)
    td_t = td_t.to(device)

    huber = nn.SmoothL1Loss(beta=0.05)
    with torch.no_grad():
        _, parts_before = _compute_loss(
            model, mg_t, eg_t, phase_t, outcome_t, td_t, huber, anchor_coeff
        )

    best_loss = float(parts_before["total"])
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Un-saturate a collapsed MLP branch while keeping linear weights intact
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
            {"params": list(model.mlp_fc1.parameters()) + list(model.mlp_fc2.parameters()), "lr": lr_mlp, "weight_decay": 1e-4},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1e-4)

    steps_run = 0
    for _ in range(total_epochs):
        optimizer.zero_grad()
        loss_t, _ = _compute_loss(
            model, mg_t, eg_t, phase_t, outcome_t, td_t, huber, anchor_coeff
        )
        loss_t.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        _clamp_weights(model)
        scheduler.step()
        steps_run += 1
        with torch.no_grad():
            cur_loss_t, _ = _compute_loss(
                model, mg_t, eg_t, phase_t, outcome_t, td_t, huber, anchor_coeff
            )
            cur_val = float(cur_loss_t.item())
            if cur_val < best_loss:
                best_loss = cur_val
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    with torch.no_grad():
        _, parts_after = _compute_loss(
            model, mg_t, eg_t, phase_t, outcome_t, td_t, huber, anchor_coeff
        )

    total_games = len(games)
    improved = parts_after["total"] < parts_before["total"]
    games_ok = total_games >= prev_games_trained
    kept = (improved and games_ok) if require_improvement else True

    if not kept:
        reject_reason = "games_count_decreased" if not games_ok else "loss_not_improved"
        return {
            "trained": True,
            "kept": False,
            "reason": reject_reason,
            "device": str(device),
            "gpu_name": gpu_name,
            "version": int(cur.get("version", 1)),
            "games_trained": total_games,
            "prev_games_trained": prev_games_trained,
            "positions": int(mg_t.shape[0]),
            "epochs": steps_run,
            "loss_before": round(parts_before["total"], 6),
            "loss_after": round(parts_after["total"], 6),
            "loss_before_raw": float(parts_before["total"]),
            "loss_after_raw": float(parts_after["total"]),
            "loss_delta": round(parts_after["total"] - parts_before["total"], 6),
        }

    model_cpu = model.to("cpu")
    new_mg = [round(float(x), 4) for x in model_cpu.mg_weights.detach().tolist()]
    new_eg = [round(float(x), 4) for x in model_cpu.eg_weights.detach().tolist()]

    deltas: list[dict[str, Any]] = []
    for i, name in enumerate(FEATURE_NAMES):
        dmg = round(new_mg[i] - mg_init[i], 4)
        deg = round(new_eg[i] - eg_init[i], 4)
        mag = max(abs(dmg), abs(deg))
        if mag > 1e-4:
            deltas.append({"feature": name, "delta_mg": dmg, "delta_eg": deg, "max_abs": round(mag, 4)})
    deltas.sort(key=lambda d: d["max_abs"], reverse=True)

    new_version = int(cur.get("version", 1)) + 1
    total_steps = int(cur.get("train_steps", 0)) + steps_run

    updated_payload = {
        "version": new_version,
        "games_trained": total_games,
        "train_steps": total_steps,
        "positions_trained": int(mg_t.shape[0]),
        "texel_k": texel_k,
        "device": str(device),
        "gpu_name": gpu_name,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "feature_names": list(FEATURE_NAMES),
        "mg_weights": {name: new_mg[i] for i, name in enumerate(FEATURE_NAMES)},
        "eg_weights": {name: new_eg[i] for i, name in enumerate(FEATURE_NAMES)},
        "mlp": {
            "enabled": True,
            "hidden": hidden,
            "scale_cp": scale_cp,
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
    }

    _atomic_write_text(weights_path, json.dumps(updated_payload, indent=2))
    pt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": new_version,
            "device": str(device),
            "gpu_name": gpu_name,
            "model_state_dict": model_cpu.state_dict(),
            "games_trained": total_games,
            "train_steps": total_steps,
            "loss_before": parts_before["total"],
            "loss_after": parts_after["total"],
        },
        pt_path,
    )

    log_entry = {
        "timestamp": updated_payload["updated_at"],
        "version": new_version,
        "device": str(device),
        "gpu_name": gpu_name,
        "kept": True,
        "games_trained": total_games,
        "positions": int(mg_t.shape[0]),
        "epochs": steps_run,
        "loss_before": updated_payload["loss_before"],
        "loss_after": updated_payload["loss_after"],
        "loss_before_raw": float(parts_before["total"]),
        "loss_after_raw": float(parts_after["total"]),
        "loss_delta": round(updated_payload["loss_after"] - updated_payload["loss_before"], 6),
        "top_weight_deltas": deltas[:6],
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(log_entry) + "\n")

    return {
        "trained": True,
        "kept": True,
        "device": str(device),
        "gpu_name": gpu_name,
        "version": new_version,
        "games_trained": total_games,
        "prev_games_trained": prev_games_trained,
        "positions": int(mg_t.shape[0]),
        "epochs": steps_run,
        "loss_before": updated_payload["loss_before"],
        "loss_after": updated_payload["loss_after"],
        "loss_before_raw": float(parts_before["total"]),
        "loss_after_raw": float(parts_after["total"]),
        "loss_delta": log_entry["loss_delta"],
        "top_weight_deltas": deltas[:6],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PyTorch GPU trainer for uci_natural_theory")
    parser.add_argument("--train", action="store_true", help="Run weight optimization pass on CUDA GPU")
    parser.add_argument("--init-weights", action="store_true", help="Write default weights.json if missing")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH)
    parser.add_argument("--pt", type=Path, default=DEFAULT_PT_PATH)
    parser.add_argument("--replay", type=Path, default=DEFAULT_REPLAY_PATH)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--lr-linear", type=float, default=0.9)
    parser.add_argument("--lr-mlp", type=float, default=0.015)
    parser.add_argument("--anchor", type=float, default=0.05)
    parser.add_argument("--max-games", type=int, default=0, help="Max replay games (0 = all played games)")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Explicitly allow CPU fallback (disabled by default so training runs on Colab GPU)",
    )
    parser.add_argument("--no-require-improvement", action="store_true", help="Write weights even if loss did not drop")
    args = parser.parse_args(argv)

    if args.init_weights and not args.weights.exists():
        _atomic_write_text(args.weights, json.dumps(default_weights_dict(), indent=2))

    if args.train or not args.init_weights:
        result = train_weights(
            weights_path=args.weights,
            pt_path=args.pt,
            replay_path=args.replay,
            log_path=args.log,
            epochs=args.epochs,
            lr_linear=args.lr_linear,
            lr_mlp=args.lr_mlp,
            anchor_coeff=args.anchor,
            max_games=args.max_games,
            allow_cpu=args.allow_cpu,
            require_improvement=not args.no_require_improvement,
        )
        print(json.dumps(result))
        if result.get("reason") == CPU_DISABLED_REASON:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
