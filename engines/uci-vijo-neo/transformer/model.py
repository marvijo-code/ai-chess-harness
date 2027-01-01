#!/usr/bin/env python3
"""Compact 64-Square Chess Transformer (PyTorch) with Smolgen, SwiGLU, and Multi-Task Heads.

Designed for Intuition-First Chess:
- Input: (B, 64, 20) side-to-move POV square tokens
- Backbone: Pre-RMSNorm + Smolgen dynamic 64x64 attention bias + SwiGLU FFN
- Heads:
    1. Bilinear From-To Policy (64x64) + Underpromotion Bias (8x3 -> 4168 flat logits)
    2. Attention-Pooled WDL Value Head ([Loss, Draw, Win])
    3. Moves-Left Head (softplus remaining plies)
- Exports directly to per-row symmetric INT8 .vtf format (VIJOTF01).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import format as vtf_fmt


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = vtf_fmt.RMS_EPS) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ms = x.float().pow(2).mean(dim=-1, keepdim=True)
        normed = x.float() * torch.rsqrt(ms + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class SmolgenAttention(nn.Module):
    def __init__(self, cfg: vtf_fmt.VtfConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.smolgen_dim = cfg.smolgen_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.smol1 = nn.Linear(cfg.d_model, cfg.smolgen_dim, bias=False)
        self.smol2 = nn.Linear(cfg.smolgen_dim, cfg.n_heads * cfg.smolgen_dim, bias=False)
        self.attn_out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, h: torch.Tensor, smol_basis: nn.Linear) -> torch.Tensor:
        bsz, seq_len, _ = h.shape
        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # Smolgen: global pool -> bottleneck -> shared 64x64 basis -> per-head bias
        g_pool = h.mean(dim=1)  # [B, d_model]
        s1 = F.silu(self.smol1(g_pool))  # [B, smolgen_dim]
        s2 = self.smol2(s1).view(bsz, self.n_heads, self.smolgen_dim)  # [B, H, smolgen_dim]
        smol_bias = smol_basis(s2).view(bsz, self.n_heads, seq_len, seq_len)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + smol_bias
        probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
        ctx = torch.matmul(probs, v)
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.attn_out(ctx)


class SwiGLUBlock(nn.Module):
    def __init__(self, cfg: vtf_fmt.VtfConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = SmolgenAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.ffn_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.ffn_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, smol_basis: nn.Linear) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), smol_basis)
        h2 = self.norm2(x)
        x = x + self.ffn_down(F.silu(self.ffn_gate(h2)) * self.ffn_up(h2))
        return x


def _build_underpromo_index_tables() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute lookup tensors mapping the 72 underpromo slots to (from_sq, to_sq, promo_idx)."""
    from_sqs: list[int] = []
    to_sqs: list[int] = []
    file_tos: list[int] = []
    promo_idxs: list[int] = []
    valid_mask: list[bool] = []
    for file_from in range(8):
        for dir_idx in range(3):
            file_to = file_from + (dir_idx - 1)
            for p_idx in range(3):
                if 0 <= file_to < 8:
                    from_sqs.append((6 << 3) | file_from)
                    to_sqs.append((7 << 3) | file_to)
                    file_tos.append(file_to)
                    promo_idxs.append(p_idx)
                    valid_mask.append(True)
                else:
                    from_sqs.append(0)
                    to_sqs.append(0)
                    file_tos.append(0)
                    promo_idxs.append(0)
                    valid_mask.append(False)
    base_flat = torch.tensor([f * 64 + t for f, t in zip(from_sqs, to_sqs)], dtype=torch.long)
    promo_flat = torch.tensor([ft * 3 + pi for ft, pi in zip(file_tos, promo_idxs)], dtype=torch.long)
    valid_t = torch.tensor(valid_mask, dtype=torch.bool)
    return base_flat, promo_flat, valid_t


class VijoChessTransformer(nn.Module):
    def __init__(self, config: vtf_fmt.VtfConfig) -> None:
        super().__init__()
        self.config = config
        cfg = config

        self.in_proj = nn.Linear(cfg.in_features, cfg.d_model, bias=True)
        self.pos_emb = nn.Parameter(torch.zeros(vtf_fmt.NUM_SQUARES, cfg.d_model))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

        self.smol_basis = nn.Linear(cfg.smolgen_dim, vtf_fmt.NUM_SQUARES * vtf_fmt.NUM_SQUARES, bias=False)
        self.blocks = nn.ModuleList([SwiGLUBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)

        # Policy head: bilinear from-to + enemy back-rank underpromotion bias
        self.pol_q = nn.Linear(cfg.d_model, cfg.d_pol, bias=True)
        self.pol_k = nn.Linear(cfg.d_model, cfg.d_pol, bias=True)
        self.pol_promo = nn.Linear(cfg.d_model, 3, bias=True)

        # WDL Value head
        self.val_pool = nn.Linear(cfg.d_model, 1, bias=True)
        self.val_fc1 = nn.Linear(cfg.d_model, cfg.d_val, bias=True)
        self.val_fc2 = nn.Linear(cfg.d_val, 3, bias=True)

        # MLH head
        self.mlh_fc1 = nn.Linear(cfg.d_model, cfg.d_mlh, bias=True)
        self.mlh_fc2 = nn.Linear(cfg.d_mlh, 1, bias=True)

        base_flat, promo_flat, valid_t = _build_underpromo_index_tables()
        self.register_buffer("_up_base_flat", base_flat, persistent=False)
        self.register_buffer("_up_promo_flat", promo_flat, persistent=False)
        self.register_buffer("_up_valid", valid_t, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.kaiming_uniform_(mod.weight, a=math.sqrt(5))
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        # Keep residual output projections and smolgen basis gently scaled at init
        scale_res = 1.0 / math.sqrt(2.0 * max(1, self.config.n_layers))
        for blk in self.blocks:
            with torch.no_grad():
                blk.attn.attn_out.weight.mul_(scale_res)
                blk.ffn_down.weight.mul_(scale_res)
        with torch.no_grad():
            self.smol_basis.weight.mul_(0.1)
            self.val_fc2.weight.mul_(0.1)
            self.mlh_fc2.weight.mul_(0.1)
            # Initialize MLH bias near ~40 plies so early training converges smoothly
            self.mlh_fc2.bias.fill_(30.0)

    @classmethod
    def from_preset(cls, preset: str) -> "VijoChessTransformer":
        return cls(vtf_fmt.VtfConfig.from_preset(preset))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            tokens: (B, 64, 20) float tensor.

        Returns:
            dict with:
              policy_logits: (B, 4168)
              from_to_logits: (B, 64, 64)
              promo_bias: (B, 8, 3)
              wdl_logits: (B, 3)  [Loss, Draw, Win]
              mlh: (B,)           predicted remaining plies (positive)
        """
        x = F.silu(self.in_proj(tokens) + self.pos_emb.unsqueeze(0))
        for blk in self.blocks:
            x = blk(x, self.smol_basis)
        x = self.final_norm(x)

        # Bilinear from-to policy
        pq = self.pol_q(x)
        pk = self.pol_k(x)
        from_to = torch.matmul(pq, pk.transpose(-2, -1)) * (1.0 / math.sqrt(self.config.d_pol))
        promo_bias = self.pol_promo(x[:, 56:64, :])  # (B, 8, 3)

        flat_base = from_to.reshape(tokens.shape[0], vtf_fmt.POLICY_BASE_SIZE)
        flat_promo = promo_bias.reshape(tokens.shape[0], 24)
        up_logits = flat_base[:, self._up_base_flat] + flat_promo[:, self._up_promo_flat]
        up_logits = up_logits.masked_fill(~self._up_valid.unsqueeze(0), -1e4)
        policy_logits = torch.cat([flat_base, up_logits], dim=-1)

        # Attention-pooled value & MLH heads
        pool_logits = self.val_pool(x).squeeze(-1)  # (B, 64)
        pool_w = F.softmax(pool_logits.float(), dim=-1).to(x.dtype)
        val_pooled = torch.bmm(pool_w.unsqueeze(1), x).squeeze(1)  # (B, d_model)

        vh = F.silu(self.val_fc1(val_pooled))
        wdl_logits = self.val_fc2(vh)

        mh = F.silu(self.mlh_fc1(val_pooled))
        mlh_raw = self.mlh_fc2(mh).squeeze(-1)
        mlh = F.softplus(mlh_raw.float())

        return {
            "policy_logits": policy_logits,
            "from_to_logits": from_to,
            "promo_bias": promo_bias,
            "wdl_logits": wdl_logits,
            "mlh": mlh,
        }


def _ql(linear: nn.Linear) -> vtf_fmt.QuantLinear:
    w = linear.weight.detach().cpu().float().numpy()
    b = None if linear.bias is None else linear.bias.detach().cpu().float().numpy()
    return vtf_fmt.quantize_linear(w, b)


def quantize_torch_model(model: VijoChessTransformer) -> vtf_fmt.VtfModelWeights:
    """Convert a PyTorch VijoChessTransformer to per-row symmetric INT8 VtfModelWeights."""
    blocks: list[vtf_fmt.QuantBlock] = []
    for blk in model.blocks:
        blocks.append(
            vtf_fmt.QuantBlock(
                norm1_w=blk.norm1.weight.detach().cpu().float().numpy().copy(),
                qkv=_ql(blk.attn.qkv),
                smol1=_ql(blk.attn.smol1),
                smol2=_ql(blk.attn.smol2),
                attn_out=_ql(blk.attn.attn_out),
                norm2_w=blk.norm2.weight.detach().cpu().float().numpy().copy(),
                ffn_gate=_ql(blk.ffn_gate),
                ffn_up=_ql(blk.ffn_up),
                ffn_down=_ql(blk.ffn_down),
            )
        )
    return vtf_fmt.VtfModelWeights(
        config=model.config,
        in_proj=_ql(model.in_proj),
        pos_emb=model.pos_emb.detach().cpu().float().numpy().copy(),
        smol_basis=_ql(model.smol_basis),
        blocks=blocks,
        final_norm_w=model.final_norm.weight.detach().cpu().float().numpy().copy(),
        pol_q=_ql(model.pol_q),
        pol_k=_ql(model.pol_k),
        pol_promo=_ql(model.pol_promo),
        val_pool=_ql(model.val_pool),
        val_fc1=_ql(model.val_fc1),
        val_fc2=_ql(model.val_fc2),
        mlh_fc1=_ql(model.mlh_fc1),
        mlh_fc2=_ql(model.mlh_fc2),
    )


def export_to_vtf(
    model: VijoChessTransformer,
    out_path: Path,
    manifest_path: Path | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    weights = quantize_torch_model(model)
    meta = {"parameters": model.count_parameters()}
    if extra_meta:
        meta.update(extra_meta)
    return vtf_fmt.save_vtf(weights, out_path, manifest_path=manifest_path, extra_meta=meta)
