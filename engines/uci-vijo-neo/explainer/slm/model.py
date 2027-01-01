#!/usr/bin/env python3
"""From-scratch compact Decoder-Only Transformer for uci-vijo-neo Wave 4b Explainer SLM.

Architecture:
  - Pre-norm Decoder-Only Transformer
  - RMSNorm
  - Rotary Positional Embeddings (RoPE, half-split)
  - Grouped-Query Attention (GQA)
  - SwiGLU feed-forward network
  - Weight-tied input token embeddings and output LM head

Default production preset ("prod"):
  d_model=384, n_layers=9, n_heads=6, n_kv_heads=2, d_ff=1024, vocab_size=4096
  -> 15,735,936 parameters (~15.74M), INT8 .vslm size ~15.9 MB (<= 22 MB).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SLMConfig:
    vocab_size: int = 4096
    d_model: int = 384
    n_layers: int = 9
    n_heads: int = 6
    n_kv_heads: int = 2
    d_ff: int = 1024
    max_seq_len: int = 160
    rope_theta: float = 10000.0
    rms_eps: float = 1e-5
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def n_rep(self) -> int:
        return self.n_heads // self.n_kv_heads

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SLMConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    @classmethod
    def preset(cls, name: str, vocab_size: int | None = None) -> "SLMConfig":
        key = name.strip().lower()
        if key == "prod":
            cfg = cls(
                vocab_size=vocab_size or 4096,
                d_model=384,
                n_layers=9,
                n_heads=6,
                n_kv_heads=2,
                d_ff=1024,
                max_seq_len=160,
            )
        elif key == "large":
            cfg = cls(
                vocab_size=vocab_size or 4096,
                d_model=384,
                n_layers=11,
                n_heads=6,
                n_kv_heads=2,
                d_ff=1024,
                max_seq_len=160,
            )
        elif key == "tiny":
            cfg = cls(
                vocab_size=vocab_size or 512,
                d_model=64,
                n_layers=2,
                n_heads=4,
                n_kv_heads=2,
                d_ff=192,
                max_seq_len=128,
            )
        else:
            raise ValueError(f"Unknown preset: {name!r} (expected prod, large, tiny)")
        return cfg


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms).type_as(x) * self.weight


def precompute_rope_tables(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    idx = torch.arange(0, half, dtype=torch.float32, device=device)
    inv_freq = 1.0 / (theta ** (2.0 * idx / float(head_dim)))
    positions = torch.arange(0, max_seq_len, dtype=torch.float32, device=device)
    angles = torch.outer(positions, inv_freq)  # [max_seq_len, half]
    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply half-split RoPE to x of shape [B, H, T, D]."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    c = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, T, half]
    s = sin.unsqueeze(0).unsqueeze(0)
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    return torch.cat((y1, y2), dim=-1).type_as(x)


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: SLMConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_rep
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        q = self.wq(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q.float(), cos, sin).type_as(x)
        k = apply_rope(k.float(), cos, sin).type_as(x)

        if kv_cache is not None:
            k = torch.cat((kv_cache[0], k), dim=2)
            v = torch.cat((kv_cache[1], v), dim=2)
        new_cache = (k, v)

        if self.n_rep > 1:
            k_eff = k.repeat_interleave(self.n_rep, dim=1)
            v_eff = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_eff = k
            v_eff = v

        total_len = k_eff.shape[2]
        att = torch.matmul(q.float(), k_eff.float().transpose(-2, -1)) * self.scale
        if seq_len > 1:
            # Causal mask supporting both full prefill (total_len == seq_len) and chunked prefill.
            offset = total_len - seq_len
            q_pos = torch.arange(offset, total_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(0, total_len, device=x.device).unsqueeze(0)
            mask = k_pos > q_pos
            att = att.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        probs = F.softmax(att, dim=-1)
        if self.training and self.dropout > 0.0:
            probs = F.dropout(probs, p=self.dropout, training=True)

        out = torch.matmul(probs, v_eff.float()).type_as(x)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.wo(out), new_cache


class SwiGLUFFN(nn.Module):
    def __init__(self, cfg: SLMConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: SLMConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.attn = GroupedQueryAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.ffn = SwiGLUFFN(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        h, new_cache = self.attn(self.attn_norm(x), cos, sin, kv_cache=kv_cache)
        x = x + h
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_cache


class VijoExplainerSLM(nn.Module):
    """Compact Decoder-Only Transformer with tied token embeddings and LM head."""

    def __init__(self, cfg: SLMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.rms_eps)

        cos, sin = precompute_rope_tables(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        residual_std = 0.02 / math.sqrt(2.0 * self.cfg.n_layers)
        for layer in self.layers:
            nn.init.normal_(layer.attn.wq.weight, mean=0.0, std=0.02)
            nn.init.normal_(layer.attn.wk.weight, mean=0.0, std=0.02)
            nn.init.normal_(layer.attn.wv.weight, mean=0.0, std=0.02)
            nn.init.normal_(layer.attn.wo.weight, mean=0.0, std=residual_std)
            nn.init.normal_(layer.ffn.w_gate.weight, mean=0.0, std=0.02)
            nn.init.normal_(layer.ffn.w_up.weight, mean=0.0, std=0.02)
            nn.init.normal_(layer.ffn.w_down.weight, mean=0.0, std=residual_std)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        _, seq_len = input_ids.shape
        end_pos = start_pos + seq_len
        if end_pos > self.cfg.max_seq_len:
            raise ValueError(f"Sequence length {end_pos} exceeds max_seq_len {self.cfg.max_seq_len}")

        x = self.tok_emb(input_ids)
        cos = self.rope_cos[start_pos:end_pos].to(x.device)
        sin = self.rope_sin[start_pos:end_pos].to(x.device)

        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            cache = kv_caches[idx] if kv_caches is not None else None
            x, updated = layer(x, cos, sin, kv_cache=cache)
            new_caches.append(updated)

        h = self.final_norm(x)
        logits = F.linear(h, self.tok_emb.weight)
        return logits, new_caches

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 45,
        eos_id: int = 2,
    ) -> list[int]:
        self.eval()
        device = self.tok_emb.weight.device
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        logits, caches = self.forward(inp, kv_caches=None, start_pos=0)
        pos = len(prompt_ids)
        generated: list[int] = []

        next_id = int(torch.argmax(logits[0, -1]).item())
        for _ in range(max_new_tokens):
            if next_id == eos_id or pos >= self.cfg.max_seq_len:
                break
            generated.append(next_id)
            step_in = torch.tensor([[next_id]], dtype=torch.long, device=device)
            logits, caches = self.forward(step_in, kv_caches=caches, start_pos=pos)
            pos += 1
            next_id = int(torch.argmax(logits[0, -1]).item())
        return generated
