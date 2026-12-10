#!/usr/bin/env python3
"""Persistent GPU HTTP inference server for Queen (princeton-nlp/queen_pawn-8).

Designed for Linux CUDA 13 GPU hosts (Google Colab Pro+ L4/A100 or GCP Spot L4).
Pure parsing/validation/response helpers are importable without torch/vLLM/GPU.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any
import uuid

import chess

DEFAULT_MODEL_DIR = "princeton-nlp/queen_pawn-8"
DEFAULT_PROMPT = "Analyze the position carefully and find the best move for player."
SECTION_NAMES = (
    "ANALYSIS",
    "BEST_MOVE",
    "CRITICAL_LINE",
    "PROMISING_MOVES",
    "EVALUATION",
)
_SECTION_RE = re.compile(
    r"(?m)^\s*(ANALYSIS|BEST_MOVE|CRITICAL_LINE|PROMISING_MOVES|EVALUATION)\s*:\s*"
)
_FAST_STOP_STRINGS_BY_STAGE: dict[str, tuple[str, ...]] = {
    "best_move": ("\nCRITICAL_LINE:", "CRITICAL_LINE:"),
    "critical_line": ("\nPROMISING_MOVES:", "PROMISING_MOVES:"),
}
_FAST_STOP_STRINGS = list(_FAST_STOP_STRINGS_BY_STAGE["best_move"])
_TRAILING_POV_RE = re.compile(
    r"(?:<(?:PIECE|SQUARE|PLAYER|OPPONENT|EMPTY)[^>]*>)*(?:<[^>]*)?$"
)


def _resolve_fast_stop_after(value: str | None) -> str:
    norm = str(value or "").strip().lower()
    if norm == "critical_line":
        return "critical_line"
    return "best_move"


def detect_checkpoint_quantization(model_dir: str | Path) -> dict[str, Any] | None:
    """Inspect local model_dir/config.json for a pre-quantized quantization_config."""
    model_path = Path(model_dir)
    if not model_path.is_dir():
        return None
    cfg_path = model_path / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    qcfg = cfg.get("quantization_config")
    if not isinstance(qcfg, dict) or not qcfg:
        return None
    quant_method = str(qcfg.get("quant_method") or "").strip().lower()
    num_bits = qcfg.get("bits")
    group_size = qcfg.get("group_size")
    if quant_method == "compressed-tensors":
        groups = qcfg.get("config_groups") or {}
        if isinstance(groups, dict):
            for grp in groups.values():
                if isinstance(grp, dict) and isinstance(grp.get("weights"), dict):
                    w = grp["weights"]
                    num_bits = w.get("num_bits", num_bits)
                    group_size = w.get("group_size", group_size)
                    break
    return {
        "quant_method": quant_method or "unknown",
        "format": str(qcfg.get("format") or "").strip().lower(),
        "bits": int(num_bits) if isinstance(num_bits, int) else None,
        "group_size": int(group_size) if isinstance(group_size, int) else None,
    }


def resolve_quantization_mode(
    requested: str | None,
    checkpoint_q: dict[str, Any] | None,
    cuda_cap: tuple[int, int],
) -> tuple[str, str | None]:
    """Return (reported_quant_label, vllm_quantization_arg_or_none)."""
    q_req = str(requested or "auto").strip().lower()
    if checkpoint_q is not None:
        method = str(checkpoint_q.get("quant_method") or "unknown")
        bits = checkpoint_q.get("bits")
        label = f"w{bits}a16" if method == "compressed-tensors" and bits else method
        if q_req in ("auto", "w4a16", "int4", "compressed-tensors", method):
            # Let vLLM load quantization_config natively from config.json without overriding to fp8.
            return label, None
        if q_req in ("none", "bf16", "bfloat16", ""):
            return label, None
        if q_req == "fp8":
            raise ValueError(
                f"Cannot force fp8 on pre-quantized checkpoint ({label}); use --quantization auto or w4a16."
            )
        raise ValueError(f"Unsupported quantization mode: {requested}")

    if q_req == "auto":
        return ("fp8", "fp8") if cuda_cap >= (8, 9) else ("none", None)
    if q_req == "fp8":
        return "fp8", "fp8"
    if q_req in ("none", "bf16", "bfloat16", ""):
        return "none", None
    if q_req in ("w4a16", "int4"):
        raise ValueError(
            f"Quantization mode '{q_req}' requires a pre-quantized 4-bit checkpoint "
            "(run engines/queen-competitor/quantize_queen.py first)."
        )
    raise ValueError(f"Unsupported quantization mode: {requested}")


def resolve_xattn_quant_mode(requested: str | None, cuda_cap: tuple[int, int]) -> str:
    """Resolve cross-attention linear quantization mode ('fp8', 'int8', 'int4', or 'none')."""
    x_req = str(requested or "auto").strip().lower()
    if x_req == "auto":
        return "int4" if cuda_cap >= (8, 0) else "none"
    if x_req in ("fp8", "int8", "int4"):
        return x_req
    if x_req in ("none", "bf16", "bfloat16", ""):
        return "none"
    raise ValueError(f"Unsupported xattn quantization mode: {requested}")


def _build_quantized_xattn_linear(linear: Any, mode: str) -> Any:
    """Replace a decode-path DenseXAttnInfer nn.Linear with a CUDA-graph-safe quantized module."""
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    if mode == "fp8":
        from vllm import _custom_ops as ops  # type: ignore[import-not-found]

        class _FP8XAttnLinear(nn.Module):
            def __init__(self, src: nn.Linear) -> None:
                super().__init__()
                w = src.weight.detach().to(torch.float32)
                w_scale = (w.abs().amax(dim=1, keepdim=True) / 448.0).clamp(min=1e-8)
                w_fp8 = (w / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                self.register_buffer("w_fp8_t", w_fp8.contiguous().t())
                self.register_buffer("w_scale_t", w_scale.to(torch.float32).t().contiguous())
                self.out_dtype = src.weight.dtype

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x_2d = x.reshape(-1, x.shape[-1])
                x_fp8, x_scale = ops.scaled_fp8_quant(x_2d, use_per_token_if_dynamic=True)
                out = ops.cutlass_scaled_mm(
                    x_fp8, self.w_fp8_t, x_scale, self.w_scale_t, out_dtype=self.out_dtype
                )
                return out.reshape(*x.shape[:-1], out.shape[-1])

        return _FP8XAttnLinear(linear)

    if mode == "int4":
        from vllm import _custom_ops as ops  # type: ignore[import-not-found]
        from vllm.model_executor.layers.quantization.utils import marlin_utils as mu  # type: ignore[import-not-found]
        from vllm.scalar_type import scalar_types  # type: ignore[import-not-found]

        class _MarlinInt4XAttnLinear(nn.Module):
            def __init__(self, src: nn.Linear, group_size: int = 64) -> None:
                super().__init__()
                w = src.weight.detach().to(torch.float32)
                out_f, in_f = w.shape
                dev = w.device
                out_dtype = src.weight.dtype
                num_groups = in_f // group_size
                w_g = w.reshape(out_f, num_groups, group_size)
                max_abs = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
                best_scale = max_abs / 7.0
                best_err = torch.full(
                    (out_f, num_groups), float("inf"), dtype=torch.float32, device=dev
                )
                for step in range(8):
                    alpha = 0.80 + (0.20 * step / 7.0)
                    cand = (max_abs * alpha) / 7.0
                    q_c = torch.clamp(torch.round(w_g / cand), -8.0, 7.0)
                    err = ((w_g - q_c * cand) ** 2).mean(dim=-1)
                    better = err < best_err
                    best_err = torch.where(better, err, best_err)
                    best_scale = torch.where(better.unsqueeze(-1), cand, best_scale)
                q_u4 = (
                    torch.clamp(torch.round(w_g / best_scale), -8, 7).to(torch.int32) + 8
                ).reshape(out_f, in_f)
                q_kn = q_u4.t().contiguous().reshape(in_f // 8, 8, out_f)
                shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=dev).view(1, 8, 1)
                qweight = (q_kn << shifts).sum(dim=1, dtype=torch.int32).contiguous()
                empty_perm = torch.empty(0, dtype=torch.int32, device=dev)
                marlin_w = ops.gptq_marlin_repack(qweight, empty_perm, in_f, out_f, 4)
                scales_kn = best_scale.squeeze(-1).t().to(out_dtype).contiguous()
                marlin_s = mu.marlin_permute_scales(
                    scales_kn, size_k=in_f, size_n=out_f, group_size=group_size
                )
                self.register_buffer("weight", marlin_w)
                self.register_buffer("scales", marlin_s)
                self.register_buffer("g_idx", mu.marlin_make_empty_g_idx(dev))
                self.register_buffer("perm", mu.marlin_make_empty_g_idx(dev))
                self.register_buffer("zp", mu.marlin_make_empty_g_idx(dev))
                self.register_buffer("workspace", mu.marlin_make_workspace_new(dev))
                self.in_f = in_f
                self.out_f = out_f

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x_2d = x.reshape(-1, x.shape[-1])
                out = ops.marlin_gemm(
                    x_2d,
                    None,
                    self.weight,
                    None,
                    self.scales,
                    None,
                    None,
                    self.zp,
                    self.g_idx,
                    self.perm,
                    self.workspace,
                    scalar_types.uint4b8,
                    size_m=x_2d.shape[0],
                    size_n=self.out_f,
                    size_k=self.in_f,
                    is_k_full=True,
                    use_atomic_add=False,
                    use_fp32_reduce=True,
                    is_zp_float=False,
                )
                return out.reshape(*x.shape[:-1], self.out_f)

        return _MarlinInt4XAttnLinear(linear, group_size=64)

    if mode == "int8":

        class _Int8XAttnLinear(nn.Module):
            def __init__(self, src: nn.Linear) -> None:
                super().__init__()
                w = src.weight.detach().to(torch.float32)
                w_scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
                w_i8 = torch.clamp(torch.round(w / w_scale), -127, 127).to(torch.int8)
                self.register_buffer("w_i8", w_i8.contiguous())
                self.register_buffer("w_scale", w_scale.to(src.weight.dtype).contiguous())

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                w = self.w_i8.to(x.dtype) * self.w_scale
                return F.linear(x, w)

        return _Int8XAttnLinear(linear)

    return linear


def _install_xattn_quant_hook(fl_mod: Any, mode: str) -> None:
    """Wrap attach_xattn so decode-path xattn linears quantize before CUDA graph capture."""
    cls = getattr(fl_mod, "ChessFlamingoSmolLM3ForCausalLM", None)
    if cls is None:
        return
    cls._queen_xattn_quant_mode = mode
    if getattr(cls, "_queen_xattn_quant_patched", False):
        return

    orig_attach = cls.attach_xattn

    def _patched_attach_xattn(self: Any, state_dict: Any, encoder_dim: int = 1024) -> None:
        orig_attach(self, state_dict, encoder_dim=encoder_dim)
        active_mode = getattr(cls, "_queen_xattn_quant_mode", "none")
        if active_mode == "none" or not getattr(self, "x_attn_layers", None):
            return
        import torch  # type: ignore[import-not-found]

        # Quantize the 4 per-token decode linears; keep W_K/W_V in bfloat16 (prefill-only).
        for layer in self.x_attn_layers:
            layer.W_Q = _build_quantized_xattn_linear(layer.W_Q, active_mode)
            layer.W_O = _build_quantized_xattn_linear(layer.W_O, active_mode)
            layer.ffn.fc1 = _build_quantized_xattn_linear(layer.ffn.fc1, active_mode)
            layer.ffn.fc2 = _build_quantized_xattn_linear(layer.ffn.fc2, active_mode)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    cls.attach_xattn = _patched_attach_xattn
    cls._queen_xattn_quant_patched = True


def _install_graph_safe_xattn_hook(fl_mod: Any) -> None:
    """Patch Flamingo x-attn hook so torch.compile and CUDA graphs capture all 16 layers for max_num_seqs=1."""
    cls = getattr(fl_mod, "ChessFlamingoSmolLM3ForCausalLM", None)
    if cls is None or getattr(cls, "_queen_graph_safe_patched", False):
        return

    def _graph_safe_make_hook(self: Any, xattn_idx: int):
        def hook(module: Any, args: Any, kwargs: dict[str, Any]):
            if not getattr(self, "_xattn_ready", False):
                return None
            if args:
                h, rest = args[0], args[1:]
            else:
                h, rest = kwargs["hidden_states"], ()
            squeeze = h.dim() == 3
            y = h[0] if squeeze else h
            t_len = y.shape[0]
            layer = self.x_attn_layers[xattn_idx]
            slot = self.slot_buf[:1]
            k_tok = self.k_cache[slot, xattn_idx]
            v_tok = self.v_cache[slot, xattn_idx]
            if t_len == 1:
                y = layer(y, k_tok, v_tok, None)
            else:
                y = layer(y, k_tok, v_tok, [(0, t_len)])
            y = y.unsqueeze(0) if squeeze else y
            if args:
                return (y, *rest), kwargs
            kwargs["hidden_states"] = y
            return args, kwargs

        return hook

    cls._make_hook = _graph_safe_make_hook
    cls._queen_graph_safe_patched = True


def _strip_incomplete_pov_tail(raw_text: str) -> str:
    """Hold back trailing POV tag clusters or unclosed '<...' before Translator decoding."""
    m = _TRAILING_POV_RE.search(raw_text)
    if m and m.start() < len(raw_text):
        return raw_text[: m.start()]
    return raw_text


def _move_to_uci(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, chess.Move):
        return val.uci()
    return str(val)


def _extract_chosen_move(
    choose_move_fn: Any,
    board_fen: str,
    raw_text: str,
    game_id: int,
    move_policy: str = "structured",
) -> tuple[str | None, str, Any]:
    """Normalize eval_policy.choose_move return values."""
    chosen = choose_move_fn(board_fen, raw_text, int(game_id), move_policy)
    best_move_uci: str | None = None
    move_source = "unknown"
    critical_line: Any = None
    if isinstance(chosen, tuple):
        if len(chosen) >= 1:
            best_move_uci = _move_to_uci(chosen[0])
        if len(chosen) >= 2:
            move_source = str(chosen[1])
        if len(chosen) >= 3:
            critical_line = chosen[2]
    elif isinstance(chosen, dict):
        best_move_uci = _move_to_uci(chosen.get("best_move_uci") or chosen.get("move"))
        move_source = str(chosen.get("move_source") or "structured")
        critical_line = chosen.get("critical_line")
    return best_move_uci, move_source, critical_line


def _extract_generate_result(result: Any) -> tuple[str, int]:
    """Normalize ChessFlamingoGenerator.generate return values."""
    raw_text = ""
    generated_tokens = 0
    if isinstance(result, list) and result:
        item = result[0]
        if isinstance(item, dict):
            raw_text = str(item.get("text") or item.get("raw_text") or "")
            generated_tokens = int(
                item.get("generated_tokens") or len(item.get("token_ids") or []) or 0
            )
        else:
            raw_text = str(getattr(item, "text", item))
            generated_tokens = int(getattr(item, "generated_tokens", 0) or 0)
    elif isinstance(result, dict):
        raw_text = str(result.get("text") or result.get("raw_text") or "")
        generated_tokens = int(
            result.get("generated_tokens") or len(result.get("token_ids") or []) or 0
        )
    else:
        raw_text = str(result)
    return raw_text, generated_tokens


def configure_vllm_env(model_dir: str | None = None) -> None:
    """Set mandatory vLLM v1 environment flags before importing Queen/vLLM."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_DISABLE_REQUEST_ID_RANDOMIZATION"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    if model_dir:
        model_path = Path(model_dir)
        if model_path.is_dir():
            resolved = str(model_path.resolve())
            existing_pp = os.environ.get("PYTHONPATH", "")
            parts = [p for p in existing_pp.split(os.pathsep) if p]
            if resolved not in parts:
                os.environ["PYTHONPATH"] = os.pathsep.join([resolved, *parts]) if parts else resolved
            if resolved not in sys.path:
                sys.path.insert(0, resolved)


def _normalize_critical_line(raw_line: Any) -> list[str]:
    if raw_line is None:
        return []
    if isinstance(raw_line, list):
        return [str(tok).strip() for tok in raw_line if str(tok).strip()]
    if isinstance(raw_line, dict):
        steps = raw_line.get("legal_steps")
        if isinstance(steps, list):
            out = [
                str(step.get("uci")).strip()
                for step in steps
                if isinstance(step, dict) and step.get("uci")
            ]
            if out:
                return out
        for key in ("moves", "uci", "san", "line"):
            val = raw_line.get(key)
            if isinstance(val, list):
                return [str(tok).strip() for tok in val if str(tok).strip()]
            if isinstance(val, str) and val.strip():
                return [tok.strip() for tok in val.replace(",", " ").split() if tok.strip()]
        return []
    text = str(raw_line).strip()
    if not text:
        return []
    return [tok.strip() for tok in text.replace(",", " ").split() if tok.strip()]


def parse_queen_sections(decoded_text: str) -> dict[str, Any]:
    """Extract ANALYSIS, BEST_MOVE, CRITICAL_LINE, PROMISING_MOVES, and EVALUATION."""
    sections: dict[str, str] = {name: "" for name in SECTION_NAMES}
    if not decoded_text:
        return {
            "analysis": "",
            "best_move": "",
            "critical_line": [],
            "promising_moves": "",
            "evaluation_text": "",
        }

    matches = list(_SECTION_RE.finditer(decoded_text))
    for idx, match in enumerate(matches):
        name = match.group(1)
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(decoded_text)
        sections[name] = decoded_text[start:end].strip()

    return {
        "analysis": sections["ANALYSIS"],
        "best_move": sections["BEST_MOVE"],
        "critical_line": _normalize_critical_line(sections["CRITICAL_LINE"]),
        "promising_moves": sections["PROMISING_MOVES"],
        "evaluation_text": sections["EVALUATION"],
    }


def validate_queen_move(
    fen: str,
    best_move_uci: str | None,
    move_source: str,
) -> tuple[bool, str]:
    """Strictly enforce the no-fallback-move boundary on Queen outputs."""
    if str(move_source or "").strip() == "random_legal_fallback":
        return False, "queen_random_legal_fallback_rejected"
    if not best_move_uci or not isinstance(best_move_uci, str):
        return False, "missing_best_move_uci"

    uci_clean = best_move_uci.strip().lower()
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        return False, f"invalid_fen: {exc}"

    try:
        move = chess.Move.from_uci(uci_clean)
    except ValueError as exc:
        return False, f"invalid_uci: {exc}"

    if move not in board.legal_moves:
        return False, f"illegal_move: {uci_clean}"

    return True, "ok"


def build_move_response(
    fen: str,
    best_move_uci: str | None,
    move_source: str,
    decoded_text: str,
    *,
    critical_line: list[str] | dict[str, Any] | str | None = None,
    evaluation_text: str | None = None,
    generated_tokens: int = 0,
    elapsed_ms: int = 0,
) -> tuple[int, dict[str, Any]]:
    """Build the HTTP status code and JSON payload for POST /move."""
    parsed = parse_queen_sections(decoded_text)
    eval_out = evaluation_text if evaluation_text is not None else parsed["evaluation_text"]
    crit_out = (
        _normalize_critical_line(critical_line)
        if critical_line is not None
        else parsed["critical_line"]
    )

    ok, reason = validate_queen_move(fen, best_move_uci, move_source)
    if not ok:
        return 422, {
            "error": "queen_fallback_or_illegal",
            "reason": reason,
            "move_source": str(move_source or ""),
            "best_move_uci": best_move_uci,
            "decoded_text": decoded_text,
        }

    return 200, {
        "best_move_uci": best_move_uci.strip().lower(),
        "move_source": str(move_source or "structured"),
        "decoded_text": decoded_text,
        "evaluation_text": eval_out,
        "critical_line": crit_out,
        "generated_tokens": int(generated_tokens),
        "elapsed_ms": int(elapsed_ms),
    }


class QueenModelRuntime:
    """Lazy-free persistent GPU runtime wrapping ChessFlamingoGenerator."""

    def __init__(
        self,
        model_dir: str,
        prompt: str | None = None,
        *,
        quantization: str = "auto",
        xattn_quant: str = "auto",
        enforce_eager: bool = False,
        fast_stop_after: str = "best_move",
    ) -> None:
        configure_vllm_env(model_dir)
        import torch  # type: ignore[import-not-found]

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; Queen requires a Linux CUDA GPU.")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "Native bfloat16 is unsupported on this GPU; use L4, A100, or H100."
            )

        model_path = Path(model_dir)
        cfg: dict[str, Any] = {}
        if model_path.is_dir():
            model_path = model_path.resolve()
            cfg_file = model_path / "inference_config.json"
            if cfg_file.is_file():
                cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            self.model_dir = str(model_path)
        else:
            self.model_dir = model_dir

        self.prompt = prompt or cfg.get("prompt") or DEFAULT_PROMPT
        self.move_policy = str(cfg.get("move_policy") or "structured")
        self.seed = int(cfg.get("seed") or 20260823)
        self.device = torch.cuda.get_device_name(0)
        self.dtype = "bfloat16"
        cap = torch.cuda.get_device_capability(0)
        self.checkpoint_quantization = detect_checkpoint_quantization(model_path)
        self.quantization, self._vllm_quantization = resolve_quantization_mode(
            quantization, self.checkpoint_quantization, cap
        )
        self.xattn_quant = resolve_xattn_quant_mode(xattn_quant, cap)
        self.enforce_eager = bool(enforce_eager)
        self.fast_stop_after = _resolve_fast_stop_after(fast_stop_after)
        self._lock = threading.Lock()

        try:
            from models.vllm.flamingo_generate import ChessFlamingoGenerator  # type: ignore[import-not-found]
            from utils.eval_policy import choose_move  # type: ignore[import-not-found]
            from utils.translate_helpers import Translator  # type: ignore[import-not-found]
            upstream_layout = True
        except ImportError:
            from eval_policy import choose_move  # type: ignore[import-not-found]
            from flamingo_generate import ChessFlamingoGenerator  # type: ignore[import-not-found]
            from translator import Translator  # type: ignore[import-not-found]
            upstream_layout = False

        self._choose_move = choose_move
        self._translator_cls = Translator
        lc0_dir = model_path / "lc0"
        if upstream_layout or lc0_dir.is_dir():
            try:
                from models.vllm import flamingo as fl  # type: ignore[import-not-found]

                if not self.enforce_eager:
                    _install_graph_safe_xattn_hook(fl)
                _install_xattn_quant_hook(fl, self.xattn_quant)
            except ImportError:
                pass
            if not self.enforce_eager or self._vllm_quantization is not None:
                import vllm  # type: ignore[import-not-found]

                orig_llm = vllm.LLM

                def _patched_llm(**kw: Any) -> Any:
                    if self._vllm_quantization is not None:
                        kw["quantization"] = self._vllm_quantization
                    kw["enforce_eager"] = self.enforce_eager
                    return orig_llm(**kw)

                vllm.LLM = _patched_llm
                try:
                    self._generator = ChessFlamingoGenerator(
                        model_path,
                        lc0_dir,
                        dtype="bfloat16",
                        gpu_memory_utilization=float(cfg.get("gpu_memory_utilization") or 0.72),
                        max_model_len=int(cfg.get("max_model_len") or 2304),
                        max_num_seqs=1,
                        seed=self.seed,
                        enforce_eager=True,
                        use_v1_vllm=True,
                    )
                finally:
                    vllm.LLM = orig_llm
            else:
                self._generator = ChessFlamingoGenerator(
                    model_path,
                    lc0_dir,
                    dtype="bfloat16",
                    gpu_memory_utilization=float(cfg.get("gpu_memory_utilization") or 0.72),
                    max_model_len=int(cfg.get("max_model_len") or 2304),
                    max_num_seqs=1,
                    seed=self.seed,
                    enforce_eager=True,
                    use_v1_vllm=True,
                )
        else:
            self._generator = ChessFlamingoGenerator(
                model_dir,
                max_num_seqs=1,
                gpu_memory_utilization=float(cfg.get("gpu_memory_utilization") or 0.72),
                enforce_eager=True,
                use_v1_vllm=True,
            )

    def _request_seed(self, board: chess.Board, game_id: int) -> int:
        digest = hashlib.blake2b(
            f"{self.seed}|{int(game_id)}|{board.ply()}".encode(), digest_size=8
        ).digest()
        return int.from_bytes(digest, "big") % (2**31 - 1)

    def _add_vllm_request(
        self,
        engine: Any,
        req_id: str,
        prompt_ids: list[int],
        sampling_params: Any,
    ) -> str:
        try:
            from vllm.inputs import TokensPrompt  # type: ignore[import-not-found]
        except ImportError:
            from vllm import TokensPrompt  # type: ignore[import-not-found]

        prompt_obj = TokensPrompt(prompt_token_ids=prompt_ids)
        try:
            res = engine.add_request(req_id, prompt_obj, sampling_params)
        except TypeError:
            try:
                res = engine.add_request(
                    request_id=req_id, prompt=prompt_obj, params=sampling_params
                )
            except TypeError:
                res = engine.add_request(req_id, prompt=prompt_obj, params=sampling_params)
        return str(res) if isinstance(res, str) and res else req_id

    def _build_sampling_params(
        self,
        max_tokens: int,
        fast_stop: bool,
        seed: int | None = None,
        fast_stop_after: str | None = None,
    ) -> Any:
        from vllm import SamplingParams  # type: ignore[import-not-found]

        kwargs: dict[str, Any] = {
            "temperature": 0.6,
            "top_k": 20,
            "top_p": 0.95,
            "repetition_penalty": 1.0,
            "max_tokens": max_tokens,
            "stop_token_ids": [self._generator.im_end],
        }
        if seed is not None:
            kwargs["seed"] = seed
        if fast_stop:
            stage = _resolve_fast_stop_after(
                fast_stop_after
                if fast_stop_after is not None
                else getattr(self, "fast_stop_after", "best_move")
            )
            kwargs["stop"] = list(_FAST_STOP_STRINGS_BY_STAGE[stage])
        return SamplingParams(**kwargs)

    def _stream_vllm_tokens(
        self,
        *,
        fen: str,
        history: list[str],
        turn: chess.Color,
        max_tokens: int,
        fast_stop: bool,
        request_seed: int | None = None,
        fast_stop_after: str | None = None,
    ) -> Iterator[tuple[str, str, int]]:
        """Yield ('delta', text, tokens) chunks, then ('final', raw_text, tokens)."""
        gen = self._generator
        translator = self._translator_cls(turn)
        engine = getattr(getattr(gen, "llm", None), "llm_engine", None)
        if engine is None:
            result = gen.generate(
                [fen],
                [self.prompt],
                [history],
                max_tokens=max_tokens,
                temperature=0.6,
                top_k=20,
                top_p=0.95,
                repetition_penalty=1.0,
                seeds=([request_seed] if request_seed is not None else None),
            )
            raw_text, generated_tokens = _extract_generate_result(result)
            decoded_text = translator.decode_absolute(raw_text)
            if decoded_text:
                yield ("delta", decoded_text, generated_tokens)
            yield ("final", raw_text, generated_tokens)
            return

        req_id = f"queen-stream-{uuid.uuid4().hex}"
        actual_req_id = req_id
        enc = gen._encode([fen], [history])
        gen.fl.set_encoder_states(req_id, enc[0])
        completed = False
        try:
            try:
                prompt_ids = gen._prompt_ids(self.prompt)
                sp = self._build_sampling_params(
                    max_tokens=max_tokens,
                    fast_stop=fast_stop,
                    seed=request_seed,
                    fast_stop_after=fast_stop_after,
                )
                actual_req_id = self._add_vllm_request(engine, req_id, prompt_ids, sp)
                if actual_req_id != req_id:
                    gen.fl.set_encoder_states(actual_req_id, enc[0])
            except (AttributeError, TypeError):
                gen.fl.drop_encoder_states([req_id, actual_req_id])
                result = gen.generate(
                    [fen],
                    [self.prompt],
                    [history],
                    max_tokens=max_tokens,
                    temperature=0.6,
                    top_k=20,
                    top_p=0.95,
                    repetition_penalty=1.0,
                    seeds=([request_seed] if request_seed is not None else None),
                )
                raw_text, generated_tokens = _extract_generate_result(result)
                decoded_text = translator.decode_absolute(raw_text)
                if decoded_text:
                    yield ("delta", decoded_text, generated_tokens)
                completed = True
                yield ("final", raw_text, generated_tokens)
                return

            last_sent_decoded = ""
            last_emit_tokens = 0
            last_emit_time = time.monotonic()
            final_ids: list[int] = []
            im_end = getattr(gen, "im_end", None)
            tracked_ids = {req_id, actual_req_id}

            while engine.has_unfinished_requests():
                step_outs = engine.step()
                if not step_outs:
                    continue
                out = None
                for candidate in step_outs:
                    if getattr(candidate, "request_id", actual_req_id) in tracked_ids:
                        out = candidate
                        break
                if out is None or not getattr(out, "outputs", None):
                    continue
                ids = list(out.outputs[0].token_ids)
                while ids and im_end is not None and ids[-1] == im_end:
                    ids.pop()
                final_ids = ids
                now = time.monotonic()
                if ids and (len(ids) - last_emit_tokens >= 8 or now - last_emit_time >= 0.35):
                    raw_so_far = gen.tok.decode(ids, skip_special_tokens=False)
                    safe_raw = _strip_incomplete_pov_tail(raw_so_far)
                    decoded_so_far = translator.decode_absolute(safe_raw)
                    if (
                        len(decoded_so_far) > len(last_sent_decoded)
                        and decoded_so_far.startswith(last_sent_decoded)
                    ):
                        delta = decoded_so_far[len(last_sent_decoded) :]
                        last_sent_decoded = decoded_so_far
                        last_emit_tokens = len(ids)
                        last_emit_time = now
                        yield ("delta", delta, len(ids))

            raw_text = (
                gen.tok.decode(final_ids, skip_special_tokens=False) if final_ids else ""
            )
            decoded_final = translator.decode_absolute(raw_text)
            if (
                len(decoded_final) > len(last_sent_decoded)
                and decoded_final.startswith(last_sent_decoded)
            ):
                rem = decoded_final[len(last_sent_decoded) :]
                if rem:
                    yield ("delta", rem, len(final_ids))
            completed = True
            yield ("final", raw_text, len(final_ids))
        finally:
            try:
                drop_ids = [req_id] if actual_req_id == req_id else [req_id, actual_req_id]
                gen.fl.drop_encoder_states(drop_ids)
            except Exception:
                pass
            if not completed:
                for rid in ({req_id, actual_req_id}):
                    try:
                        engine.abort_request(rid)
                    except Exception:
                        try:
                            engine.abort_request([rid])
                        except Exception:
                            pass

    def infer_move(
        self,
        *,
        fen: str,
        history: list[str],
        game_id: int,
        max_tokens: int,
        fast_stop: bool = False,
        fast_stop_after: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        board = chess.Board(fen)
        if not board.is_valid():
            return 400, {"error": "invalid_fen"}
        max_tokens = max(16, min(int(max_tokens), 2048))
        request_seed = self._request_seed(board, game_id)
        started = time.monotonic()
        raw_text = ""
        generated_tokens = 0
        with self._lock:
            if fast_stop:
                for kind, text_val, tok_count in self._stream_vllm_tokens(
                    fen=board.fen(),
                    history=history,
                    turn=board.turn,
                    max_tokens=max_tokens,
                    fast_stop=True,
                    request_seed=request_seed,
                    fast_stop_after=fast_stop_after,
                ):
                    if kind == "final":
                        raw_text = text_val
                        generated_tokens = tok_count
            else:
                result = self._generator.generate(
                    [board.fen()],
                    [self.prompt],
                    [history],
                    max_tokens=max_tokens,
                    temperature=0.6,
                    top_k=20,
                    top_p=0.95,
                    repetition_penalty=1.0,
                    seeds=[request_seed],
                )
                raw_text, generated_tokens = _extract_generate_result(result)

        decoded_text = self._translator_cls(board.turn).decode_absolute(raw_text)
        best_move_uci, move_source, critical_line = _extract_chosen_move(
            self._choose_move, board.fen(), raw_text, request_seed, self.move_policy
        )

        elapsed_ms = int((time.monotonic() - started) * 1000)
        return build_move_response(
            fen=fen,
            best_move_uci=best_move_uci,
            move_source=move_source,
            decoded_text=decoded_text,
            critical_line=critical_line,
            generated_tokens=generated_tokens,
            elapsed_ms=elapsed_ms,
        )

    def infer_move_stream(
        self,
        *,
        fen: str,
        history: list[str],
        game_id: int,
        max_tokens: int,
        fast_stop: bool = True,
        fast_stop_after: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        board = chess.Board(fen)
        if not board.is_valid():
            yield {"type": "done", "status": 400, "payload": {"error": "invalid_fen"}}
            return
        max_tokens = max(16, min(int(max_tokens), 2048))
        request_seed = self._request_seed(board, game_id)
        started = time.monotonic()
        raw_text = ""
        generated_tokens = 0
        with self._lock:
            for kind, text_val, tok_count in self._stream_vllm_tokens(
                fen=board.fen(),
                history=history,
                turn=board.turn,
                max_tokens=max_tokens,
                fast_stop=fast_stop,
                request_seed=request_seed,
                fast_stop_after=fast_stop_after,
            ):
                if kind == "delta":
                    yield {"type": "delta", "text": text_val, "tokens": tok_count}
                elif kind == "final":
                    raw_text = text_val
                    generated_tokens = tok_count

        decoded_text = self._translator_cls(board.turn).decode_absolute(raw_text)
        best_move_uci, move_source, critical_line = _extract_chosen_move(
            self._choose_move, board.fen(), raw_text, request_seed, self.move_policy
        )
        elapsed_ms = int((time.monotonic() - started) * 1000)
        status, payload = build_move_response(
            fen=fen,
            best_move_uci=best_move_uci,
            move_source=move_source,
            decoded_text=decoded_text,
            critical_line=critical_line,
            generated_tokens=generated_tokens,
            elapsed_ms=elapsed_ms,
        )
        yield {"type": "done", "status": status, "payload": payload}


def make_handler(
    runtime: Any,
    auth_token: str | None = None,
) -> type[BaseHTTPRequestHandler]:
    """Create a ThreadingHTTPServer handler bound to the given Queen runtime."""
    expected_token = (auth_token or "").strip()

    class QueenHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(
            self, status: int, payload: dict[str, Any], *, close: bool = False
        ) -> None:
            body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
            should_close = close or status >= 400
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if should_close:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            sys.stderr.write(f"[queen_server] {format % args}\n")

        def do_GET(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0] in ("/healthz", "/health"):
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "model": getattr(runtime, "model_dir", DEFAULT_MODEL_DIR),
                        "device": getattr(runtime, "device", "unknown"),
                        "dtype": getattr(runtime, "dtype", "bfloat16"),
                        "quantization": getattr(runtime, "quantization", "none"),
                        "xattn_quant": getattr(runtime, "xattn_quant", "none"),
                        "cuda_graphs": not bool(getattr(runtime, "enforce_eager", True)),
                        "fast_stop_after": getattr(runtime, "fast_stop_after", "best_move"),
                    },
                )
                return
            self._send_json(404, {"error": "not_found"})

        def _parse_move_request(self) -> dict[str, Any] | None:
            if expected_token:
                provided = (self.headers.get("X-Queen-Token") or "").strip()
                if not hmac.compare_digest(
                    provided.encode("utf-8"), expected_token.encode("utf-8")
                ):
                    self._send_json(401, {"error": "unauthorized"})
                    return None

            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "invalid_content_length"})
                return None

            raw_body = self.rfile.read(max(0, length))
            try:
                req = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": f"invalid_json: {exc}"})
                return None

            if not isinstance(req, dict) or not isinstance(req.get("fen"), str):
                self._send_json(400, {"error": "missing_fen"})
                return None

            history = req.get("history") or []
            if not isinstance(history, list) or not all(isinstance(x, str) for x in history):
                self._send_json(400, {"error": "invalid_history"})
                return None
            return req

        def do_POST(self) -> None:  # noqa: N802
            route = self.path.split("?", 1)[0]
            if route not in ("/move", "/move-stream"):
                self._send_json(404, {"error": "not_found"})
                return

            req = self._parse_move_request()
            if req is None:
                return

            fen = req["fen"]
            history = req.get("history") or []
            game_id = int(req.get("game_id") or 0)
            max_tokens = int(req.get("max_tokens") or 900)
            fast_stop_after = req.get("fast_stop_after")

            if route == "/move":
                fast_stop = bool(req.get("fast_stop", False))
                call_kw: dict[str, Any] = {
                    "fen": fen,
                    "history": history,
                    "game_id": game_id,
                    "max_tokens": max_tokens,
                    "fast_stop": fast_stop,
                }
                if fast_stop_after is not None:
                    call_kw["fast_stop_after"] = str(fast_stop_after)
                try:
                    status, payload = runtime.infer_move(**call_kw)
                except TypeError:
                    try:
                        status, payload = runtime.infer_move(
                            fen=fen,
                            history=history,
                            game_id=game_id,
                            max_tokens=max_tokens,
                        )
                    except Exception as exc:
                        self._send_json(500, {"error": f"inference_error: {exc}"})
                        return
                except Exception as exc:
                    self._send_json(500, {"error": f"inference_error: {exc}"})
                    return

                self._send_json(status, payload)
                return

            fast_stop = bool(req.get("fast_stop", True))
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            stream_kw: dict[str, Any] = {
                "fen": fen,
                "history": history,
                "game_id": game_id,
                "max_tokens": max_tokens,
                "fast_stop": fast_stop,
            }
            if fast_stop_after is not None:
                stream_kw["fast_stop_after"] = str(fast_stop_after)
            try:
                for event in runtime.infer_move_stream(**stream_kw):
                    line = (json.dumps(event, ensure_ascii=True) + "\n").encode("utf-8")
                    self.wfile.write(line)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as exc:
                err_event = {
                    "type": "done",
                    "status": 500,
                    "payload": {"error": f"inference_error: {exc}"},
                }
                try:
                    line = (json.dumps(err_event, ensure_ascii=True) + "\n").encode("utf-8")
                    self.wfile.write(line)
                    self.wfile.flush()
                except OSError:
                    pass

    return QueenHandler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Persistent GPU HTTP server for Queen.")
    parser.add_argument(
        "--model-dir",
        default=os.environ.get("QUEEN_MODEL_DIR", DEFAULT_MODEL_DIR),
        help="HuggingFace model ID or local model directory.",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("QUEEN_HOST", "0.0.0.0"),
        help="Bind address.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("QUEEN_PORT", "8787")),
        help="Listen port.",
    )
    parser.add_argument(
        "--prompt",
        default=os.environ.get("QUEEN_PROMPT", DEFAULT_PROMPT),
        help="Prompt string passed to ChessFlamingoGenerator.",
    )
    parser.add_argument(
        "--auth-token",
        default=os.environ.get("QUEEN_AUTH_TOKEN", ""),
        help="Optional shared secret required in X-Queen-Token for POST /move.",
    )
    parser.add_argument(
        "--quantization",
        default=os.environ.get("QUEEN_QUANTIZATION", "auto"),
        choices=["auto", "w4a16", "int4", "fp8", "none"],
        help=(
            "Weight quantization mode ('auto' preserves pre-quantized config.json checkpoints "
            "or enables fp8 on sm_89+ GPUs for BF16 checkpoints)."
        ),
    )
    parser.add_argument(
        "--xattn-quant",
        default=os.environ.get("QUEEN_XATTN_QUANT", "auto"),
        choices=["auto", "fp8", "int8", "int4", "none"],
        help="Graph-safe quantization mode for decode-path DenseXAttnInfer linears (default: auto).",
    )
    parser.add_argument(
        "--enforce-eager",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("QUEEN_ENFORCE_EAGER", "0").strip().lower()
        in ("1", "true", "yes"),
        help="Disable CUDA graphs/torch.compile (slower; default uses graph-safe xattn).",
    )
    parser.add_argument(
        "--fast-stop-after",
        default=os.environ.get("QUEEN_FAST_STOP_AFTER", "best_move"),
        choices=["best_move", "critical_line"],
        help="Early-stop section when fast_stop=true ('best_move' stops at CRITICAL_LINE:).",
    )
    args = parser.parse_args(argv)

    configure_vllm_env(args.model_dir)
    runtime = QueenModelRuntime(
        model_dir=args.model_dir,
        prompt=args.prompt,
        quantization=args.quantization,
        xattn_quant=args.xattn_quant,
        enforce_eager=args.enforce_eager,
        fast_stop_after=args.fast_stop_after,
    )
    auth_token = args.auth_token.strip() or None
    server = ThreadingHTTPServer(
        (args.host, args.port), make_handler(runtime, auth_token=auth_token)
    )
    sys.stderr.write(
        f"[queen_server] Listening on http://{args.host}:{args.port} "
        f"(model={args.model_dir}, device={runtime.device}, dtype={runtime.dtype}, "
        f"quantization={runtime.quantization}, xattn_quant={runtime.xattn_quant}, "
        f"cuda_graphs={not runtime.enforce_eager}, "
        f"fast_stop_after={runtime.fast_stop_after})\n"
    )
    sys.stderr.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
