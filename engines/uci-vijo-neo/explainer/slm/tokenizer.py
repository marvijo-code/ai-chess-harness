#!/usr/bin/env python3
"""Compact chess-domain byte-level BPE tokenizer (vocab_size <= 4096).

Pure Python trainer + deterministic binary .vtok v1 export so C++ needs zero
Python/HuggingFace dependencies. Encoding and decoding match C++ bit-for-bit.
"""

from __future__ import annotations

import argparse
import heapq
import json
import struct
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

VTOK_MAGIC = b"VTOK"
VTOK_VERSION = 1

SPECIAL_TOKENS: tuple[str, ...] = (
    "<pad>",
    "<bos>",
    "<eos>",
    "<facts>",
    "<explain>",
)

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
FACTS_ID = 3
EXPLAIN_ID = 4

NUM_SPECIAL = len(SPECIAL_TOKENS)
BASE_VOCAB = NUM_SPECIAL + 256
MAX_VOCAB_SIZE = 4096
MAX_PIECE_BYTES = 64


def split_pieces(data: bytes) -> list[bytes]:
    """Deterministic ASCII space-anchored piece splitter (mirrored identically in C++).

    Each ASCII space (0x20) starts a new piece unless at index 0. Any piece exceeding
    MAX_PIECE_BYTES is chunked so BPE merge loops stay tightly bounded.
    """
    if not data:
        return []
    pieces: list[bytes] = []
    start = 0
    n = len(data)
    for i in range(1, n):
        if data[i] == 0x20 or (i - start) >= MAX_PIECE_BYTES:
            pieces.append(data[start:i])
            start = i
    if start < n:
        pieces.append(data[start:n])
    return pieces


class ChessBPETokenizer:
    """Lossless byte-level BPE tokenizer with fixed special tokens and .vtok v1 I/O."""

    def __init__(
        self,
        merges: list[tuple[int, int]] | None = None,
        special_tokens: tuple[str, ...] = SPECIAL_TOKENS,
    ) -> None:
        self.special_tokens: tuple[str, ...] = tuple(special_tokens)
        self.num_special: int = len(self.special_tokens)
        self.base_vocab: int = self.num_special + 256
        self.merges: list[tuple[int, int]] = list(merges or [])
        if self.base_vocab + len(self.merges) > MAX_VOCAB_SIZE:
            raise ValueError(f"vocab_size exceeds {MAX_VOCAB_SIZE}")

        self.special_to_id: dict[str, int] = {tok: i for i, tok in enumerate(self.special_tokens)}
        self.merge_rank: dict[tuple[int, int], tuple[int, int]] = {}
        self.id_to_bytes: list[bytes] = []
        self._rebuild_tables()

    def _rebuild_tables(self) -> None:
        self.id_to_bytes = [tok.encode("utf-8") for tok in self.special_tokens]
        for b in range(256):
            self.id_to_bytes.append(bytes([b]))
        self.merge_rank.clear()
        for rank, (left, right) in enumerate(self.merges):
            new_id = self.base_vocab + rank
            self.merge_rank[(left, right)] = (rank, new_id)
            self.id_to_bytes.append(self.id_to_bytes[left] + self.id_to_bytes[right])

    @property
    def vocab_size(self) -> int:
        return self.base_vocab + len(self.merges)

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 4096,
        min_freq: int = 2,
    ) -> "ChessBPETokenizer":
        """Train byte-level BPE merges in pure Python using incremental pair counts."""
        if vocab_size < BASE_VOCAB or vocab_size > MAX_VOCAB_SIZE:
            raise ValueError(f"vocab_size must be in [{BASE_VOCAB}, {MAX_VOCAB_SIZE}]")

        target_merges = vocab_size - BASE_VOCAB
        piece_freqs: Counter[bytes] = Counter()
        for text in texts:
            if not text:
                continue
            for piece in split_pieces(text.encode("utf-8")):
                piece_freqs[piece] += 1

        # Store each unique piece as mutable token id list + frequency.
        words: list[list[int]] = []
        freqs: list[int] = []
        for piece, freq in sorted(piece_freqs.items()):
            words.append([NUM_SPECIAL + b for b in piece])
            freqs.append(freq)

        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)

        for wi, w in enumerate(words):
            f = freqs[wi]
            for i in range(len(w) - 1):
                pair = (w[i], w[i + 1])
                pair_counts[pair] += f
                pair_to_words[pair].add(wi)

        # Lazy max-heap storing (-count, left, right) for deterministic tie-breaking.
        heap: list[tuple[int, int, int]] = [(-cnt, p[0], p[1]) for p, cnt in pair_counts.items() if cnt >= min_freq]
        heapq.heapify(heap)

        merges: list[tuple[int, int]] = []
        for merge_idx in range(target_merges):
            best_pair: tuple[int, int] | None = None
            while heap:
                neg_cnt, a, b = heapq.heappop(heap)
                cur = pair_counts.get((a, b), 0)
                if cur < min_freq:
                    continue
                if cur != -neg_cnt:
                    heapq.heappush(heap, (-cur, a, b))
                    continue
                best_pair = (a, b)
                break

            if best_pair is None:
                break

            a, b = best_pair
            new_id = BASE_VOCAB + merge_idx
            merges.append((a, b))

            affected = list(pair_to_words.pop(best_pair, ()))
            touched_pairs: set[tuple[int, int]] = set()
            pair_counts[best_pair] = 0

            for wi in affected:
                w = words[wi]
                if len(w) < 2:
                    continue
                # Quick check if pair still exists in w
                has_pair = False
                for i in range(len(w) - 1):
                    if w[i] == a and w[i + 1] == b:
                        has_pair = True
                        break
                if not has_pair:
                    continue

                f = freqs[wi]
                # Remove old pairs of w
                for i in range(len(w) - 1):
                    p_old = (w[i], w[i + 1])
                    if p_old != best_pair:
                        pair_counts[p_old] -= f
                        touched_pairs.add(p_old)

                # Merge non-overlapping occurrences left-to-right
                new_w: list[int] = []
                i = 0
                wl = len(w)
                while i < wl:
                    if i + 1 < wl and w[i] == a and w[i + 1] == b:
                        new_w.append(new_id)
                        i += 2
                    else:
                        new_w.append(w[i])
                        i += 1
                words[wi] = new_w

                # Add new pairs of new_w
                for i in range(len(new_w) - 1):
                    p_new = (new_w[i], new_w[i + 1])
                    pair_counts[p_new] += f
                    pair_to_words[p_new].add(wi)
                    touched_pairs.add(p_new)

            for tp in touched_pairs:
                cnt = pair_counts.get(tp, 0)
                if cnt >= min_freq:
                    heapq.heappush(heap, (-cnt, tp[0], tp[1]))

        return cls(merges=merges, special_tokens=SPECIAL_TOKENS)

    def _encode_piece(self, piece: bytes) -> list[int]:
        ids = [self.num_special + b for b in piece]
        if len(ids) < 2 or not self.merge_rank:
            return ids

        while len(ids) >= 2:
            best_rank = 1 << 30
            best_pair: tuple[int, int] | None = None
            best_new_id = -1
            for i in range(len(ids) - 1):
                hit = self.merge_rank.get((ids[i], ids[i + 1]))
                if hit is not None and hit[0] < best_rank:
                    best_rank, best_new_id = hit
                    best_pair = (ids[i], ids[i + 1])
            if best_pair is None:
                break
            a, b = best_pair
            merged: list[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                    merged.append(best_new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        return ids

    def encode_text(self, text: str) -> list[int]:
        """Encode plain text (without parsing special token literals)."""
        out: list[int] = []
        for piece in split_pieces(text.encode("utf-8")):
            out.extend(self._encode_piece(piece))
        return out

    def encode(self, text: str) -> list[int]:
        """Encode text that may include special token strings like <bos>, <facts>, <explain>."""
        out: list[int] = []
        pos = 0
        n = len(text)
        while pos < n:
            next_pos = n
            matched_tok = ""
            for tok in self.special_tokens:
                idx = text.find(tok, pos)
                if idx != -1 and idx < next_pos:
                    next_pos = idx
                    matched_tok = tok
            if next_pos > pos:
                out.extend(self.encode_text(text[pos:next_pos]))
            if matched_tok:
                out.append(self.special_to_id[matched_tok])
                pos = next_pos + len(matched_tok)
            else:
                break
        return out

    def encode_prompt(self, facts_prompt: str) -> list[int]:
        """Build canonical prompt token sequence: <bos> <facts> ... <explain>."""
        return [BOS_ID, FACTS_ID] + self.encode_text(facts_prompt) + [EXPLAIN_ID]

    def encode_pair(self, facts_prompt: str, explanation: str) -> tuple[list[int], int]:
        """Return (full_token_ids, prompt_len) for causal LM loss masking."""
        prompt_ids = self.encode_prompt(facts_prompt)
        expl_ids = self.encode_text(explanation) + [EOS_ID]
        return prompt_ids + expl_ids, len(prompt_ids)

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        chunks: list[bytes] = []
        vsz = self.vocab_size
        for tid in ids:
            if tid < 0 or tid >= vsz:
                continue
            if skip_special and tid < self.num_special:
                continue
            chunks.append(self.id_to_bytes[tid])
        return b"".join(chunks).decode("utf-8", errors="replace")

    def to_bytes(self) -> bytes:
        parts = [
            struct.pack(
                "<4sIIII",
                VTOK_MAGIC,
                VTOK_VERSION,
                self.vocab_size,
                self.num_special,
                len(self.merges),
            )
        ]
        for tok in self.special_tokens:
            tb = tok.encode("utf-8")
            parts.append(struct.pack("<H", len(tb)))
            parts.append(tb)
        for left, right in self.merges:
            parts.append(struct.pack("<HH", left, right))
        return b"".join(parts)

    def save(self, path: Path) -> int:
        blob = self.to_bytes()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
        return len(blob)

    @classmethod
    def from_bytes(cls, blob: bytes) -> "ChessBPETokenizer":
        if len(blob) < 20:
            raise ValueError("vtok blob too short")
        magic, version, vocab_size, num_special, num_merges = struct.unpack_from("<4sIIII", blob, 0)
        if magic != VTOK_MAGIC:
            raise ValueError(f"Invalid vtok magic: {magic!r}")
        if version != VTOK_VERSION:
            raise ValueError(f"Unsupported vtok version: {version}")
        if vocab_size != num_special + 256 + num_merges:
            raise ValueError("Corrupt vtok header vocab_size mismatch")

        offset = 20
        specials: list[str] = []
        for _ in range(num_special):
            (slen,) = struct.unpack_from("<H", blob, offset)
            offset += 2
            specials.append(blob[offset : offset + slen].decode("utf-8"))
            offset += slen

        merges: list[tuple[int, int]] = []
        for _ in range(num_merges):
            left, right = struct.unpack_from("<HH", blob, offset)
            offset += 4
            merges.append((left, right))

        return cls(merges=merges, special_tokens=tuple(specials))

    @classmethod
    def load(cls, path: Path) -> "ChessBPETokenizer":
        return cls.from_bytes(path.read_bytes())


def train_from_jsonl(
    corpus_path: Path,
    out_vtok: Path,
    vocab_size: int = 4096,
    min_freq: int = 2,
    max_rows: int = 0,
) -> dict[str, object]:
    texts: list[str] = []
    with corpus_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if max_rows > 0 and idx >= max_rows:
                break
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "prompt" in row:
                texts.append(str(row["prompt"]))
            if "explanation" in row:
                texts.append(str(row["explanation"]))

    tok = ChessBPETokenizer.train(texts, vocab_size=vocab_size, min_freq=min_freq)
    nbytes = tok.save(out_vtok)

    # Round-trip check on first 50 texts
    rt_ok = 0
    sample_n = min(50, len(texts))
    for t in texts[:sample_n]:
        if tok.decode(tok.encode_text(t), skip_special=False) == t:
            rt_ok += 1

    return {
        "ok": rt_ok == sample_n and tok.vocab_size <= MAX_VOCAB_SIZE,
        "vocab_size": tok.vocab_size,
        "num_merges": len(tok.merges),
        "vtok_bytes": nbytes,
        "out_vtok": str(out_vtok),
        "roundtrip_passed": rt_ok,
        "roundtrip_total": sample_n,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train and export compact chess-domain .vtok BPE tokenizer")
    p.add_argument("--corpus", type=Path, required=True, help="Input JSONL corpus from build_corpus.py")
    p.add_argument("--out", type=Path, required=True, help="Output .vtok binary path")
    p.add_argument("--vocab-size", type=int, default=4096, help="Target vocabulary size (<= 4096)")
    p.add_argument("--min-freq", type=int, default=2, help="Minimum pair frequency for BPE merge")
    p.add_argument("--max-rows", type=int, default=0, help="Max corpus rows to scan (0 = all)")
    args = p.parse_args(argv)

    summary = train_from_jsonl(
        corpus_path=args.corpus,
        out_vtok=args.out,
        vocab_size=args.vocab_size,
        min_freq=args.min_freq,
        max_rows=args.max_rows,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
