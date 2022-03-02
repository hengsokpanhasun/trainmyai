"""Tokenizers built from scratch: a char tokenizer and a minimal BPE tokenizer."""
from __future__ import annotations

import numpy as np


class CharTokenizer:
    """Deterministic character-level tokenizer (used by the demo model)."""

    def __init__(self, text: str):
        chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.itos = {i: c for c, i in self.stoi.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def encode(self, text: str) -> np.ndarray:
        return np.array([self.stoi[c] for c in text if c in self.stoi], dtype=np.int64)

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)


class BPETokenizer:
    """
    A compact byte-pair-encoding tokenizer. Starts from bytes and learns the most
    frequent adjacent-pair merges, the technique modern subword tokenizers use.
    """

    def __init__(self) -> None:
        self.merges: list[tuple[int, int]] = []
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    @staticmethod
    def _pairs(ids: list[int]) -> dict[tuple[int, int], int]:
        counts: dict[tuple[int, int], int] = {}
        for a, b in zip(ids, ids[1:]):
            counts[(a, b)] = counts.get((a, b), 0) + 1
        return counts

    @staticmethod
    def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        out, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    def train(self, text: str, vocab_size: int = 300) -> "BPETokenizer":
        ids = list(text.encode("utf-8"))
        n_merges = max(0, vocab_size - 256)
        for m in range(n_merges):
            pairs = self._pairs(ids)
            if not pairs:
                break
            pair = max(pairs, key=lambda p: pairs[p])
            if pairs[pair] < 2:
                break
            new_id = 256 + m
            ids = self._merge(ids, pair, new_id)
            self.merges.append(pair)
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
        return self

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        for m, pair in enumerate(self.merges):
            ids = self._merge(ids, pair, 256 + m)
        return ids

    def decode(self, ids) -> str:
        return b"".join(self.vocab[int(i)] for i in ids).decode("utf-8", errors="replace")
