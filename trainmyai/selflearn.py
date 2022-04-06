"""
Self-learning loop: the model studies text (which can come from web crawl/search),
trains on it, measures whether it improved, and keeps a memory of every lesson.
"""
from __future__ import annotations

import numpy as np

from .tokenizer import CharTokenizer
from .nn import GPT
from .optim import Adam
from .data import get_batch


class SelfLearner:
    def __init__(self, base_text: str, block_size: int = 16, n_embd: int = 32,
                 n_head: int = 2, n_layer: int = 2, lr: float = 3e-3, seed: int = 0):
        self.tok = CharTokenizer(base_text)
        self.block_size = block_size
        self.model = GPT(self.tok.vocab_size, block_size, n_embd, n_head, n_layer, seed)
        self.opt = Adam(self.model.parameters(), lr=lr)
        self.rng = np.random.default_rng(seed)
        self.memory: list[dict] = []

    def _eval(self, ids: np.ndarray, iters: int = 10, batch: int = 16) -> float:
        total = 0.0
        for _ in range(iters):
            x, y = get_batch(ids, self.block_size, batch, self.rng)
            total += float(self.model.loss(x, y).data)
        return total / iters

    def study(self, text: str, steps: int = 100, batch: int = 16,
              source: str = "text") -> dict:
        """Train on `text`, recording loss before/after as a durable lesson."""
        ids = self.tok.encode(text)
        if len(ids) <= self.block_size + 1:
            raise ValueError("text too short to study")
        before = self._eval(ids)
        for _ in range(steps):
            x, y = get_batch(ids, self.block_size, batch, self.rng)
            loss = self.model.loss(x, y)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        after = self._eval(ids)
        lesson = {
            "source": source,
            "steps": steps,
            "loss_before": before,
            "loss_after": after,
            "improved": after < before,
        }
        self.memory.append(lesson)
        return lesson
