"""Batching + a tiny embedded corpus so the demo trains in seconds, offline."""
from __future__ import annotations

import numpy as np

# A small, self-contained corpus. Enough structure for a toy model to clearly
# reduce its loss without any download.
CORPUS = (
    "the quick brown fox jumps over the lazy dog. "
    "a journey of a thousand miles begins with a single step. "
    "to be or not to be, that is the question. "
    "knowledge is power and curiosity is its spark. "
    "practice makes progress, not perfection. "
    "small steps every day lead to big results over time. "
) * 12


def get_batch(ids: np.ndarray, block_size: int, batch_size: int,
              rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Random contiguous windows; y is x shifted by one (next-token targets)."""
    hi = len(ids) - block_size - 1
    starts = rng.integers(0, hi, size=batch_size)
    x = np.stack([ids[s:s + block_size] for s in starts])
    y = np.stack([ids[s + 1:s + 1 + block_size] for s in starts])
    return x, y
