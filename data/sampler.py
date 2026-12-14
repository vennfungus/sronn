"""Vectorised negative sampling with popularity weighting."""

from __future__ import annotations

import numpy as np


class NegativeSampler:
    """Sample item indices proportionally to popularity raised to 0.75."""

    def __init__(self, item_popularity: np.ndarray) -> None:
        popularity = np.asarray(item_popularity, dtype=np.float32).reshape(-1)
        weights = np.power(popularity, np.float32(0.75), dtype=np.float32)
        if weights.sum() <= np.float32(0.0):
            weights = np.ones_like(weights, dtype=np.float32)
        self.cdf = np.cumsum(weights / weights.sum(), dtype=np.float32)
        self.cdf[-1] = np.float32(1.0)
        self.num_items = int(popularity.size)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Return ``n`` sampled item indices as ``int32``."""
        if n < 0:
            raise ValueError("n must be non-negative")
        if self.num_items == 0:
            if n == 0:
                return np.empty(0, dtype=np.int32)
            raise ValueError("cannot sample from an empty item pool")
        draws = rng.random(n, dtype=np.float32)
        return np.searchsorted(self.cdf, draws, side="right").astype(np.int32)