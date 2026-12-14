"""Learned linear projector between vector dimensions."""

from __future__ import annotations

import numpy as np


class Projector:
    """Project vectors with ``x @ W + b``."""

    def __init__(self, in_dim: int, out_dim: int, seed: int = 42) -> None:
        if in_dim <= 0 or out_dim <= 0:
            raise ValueError("projection dimensions must be positive")
        rng = np.random.default_rng(seed)
        scale = np.float32(np.sqrt(2.0 / (in_dim + out_dim)))
        self.W = (
            rng.standard_normal((in_dim, out_dim)).astype(np.float32) * scale
        )
        self.b = np.zeros(out_dim, dtype=np.float32)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Project a 1-D or 2-D float32 input batch."""
        array = np.asarray(x, dtype=np.float32)
        return np.asarray(array @ self.W + self.b, dtype=np.float32)

    def backward(
        self,
        x: np.ndarray,
        grad_out: np.ndarray,
        lr: float,
    ) -> None:
        """Apply an SGD update to ``W`` and ``b``."""
        array = np.asarray(x, dtype=np.float32)
        gradient = np.asarray(grad_out, dtype=np.float32)
        if array.ndim == 1:
            array = array[None, :]
            gradient = gradient[None, :]
        learning_rate = np.float32(lr)
        grad_w = array.T @ gradient
        grad_b = gradient.sum(axis=0)
        self.W -= learning_rate * grad_w
        self.b -= learning_rate * grad_b