"""Sparse-capable optimisers for NumPy parameter tables."""

from __future__ import annotations

import numpy as np


class SGD:
    """Stochastic gradient descent with sparse index updates."""

    def __init__(self, lr: float = 0.01) -> None:
        self.lr = np.float32(lr)

    def step(
        self,
        table: np.ndarray,
        ids: np.ndarray,
        grads: np.ndarray,
    ) -> None:
        """Apply gradients for selected rows using ``np.add.at``."""
        np.add.at(
            table,
            np.asarray(ids, dtype=np.int32),
            -self.lr * np.asarray(grads, dtype=np.float32),
        )


class SparseAdam:
    """Adam optimiser for a table with sparse row updates."""

    def __init__(
        self,
        table_shape: tuple[int, ...],
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.lr = np.float32(lr)
        self.beta1 = np.float32(beta1)
        self.beta2 = np.float32(beta2)
        self.eps = np.float32(eps)
        self.m = np.zeros(table_shape, dtype=np.float32)
        self.v = np.zeros(table_shape, dtype=np.float32)
        self.t = 0

    def step(
        self,
        table: np.ndarray,
        ids: np.ndarray,
        grads: np.ndarray,
    ) -> None:
        """Update only rows touched by ``ids``."""
        row_ids = np.asarray(ids, dtype=np.int32).reshape(-1)
        gradient = np.asarray(grads, dtype=np.float32)
        if row_ids.size == 0:
            return
        if gradient.ndim == 1:
            gradient = gradient.reshape(-1)
        if gradient.shape[0] != row_ids.size:
            raise ValueError("ids and grads must have the same row count")

        unique_ids, inverse = np.unique(row_ids, return_inverse=True)
        aggregated = np.zeros(
            (unique_ids.size,) + gradient.shape[1:],
            dtype=np.float32,
        )
        np.add.at(aggregated, inverse, gradient)

        self.t += 1
        first_moment = self.m[unique_ids]
        second_moment = self.v[unique_ids]
        first_moment[:] = (
            self.beta1 * first_moment
            + (np.float32(1.0) - self.beta1) * aggregated
        )
        second_moment[:] = (
            self.beta2 * second_moment
            + (np.float32(1.0) - self.beta2) * aggregated * aggregated
        )
        correction1 = np.float32(1.0) - np.power(
            self.beta1, np.float32(self.t)
        )
        correction2 = np.float32(1.0) - np.power(
            self.beta2, np.float32(self.t)
        )
        update = (
            first_moment
            / correction1
            / (np.sqrt(second_moment / correction2) + self.eps)
        )
        np.add.at(table, unique_ids, -self.lr * update)
