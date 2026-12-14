"""Numerically stable binary cross-entropy with logits."""

from __future__ import annotations

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Evaluate sigmoid without overflow."""
    array = np.asarray(x, dtype=np.float32)
    result = np.empty_like(array)
    nonnegative = array >= 0.0
    result[nonnegative] = np.float32(1.0) / (
        np.float32(1.0) + np.exp(-array[nonnegative])
    )
    exp_x = np.exp(array[~nonnegative])
    result[~nonnegative] = exp_x / (np.float32(1.0) + exp_x)
    return result


def weighted_bce_with_logits(
    logits: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Return mean weighted BCE loss and its gradient."""
    x = np.asarray(logits, dtype=np.float32)
    y = np.asarray(labels, dtype=np.float32)
    w = np.asarray(weights, dtype=np.float32)
    # max(x, 0) - x*y + log1p(exp(-|x|)) is stable for large logits.
    per_element = (
        np.maximum(x, np.float32(0.0))
        - x * y
        + np.log1p(np.exp(-np.abs(x)))
    )
    weighted = per_element * w
    loss = np.mean(weighted, dtype=np.float32)
    gradient = (
        (sigmoid(x) - y)
        * w
        / np.float32(max(weighted.size, 1))
    ).astype(np.float32)
    return float(loss), gradient