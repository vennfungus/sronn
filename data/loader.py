"""Load prepared vectors and interaction records."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_vectors(path: str | Path) -> dict[int, np.ndarray]:
    """Load an ``.npz`` file containing ``ids`` and ``vectors`` arrays."""
    with np.load(Path(path), allow_pickle=False) as data:
        ids = np.asarray(data["ids"]).reshape(-1)
        vectors = np.asarray(data["vectors"], dtype=np.float32)
    if len(ids) != vectors.shape[0]:
        raise ValueError("ids and vectors must contain the same number of rows")
    return {int(identifier): vectors[index] for index, identifier in enumerate(ids)}


def load_interactions(path: str | Path) -> list[tuple[int, int, float]]:
    """Load interactions from a JSON Lines file."""
    interactions: list[tuple[int, int, float]] = []
    with Path(path).open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            record = json.loads(line)
            interactions.append(
                (
                    int(record["user_id"]),
                    int(record["item_id"]),
                    float(record["weight"]),
                )
            )
    return interactions


def train_val_split(
    interactions: list[tuple[int, int, float]],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[tuple[int, int, float]], list[tuple[int, int, float]]]:
    """Randomly split interactions while preserving float and int values."""
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be in [0, 1)")
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(interactions))
    n_val = int(len(interactions) * val_ratio)
    val_indices = set(indices[:n_val].tolist())
    train = [row for index, row in enumerate(interactions) if index not in val_indices]
    val = [row for index, row in enumerate(interactions) if index in val_indices]
    return train, val