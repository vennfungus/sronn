"""Ranking metrics for recommendation evaluation."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from data.csr import CSRMatrix


def recall_at_k(
    recommended: list[int],
    ground_truth: list[int] | set[int],
    k: int,
) -> float:
    """Compute recall as retrieved relevant items divided by relevant count."""
    if k <= 0:
        return 0.0
    truth = set(ground_truth)
    if not truth:
        return 0.0
    return float(len(set(recommended[:k]) & truth) / len(truth))


def ndcg_at_k(
    recommended: list[int],
    ground_truth: list[int] | set[int],
    k: int,
) -> float:
    """Compute normalised discounted cumulative gain."""
    if k <= 0:
        return 0.0
    truth = set(ground_truth)
    if not truth:
        return 0.0
    dcg = 0.0
    for rank, item_id in enumerate(recommended[:k], start=1):
        if item_id in truth:
            dcg += 1.0 / np.log2(rank + 1.0)
    ideal_count = min(len(truth), k)
    idcg = sum(
        1.0 / np.log2(rank + 1.0)
        for rank in range(1, ideal_count + 1)
    )
    return float(dcg / idcg)


def evaluate(
    model: object,
    val_csr: CSRMatrix,
    user_vecs: dict[int, np.ndarray],
    item_vecs: dict[int, np.ndarray],
    k: int = 10,
) -> dict[str, float]:
    """Evaluate per-user recall and NDCG from a validation CSR matrix."""
    recalls: list[float] = []
    ndcgs: list[float] = []
    all_item_ids = sorted(item_vecs)
    for user_id in range(val_csr.shape[0]):
        indices, _ = val_csr.row(user_id)
        if indices.size == 0:
            continue
        truth = [int(index) for index in indices]
        if user_id not in user_vecs:
            continue
        scores = np.asarray(
            [model.score(user_id, int(item_id)) for item_id in all_item_ids],
            dtype=np.float32,
        )
        ranking = np.argsort(-scores, kind="stable")[:k]
        recommended = [all_item_ids[int(index)] for index in ranking]
        recalls.append(recall_at_k(recommended, truth, k))
        ndcgs.append(ndcg_at_k(recommended, truth, k))
    return {
        "Recall@K": float(np.mean(recalls, dtype=np.float32)) if recalls else 0.0,
        "NDCG@K": float(np.mean(ndcgs, dtype=np.float32)) if ndcgs else 0.0,
    }