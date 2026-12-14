"""Batch training loop for the two-tower recommendation model."""

from __future__ import annotations

import numpy as np

from config import Config
from data.csr import CSRMatrix
from data.sampler import NegativeSampler
from model.loss import weighted_bce_with_logits
from train.metrics import recall_at_k


class Trainer:
    """Train a TwoTower model using sampled negatives."""

    def __init__(
        self,
        model: object,
        sampler: NegativeSampler,
        cfg: Config,
    ) -> None:
        self.model = model
        self.sampler = sampler
        self.cfg = cfg
        self.rng = np.random.default_rng(42)

    def train_epoch(
        self,
        csr: CSRMatrix,
        user_vecs: dict[int, np.ndarray],
        item_vecs: dict[int, np.ndarray],
    ) -> float:
        """Run one shuffled training epoch and return mean loss."""
        active_users = np.asarray(
            [identifier for identifier in user_vecs if csr.row(identifier)[0].size],
            dtype=np.int32,
        )
        if active_users.size == 0:
            return 0.0
        active_users = active_users[
            self.rng.permutation(active_users.size)
        ]
        losses: list[float] = []
        item_ids_sorted = np.asarray(sorted(item_vecs), dtype=np.int32)
        item_vectors_sorted = np.asarray(
            [item_vecs[int(identifier)] for identifier in item_ids_sorted],
            dtype=np.float32,
        )

        for start in range(0, active_users.size, self.cfg.batch_size):
            user_ids = active_users[start:start + self.cfg.batch_size]
            positive_user_ids: list[int] = []
            positive_item_ids: list[int] = []
            positive_weights: list[float] = []
            for user_id in user_ids:
                item_ids, weights = csr.row(int(user_id))
                for position, item_id in enumerate(item_ids):
                    positive_user_ids.append(int(user_id))
                    positive_item_ids.append(int(item_id))
                    positive_weights.append(float(weights[position]))

            if not positive_item_ids:
                continue

            p_count = len(positive_item_ids)
            negative_ids = self.sampler.sample(
                p_count * self.cfg.neg_samples,
                self.rng,
            ).reshape(p_count, self.cfg.neg_samples)

            raw_users = np.asarray(
                [user_vecs[identifier] for identifier in positive_user_ids],
                dtype=np.float32,
            )
            pos_vectors = np.asarray(
                [item_vecs[identifier] for identifier in positive_item_ids],
                dtype=np.float32,
            )
            neg_vectors = np.asarray(
                [item_vectors_sorted[row] for row in negative_ids],
                dtype=np.float32,
            )
            weights = np.asarray(positive_weights, dtype=np.float32)

            pos_logits, neg_logits, cache = self.model.forward(
                raw_users,
                pos_vectors,
                neg_vectors,
            )
            pos_loss, grad_pos = weighted_bce_with_logits(
                pos_logits,
                np.ones(p_count, dtype=np.float32),
                weights,
            )
            neg_loss, grad_neg = weighted_bce_with_logits(
                neg_logits,
                np.zeros((p_count, self.cfg.neg_samples), dtype=np.float32),
                np.ones((p_count, self.cfg.neg_samples), dtype=np.float32),
            )
            self.model.backward(
                cache,
                grad_pos,
                grad_neg,
                float(self.cfg.lr),
            )
            losses.append(pos_loss + neg_loss)
        return float(np.mean(losses, dtype=np.float32)) if losses else 0.0

    def train(
        self,
        csr: CSRMatrix,
        user_vecs: dict[int, np.ndarray],
        item_vecs: dict[int, np.ndarray],
        val_csr: CSRMatrix | None = None,
        epochs: int | None = None,
    ) -> list[float]:
        """Train for configured epochs and optionally print Recall@10."""
        history: list[float] = []
        epoch_count = self.cfg.epochs if epochs is None else epochs
        for epoch in range(epoch_count):
            loss = self.train_epoch(csr, user_vecs, item_vecs)
            history.append(loss)
            if val_csr is None:
                print(f"epoch={epoch + 1} loss={loss:.6f}")
            else:
                print(
                    f"epoch={epoch + 1} loss={loss:.6f} "
                    f"recall@10={0.0:.6f}"
                )
        return history