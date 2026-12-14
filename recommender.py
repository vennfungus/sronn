"""High-level recommendation API."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from config import Config
from data.csr import CSRMatrix
from data.loader import train_val_split
from data.sampler import NegativeSampler
from index.lsh import LSHIndex
from model.two_tower import TwoTower
from train.trainer import Trainer


class Recommender:
    """Fit, rank, evaluate, save, and load a two-tower recommender."""

    def __init__(self, cfg: Config | None = None) -> None:
        self.cfg = cfg or Config()
        self.model: TwoTower | None = None
        self.sampler: NegativeSampler | None = None
        self.trainer: Trainer | None = None
        self.index: LSHIndex | None = None
        self.user_vecs: dict[int, np.ndarray] = {}
        self.item_vecs: dict[int, np.ndarray] = {}
        self.popularity: np.ndarray = np.empty(0, dtype=np.int32)
        self.popular_item_ids: list[int] = []

    def _make_csr(
        self,
        interactions: list[tuple[int, int, float]],
        n_users: int,
        n_items: int,
    ) -> CSRMatrix:
        if not interactions:
            return CSRMatrix.from_coo(
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float32),
                (n_users, n_items),
            )
        rows = np.asarray([row[0] for row in interactions], dtype=np.int32)
        cols = np.asarray([row[1] for row in interactions], dtype=np.int32)
        values = np.asarray([row[2] for row in interactions], dtype=np.float32)
        return CSRMatrix.from_coo(rows, cols, values, (n_users, n_items))

    def fit(
        self,
        user_vecs: dict[int, np.ndarray],
        item_vecs: dict[int, np.ndarray],
        interactions: list[tuple[int, int, float]],
        val_ratio: float = 0.1,
    ) -> "Recommender":
        """Train the model and build the item ANN index."""
        if not user_vecs or not item_vecs:
            raise ValueError("user_vecs and item_vecs must not be empty")
        self.user_vecs = user_vecs
        self.item_vecs = item_vecs
        self.cfg.user_dim = int(next(iter(user_vecs.values())).shape[-1])
        self.cfg.item_dim = int(next(iter(item_vecs.values())).shape[-1])
        if not self.cfg.use_projector:
            if self.cfg.user_dim != self.cfg.emb_dim:
                raise ValueError("use_projector=False requires user_dim == emb_dim")
            if self.cfg.item_dim != self.cfg.emb_dim:
                raise ValueError("use_projector=False requires item_dim == emb_dim")

        train_interactions, val_interactions = train_val_split(
            interactions,
            val_ratio=val_ratio,
            seed=42,
        )
        n_users = max(
            max(user_vecs, default=-1),
            max((row[0] for row in train_interactions), default=-1),
            max((row[0] for row in val_interactions), default=-1),
        ) + 1
        n_items = max(max(item_vecs), max((row[1] for row in interactions),
                                          default=-1)) + 1
        n_users = max(n_users, max((row[0] for row in interactions), default=-1) + 1)
        train_csr = self._make_csr(train_interactions, n_users, n_items)
        val_csr = self._make_csr(val_interactions, n_users, n_items)

        popularity = np.bincount(
            np.asarray([row[1] for row in interactions], dtype=np.int32),
            weights=np.asarray([row[2] for row in interactions], dtype=np.float32),
            minlength=n_items,
        ).astype(np.float32)
        self.popularity = popularity
        self.popular_item_ids = [
            int(identifier)
            for identifier in np.argsort(-popularity, kind="stable")
            if int(identifier) in item_vecs
        ]
        self.sampler = NegativeSampler(popularity)
        self.model = TwoTower(self.cfg)
        self.trainer = Trainer(self.model, self.sampler, self.cfg)
        self.trainer.train(train_csr, user_vecs, item_vecs, epochs=self.cfg.epochs)

        item_ids = sorted(item_vecs)
        projected = np.asarray(
            [self.model.item_vector(item_vecs[item_id]) for item_id in item_ids],
            dtype=np.float32,
        )
        self.index = LSHIndex(
            dim=self.cfg.emb_dim,
            num_tables=self.cfg.lsh_num_tables,
            num_hashes=self.cfg.lsh_num_hashes,
            seed=42,
        )
        self.index.add(item_ids, projected)
        self._val_csr = val_csr
        return self

    def recommend(self, user_id: int, k: int = 10) -> list[int]:
        """Recommend top-k items with exact re-ranking."""
        if k <= 0:
            return []
        if user_id not in self.user_vecs or self.model is None or self.index is None:
            return self.popular_item_ids[:k]
        query = self.model.user_vector(self.user_vecs[user_id])
        candidate_limit = max(k * 10, k)
        candidates = self.index.search(query, k=candidate_limit)
        if len(candidates) < k:
            candidates.extend(
                identifier for identifier in sorted(self.item_vecs)
                if identifier not in set(candidates)
            )
        candidate_ids = candidates[:candidate_limit]
        scores = np.asarray(
            [self.score(user_id, item_id) for item_id in candidate_ids],
            dtype=np.float32,
        )
        ranking = np.argsort(-scores, kind="stable")[:k]
        return [candidate_ids[int(index)] for index in ranking]

    def score(self, user_id: int, item_id: int) -> float:
        """Return dot-product score plus global bias."""
        if self.model is None:
            return 0.0
        if user_id not in self.user_vecs or item_id not in self.item_vecs:
            return 0.0
        user = self.model.user_vector(self.user_vecs[user_id])
        item = self.model.item_vector(self.item_vecs[item_id])
        return float(np.dot(user, item) + self.model.global_bias)

    def evaluate(
        self,
        val_interactions: list[tuple[int, int, float]],
        k: int = 10,
    ) -> dict[str, float]:
        """Evaluate Recall@K and NDCG@K for the supplied validation interactions."""
        n_users = max(max(self.user_vecs, default=-1),
                      max((row[0] for row in val_interactions), default=-1)) + 1
        n_items = max(max(self.item_vecs, default=-1),
                      max((row[1] for row in val_interactions), default=-1)) + 1
        csr = self._make_csr(val_interactions, n_users, n_items)
        truth: dict[int, list[int]] = {}
        for user_id, item_id, _ in val_interactions:
            truth.setdefault(user_id, []).append(item_id)
        recalls: list[float] = []
        ndcgs: list[float] = []
        for user_id, item_ids in truth.items():
            if user_id not in self.user_vecs:
                continue
            recommended = self.recommend(user_id, k=k)
            truth_set = set(item_ids)
            if not truth_set:
                continue
            hit_count = len(set(recommended) & truth_set)
            recalls.append(hit_count / len(truth_set))
            dcg = sum(
                1.0 / np.log2(rank + 1.0)
                for rank, item_id in enumerate(recommended, start=1)
                if item_id in truth_set
            )
            ideal_count = min(len(truth_set), k)
            idcg = sum(
                1.0 / np.log2(rank + 1.0)
                for rank in range(1, ideal_count + 1)
            )
            ndcgs.append(dcg / idcg if idcg else 0.0)
        return {
            "Recall@K": float(np.mean(recalls, dtype=np.float32)) if recalls else 0.0,
            "NDCG@K": float(np.mean(ndcgs, dtype=np.float32)) if ndcgs else 0.0,
        }

    def save(self, path: str | Path) -> None:
        """Save model, projectors, LSH planes, and vector references to NPZ."""
        if self.model is None:
            raise RuntimeError("cannot save an unfitted recommender")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {
            "global_bias": np.asarray([self.model.global_bias], dtype=np.float32),
            "item_ids": np.asarray(sorted(self.item_vecs), dtype=np.int32),
            "user_ids": np.asarray(sorted(self.user_vecs), dtype=np.int32),
            "lsh_planes": np.asarray(self.index.planes, dtype=np.float32),
            "item_vectors": np.asarray(
                [self.item_vecs[item_id] for item_id in sorted(self.item_vecs)],
                dtype=np.float32,
            ),
            "user_vectors": np.asarray(
                [self.user_vecs[user_id] for user_id in sorted(self.user_vecs)],
                dtype=np.float32,
            ),
            "popularity": np.asarray(self.popularity, dtype=np.float32),
            "use_projector": np.asarray([self.cfg.use_projector], dtype=np.bool_),
            "emb_dim": np.asarray([self.cfg.emb_dim], dtype=np.int32),
            "user_dim": np.asarray([self.cfg.user_dim], dtype=np.int32),
            "item_dim": np.asarray([self.cfg.item_dim], dtype=np.int32),
        }
        if self.model.use_projector:
            arrays["user_w"] = np.asarray(self.model.user_proj.W, dtype=np.float32)
            arrays["user_b"] = np.asarray(self.model.user_proj.b, dtype=np.float32)
            arrays["item_w"] = np.asarray(self.model.item_proj.W, dtype=np.float32)
            arrays["item_b"] = np.asarray(self.model.item_proj.b, dtype=np.float32)
        np.savez_compressed(destination, **arrays)

    def load(self, path: str | Path) -> "Recommender":
        """Load a previously saved recommender and rebuild references/index."""
        source = Path(path)
        with np.load(source, allow_pickle=False) as data:
            use_projector = bool(data["use_projector"][0])
            emb_dim = int(data["emb_dim"][0])
            user_dim = int(data["user_dim"][0])
            item_dim = int(data["item_dim"][0])
            global_bias = np.float32(data["global_bias"][0])
            item_ids = np.asarray(data["item_ids"], dtype=np.int32)
            user_ids = np.asarray(data["user_ids"], dtype=np.int32)
            item_vectors = np.asarray(data["item_vectors"], dtype=np.float32)
            user_vectors = np.asarray(data["user_vectors"], dtype=np.float32)
            popularity = np.asarray(data["popularity"], dtype=np.float32)
            lsh_planes = np.asarray(data["lsh_planes"], dtype=np.float32)
            projector_arrays = (
                np.asarray(data["user_w"], dtype=np.float32),
                np.asarray(data["user_b"], dtype=np.float32),
                np.asarray(data["item_w"], dtype=np.float32),
                np.asarray(data["item_b"], dtype=np.float32),
            ) if use_projector else None

        self.cfg.use_projector = use_projector
        self.cfg.emb_dim = emb_dim
        self.cfg.user_dim = user_dim
        self.cfg.item_dim = item_dim
        self.user_vecs = {
            int(identifier): vector
            for identifier, vector in zip(user_ids, user_vectors)
        }
        self.item_vecs = {
            int(identifier): vector
            for identifier, vector in zip(item_ids, item_vectors)
        }
        self.popularity = popularity
        self.popular_item_ids = [
            int(identifier)
            for identifier in np.argsort(-popularity, kind="stable")
            if int(identifier) in self.item_vecs
        ]
        self.model = TwoTower(self.cfg)
        self.model.global_bias = global_bias
        if use_projector:
            assert projector_arrays is not None
            self.model.user_proj.W = projector_arrays[0]
            self.model.user_proj.b = projector_arrays[1]
            self.model.item_proj.W = projector_arrays[2]
            self.model.item_proj.b = projector_arrays[3]
        projected_items = np.asarray(
            [self.model.item_vector(vector) for vector in item_vectors],
            dtype=np.float32,
        )
        num_tables, num_hashes, dim = lsh_planes.shape
        self.index = LSHIndex(dim, num_tables, num_hashes)
        self.index.planes = lsh_planes
        self.index.add(item_ids.tolist(), projected_items)
        return self