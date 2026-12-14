"""Locality-sensitive hashing index implemented with NumPy."""

from __future__ import annotations

import numpy as np


class LSHIndex:
    """Random hyperplane LSH index for approximate vector search."""

    def __init__(
        self,
        dim: int,
        num_tables: int = 16,
        num_hashes: int = 8,
        seed: int = 42,
    ) -> None:
        if dim <= 0 or num_tables <= 0 or num_hashes <= 0:
            raise ValueError("LSH dimensions and counts must be positive")
        self.dim = int(dim)
        self.num_tables = int(num_tables)
        self.num_hashes = int(num_hashes)
        rng = np.random.default_rng(seed)
        self.planes = rng.standard_normal(
            (num_tables, num_hashes, dim)
        ).astype(np.float32)
        self.buckets: list[dict[int, list[int]]] = [
            {} for _ in range(num_tables)
        ]
        self.ids: list[int] = []
        self.vectors: dict[int, np.ndarray] = {}

    def _hash(self, vecs: np.ndarray, table_idx: int) -> np.ndarray:
        """Map 1-D or 2-D vectors to packed integer signatures."""
        vectors = np.asarray(vecs, dtype=np.float32)
        single = vectors.ndim == 1
        if single:
            vectors = vectors[None, :]
        if vectors.shape[-1] != self.dim:
            raise ValueError("vector dimension does not match LSH index")
        signs = np.asarray(
            (self.planes[table_idx] @ vectors.T) >= 0.0,
            dtype=np.int32,
        )
        weights = np.left_shift(
            np.ones(self.num_hashes, dtype=np.int64),
            np.arange(self.num_hashes, dtype=np.int64),
        )
        packed = np.asarray(signs.T @ weights, dtype=np.int64)
        return packed[0] if single else packed

    def add(self, ids: list[int] | np.ndarray, vecs: np.ndarray) -> None:
        """Insert vectors and retain their externally visible item IDs."""
        identifiers = np.asarray(ids, dtype=np.int32).reshape(-1)
        vectors = np.asarray(vecs, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors[None, :]
        if identifiers.size != vectors.shape[0]:
            raise ValueError("ids and vecs must contain the same row count")
        if vectors.shape[-1] != self.dim:
            raise ValueError("vector dimension does not match LSH index")

        for table_idx in range(self.num_tables):
            signatures = self._hash(vectors, table_idx)
            for identifier, signature in zip(identifiers, signatures):
                key = int(signature)
                self.buckets[table_idx].setdefault(key, []).append(int(identifier))
        for identifier, vector in zip(identifiers, vectors):
            item_id = int(identifier)
            self.ids.append(item_id)
            self.vectors[item_id] = np.asarray(vector, dtype=np.float32)

    def search(self, query: np.ndarray, k: int = 100) -> list[int]:
        """Return a de-duplicated union of candidate items."""
        if k <= 0:
            return []
        candidates: list[int] = []
        seen: set[int] = set()
        for table_idx in range(self.num_tables):
            signature = int(self._hash(query, table_idx))
            nearby_keys = sorted(
                self.buckets[table_idx],
                key=lambda key: (key ^ signature).bit_count(),
            )
            for bucket_key in nearby_keys:
                for identifier in self.buckets[table_idx][bucket_key]:
                    if identifier not in seen:
                        seen.add(identifier)
                        candidates.append(identifier)
        if candidates and all(identifier in self.vectors for identifier in candidates):
            query_vector = np.asarray(query, dtype=np.float32)
            candidate_vectors = np.asarray(
                [self.vectors[identifier] for identifier in candidates],
                dtype=np.float32,
            )
            similarities = candidate_vectors @ query_vector
            ranking = np.argsort(-similarities, kind="stable")[:k]
            return [candidates[int(index)] for index in ranking]
        return candidates