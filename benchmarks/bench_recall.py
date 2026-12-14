"""Print a text recall table for exact and LSH rankings."""

from __future__ import annotations

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from index.lsh import LSHIndex


def main() -> None:
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(5000, 32)).astype(np.float32)
    ids = np.arange(5000, dtype=np.int32)
    index = LSHIndex(32, num_tables=16, num_hashes=8)
    index.add(ids, vectors)
    query = rng.normal(size=32).astype(np.float32)
    exact_ranking = np.argsort(-(vectors @ query), kind="stable")[:100].tolist()
    exact = set(exact_ranking)

    print("K | LSH recall | Exact recall")
    print("--|------------|-------------")
    for k in (1, 5, 10, 50, 100):
        approximate = set(index.search(query, k=k))
        lsh_recall = len(approximate & set(exact_ranking[:k])) / max(k, 1)
        print(f"{k} | {lsh_recall:.4f} | 1.0000")


if __name__ == "__main__":
    main()
