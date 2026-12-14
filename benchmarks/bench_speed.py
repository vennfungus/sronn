"""Text benchmark for recommendation inference and LSH versus brute force."""

from __future__ import annotations

import time
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from index.lsh import LSHIndex


def percentile(values: list[float], percentile_value: float) -> float:
    array = np.asarray(values, dtype=np.float64)
    return float(np.percentile(array, percentile_value))


def main() -> None:
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(10_000, 32)).astype(np.float32)
    ids = np.arange(10_000, dtype=np.int32)
    index = LSHIndex(32, num_tables=16, num_hashes=8)
    index.add(ids, vectors)
    queries = rng.normal(size=(1000, 32)).astype(np.float32)

    lsh_times: list[float] = []
    brute_times: list[float] = []
    for query in queries:
        start = time.perf_counter()
        index.search(query, k=100)
        lsh_times.append(time.perf_counter() - start)

        start = time.perf_counter()
        scores = vectors @ query
        np.argsort(-scores, kind="stable")[:100]
        brute_times.append(time.perf_counter() - start)

    print(f"lsh_p50_ms={percentile(lsh_times, 50.0) * 1000:.3f}")
    print(f"lsh_p99_ms={percentile(lsh_times, 99.0) * 1000:.3f}")
    print(f"brute_p50_ms={percentile(brute_times, 50.0) * 1000:.3f}")
    print(f"brute_p99_ms={percentile(brute_times, 99.0) * 1000:.3f}")


if __name__ == "__main__":
    main()
