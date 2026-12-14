"""Compare projected and direct-vector memory estimates."""

from __future__ import annotations

import tracemalloc

import psutil


def main() -> None:
    tracemalloc.start()
    item_count = 1_000_000
    source_dim = 128
    projected_dim = 64
    direct_bytes = item_count * source_dim * 4
    projected_bytes = item_count * projected_dim * 4
    current, peak = tracemalloc.get_traced_memory()
    process = psutil.Process()
    print(f"direct_item_vectors_bytes={direct_bytes}")
    print(f"projected_item_vectors_bytes={projected_bytes}")
    print(f"tracemalloc_current_bytes={current}")
    print(f"tracemalloc_peak_bytes={peak}")
    print(f"process_rss_bytes={process.memory_info().rss}")


if __name__ == "__main__":
    main()
