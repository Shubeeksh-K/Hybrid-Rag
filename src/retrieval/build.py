"""Embed every chunk of the final system once and save the vectors.

    uv run python -m src.retrieval.build

Run after `src.chunking.run` and `src.retrieval.enrich`. Later searches load the saved vectors
instead of embedding again. (Without this step the first search does it, which takes a few minutes.)
"""
from __future__ import annotations

import time

from ..chunking.base import load_jsonl
from ..paths import chunk_file
from .dense import CACHE_DIR, DenseIndex, QwenEmbedder
from .enrich import add_descriptions
from .pipeline import STRATEGY


def main() -> None:
    """Embed the described chunks and save the vectors."""
    start = time.time()
    chunks = add_descriptions(load_jsonl(chunk_file(STRATEGY)), STRATEGY)
    DenseIndex(chunks, QwenEmbedder(), f"{STRATEGY}+enrich")
    print(f"{len(chunks)} chunks embedded in {time.time() - start:.0f}s -> {CACHE_DIR}")


if __name__ == "__main__":
    main()
