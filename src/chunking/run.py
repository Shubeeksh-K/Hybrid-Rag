"""Build the final chunk file (recursive chunks) and print a short size report.

    uv run python -m src.chunking.run

The other chunking methods we compared are built by `python -m alternatives.chunking.run_all`.
"""
from __future__ import annotations

from ..parser.schema import Document
from ..paths import PARSED_NOTES, chunk_file
from .base import save_jsonl, summarize
from .recursive import chunk_recursive


def main() -> None:
    """Chunk the parsed notes and save the result."""
    doc = Document.load(PARSED_NOTES)
    chunks = chunk_recursive(doc)
    save_jsonl(chunks, chunk_file("recursive"))
    for name, value in summarize(chunks, doc).items():
        print(f"{name:<18}{value}")


if __name__ == "__main__":
    main()
