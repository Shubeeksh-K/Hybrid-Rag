"""Demo logic without Streamlit, so it can be tested with fakes.

The Streamlit page (streamlit_app.py) only wires inputs to these functions and
draws the results. Nothing here loads a model on import: the embedder and the
retrievers are built by the caller (and cached there).
"""
from __future__ import annotations

from pathlib import Path

from src.retrieval.dense import DenseIndex, Embedder
from src.retrieval.hybrid import Retriever

ROOT = Path(__file__).resolve().parents[1]

# Order shown in the UI: recursive first (default for answering), proposed methods last.
STRATEGIES = ["recursive", "fixed", "section", "equation", "hierarchical"]
MODES = ["hybrid", "rrf", "bm25", "dense", "symbol"]
DENSE_MODES = ["full", "funnel", "short"]

STRATEGY_INFO = {
    "recursive": "Baseline: split on paragraphs/lines, merge to 256 tokens (RAG-library default).",
    "fixed": "Baseline: 256-token windows with 32 overlap, structure-blind.",
    "section": "Baseline: one chunk per section.",
    "equation": "Proposed: equations atomic, grouped, with surrounding sentences.",
    "hierarchical": "Proposed: section > derivation > leaf, all levels in one index.",
}


def build_retriever(strategy: str, embedder: Embedder | None) -> Retriever:
    """Load one chunk file and its indexes. Dense uses the cached embeddings."""
    r = Retriever(strategy)
    if embedder is not None:
        r.dense = DenseIndex(r.chunks, embedder, strategy)
    return r
