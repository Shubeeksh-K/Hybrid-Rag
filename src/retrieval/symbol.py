"""Symbol search: match mathematical notation instead of words.

The same formula can be typed many ways (`\\phi`, `\\varphi`, `ϕ`; `\\partial_\\mu` or
`\\partial_\\nu`). The normalizer (parser/normalizer.py) reduces each chunk's formulas to
canonical symbol tokens, and the question's formulas are reduced the same way. The two are
then matched with BM25, so rare structures such as `PARTIAL[mu](PHI)` count far more than a
bare `m`. A question without mathematics gives no symbol scores at all.
"""
from __future__ import annotations

import numpy as np

from ..chunking.base import Chunk
from ..parser.normalizer import symbols_of_query, symbols_of_text
from .bm25 import BM25


class SymbolIndex:
    """Notation search: matches the mathematical symbols of a question against each chunk's."""

    def __init__(self, chunks: list[Chunk]):
        self.docs = [symbols_of_text(c.text) for c in chunks]
        self.bm25 = BM25(self.docs)
        self.n = len(chunks)

    def scores(self, query: str) -> np.ndarray:
        """The symbol score of every chunk (all zero when the question has no mathematics)."""
        q = symbols_of_query(query)
        return self.bm25.scores(q) if q else np.zeros(self.n)
