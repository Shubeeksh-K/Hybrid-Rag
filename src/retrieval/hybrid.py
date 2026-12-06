"""Hybrid search: combine three ways of matching a question to a chunk.

    keyword  (BM25)   shared words, with rare words counting more
    symbol            shared mathematical notation (see parser/normalizer.py)
    dense             similar meaning (see dense.py)

The three scores are on different scales, so each is rescaled to 0..1 over the candidate
chunks and the three are added with equal weight. Candidates are the best `candidates`
chunks of each signal. A signal that finds nothing at all (for example the symbol signal for
a question without mathematics) is left out instead of adding noise.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..chunking.base import Chunk
from .bm25 import LexicalIndex
from .dense import DenseIndex
from .symbol import SymbolIndex


@dataclass
class Hit:
    """One search result."""

    rank: int
    score: float
    chunk: Chunk
    signals: dict[str, float] = field(default_factory=dict)  # the rescaled score of each signal


def best_indices(scores: np.ndarray, n: int) -> np.ndarray:
    """Positions of the n highest scores (ties keep their original order)."""
    return np.argsort(-scores, kind="stable")[:n]


def rescale(scores: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Rescale scores of the candidates to 0..1 (lowest candidate 0, highest 1); others get 0."""
    out = np.zeros(len(scores))
    values = scores[candidates]
    low, high = values.min(), values.max()
    out[candidates] = (values - low) / (high - low) if high > low else 1.0
    return out


class HybridRetriever:
    """Keyword, symbol and dense search over one set of chunks, combined."""

    def __init__(self, chunks: list[Chunk], dense: DenseIndex, candidates: int = 50):
        self.chunks = chunks
        self.candidates = candidates
        self.keyword = LexicalIndex(chunks)
        self.symbol = SymbolIndex(chunks)
        self.dense = dense

    def signal_scores(self, query: str) -> dict[str, np.ndarray]:
        """The raw score of every chunk under each signal."""
        return {"dense": self.dense.scores(query),
                "keyword": self.keyword.scores(query),
                "symbol": self.symbol.scores(query)}

    def retrieve(self, query: str, k: int = 5) -> list[Hit]:
        """The k best chunks for a question, best first."""
        raw = {name: s for name, s in self.signal_scores(query).items() if np.any(s > 0)}
        if not raw:
            return []
        pool = np.unique(np.concatenate([best_indices(s, self.candidates) for s in raw.values()]))
        rescaled = {name: rescale(s, pool) for name, s in raw.items()}
        total = sum(rescaled.values())
        order = pool[np.argsort(-total[pool], kind="stable")][:k]
        return [Hit(rank, float(total[i]), self.chunks[i], {n: float(v[i]) for n, v in rescaled.items()})
                for rank, i in enumerate(order, 1)]
