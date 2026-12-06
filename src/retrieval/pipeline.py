"""The final search pipeline, from a question to a ranked list of chunks.

    1. hybrid search (keyword + symbol + dense) over recursive chunks that carry a
       plain-language description, keeping the best `pool` results;
    2. a reranker re-scores those and puts them in its own order.

Step 2 is skipped for questions that contain mathematics: the reranker is a general language
model and, on those questions, it ranked worse than the hybrid search (see docs/final_approach.md).
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from ..chunking.base import index_text, load_jsonl
from ..parser.normalizer import symbols_of_query
from ..paths import chunk_file
from .dense import DenseIndex, Embedder, QwenEmbedder
from .enrich import add_descriptions
from .hybrid import Hit, HybridRetriever
from .rerank import Reranker

STRATEGY = "recursive"   # the chunking method of the final system
POOL = 40                # how many hybrid results the reranker re-scores


class Searcher(Protocol):
    """Anything that can answer a search: the pipeline, or a stand-in in tests."""

    def retrieve(self, query: str, k: int) -> list[Hit]:
        """The k best chunks for a question."""


class SearchPipeline:
    """Hybrid search followed by reranking (see the module docstring)."""

    def __init__(self, retriever: HybridRetriever, reranker: Reranker | None = None, pool: int = POOL):
        self.retriever, self.reranker, self.pool = retriever, reranker, pool
        self.chunks = retriever.chunks

    @classmethod
    def load(cls, strategy: str = STRATEGY, embedder: Embedder | None = None,
             reranker: Reranker | None = None) -> "SearchPipeline":
        """Load chunks, descriptions and vectors from disk and return a ready pipeline.

        Needs the files made by `src.chunking.run` and `src.retrieval.enrich`; the embedding
        model and the reranker are downloaded on first use.
        """
        chunks = add_descriptions(load_jsonl(chunk_file(strategy)), strategy)
        dense = DenseIndex(chunks, embedder or QwenEmbedder(), f"{strategy}+enrich")
        return cls(HybridRetriever(chunks, dense), reranker or Reranker())

    def retrieve(self, query: str, k: int = 5) -> list[Hit]:
        """The k best chunks for a question, best first."""
        rerank = self.reranker is not None and not symbols_of_query(query)
        hits = self.retriever.retrieve(query, k=max(k, self.pool) if rerank else k)
        if rerank and hits:
            scores = self.reranker.scores(query, [index_text(h.chunk) for h in hits])
            order = np.argsort(-scores, kind="stable")
            hits = [Hit(rank, float(scores[i]), hits[i].chunk, {**hits[i].signals, "rerank": float(scores[i])})
                    for rank, i in enumerate(order, 1)]
        return hits[:k]
