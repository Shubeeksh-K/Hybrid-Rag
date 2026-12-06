"""The full retrieval pipeline: optional query expansion -> hybrid candidates -> optional rerank.

Every stage can be switched off, so each one can be measured. With no expander and no
reranker this is exactly `Retriever.retrieve(mode="hybrid")`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.chunking.base import index_text, load_jsonl
from src.parser.normalizer import symbols_of_query

from .dense_matryoshka import PRESETS, DenseIndex, Embedder
from .hybrid_modes import CHUNK_DIR, Hit, Retriever


@dataclass(frozen=True)
class PipelineConfig:
    """Every switch of the experimental pipeline: chunker, embedder, descriptions, expansion, reranking, weights."""
    strategy: str = "recursive"
    embedder: str = "nomic"
    enrich: bool = False
    expand: bool = False
    rerank: bool = False
    weights: tuple[float, float, float] = (1.0, 1.0, 1.0)   # dense, bm25, symbol
    dense_mode: str = "full"
    top_n: int = 50              # candidates per signal
    pool: int = 40               # hybrid results handed to the reranker
    blend: float = 0.0           # weight of the hybrid score next to the reranker score
    rerank_math: bool = True     # False: queries containing mathematics skip the reranker

    def label(self) -> str:
        """A short readable name for the configuration."""
        parts = [self.strategy, self.embedder]
        if self.enrich:
            parts.append("enrich")
        if self.expand:
            parts.append("expand")
        if self.rerank:
            parts.append(f"rerank(b={self.blend:g}{'' if self.rerank_math else ',prose-only'})")
        if self.weights != (1.0, 1.0, 1.0):
            parts.append("w=" + "/".join(f"{w:g}" for w in self.weights))
        return " + ".join(parts)


# The pipeline before this round of work.
BASELINE = PipelineConfig()
# The pipeline chosen on the development questions (see alternatives/results.md). Needs the descriptions
# built by `python -m src.retrieval.enrich` for the chosen chunker.
IMPROVED = PipelineConfig(embedder="qwen3", enrich=True, rerank=True, rerank_math=False)


def _unit(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi > lo else np.ones_like(x)


class Pipeline:
    """Query expansion, hybrid search and optional reranking, each stage switchable."""
    def __init__(self, config: PipelineConfig, retriever: Retriever,
                 reranker=None, expander: Callable[[str], str] | None = None):
        if config.rerank and reranker is None:
            raise ValueError("config.rerank needs a reranker")
        if config.expand and expander is None:
            raise ValueError("config.expand needs an expander")
        self.config, self.retriever = config, retriever
        self.reranker, self.expander = reranker, expander
        self.chunks = retriever.chunks

    def retrieve(self, query: str, k: int = 5, **_ignored) -> list[Hit]:
        """The k best chunks for a question (extra keyword arguments are accepted and ignored)."""
        cfg = self.config
        search = self.expander(query) if cfg.expand else query
        rerank = cfg.rerank and (cfg.rerank_math or not symbols_of_query(query))
        n = max(k, cfg.pool) if rerank else k
        hits = self.retriever.retrieve(search, k=n, mode="hybrid", dense_mode=cfg.dense_mode,
                                       weights=cfg.weights, top_n=cfg.top_n, with_parent=False)
        if rerank and hits:
            # the reranker judges the ORIGINAL question against the real passage text
            scores = self.reranker.scores(query, [index_text(h.chunk) for h in hits])
            final = scores
            if cfg.blend:
                final = _unit(scores) + cfg.blend * _unit(np.array([h.score for h in hits]))
            order = np.argsort(-final, kind="stable")
            hits = [Hit(r, float(final[i]), hits[i].chunk, hits[i].parent,
                        {**hits[i].signals, "rerank": float(scores[i])})
                    for r, i in enumerate(order, 1)]
        return hits[:k]


def load_retriever(config: PipelineConfig, embedder: Embedder | None = None) -> Retriever:
    """Load chunks (with descriptions if enabled) and dense vectors for a configuration."""
    chunks = load_jsonl(CHUNK_DIR / f"chunks_{config.strategy}.jsonl")
    cache_name = config.strategy
    if config.enrich:
        from src.retrieval.enrich import add_descriptions as apply
        chunks = apply(chunks, config.strategy)
        cache_name += "+enrich"
    r = Retriever(config.strategy, chunks=chunks)
    r.dense = DenseIndex(r.chunks, embedder or PRESETS[config.embedder](), cache_name)
    return r


def build(config: PipelineConfig) -> Pipeline:
    """Load everything a configuration needs (indexes, reranker) and return a ready pipeline."""
    reranker = None
    if config.rerank:
        from src.retrieval.rerank import Reranker
        reranker = Reranker()
    return Pipeline(config, load_retriever(config), reranker)
