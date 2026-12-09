"""Second look at the best results: a model reads the question and a chunk together.

The first search scores the question and each chunk separately, which is fast but coarse.
A "reranker" (here BAAI/bge-reranker-v2-m3) reads the question and one chunk side by side and
gives a more careful relevance score, but it is slower, so it only re-scores the best few.
"""
from __future__ import annotations

import numpy as np

from .model_loading import MODEL_LOAD_LOCK

RERANK_MODEL = "BAAI/bge-reranker-v2-m3"


class Reranker:
    """Scores (question, passage) pairs. The model loads on first use; scores are remembered."""

    def __init__(self, model_name: str = RERANK_MODEL, max_length: int = 1024, batch_size: int = 8):
        self.model_name, self.max_length, self.batch_size = model_name, max_length, batch_size
        self._model = None
        self._seen: dict[tuple[str, str], float] = {}

    def _load(self):
        with MODEL_LOAD_LOCK:
            if self._model is None:
                import torch
                from sentence_transformers import CrossEncoder
                device = "mps" if torch.backends.mps.is_available() else "cpu"
                self._model = CrossEncoder(self.model_name, device=device, max_length=self.max_length)
        return self._model

    def scores(self, query: str, passages: list[str]) -> np.ndarray:
        """Relevance of each passage to the question (higher is more relevant)."""
        unscored = [p for p in dict.fromkeys(passages) if (query, p) not in self._seen]
        if unscored:
            out = self._load().predict([(query, p) for p in unscored], batch_size=self.batch_size,
                                       show_progress_bar=False)
            for p, s in zip(unscored, out):
                self._seen[(query, p)] = float(s)
        return np.array([self._seen[(query, p)] for p in passages], dtype=float)
