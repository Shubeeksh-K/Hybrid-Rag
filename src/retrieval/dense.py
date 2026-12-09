"""Dense search: find chunks whose meaning is close to the question.

An embedding model turns a text into a list of numbers (a vector) so that texts with similar
meaning get similar vectors. Every chunk is embedded once and the vectors are saved on disk.
A question is embedded when it is asked, and every chunk is scored by how close its vector is
to the question's vector (cosine similarity).

The embedding model sits behind the small `Embedder` interface, so tests can use a fake one.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..chunking.base import Chunk, index_text
from ..paths import PROCESSED
from .model_loading import MODEL_LOAD_LOCK

CACHE_DIR = PROCESSED / "index"


class Embedder(Protocol):
    """Anything that can turn texts into vectors."""

    key: str  # short name, used in the cache file name

    def embed(self, texts: list[str], kind: str) -> np.ndarray:
        """Return one vector per text. `kind` is "document" (a chunk) or "query" (a question)."""


@dataclass
class QwenEmbedder:
    """Qwen3-Embedding-0.6B, the embedding model of the final system (1,024 numbers per text).

    The model was trained to expect an instruction in front of a question, so questions get
    one; chunks do not. The model is downloaded on first use and loaded only when needed.
    """

    model_name: str = "Qwen/Qwen3-Embedding-0.6B"
    key: str = "qwen3-1024"
    query_prefix: str = ("Instruct: Given a question about quantum field theory, retrieve passages "
                         "from lecture notes that answer it\nQuery: ")
    max_seq_length: int = 1024
    batch_size: int = 8

    def __post_init__(self):
        self._model = None

    def _load(self):
        with MODEL_LOAD_LOCK:
            if self._model is None:
                import torch
                from sentence_transformers import SentenceTransformer
                device = "mps" if torch.backends.mps.is_available() else "cpu"
                model = SentenceTransformer(self.model_name, device=device)
                model.max_seq_length = self.max_seq_length
                self._model = model
        return self._model

    def embed(self, texts: list[str], kind: str) -> np.ndarray:
        """Embed texts; questions (`kind="query"`) get the instruction prefix."""
        prefix = self.query_prefix if kind == "query" else ""
        vectors = self._load().encode([prefix + t for t in texts], batch_size=self.batch_size,
                                      convert_to_numpy=True, normalize_embeddings=False,
                                      show_progress_bar=len(texts) > 64)
        return vectors.astype(np.float32)


@dataclass
class NomicEmbedder:
    """nomic-embed-text-v1.5 (768 numbers per text), the embedding model of the first system.

    The derivation checker still looks up its evidence with this model, because that is the
    setting its accuracy was measured with (see docs/final_approach.md, section C3). Each
    vector is normalised across its numbers before use, as the model's authors recommend.
    Downloading the model runs code shipped in its repository (`trust_remote_code`).
    """

    model_name: str = "nomic-ai/nomic-embed-text-v1.5"
    key: str = "nomic768-ln"
    max_seq_length: int = 1024
    batch_size: int = 16
    device: str | None = None

    def __post_init__(self):
        self._model = None

    def _load(self):
        with MODEL_LOAD_LOCK:
            if self._model is None:
                import torch
                from sentence_transformers import SentenceTransformer
                device = self.device or ("mps" if torch.backends.mps.is_available() else "cpu")
                model = SentenceTransformer(self.model_name, device=device, trust_remote_code=True)
                model.max_seq_length = self.max_seq_length
                self._model = model
        return self._model

    def embed(self, texts: list[str], kind: str) -> np.ndarray:
        """Embed texts with the prefix the model expects for chunks or questions."""
        prefix = "search_query: " if kind == "query" else "search_document: "
        raw = self._load().encode([prefix + t for t in texts], batch_size=self.batch_size,
                                  convert_to_numpy=True, normalize_embeddings=False,
                                  show_progress_bar=len(texts) > 64).astype(np.float32)
        return (raw - raw.mean(axis=1, keepdims=True)) / (raw.std(axis=1, keepdims=True) + 1e-5)


def unit_length(vectors: np.ndarray) -> np.ndarray:
    """Scale each vector to length 1, so a dot product between two of them is their cosine."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def _fingerprint(texts: list[str], embedder_key: str) -> str:
    """A hash of everything the saved vectors depend on, to detect stale caches."""
    h = hashlib.sha256(embedder_key.encode())
    for t in texts:
        h.update(t.encode())
    return h.hexdigest()


class DenseIndex:
    """All chunk vectors, searchable by question.

    `name` identifies the chunk set in the cache file name (e.g. "recursive+enrich"). The
    vectors are recomputed whenever the chunk texts or the embedding model change.
    """

    def __init__(self, chunks: list[Chunk], embedder: Embedder, name: str, use_cache: bool = True):
        self.embedder = embedder
        self.vectors = unit_length(self._load_or_embed([index_text(c) for c in chunks], name, use_cache))

    def _load_or_embed(self, texts: list[str], name: str, use_cache: bool) -> np.ndarray:
        path = CACHE_DIR / f"{name}__{self.embedder.key}.npy"
        meta = path.with_suffix(".json")
        fingerprint = _fingerprint(texts, self.embedder.key)
        if use_cache and path.exists() and meta.exists() and json.loads(meta.read_text())["fp"] == fingerprint:
            return np.load(path)
        vectors = self.embedder.embed(texts, "document")
        if use_cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, vectors)
            meta.write_text(json.dumps({"fp": fingerprint, "n": len(texts), "dim": int(vectors.shape[1])}))
        return vectors

    def scores(self, query: str) -> np.ndarray:
        """Cosine similarity between the question and every chunk."""
        q = unit_length(self.embedder.embed([query], "query"))
        return (self.vectors @ q[0]).astype(np.float32)
