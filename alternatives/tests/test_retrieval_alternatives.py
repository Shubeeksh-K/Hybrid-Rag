"""Tests of the alternative search code: Matryoshka funnel, all search modes, hierarchical parents.

Need the chunk files built by `python -m alternatives.chunking.run_all`.
"""
import zlib

import numpy as np
import pytest

from alternatives.retrieval.dense_matryoshka import DenseIndex, mrl_vectors
from alternatives.retrieval.hybrid_modes import CHUNK_DIR, Retriever
from src.retrieval.bm25 import lexical_tokens

HAVE_CHUNKS = (CHUNK_DIR / "chunks_equation.jsonl").exists()
needs_chunks = pytest.mark.skipif(not HAVE_CHUNKS, reason="run alternatives.chunking.run_all first")


# ---- dense (fake embedder, no model download) ---------------------------------
class FakeEmbedder:
    key, layer_norm = "fake", False

    def embed(self, texts, kind):
        out = np.zeros((len(texts), 256), dtype=np.float32)
        for r, t in enumerate(texts):
            for w in lexical_tokens(t):
                out[r, zlib.crc32(w.encode()) % 256] += 1.0
        return out


def test_mrl_truncation_is_normalized_prefix():
    raw = np.random.default_rng(0).normal(size=(4, 32)).astype(np.float32)
    short = mrl_vectors(raw, 8, False)
    assert short.shape == (4, 8) and np.allclose(np.linalg.norm(short, axis=1), 1)
    p = raw[:, :8] / np.linalg.norm(raw[:, :8], axis=1, keepdims=True)
    assert np.allclose(short, p, atol=1e-6)


@needs_chunks
def test_funnel_modes():
    r = Retriever("section")
    d = DenseIndex(r.chunks, FakeEmbedder(), "section", short_dim=64, shortlist=10, cache=False)
    q = "scalar field Klein-Gordon equation action"
    full, short, funnel = (d.scores(q, m) for m in ("full", "short", "funnel"))
    assert np.isfinite(full).all() and np.isfinite(short).all()
    assert np.isfinite(funnel).sum() == 10
    shortlist = set(np.argsort(-short)[:10])
    assert set(np.flatnonzero(np.isfinite(funnel))) == shortlist
    d_all = DenseIndex(r.chunks, FakeEmbedder(), "section", short_dim=64, shortlist=len(r.chunks), cache=False)
    assert d_all.scores(q, "funnel").argmax() == full.argmax()  # full shortlist == full search


# ---- retriever -------------------------------------------------------------------
@pytest.fixture(scope="module")
def retr():
    r = Retriever("equation")
    r.dense = DenseIndex(r.chunks, FakeEmbedder(), "equation", short_dim=64, cache=False)
    return r


@needs_chunks
@pytest.mark.parametrize("mode", ["bm25", "dense", "symbol", "hybrid", "rrf"])
def test_all_modes_return_sorted_hits(retr, mode):
    hits = retr.retrieve(r"\Box\phi + m^2\phi = 0", k=5, mode=mode)
    assert len(hits) == 5
    assert [h.rank for h in hits] == [1, 2, 3, 4, 5]
    assert all(a.score >= b.score for a, b in zip(hits, hits[1:]))


@needs_chunks
def test_symbol_query_finds_klein_gordon_variation(retr):
    top = retr.retrieve(r"\Box\phi + m^2\phi = 0", k=3, mode="symbol")
    assert any("6:eq3" in h.chunk.equation_ids for h in top)


@needs_chunks
def test_symbol_signal_abstains_without_math(retr):
    assert retr.symbol.scores("How is the Klein-Gordon equation derived?").sum() == 0


@needs_chunks
def test_hierarchical_hits_carry_parent():
    r = Retriever("hierarchical")
    hits = r.retrieve(r"\partial_\mu\phi\partial^\mu\phi", k=5, mode="bm25")
    for h in hits:
        assert (h.parent is None) == (h.chunk.parent_id is None)
        if h.parent:
            assert h.parent.chunk_id == h.chunk.parent_id
