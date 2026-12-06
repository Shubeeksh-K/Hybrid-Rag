"""Tests of the search pieces: symbol normalizer, keyword search, dense search, hybrid search."""
import numpy as np
import pytest

from src.chunking.base import load_jsonl
from src.parser.normalizer import symbols_of_latex, symbols_of_query, symbols_of_text
from src.paths import chunk_file
from src.retrieval.bm25 import BM25, lexical_tokens
from src.retrieval.dense import DenseIndex, unit_length
from src.retrieval.hybrid import HybridRetriever, rescale
from src.retrieval.symbol import SymbolIndex
from tests.fakes import FakeEmbedder, make_chunk


# ---- normalizer --------------------------------------------------------------
@pytest.mark.parametrize("latex", [r"\phi", "ϕ", "φ", r"\varphi"])
def test_phi_variants_same_symbol(latex):
    assert symbols_of_latex(latex) == ["PHI"]


def test_operator_and_index_notation():
    assert "PARTIAL[mu](PHI)" in symbols_of_latex(r"\partial_\mu \phi")
    assert "PARTIAL[_](PHI)" in symbols_of_latex(r"\partial_\nu \phi")  # relabel-invariant
    assert "g[mu,nu]" in symbols_of_latex(r"g_{\mu\nu}")
    assert "g^[mu,nu]" in symbols_of_latex(r"g^{\mu\nu}")  # up vs down differ
    assert "m^[2]" in symbols_of_latex("m^2")
    assert "BOX(PHI)" in symbols_of_latex(r"\Box\phi")


def test_text_and_query_extraction():
    assert symbols_of_text("the field $\\phi$ obeys prose") == ["PHI"]
    assert symbols_of_query("How is the Klein-Gordon equation derived?") == []
    assert "BOX(PHI)" in symbols_of_query(r"\Box\phi + m^2\phi = 0")
    assert "m" not in symbols_of_query("what is the field?")


# ---- lexical ------------------------------------------------------------------
def test_lexical_tokens_split_latex():
    assert lexical_tokens(r"\partial_\mu\phi, Klein-Gordon") == ["partial", "mu", "phi", "klein", "gordon"]


def test_bm25_ranks_matching_doc_first():
    bm = BM25([["scalar", "field"], ["dirac", "spinor"], ["scalar", "scalar", "mass"]])
    s = bm.scores(["dirac"])
    assert s.argmax() == 1 and s[0] == 0
    assert bm.scores(["zzz"]).sum() == 0


# ---- dense (fake embedder, no model download) ----------------------------------
CHUNKS = [make_chunk(1, "the klein gordon equation"), make_chunk(2, "gordon gordon klein equation action"),
          make_chunk(3, r"photons and $\Box\phi = 0$"), make_chunk(4, "unrelated renormalization")]


def test_unit_length_makes_dot_product_a_cosine():
    v = unit_length(np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32))
    assert np.allclose(v[0], [0.6, 0.8]) and np.allclose(v[1], [0.0, 0.0])


def test_dense_scores_rank_shared_words_first():
    index = DenseIndex(CHUNKS, FakeEmbedder(), "t", use_cache=False)
    scores = index.scores("klein gordon equation")
    assert scores.shape == (4,) and scores.argmax() in (0, 1) and scores[3] < scores[0]


def test_dense_cache_is_reused_and_invalidated(tmp_path, monkeypatch):
    monkeypatch.setattr("src.retrieval.dense.CACHE_DIR", tmp_path)

    class Counting(FakeEmbedder):
        calls = 0

        def embed(self, texts, kind):
            Counting.calls += kind == "document"
            return super().embed(texts, kind)

    DenseIndex(CHUNKS, Counting(), "t")
    DenseIndex(CHUNKS, Counting(), "t")
    assert Counting.calls == 1                       # second load came from disk
    DenseIndex(CHUNKS[:3], Counting(), "t")
    assert Counting.calls == 2                       # different texts: recomputed


# ---- hybrid -------------------------------------------------------------------------
@pytest.fixture
def retriever():
    return HybridRetriever(list(CHUNKS), DenseIndex(CHUNKS, FakeEmbedder(), "t", use_cache=False))


def test_rescale_maps_candidates_to_unit_range():
    s = np.array([5.0, 1.0, 3.0, 99.0])
    out = rescale(s, np.array([0, 1, 2]))
    assert list(out) == [1.0, 0.0, 0.5, 0.0]        # chunk 3 is not a candidate


def test_hybrid_hits_are_ranked_and_carry_signals(retriever):
    hits = retriever.retrieve("klein gordon equation", k=3)
    assert [h.rank for h in hits] == [1, 2, 3]
    assert all(a.score >= b.score for a, b in zip(hits, hits[1:]))
    assert hits[0].chunk.chunk_id in ("t:1", "t:2") and set(hits[0].signals) >= {"dense", "keyword"}


def test_silent_signal_is_left_out(retriever):
    hits = retriever.retrieve("klein gordon equation", k=4)     # no mathematics in the question
    assert all("symbol" not in h.signals for h in hits)
    assert "symbol" in retriever.retrieve(r"\Box\phi = 0", k=1)[0].signals


def test_symbol_signal_abstains_without_math():
    assert SymbolIndex(CHUNKS).scores("How is the Klein-Gordon equation derived?").sum() == 0


@pytest.mark.skipif(not chunk_file("recursive").exists(), reason="run src.chunking.run first")
def test_symbol_query_finds_klein_gordon_variation():
    chunks = load_jsonl(chunk_file("recursive"))
    top = np.argsort(-SymbolIndex(chunks).scores(r"\Box\phi + m^2\phi = 0"))[:3]
    assert any("6:eq3" in chunks[i].equation_ids + chunks[i].cut_equation_ids for i in top)
