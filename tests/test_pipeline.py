"""Tests of the search pipeline (hybrid + reranker) and of the chunk descriptions."""
import json

import numpy as np

from src.chunking.base import index_text
from src.retrieval.dense import DenseIndex
from src.retrieval.enrich import add_descriptions, write_descriptions
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.pipeline import SearchPipeline
from tests.fakes import FakeEmbedder, FakeLLM, make_chunk

CHUNKS = [make_chunk(1, "the klein gordon equation"), make_chunk(2, "gordon gordon klein equation action"),
          make_chunk(3, r"photons and \Box\phi = 0"), make_chunk(4, "unrelated renormalization")]


class PrefersRenormalization:
    """A fake reranker: puts the passage about renormalization first, then shorter passages."""

    def __init__(self):
        self.calls = []

    def scores(self, query, passages):
        self.calls.append(query)
        return np.array([100.0 if "renormalization" in p else -len(p) for p in passages])


def retriever():
    return HybridRetriever(list(CHUNKS), DenseIndex(CHUNKS, FakeEmbedder(), "t", use_cache=False))


def test_pipeline_without_reranker_is_plain_hybrid_search():
    expected = [h.chunk.chunk_id for h in retriever().retrieve("klein gordon", k=3)]
    assert [h.chunk.chunk_id for h in SearchPipeline(retriever()).retrieve("klein gordon", k=3)] == expected


def test_reranker_reorders_and_questions_with_math_skip_it():
    reranker = PrefersRenormalization()
    pipeline = SearchPipeline(retriever(), reranker)
    assert pipeline.retrieve("klein gordon renormalization", k=1)[0].chunk.chunk_id == "t:4"
    pipeline.retrieve(r"\Box\phi = 0", k=1)
    assert reranker.calls == ["klein gordon renormalization"]   # the formula question bypassed it


def test_write_descriptions_resumes_and_description_is_searched_not_shown(tmp_path):
    out = tmp_path / "d.json"
    out.write_text(json.dumps({"t:1": "kept"}))
    llm = FakeLLM(["a plain description"])
    done = write_descriptions(CHUNKS[:2], llm, out)
    assert done == {"t:1": "kept", "t:2": "a plain description"} and len(llm.calls) == 1
    chunk = make_chunk(9, "body")
    chunk.extra = "described"
    assert index_text(chunk) == "1 Section\ndescribed\nbody" and chunk.text == "body"


def test_add_descriptions_requires_every_chunk(tmp_path, monkeypatch):
    path = tmp_path / "d.json"
    path.write_text(json.dumps({"t:1": "one"}))
    monkeypatch.setattr("src.retrieval.enrich.description_file", lambda strategy: path)
    try:
        add_descriptions(CHUNKS[:2], "t")
    except ValueError as error:
        assert "1 t chunks have no description" in str(error)
    else:
        raise AssertionError("a missing description should be an error")
