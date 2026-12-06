"""Tests of the alternative pipeline options: query expansion, blending, configuration parsing."""
import numpy as np
import pytest

from alternatives.evaluation.experiments import parse_config
from alternatives.retrieval.dense_matryoshka import DenseIndex
from alternatives.retrieval.expand import Expander
from alternatives.retrieval.hybrid_modes import Retriever
from alternatives.retrieval.pipeline_options import BASELINE, Pipeline, PipelineConfig
from tests.fakes import FakeEmbedder, FakeLLM, make_chunk

CHUNKS = [make_chunk(1, "the klein gordon equation"), make_chunk(2, "gordon gordon klein equation action"),
          make_chunk(3, r"photons and \Box\phi = 0"), make_chunk(4, "unrelated renormalization")]


class PrefersRenormalization:
    """A fake reranker: puts the passage about renormalization first."""

    def scores(self, query, passages):
        return np.array([100.0 if "renormalization" in p else -len(p) for p in passages])


class FakeWithLayerNorm(FakeEmbedder):
    """The older dense index also asks the embedder whether to layer-normalize."""

    layer_norm = False


def retriever():
    r = Retriever("t", chunks=list(CHUNKS))
    r.dense = DenseIndex(CHUNKS, FakeWithLayerNorm(), "t", short_dim=64, cache=False)
    return r


def test_pipeline_without_extras_matches_hybrid():
    expected = retriever().retrieve("klein gordon", k=3, mode="hybrid", dense_mode="full")
    got = Pipeline(BASELINE, retriever()).retrieve("klein gordon", k=3)
    assert [h.chunk.chunk_id for h in got] == [h.chunk.chunk_id for h in expected]


def test_missing_stage_is_an_error():
    with pytest.raises(ValueError):
        Pipeline(PipelineConfig(rerank=True), retriever())


def test_blend_keeps_some_of_the_hybrid_order():
    p = Pipeline(PipelineConfig(rerank=True, blend=1.0), retriever(), PrefersRenormalization())
    assert p.retrieve("klein gordon renormalization", k=1)[0].chunk.chunk_id == "t:4"


def test_expander_appends_and_caches(tmp_path):
    llm = FakeLLM(["Klein-Gordon field equation"])
    e = Expander(llm, tmp_path / "x.json")
    assert e("wave rule") == "wave rule\nKlein-Gordon field equation"
    e("wave rule")
    assert len(llm.calls) == 1 and (tmp_path / "x.json").exists()


def test_parse_config_reads_weights():
    assert parse_config('{"weights":[2,1,1],"rerank":true}').weights == (2.0, 1.0, 1.0)
