"""Tests for the demo logic (app/core.py). No models, no data files."""
from app import core
from src.chunking.base import Chunk
from src.chunking.run import STRATEGIES as CHUNKERS
from src.retrieval.build import ALL as EMBEDDED
from src.retrieval.hybrid import Retriever


def chunk(i, text):
    return Chunk(chunk_id=f"c{i}", strategy="t", text=text, header_path="1 Intro", section_id="1",
                 block_ids=[f"1:b{i}"], line_start=i, line_end=i, n_tokens=20)


def test_demo_offers_exactly_the_built_chunkers():
    assert sorted(core.STRATEGIES) == sorted(CHUNKERS) == sorted(EMBEDDED)
    assert set(core.STRATEGY_INFO) == set(core.STRATEGIES)


def test_every_non_dense_mode_is_accepted_by_the_retriever():
    r = Retriever("t", chunks=[chunk(1, r"The Klein-Gordon equation \Box\phi = m^2\phi."),
                               chunk(2, "Wick contractions.")])
    for mode in core.MODES:
        if mode != "dense":
            assert r.retrieve(r"Klein-Gordon \Box\phi", k=1, mode=mode)[0].chunk.chunk_id == "c1"
