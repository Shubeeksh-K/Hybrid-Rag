"""Model constructors must not overlap while Transformers patches PyTorch globals."""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
from types import SimpleNamespace

import pytest

from src.retrieval.dense import NomicEmbedder, QwenEmbedder
from src.retrieval.rerank import Reranker


def test_concurrent_first_loads_are_serialized_and_each_model_is_cached(monkeypatch):
    state = {"active": 0, "peak": 0, "calls": 0}
    state_lock = Lock()

    def constructor(*args, **kwargs):
        with state_lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            state["calls"] += 1
        try:
            time.sleep(0.02)
            return SimpleNamespace()
        finally:
            with state_lock:
                state["active"] -= 1

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(
        SentenceTransformer=constructor, CrossEncoder=constructor,
    ))
    models = [QwenEmbedder(), NomicEmbedder(device="cpu"), Reranker()]
    requests = models * 3
    ready = Barrier(len(requests))

    def load(model):
        ready.wait(timeout=10)
        return model._load()

    with ThreadPoolExecutor(max_workers=len(requests)) as pool:
        loaded = list(pool.map(load, requests))

    assert state["peak"] == 1
    assert state["calls"] == 3
    assert all(result is owner._model for result, owner in zip(loaded, requests))
    assert models[0]._model.max_seq_length == models[0].max_seq_length
    assert models[1]._model.max_seq_length == models[1].max_seq_length


@pytest.mark.parametrize("factory", [QwenEmbedder, NomicEmbedder, Reranker])
def test_failed_load_is_not_cached_and_does_not_block_retry(monkeypatch, factory):
    calls = []
    model = SimpleNamespace()

    def constructor(*args, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError("Checkpoint could not be loaded")
        return model

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(
        SentenceTransformer=constructor, CrossEncoder=constructor,
    ))
    loader = factory()
    with pytest.raises(RuntimeError, match="Checkpoint"):
        loader._load()
    assert loader._model is None
    assert loader._load() is model
    assert loader._load() is model
    assert len(calls) == 2
