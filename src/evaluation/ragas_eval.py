"""Ragas evaluation of saved RAG records, judged by a LOCAL model through Ollama.

    uv run --group ragas python -m src.evaluation.ragas_eval data/processed/rag_runs/test_base.json

Metrics (Ragas "collections" API):
  context_recall     is each statement of the reference answer found in the retrieved text?
  context_precision  are the useful passages ranked above the useless ones?
  faithfulness       is each claim of the answer supported by the retrieved text?
  answer_relevancy   does the answer address the question?
  answer_correctness agreement of the answer with the reference answer

Nothing is sent to any outside service; Ragas usage telemetry is switched off.
Resumable: scores already computed are kept. A metric that fails is stored as null and
counted, never silently treated as zero.
"""
from __future__ import annotations

import os

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # must be set before importing ragas

import argparse
import asyncio
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

from ..paths import PROCESSED
from ..rag.llm import OLLAMA_URL

OUT = PROCESSED / "ragas"
JUDGE_BASE = "gemma4:12b"      # a different model family from the answering models
# retrieval side: judge the retrieved passages; answer side: judge the generated answer
RETRIEVAL_METRICS = ["context_recall", "context_precision", "context_entity_recall", "context_relevance",
                     "context_utilization"]
ANSWER_METRICS = ["faithfulness", "answer_relevancy", "answer_correctness", "factual_correctness",
                  "answer_accuracy", "response_groundedness"]
METRICS = RETRIEVAL_METRICS + ANSWER_METRICS
NEEDS_NO_REFERENCE = {"faithfulness", "answer_relevancy", "context_relevance", "context_utilization",
                      "response_groundedness"}


def ensure_judge(base: str, num_ctx: int = 16384) -> str:
    """The OpenAI-compatible endpoint cannot set the context size, so bake it into a variant."""
    name = f"judge-{base.replace(':', '-')}"
    body = {"model": name, "from": base, "parameters": {"num_ctx": num_ctx, "temperature": 0}, "stream": False}
    req = urllib.request.Request(f"{OLLAMA_URL}/api/create", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=300).read()
    return name


class LocalEmbeddings:
    """One resident Qwen3 embedder for Ragas (its HuggingFace wrapper reloads the model per call)."""

    def __new__(cls):
        from ragas.embeddings.base import BaseRagasEmbedding

        from ..retrieval.dense import QwenEmbedder

        class _Impl(BaseRagasEmbedding):
            def __init__(self):
                super().__init__()
                self._emb = QwenEmbedder()

            def embed_text(self, text: str, **kwargs) -> list[float]:
                """Embed one text."""
                return self._emb.embed([text], "document")[0].tolist()

            async def aembed_text(self, text: str, **kwargs) -> list[float]:
                return self.embed_text(text)

            def embed_texts(self, texts: list[str], **kwargs) -> list[list[float]]:
                """Embed several texts."""
                return self._emb.embed(list(texts), "document").tolist()

            async def aembed_texts(self, texts: list[str], **kwargs) -> list[list[float]]:
                return self.embed_texts(texts)

        return _Impl()


def build_metrics(judge: str, names: list[str]):
    """Create the requested Ragas metrics, all judged by the local model `judge` through Ollama."""
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics import collections as m

    client = AsyncOpenAI(base_url=f"{OLLAMA_URL}/v1", api_key="local", timeout=180, max_retries=0)
    llm = llm_factory(judge, provider="openai", client=client, max_tokens=2048, temperature=0,
                      reasoning_effort="none")
    emb = None
    if {"answer_relevancy", "answer_correctness"} & set(names):
        emb = LocalEmbeddings()
    build = {
        "context_recall": lambda: m.ContextRecall(llm=llm),
        "context_precision": lambda: m.ContextPrecisionWithReference(llm=llm),
        "faithfulness": lambda: m.Faithfulness(llm=llm),
        "answer_relevancy": lambda: m.AnswerRelevancy(llm=llm, embeddings=emb),
        "answer_correctness": lambda: m.AnswerCorrectness(llm=llm, embeddings=emb),
        "context_entity_recall": lambda: m.ContextEntityRecall(llm=llm),
        "context_relevance": lambda: m.ContextRelevance(llm=llm),
        "context_utilization": lambda: m.ContextUtilization(llm=llm),
        "factual_correctness": lambda: m.FactualCorrectness(llm=llm),
        "answer_accuracy": lambda: m.AnswerAccuracy(llm=llm),
        "response_groundedness": lambda: m.ResponseGroundedness(llm=llm),
    }
    return {n: build[n]() for n in names}


def inputs(name: str, r: dict) -> dict:
    """The fields of a saved record that metric `name` needs."""
    q, a, c, ref = r["user_input"], r["response"], r["retrieved_contexts"], r.get("reference")
    return {
        "context_recall": {"user_input": q, "retrieved_contexts": c, "reference": ref},
        "context_precision": {"user_input": q, "reference": ref, "retrieved_contexts": c},
        "faithfulness": {"user_input": q, "response": a, "retrieved_contexts": c},
        "answer_relevancy": {"user_input": q, "response": a},
        "answer_correctness": {"user_input": q, "response": a, "reference": ref},
        "context_entity_recall": {"reference": ref, "retrieved_contexts": c},
        "context_relevance": {"user_input": q, "retrieved_contexts": c},
        "context_utilization": {"user_input": q, "response": a, "retrieved_contexts": c},
        "factual_correctness": {"response": a, "reference": ref},
        "answer_accuracy": {"user_input": q, "response": a, "reference": ref},
        "response_groundedness": {"response": a, "retrieved_contexts": c},
    }[name]


async def score(records: list[dict], metrics: dict, out: Path) -> list[dict]:
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"]: r for r in json.loads(out.read_text())} if out.exists() else {}
    for i, r in enumerate(records, 1):
        row = done.setdefault(r["id"], {"id": r["id"], "group": r.get("group")})
        for name, metric in metrics.items():
            if row.get(name) is not None or (not r.get("reference") and name not in NEEDS_NO_REFERENCE):
                continue
            t0 = time.time()
            try:
                value = float((await metric.ascore(**inputs(name, r))).value)
                row[name] = None if np.isnan(value) else value
            except Exception as e:  # noqa: BLE001 - a local judge can return unparsable output
                row[name], row[name + "_error"] = None, f"{type(e).__name__}: {e}"[:300]
            row[name + "_seconds"] = round(time.time() - t0, 1)
        out.write_text(json.dumps(list(done.values()), indent=1))
        print(f"{out.stem} {i}/{len(records)} " +
              " ".join(f"{n[:9]}={row.get(n) if row.get(n) is None else round(row[n], 2)}" for n in metrics),
              flush=True)
    return list(done.values())


def summarize(rows: list[dict]) -> dict:
    """Average every metric over all records and over each question style."""
    out = {}
    for name in METRICS:
        for group in ("all", "plain", "formal"):
            vals = [r[name] for r in rows if r.get(name) is not None and group in ("all", r.get("group"))]
            if vals:
                out.setdefault(name, {})[group] = float(np.mean(vals))
                out[name][f"n_{group}"] = len(vals)
    return out


def main() -> None:
    """Command line: score saved records with Ragas."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("records", type=Path, nargs="+")
    ap.add_argument("--judge", default=JUDGE_BASE)
    ap.add_argument("--every", type=int, default=1, help="score every n-th record (the judge is slow)")
    ap.add_argument("--metrics", nargs="+", choices=METRICS, default=METRICS)
    args = ap.parse_args()
    metrics = build_metrics(ensure_judge(args.judge), args.metrics)
    OUT.mkdir(parents=True, exist_ok=True)
    for path in args.records:
        suffix = f"__every{args.every}" if args.every > 1 else ""
        out = OUT / f"{path.stem}{suffix}__{args.judge.replace(':', '-')}.json"
        rows = asyncio.run(score(json.loads(path.read_text())[::args.every], metrics, out))
        print("SUMMARY", path.stem, json.dumps(summarize(rows)), flush=True)


if __name__ == "__main__":
    main()
