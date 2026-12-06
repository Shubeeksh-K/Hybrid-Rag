"""Compare pipeline variants on development questions (and, once, on the held-out test set).

    uv run python -m alternatives.evaluation.experiments --stage embed
    uv run python -m alternatives.evaluation.experiments --stage rerank|enrich|expand|weights|chunks
    uv run python -m alternatives.evaluation.experiments --final            # the frozen test set

Development questions: the 40 original, 10 student and 30 extra conversational ones.
All choices are made on those. The test set is only scored by --final.

Metrics
  hit@B    a gold block starts inside the first B tokens of retrieved context
  whole@B  a gold block is delivered UNCUT inside the first B tokens (one chunk holds all of it)
  R@5, MRR over ranked chunks
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace

from alternatives.retrieval.dense_matryoshka import PRESETS
from alternatives.retrieval.pipeline_options import (
    BASELINE,
    Pipeline,
    PipelineConfig,
    load_retriever,
)
from src.evaluation.metrics import (
    DEPTH,
    BlockIndex,
    dev_questions,
    score_question,
    summarize,
    test_questions,
)
from src.paths import PROCESSED

OUT = PROCESSED / "experiments"


class Runner:
    """Builds pipelines (sharing loaded models) and scores them on a question set."""

    def __init__(self):
        self.blocks = BlockIndex.load()
        self._retrievers, self._embedders = {}, {}
        self._reranker = self._expander = None

    def pipeline(self, cfg: PipelineConfig) -> Pipeline:
        """A ready pipeline for a configuration; indexes and models are reused between calls."""
        key = (cfg.strategy, cfg.embedder, cfg.enrich)
        if key not in self._retrievers:
            emb = self._embedders.setdefault(cfg.embedder, PRESETS[cfg.embedder]())
            self._retrievers[key] = load_retriever(cfg, emb)
        reranker = expander = None
        if cfg.rerank:
            from src.retrieval.rerank import Reranker
            self._reranker = self._reranker or Reranker()
            reranker = self._reranker
        if cfg.expand:
            from alternatives.retrieval.expand import Expander
            from src.rag.llm import OllamaLLM
            self._expander = self._expander or Expander(
                OllamaLLM("qwen3.5:9b", think=False, num_predict=120, num_ctx=4096))
            expander = self._expander
        return Pipeline(cfg, self._retrievers[key], reranker, expander)

    def run(self, cfg: PipelineConfig, questions: list[dict]) -> list[dict]:
        """Per-question metric rows for one configuration."""
        pipeline = self.pipeline(cfg)
        return [score_question(q, pipeline.retrieve(q["query"], k=DEPTH), self.blocks) for q in questions]


COLS = [("hit@1000", "formal"), ("hit@1000", "plain"), ("whole@1000", "formal"),
        ("whole@1000", "plain"), ("MRR", "balanced"), ("hit@1000", "balanced")]


def header() -> str:
    """Column headings for the printed comparison table."""
    return f"{'configuration':<62}" + "".join(f"{m + ' ' + g[:3]:>16}" for m, g in COLS)


def line(label: str, s: dict) -> str:
    """One printed row of the comparison table."""
    return f"{label:<62}" + "".join(f"{s[g][m]:>16.3f}" for m, g in COLS)


def stage_configs(stage: str, base: PipelineConfig) -> list[PipelineConfig]:
    """The configurations compared in one experiment stage."""
    if stage == "embed":
        return [replace(base, embedder=e) for e in ("nomic", "mxbai", "qwen3")]
    if stage == "rerank":
        return [base] + [replace(base, rerank=True, blend=b) for b in (0.0, 0.25, 0.5, 1.0)]
    if stage == "pool":
        return [replace(base, pool=p) for p in (20, 40, 80)]
    if stage == "enrich":
        return [base, replace(base, enrich=True)]
    if stage == "expand":
        return [base, replace(base, expand=True)]
    if stage == "weights":
        return [replace(base, weights=w) for w in
                [(1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), (1, 1, 0.5), (2, 1, 0.5), (1, 0.5, 0.5),
                 (1, 0, 0), (1, 1, 0)]]
    if stage == "chunks":
        return [replace(base, strategy=s) for s in ("fixed", "recursive", "section", "equation", "hierarchical")]
    raise ValueError(stage)


def parse_config(text: str) -> PipelineConfig:
    """Read a pipeline configuration from JSON overrides of the baseline."""
    d = json.loads(text)
    if "weights" in d:
        d["weights"] = tuple(float(x) for x in d["weights"])
    return replace(BASELINE, **d)


def main() -> None:
    """Command line: compare configurations on the development or the held-out questions."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["embed", "rerank", "pool", "enrich", "expand", "weights", "chunks"])
    ap.add_argument("--base", default="{}", help="JSON overrides of the baseline config")
    ap.add_argument("--configs", nargs="+", help="explicit JSON configs instead of a stage")
    ap.add_argument("--final", action="store_true", help="score the held-out test set")
    ap.add_argument("--name", help="output file name")
    args = ap.parse_args()
    base = parse_config(args.base)
    configs = [parse_config(c) for c in args.configs] if args.configs else stage_configs(args.stage, base)
    questions = test_questions() if args.final else dev_questions()
    runner, results = Runner(), []
    print(header(), flush=True)
    for cfg in configs:
        rows = runner.run(cfg, questions)
        results.append({"label": cfg.label(), "config": asdict(cfg), "summary": summarize(rows), "rows": rows})
        print(line(cfg.label(), results[-1]["summary"]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    name = args.name or ("final" if args.final else args.stage or "custom")
    (OUT / f"{name}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
