"""Score the final search pipeline on a question set.

    uv run python -m src.evaluation.retrieval_eval --split dev
    uv run python -m src.evaluation.retrieval_eval --split test     # held-out: report only, never tune

For every question the pipeline retrieves its best results; each is scored with the measures
in `metrics.py` (Recall@5, MRR, hit@B, whole@B). The per-question rows and the averages are
saved to data/processed/experiments/final_pipeline_<split>.json.
"""
from __future__ import annotations

import argparse
import json

from ..paths import PROCESSED
from ..retrieval.pipeline import Searcher, SearchPipeline
from .metrics import (
    DEPTH,
    BlockIndex,
    dev_questions,
    score_question,
    summarize,
    test_questions,
)

OUT = PROCESSED / "experiments"


def evaluate(searcher: Searcher, questions: list[dict], blocks: BlockIndex) -> list[dict]:
    """One row of scores per question."""
    return [score_question(q, searcher.retrieve(q["query"], k=DEPTH), blocks) for q in questions]


def print_summary(summary: dict) -> None:
    """Print the averages per question style."""
    metrics = [k for k in summary["balanced"]]
    print(f"{'group':<10}" + "".join(f"{m:>11}" for m in metrics))
    for group, values in summary.items():
        n = f" (n={values['n']})" if "n" in values else ""
        print(f"{group:<10}" + "".join(f"{values[m]:>11.3f}" for m in metrics) + n)


def main() -> None:
    """Command line: score the final pipeline and save the result."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["dev", "test"], default="dev",
                    help="dev: the development questions; test: the 60 held-out questions")
    args = ap.parse_args()
    questions = dev_questions() if args.split == "dev" else test_questions()
    rows = evaluate(SearchPipeline.load(), questions, BlockIndex.load())
    summary = summarize(rows)
    print_summary(summary)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"final_pipeline_{args.split}.json"
    path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
