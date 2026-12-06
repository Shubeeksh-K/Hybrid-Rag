"""Answer runs for the original and the in-between pipelines (the final system uses src.evaluation.rag_run).

    uv run python -m alternatives.evaluation.answer_runs --split test --pipeline '{}' --model granite4.2:8b --out orig-granite
    uv run python -m alternatives.evaluation.answer_runs --split test --pipeline '{"embedder":"qwen3","enrich":true,"rerank":true,"rerank_math":false}' --retrieve-only --out new-qwen

`--pipeline` is a JSON object of overrides of the original pipeline (nomic embeddings, hybrid search); see
alternatives/retrieval/pipeline_options.py for the fields. Otherwise the options are those of src/evaluation/rag_run.py.
"""
from __future__ import annotations

import argparse
import json

from src.evaluation.metrics import dev_questions, test_questions
from src.evaluation.rag_run import OUT, answer_questions, cache_passages, thinking_level
from src.rag.answer import CONTEXT_TOKENS
from src.rag.llm import OllamaLLM

from .experiments import Runner, parse_config


def main() -> None:
    """Command line: see the module docstring."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--pipeline", default="{}", help="JSON overrides of the original pipeline")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="granite4.2:8b")
    ap.add_argument("--budget", type=int, default=CONTEXT_TOKENS)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--retrieve-only", action="store_true")
    ap.add_argument("--sources", help="reuse passages saved under this name")
    args = ap.parse_args()

    questions = (test_questions() if args.split == "test" else dev_questions())[::args.every]
    config = parse_config(args.pipeline)
    OUT.mkdir(parents=True, exist_ok=True)
    passages_file = OUT / f"sources_{args.split}_{args.sources or args.out}.json"
    if args.retrieve_only:
        cache_passages(questions, Runner().pipeline(config), args.budget, passages_file)
        return
    passages = json.loads(passages_file.read_text()) if passages_file.exists() else None
    searcher = None if passages is not None else Runner().pipeline(config)
    llm = OllamaLLM(args.model, think=thinking_level(args.model), num_predict=2048, num_ctx=8192)
    answer_questions(questions, llm, OUT / f"{args.split}_{args.out}.json", args.budget, config.label(),
                     searcher, passages)


if __name__ == "__main__":
    main()
