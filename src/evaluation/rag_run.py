"""Run the whole system (search, pick passages, answer) on a question set and save the records.

    uv run python -m src.evaluation.rag_run --split test --out final --model qwen3.5:9b

The records (question, answer, retrieved passages, reference answer) are what the Ragas
evaluation scores. A run can be stopped and restarted: questions already saved are skipped.

Memory tip: the embedding model, the reranker and the language model are heavy. Run
`--retrieve-only` first (search only, passages saved), then rerun without it so the language
model is the only big model in memory; the saved passages are reused.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from ..paths import PROCESSED
from ..rag.answer import CONTEXT_TOKENS, SEARCH_DEPTH, Answerer, Source, pack_sources
from ..rag.llm import LLM, OllamaLLM
from ..retrieval.pipeline import Searcher, SearchPipeline
from .metrics import dev_questions, test_questions

OUT = PROCESSED / "rag_runs"


def thinking_level(model: str):
    """gpt-oss models cannot switch reasoning off, so they get the lowest level; others none."""
    return "low" if model.startswith("gpt-oss") else False


def cache_passages(questions: list[dict], searcher: Searcher, budget: int, path: Path) -> None:
    """Search for every question and save the passages the model will be shown."""
    packed = {q["id"]: [asdict(s) for s in pack_sources(searcher.retrieve(q["query"], k=SEARCH_DEPTH), budget)]
              for q in questions}
    path.write_text(json.dumps(packed, ensure_ascii=False))
    print(f"saved passages for {len(packed)} questions -> {path.name}")


def answer_questions(questions: list[dict], llm: LLM, path: Path, budget: int, label: str,
                     searcher: Searcher | None = None, passages: dict | None = None) -> list[dict]:
    """Answer each question not yet in `path` and save a record per question.

    Passages come from `passages` (saved earlier) if given, otherwise from `searcher`.
    """
    rows = json.loads(path.read_text()) if path.exists() else []
    done = {r["id"] for r in rows}
    answerer = Answerer(searcher, llm, budget) if searcher is not None else None
    path.parent.mkdir(parents=True, exist_ok=True)
    for q in questions:
        if q["id"] in done:
            continue
        start = time.time()
        if passages is not None:
            sources = [Source(**{**x, "lines": tuple(x["lines"])}) for x in passages[q["id"]]]
            a = Answerer(searcher or _NoSearch(), llm, budget).answer_from(q["query"], sources)
        else:
            a = answerer.ask(q["query"])
        rows.append({
            "id": q["id"], "group": q["group"], "user_input": q["query"], "response": a.text,
            "retrieved_contexts": [f"(section: {s.header})\n{s.text}" for s in a.sources],
            "reference": q.get("reference"), "gold_blocks": q["gold_blocks"],
            "chunk_ids": [s.chunk_id for s in a.sources], "cited": a.cited, "grounded": a.grounded,
            "refused": a.refused, "done_reason": getattr(llm, "last_done_reason", None),
            "seconds": round(time.time() - start, 2), "model": getattr(llm, "model", ""), "pipeline": label,
        })
        path.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
        print(f"{label} {q['id']} grounded={a.grounded} refused={a.refused} {rows[-1]['seconds']}s", flush=True)
    print(f"DONE {label}: passed citation check {sum(r['grounded'] for r in rows)}/{len(rows)}, "
          f"refused {sum(r['refused'] for r in rows)}, cut off {sum(r['done_reason'] == 'length' for r in rows)}")
    return rows


class _NoSearch:
    """Placeholder searcher for runs that answer from saved passages."""

    def retrieve(self, query: str, k: int):
        """Never called: saved passages are used instead."""
        raise RuntimeError("no searcher: this run answers from saved passages")


def main() -> None:
    """Command line: see the module docstring."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--out", required=True, help="name for the output files")
    ap.add_argument("--model", default="qwen3.5:9b")
    ap.add_argument("--budget", type=int, default=CONTEXT_TOKENS)
    ap.add_argument("--every", type=int, default=1, help="take every n-th question")
    ap.add_argument("--retrieve-only", action="store_true", help="only search and save the passages")
    ap.add_argument("--sources", help="reuse passages saved under this name")
    args = ap.parse_args()

    questions = (test_questions() if args.split == "test" else dev_questions())[::args.every]
    OUT.mkdir(parents=True, exist_ok=True)
    passages_file = OUT / f"sources_{args.split}_{args.sources or args.out}.json"
    if args.retrieve_only:
        cache_passages(questions, SearchPipeline.load(), args.budget, passages_file)
        return
    passages = json.loads(passages_file.read_text()) if passages_file.exists() else None
    searcher = None if passages is not None else SearchPipeline.load()
    llm = OllamaLLM(args.model, think=thinking_level(args.model), num_predict=2048, num_ctx=8192)
    answer_questions(questions, llm, OUT / f"{args.split}_{args.out}.json", args.budget, args.out,
                     searcher, passages)


if __name__ == "__main__":
    main()
