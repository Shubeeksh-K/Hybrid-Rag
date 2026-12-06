"""Chunk descriptions: a local language model describes every chunk in plain English.

    uv run python -m src.retrieval.enrich

Students rarely type LaTeX or the notes' own wording. For each chunk we ask a local model for
a short description and three questions the passage answers. The description is searched
together with the chunk (keyword and dense search) but is never shown to the user or to the
answering model. Output: data/processed/enrich_<strategy>.json (derived from the notes, so it
is not committed). The run can be stopped and restarted; finished chunks are kept.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

from ..chunking.base import Chunk, load_jsonl
from ..paths import chunk_file, description_file
from ..rag.llm import LLM, OllamaLLM

DESCRIBE_MODEL = "qwen3.5:9b"

SYSTEM = """You help students search quantum field theory lecture notes.
For the passage you are given, write:
1. One or two plain-English sentences saying what it is about. Spell out symbols and formulas in words.
2. Three short questions, worded as a student would ask them, that this passage answers.
Use only what is in the passage. No LaTeX, no preamble, at most 100 words in total."""


def add_descriptions(chunks: list[Chunk], strategy: str) -> list[Chunk]:
    """Copies of the chunks with their saved description filled in (every chunk needs one)."""
    saved = json.loads(description_file(strategy).read_text(encoding="utf-8"))
    missing = [c.chunk_id for c in chunks if c.chunk_id not in saved]
    if missing:
        raise ValueError(f"{len(missing)} {strategy} chunks have no description; run src.retrieval.enrich")
    return [replace(c, extra=saved[c.chunk_id]) for c in chunks]


def _ask(llm: LLM, prompt: str, out: Path, done: dict, tries: int = 4, wait: float = 30.0) -> str:
    """Ask the model; the local server can fail when memory is tight, so save progress and retry."""
    for attempt in range(1, tries + 1):
        try:
            return llm.chat(SYSTEM, prompt).strip()
        except OSError as e:   # includes urllib's HTTPError / URLError
            out.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
            if attempt == tries:
                raise
            print(f"retry {attempt}: {e}", flush=True)
            time.sleep(wait)


def write_descriptions(chunks: list[Chunk], llm: LLM, out: Path) -> dict[str, str]:
    """Describe every chunk not yet in `out`, saving as it goes. Returns {chunk_id: description}."""
    done = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    start = time.time()
    for i, c in enumerate(chunks, 1):
        if c.chunk_id in done:
            continue
        done[c.chunk_id] = _ask(llm, f"Section: {c.header_path}\n\nPassage:\n{c.text[:6000]}", out, done)
        if i % 20 == 0 or i == len(chunks):
            out.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
            print(f"{out.stem} {i}/{len(chunks)}  {time.time() - start:.0f}s", flush=True)
    out.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
    return done


def main() -> None:
    """Command line: describe the chunks of the chosen chunking methods."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strategies", nargs="+", default=["recursive"])
    ap.add_argument("--model", default=DESCRIBE_MODEL)
    args = ap.parse_args()
    llm = OllamaLLM(args.model, think=False, num_predict=220, num_ctx=4096)
    for s in args.strategies:
        write_descriptions(load_jsonl(chunk_file(s)), llm, description_file(s))


if __name__ == "__main__":
    main()
