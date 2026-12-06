"""Query-time expansion: ask a local LLM for the technical terms a textbook would use.

Cached on disk so evaluations are repeatable. The model sees only the question, never the notes.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.paths import PROCESSED
from src.rag.llm import LLM

CACHE = PROCESSED / "query_expansions.json"

SYSTEM = """A student is searching graduate quantum field theory lecture notes.
Rewrite the question using the standard technical names of the concepts, equations and
theorems involved. Reply with one line of at most 40 words. Do not answer the question."""


class Expander:
    """Rewrites a question with the technical terms a textbook would use, caching each rewrite on disk."""
    def __init__(self, llm: LLM, cache: Path | None = CACHE):
        self.llm, self.cache = llm, cache
        self.memo = json.loads(cache.read_text()) if cache and cache.exists() else {}

    def __call__(self, query: str) -> str:
        key = f"{getattr(self.llm, 'model', 'llm')}\t{query}"
        if key not in self.memo:
            self.memo[key] = " ".join(self.llm.chat(SYSTEM, query).split())
            if self.cache:
                self.cache.parent.mkdir(parents=True, exist_ok=True)
                self.cache.write_text(json.dumps(self.memo, indent=1, ensure_ascii=False))
        return f"{query}\n{self.memo[key]}"
