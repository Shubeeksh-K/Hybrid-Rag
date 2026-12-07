"""Cited answering: search, show the model numbered passages, check its citations.

    uv run python -m src.rag.answer "How is the Klein-Gordon equation derived from an action?"

The model may only use the numbered passages ("sources"). After it answers we check
mechanically that every citation number exists and that every sentence carries a citation (or
that the answer is the plain refusal). The check looks at format only: it cannot tell whether
a cited passage really supports the sentence. Failures are reported, not hidden.
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field

from ..retrieval.hybrid import Hit
from ..retrieval.pipeline import STRATEGY, Searcher, SearchPipeline
from .llm import DEFAULT_MODEL, LLM, OllamaLLM

REFUSAL = "Not found in the notes."
CONTEXT_TOKENS = 1500   # how much retrieved text the model gets; a middle value that fits its 8,192-token window
SEARCH_DEPTH = 12       # how many results are considered when filling that budget
SYSTEM = f"""You answer questions about quantum field theory using ONLY the numbered sources provided.
Rules:
- Every sentence of your answer must end with a citation like [1] or [2][3] naming the source(s) it relies on.
- Use only facts present in the sources. Do not add outside knowledge.
- Keep equations in LaTeX exactly as written in the sources (use $...$ for inline math).
- If the sources do not contain the answer, reply exactly: {REFUSAL}
- Be concise: at most 6 sentences."""


@dataclass
class Source:
    """A passage shown to the model under a number the answer can cite."""

    n: int
    chunk_id: str
    header: str
    text: str
    lines: tuple[int, int]   # line numbers in the source file
    tokens: int


@dataclass
class Answer:
    """The model's answer and the result of the citation check."""

    question: str
    text: str
    sources: list[Source]
    cited: list[int] = field(default_factory=list)               # source numbers the answer cites
    invalid_citations: list[int] = field(default_factory=list)   # cited numbers that do not exist
    uncited_sentences: list[str] = field(default_factory=list)   # sentences with no citation
    refused: bool = False

    @property
    def grounded(self) -> bool:
        """True if the citation check passed (a refusal also passes)."""
        return self.refused or (bool(self.cited) and not self.invalid_citations and not self.uncited_sentences)


def pack_sources(hits: list[Hit], budget: int) -> list[Source]:
    """Fill the token budget with the best results, in rank order.

    Stops once the budget is reached. A result that would push the total past 1.5x the budget
    is skipped so that one long chunk cannot crowd out the rest.
    """
    sources, used = [], 0
    for hit in hits:
        c = hit.chunk
        if sources and used + c.n_tokens > budget * 1.5:
            continue
        sources.append(Source(len(sources) + 1, c.chunk_id, c.header_path, c.text,
                              (c.line_start, c.line_end), c.n_tokens))
        used += c.n_tokens
        if used >= budget:
            break
    return sources


def build_prompt(question: str, sources: list[Source]) -> str:
    """The user message: numbered sources followed by the question."""
    blocks = [f"[{s.n}] (section: {s.header})\n{s.text}" for s in sources]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer:"


CITATION = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")


def split_sentences(text: str) -> list[str]:
    """Split an answer into sentences, ignoring full stops inside $...$ and keeping a citation with its sentence."""
    masked = re.sub(r"\$[^$]*\$", lambda m: m.group(0).replace(".", "\u0001"), text)
    boundary = rf"(?<=[.!?])((?:[^\S\n]*{CITATION.pattern})*)\s+(?=\w|[$\\])"
    parts = re.split(boundary, masked)
    sentences, i = [], 0
    while i < len(parts):
        sentence = parts[i] + (parts[i + 1] if i + 1 < len(parts) else "")
        sentences.append(sentence.replace("\u0001", ".").strip())
        i += 2
    return [s for s in sentences if s]


def verify(text: str, n_sources: int) -> tuple[list[int], list[int], list[str], bool]:
    """Citation check. Returns (cited numbers, invalid numbers, uncited sentences, refused?)."""
    refused = text.strip().rstrip(".").lower() == REFUSAL.rstrip(".").lower()
    cited = sorted({int(number) for group in CITATION.findall(text)
                    for number in group[1:-1].split(",")})
    invalid = [c for c in cited if not 1 <= c <= n_sources]
    uncited = [] if refused else [s for s in split_sentences(text) if not CITATION.search(s)]
    return cited, invalid, uncited, refused


class Answerer:
    """Answers questions from the notes with citations."""

    def __init__(self, searcher: Searcher, llm: LLM, budget: int = CONTEXT_TOKENS, depth: int = SEARCH_DEPTH):
        self.searcher, self.llm, self.budget, self.depth = searcher, llm, budget, depth

    def ask(self, question: str) -> Answer:
        """Search for passages, then answer from them."""
        hits = self.searcher.retrieve(question, k=self.depth)
        return self.answer_from(question, pack_sources(hits, self.budget))

    def answer_from(self, question: str, sources: list[Source]) -> Answer:
        """Answer from passages that were already chosen (the demo uses this)."""
        text = self.llm.chat(SYSTEM, build_prompt(question, sources))
        cited, invalid, uncited, refused = verify(text, len(sources))
        return Answer(question, text, sources, cited, invalid, uncited, refused)


def render(answer: Answer) -> str:
    """Plain-text view of an answer for the command line."""
    lines = [answer.text, ""]
    for s in answer.sources:
        mark = "*" if s.n in answer.cited else " "
        lines.append(f"{mark}[{s.n}] {s.header}  (Final.tex L{s.lines[0]}-{s.lines[1]}, {s.tokens} tok)")
    status = "grounded" if answer.grounded else (f"NOT GROUNDED: invalid={answer.invalid_citations} "
                                                 f"uncited={len(answer.uncited_sentences)}")
    lines.append(f"\n[{status}; * = cited]")
    return "\n".join(lines)


def main() -> None:
    """Command line: ask one question."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("question")
    ap.add_argument("--strategy", default=STRATEGY)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--budget", type=int, default=CONTEXT_TOKENS)
    args = ap.parse_args()
    llm = OllamaLLM(args.model, think=False, num_predict=768)
    print(render(Answerer(SearchPipeline.load(args.strategy), llm, args.budget).ask(args.question)))


if __name__ == "__main__":
    main()
