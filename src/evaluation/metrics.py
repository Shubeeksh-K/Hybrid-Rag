"""How retrieval is scored, and the question sets it is scored on.

A search result counts as correct when it contains a "gold block": a paragraph or equation of
the notes that a person marked as holding the answer. Gold blocks belong to the notes, not to
any chunking method, so every method is judged against the same truth.

Metrics (all between 0 and 1, higher is better):

  Recall@5   the share of questions with a gold block in the top 5 results
  MRR        mean of 1 / (rank of the first correct result); 1.0 means always first
  hit@B      a gold block starts within the first B tokens of the retrieved text. The same token
             budget for every method stops big chunks winning just by being big.
  whole@B    a gold block arrives complete, inside one chunk, within the first B tokens.
             This exposes methods that cut equations in half.
"""
from __future__ import annotations

import json

import numpy as np
import tiktoken

from ..chunking.base import block_text
from ..parser.schema import Document
from ..paths import BENCHMARK, PARSED_NOTES
from ..retrieval.hybrid import Hit

BUDGETS = (500, 1000, 2000)   # token budgets for hit@B and whole@B
DEPTH = 30                    # how many results to retrieve per question
# Development question files, by how the questions are phrased.
DEV_FILES = {"formal": ["questions.json"], "plain": ["student_questions.json", "dev_questions.json"]}
TOKENIZER = tiktoken.get_encoding("cl100k_base")


def dev_questions() -> list[dict]:
    """The development questions (all design choices were made on these)."""
    out = []
    for group, files in DEV_FILES.items():
        for name in files:
            out += [{**q, "group": group} for q in json.loads((BENCHMARK / name).read_text(encoding="utf-8"))]
    return out


def test_questions() -> list[dict]:
    """The 60 held-out questions. Frozen: use them only to report final results, never to choose anything."""
    questions = json.loads((BENCHMARK / "test_questions.json").read_text(encoding="utf-8"))
    return [{**q, "group": q["style"]} for q in questions]


def rank_of_first_hit(hits: list[Hit], gold: set[str]) -> int | None:
    """Rank of the first result that contains a gold block, or None."""
    for hit in hits:
        if gold.intersection(hit.chunk.block_ids):
            return hit.rank
    return None


class BlockIndex:
    """Sizes and texts of the notes' blocks, needed to lay results out within a token budget."""

    def __init__(self, text: dict[str, str], tokens: dict[str, int]):
        self.text, self.tokens = text, tokens

    @classmethod
    def load(cls) -> "BlockIndex":
        """Read the parsed notes."""
        doc = Document.load(PARSED_NOTES)
        blocks = [b for s in doc.iter_sections() for b in s.blocks]
        return cls({b.block_id: block_text(b).strip() for b in blocks},
                   {b.block_id: max(1, len(TOKENIZER.encode(b.content))) for b in blocks})

    def _spans(self, chunk) -> list[tuple[str, float, float]]:
        """Where each block of a chunk starts and ends, in tokens from the chunk's start."""
        raw = [self.tokens.get(b, 1) for b in chunk.block_ids]
        scale = chunk.n_tokens / max(1, sum(raw))
        out, pos = [], 0.0
        for block_id, t in zip(chunk.block_ids, raw):
            out.append((block_id, pos, pos + t * scale))
            pos += t * scale
        return out

    def seen(self, hits: list[Hit], budget: int) -> set[str]:
        """Blocks that start within the first `budget` tokens of the results laid end to end."""
        seen, remaining = set(), budget
        for hit in hits:
            if remaining <= 0:
                break
            seen.update(b for b, start, _ in self._spans(hit.chunk) if start < remaining)
            remaining -= hit.chunk.n_tokens
        return seen

    def whole(self, hits: list[Hit], budget: int) -> set[str]:
        """Blocks that arrive complete: one chunk holds all of the block and it ends within the budget."""
        whole, remaining = set(), budget
        for hit in hits:
            if remaining <= 0:
                break
            whole.update(b for b, _, end in self._spans(hit.chunk)
                         if end <= remaining + 1e-9 and self.text[b] in hit.chunk.text)
            remaining -= hit.chunk.n_tokens
        return whole


def score_question(question: dict, hits: list[Hit], blocks: BlockIndex) -> dict:
    """All metrics for one question."""
    gold = set(question["gold_blocks"])
    rank = rank_of_first_hit(hits[:10], gold)
    row = {"id": question["id"], "group": question["group"], "rank": rank,
           "R@5": float(bool(rank and rank <= 5)), "MRR": 1 / rank if rank else 0.0}
    for budget in BUDGETS:
        row[f"hit@{budget}"] = float(bool(blocks.seen(hits, budget) & gold))
        row[f"whole@{budget}"] = float(bool(blocks.whole(hits, budget) & gold))
    return row


def summarize(rows: list[dict]) -> dict:
    """Average the metrics per question style ("formal", "plain") and over the two styles together."""
    keys = [k for k in rows[0] if k not in ("id", "group", "rank")]
    out = {}
    for group in ("formal", "plain"):
        chosen = [r for r in rows if r["group"] == group]
        if chosen:
            out[group] = {k: float(np.mean([r[k] for r in chosen])) for k in keys} | {"n": len(chosen)}
    # the mean of the two styles, so that neither dominates just by having more questions
    out["balanced"] = {k: float(np.mean([out[g][k] for g in ("formal", "plain") if g in out])) for k in keys}
    return out


def paired_bootstrap(a: list[dict], b: list[dict], metric: str, n: int = 10000, seed: int = 0):
    """How much better is b than a? Returns (difference, low, high), a 95% interval from resampling questions.

    `a` and `b` are per-question rows for the same questions in the same order. If the interval
    contains 0, the difference could be chance.
    """
    d = np.array([y[metric] - x[metric] for x, y in zip(a, b)])
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))
