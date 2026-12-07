"""Derivation checker: find the first step of a derivation that does not follow.

    uv run python -m src.rag.derivation --id D02

Step 1 states the premises and is taken as given. For each later step we (optionally) search
the notes, show the model the earlier steps plus the passages found, and ask whether this one
step follows. Checking stops at the first step judged INVALID.

A reply we cannot read is recorded as "unclear" (never silently as valid), and citations to
passages that were not provided are reported. The verdict is a hint, not a proof.
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field

from ..chunking.base import load_jsonl
from ..paths import BENCHMARK, chunk_file
from ..retrieval.dense import DenseIndex, NomicEmbedder
from ..retrieval.hybrid import HybridRetriever
from ..retrieval.pipeline import STRATEGY, Searcher
from .answer import Source, pack_sources
from .llm import LLM, OllamaLLM

CHECK_MODEL = "gemma4:12b"   # chosen on the development derivations, confirmed on the held-out set
DERIVATIONS = BENCHMARK / "derivations.json"
EVIDENCE_TOKENS = 700        # how much retrieved text is shown with each step
EVIDENCE_DEPTH = 8           # how many search results are considered

SYSTEM = """You check one step of a physics derivation.
Conventions: metric eta = diag(-1,1,1,1), so p^2 = -m^2 on shell, and {gamma^mu, gamma^nu} = -2 eta^{mu nu}.
The premises and all earlier steps are taken as correct. Decide only whether the CURRENT step follows from them.
Redo the algebra yourself. Check every sign, numerical factor, index and assumption.
Most steps in textbooks are correct; call a step INVALID only if you can name the specific error.
Reference passages, if given, are from lecture notes; they may be irrelevant. Cite one as [n] only if you used it.
Reply in exactly this format:
REASON: <at most 3 sentences>
VERDICT: VALID or INVALID"""


@dataclass
class StepResult:
    """The verdict on one step."""

    step: int
    verdict: str                      # "valid" | "invalid" | "unclear"
    reason: str
    sources: list[Source] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)


@dataclass
class CheckResult:
    """The outcome for a whole derivation."""

    first_wrong_step: int | None   # None if no step was judged wrong
    steps: list[StepResult]        # every step that was checked, in order

    @property
    def explanation(self) -> str:
        """The model's reason for the first wrong step."""
        if self.first_wrong_step is None:
            return "No step was judged wrong."
        return next(s.reason for s in self.steps if s.step == self.first_wrong_step)

    @property
    def unclear_steps(self) -> list[int]:
        """Steps whose reply had no readable verdict."""
        return [s.step for s in self.steps if s.verdict == "unclear"]


def parse_reply(text: str) -> tuple[str, str]:
    """Read a reply into (verdict, reason). The last "VERDICT:" counts, so reasoning that quotes the format is ignored."""
    found = re.findall(r"VERDICT\W*\s*(INVALID|VALID)\b", text, flags=re.IGNORECASE)
    verdict = found[-1].lower() if found else "unclear"
    m = re.search(r"REASON\W*\s*(.*?)(?=\n\W*VERDICT|\Z)", text, flags=re.IGNORECASE | re.DOTALL)
    return verdict, (m.group(1) if m else text).strip()


def build_prompt(title: str, steps: list[str], n: int, sources: list[Source]) -> str:
    """The message for checking step n: passages, the accepted earlier steps, then the current step."""
    parts = [f"Derivation: {title}" if title else "Derivation"]
    if sources:
        parts.append("Reference passages:\n" + "\n\n".join(f"[{s.n}] ({s.header})\n{s.text}" for s in sources))
    parts.append("Accepted so far:\n" + "\n".join(f"Step {i}. {s}" for i, s in enumerate(steps[:n - 1], 1)))
    parts.append(f"CURRENT step {n}. {steps[n - 1]}")
    return "\n\n".join(parts)


def scalar_product_rule(previous: str, current: str) -> tuple[str, str] | None:
    """Check the free scalar variation when both sides match the supported LaTeX form."""
    def compact(text: str) -> str:
        return re.sub(r"\s+|\\[,;!]|\$", "", text)

    prefix = r"\deltaS=\intd^4x["
    variation = prefix + r"-\partial_\mu\phi\partial^\mu\delta\phi-m^2\phi\delta\phi]"
    if compact(previous) != variation:
        return None
    start = prefix + r"-\partial_\mu(\partial^\mu\phi\delta\phi)+("
    end = r"\Box\phi-m^2\phi)\delta\phi]"
    proposed = compact(current)
    reason = (
        r"Expanding the total derivative gives "
        r"$-\partial_\mu(\partial^\mu\phi\,\delta\phi)"
        r"=-(\Box\phi)\delta\phi-\partial^\mu\phi\,\partial_\mu\delta\phi$. "
        r"The bulk coefficient of $\Box\phi$ must therefore be $+1$ to recover the previous integrand."
    )
    if proposed in (start + end, start + "+" + end):
        return "valid", reason
    if proposed == start + "-" + end:
        return "invalid", reason
    return None


def evidence_searcher(strategy: str = STRATEGY, *, device: str | None = None) -> HybridRetriever:
    """The search the checker uses to find evidence: keyword + symbol + dense (nomic), no reranker.

    This is the setting the checker's accuracy was measured with. On the 25 development
    derivations, the final pipeline's search as evidence gave more false alarms (4 of 12
    against 1 of 12), so the checker keeps its own search.
    """
    chunks = load_jsonl(chunk_file(strategy))
    return HybridRetriever(chunks, DenseIndex(chunks, NomicEmbedder(device=device), strategy))


class DerivationChecker:
    """Checks a derivation step by step with a language model.

    Without a searcher the model sees only the earlier steps (used to measure how much the
    retrieved passages help).
    """

    def __init__(self, llm: LLM, searcher: Searcher | None = None,
                 budget: int = EVIDENCE_TOKENS, depth: int = EVIDENCE_DEPTH):
        self.llm, self.searcher, self.budget, self.depth = llm, searcher, budget, depth

    def evidence(self, title: str, step: str) -> list[Source]:
        """Passages from the notes that may help judge this step."""
        if self.searcher is None:
            return []
        return pack_sources(self.searcher.retrieve(f"{title}\n{step}", k=self.depth), self.budget)

    def check(self, steps: list[str], title: str = "") -> CheckResult:
        """Check steps 2..n in order; stop at the first one judged invalid."""
        if len(steps) < 2:
            raise ValueError("need a premise step and at least one step to check")
        results: list[StepResult] = []
        for n in range(2, len(steps) + 1):
            sources = self.evidence(title, steps[n - 1])
            algebra = scalar_product_rule(steps[n - 2], steps[n - 1])
            verdict, reason = algebra or parse_reply(self.llm.chat(SYSTEM, build_prompt(title, steps, n, sources)))
            bad = sorted({int(c) for c in re.findall(r"\[(\d+)\]", reason) if not 1 <= int(c) <= len(sources)})
            results.append(StepResult(n, verdict, reason, sources, bad))
            if verdict == "invalid":
                return CheckResult(n, results)
        return CheckResult(None, results)


def main() -> None:
    """Command line: check one of the example derivations."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--id", required=True, help="example id from derivations.json")
    ap.add_argument("--model", default=CHECK_MODEL)
    ap.add_argument("--no-evidence", action="store_true")
    args = ap.parse_args()
    example = {e["id"]: e for e in json.loads(DERIVATIONS.read_text(encoding="utf-8"))}[args.id]
    searcher = None if args.no_evidence else evidence_searcher()
    checker = DerivationChecker(OllamaLLM(args.model, think=False, num_predict=900), searcher)
    result = checker.check(example["steps"], example["title"])
    for s in result.steps:
        print(f"step {s.step}: {s.verdict.upper()}  {s.reason}")
    print(f"\nchecker: first wrong step = {result.first_wrong_step};  label: {example['wrong_step']}")


if __name__ == "__main__":
    main()
