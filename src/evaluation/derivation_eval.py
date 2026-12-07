"""Measure the derivation checker on labelled derivations, with and without retrieved passages.

    uv run python -m src.evaluation.derivation_eval [--model gemma4:12b] [--file data/benchmark/derivations_test.json]

Each example is either a correct derivation or has one planted error at a known step.

  right verdict  said "correct" for a correct derivation, or "has an error" for a wrong one
  inconclusive   no invalid step was found, and at least one step was unclear
  caught         wrong derivations where some step was flagged
  right step     wrong derivations where the flagged step is the planted one
  false alarm    correct derivations where a step was flagged
"Always say correct" gets about half of the verdicts right, so the verdict score must be read against that.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from ..paths import PROCESSED
from ..rag.derivation import (
    CHECK_MODEL,
    DERIVATIONS,
    DerivationChecker,
    evidence_searcher,
)
from ..rag.llm import OllamaLLM


def metrics(rows: list[dict]) -> dict:
    """Count the outcomes (see the module docstring) over saved per-example rows."""
    wrong = [r for r in rows if r["label"] is not None]
    right = [r for r in rows if r["label"] is None]
    inconclusive = sum(r["found"] is None and bool(r["unclear"]) for r in rows)
    return {"detection": sum(r["found"] is not None for r in wrong)
                         + sum(r["found"] is None and not r["unclear"] for r in right),
            "inconclusive": inconclusive,
            "n": len(rows),
            "caught": sum(r["found"] is not None for r in wrong), "n_wrong": len(wrong),
            "location": sum(r["found"] == r["label"] for r in wrong),
            "false_alarm": sum(r["found"] is not None for r in right), "n_correct": len(right),
            "unclear_steps": sum(len(r["unclear"]) for r in rows)}


def main() -> None:
    """Command line: run the checker over a file of examples and print the counts."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=CHECK_MODEL)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--file", type=Path, default=DERIVATIONS, help="examples to score")
    ap.add_argument("--think", choices=["off", "low", "medium", "high", "on"], default="off",
                    help="reasoning setting passed to the model")
    ap.add_argument("--settings", nargs="+", choices=["evidence", "no_evidence"],
                    default=["evidence", "no_evidence"])
    args = ap.parse_args()
    tag = args.model.replace(":", "-") + ("" if args.think == "off" else f"_think-{args.think}")
    if args.file != DERIVATIONS:
        tag += "_" + args.file.stem
    out = args.out or PROCESSED / f"results_derivation_{tag}.json"
    examples = json.loads(args.file.read_text(encoding="utf-8"))
    think = {"off": False, "on": True}.get(args.think, args.think)
    llm = OllamaLLM(args.model, think=think, num_predict=900 if think is False else 3000, num_ctx=8192)
    searcher = evidence_searcher() if "evidence" in args.settings else None
    results: dict = {name: [] for name in args.settings}
    for ex in examples:
        for name in args.settings:
            checker = DerivationChecker(llm, searcher if name == "evidence" else None)
            res = checker.check(ex["steps"], ex["title"])
            results[name].append({"id": ex["id"], "label": ex["wrong_step"], "type": ex["error_type"],
                                  "found": res.first_wrong_step, "unclear": res.unclear_steps,
                                  "steps": [asdict(s) for s in res.steps]})
            print(f"{ex['id']} {name:<12} label={ex['wrong_step']} found={res.first_wrong_step}", flush=True)
        out.write_text(json.dumps(results, indent=1), encoding="utf-8")

    for name, rows in results.items():
        m = metrics(rows)
        print(f"\n{name}: detection {m['detection']}/{m['n']}, errors caught {m['caught']}/{m['n_wrong']}, "
              f"inconclusive {m['inconclusive']}/{m['n']}, right step {m['location']}/{m['n_wrong']}, false alarms {m['false_alarm']}/{m['n_correct']}, "
              f"unclear step replies {m['unclear_steps']}")
        by_type = defaultdict(list)
        for r in rows:
            if r["type"]:
                by_type[r["type"]].append(r["found"] == r["label"])
        print("  right step by error type: " + ", ".join(f"{t} {sum(v)}/{len(v)}" for t, v in by_type.items()))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
