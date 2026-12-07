"""Is the Ragas judge any good? Compare it with the 16 answer labels and with a control.

    uv run --group ragas python -m src.evaluation.ragas_validate

1. Agreement: Ragas faithfulness against the labelled "supported" flag (16 granite answers).
2. Control: the same answers scored against the passages of a DIFFERENT question. A sound
   faithfulness judge must score these clearly lower.
"""
from __future__ import annotations

import os

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

import argparse
import asyncio
import json

import numpy as np

from ..paths import BENCHMARK, PROCESSED
from .ragas_eval import JUDGE_BASE, OUT, build_metrics, ensure_judge, score

RECORDS = PROCESSED / "rag_runs/validate_labelled.json"


def records() -> list[dict]:
    """The 16 answers with support labels plus a control copy paired with another question's passages."""
    answers = json.loads((PROCESSED / "answers.json").read_text())
    labels = json.loads((BENCHMARK / "answer_labels.json").read_text())["labels"]
    by = {(s, r["id"]): r for s, rows in answers.items() for r in rows}
    out = []
    for lab in labels:
        r = by[(lab["strategy"], lab["id"])]
        ctx = [f"(section: {s['header']})\n{s['text']}" for s in r["sources"]]
        out.append({"id": f"{lab['strategy']}-{lab['id']}", "group": "labelled", "user_input": r["question"],
                    "response": r["text"], "retrieved_contexts": ctx, "supported": lab["supported"],
                    "correct": lab["correct"], "refused": r["refused"]})
    # control: answer i paired with the passages of answer i+1 (a different question)
    shifted = [{**r, "id": r["id"] + "-shuffled", "group": "control",
                "retrieved_contexts": out[(i + 1) % len(out)]["retrieved_contexts"]} for i, r in enumerate(out)]
    return out + shifted


def auc(pos: list[float], neg: list[float]) -> float:
    """Chance that a random positive example scores above a random negative one (0.5 = no better than chance)."""
    pairs = [(p > n) + 0.5 * (p == n) for p in pos for n in neg]
    return float(np.mean(pairs)) if pairs else float("nan")


def main() -> None:
    """Command line: score the labelled records and the control, and print how well the judge separates them."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--judge", default=JUDGE_BASE)
    args = ap.parse_args()
    recs = records()
    RECORDS.parent.mkdir(parents=True, exist_ok=True)
    RECORDS.write_text(json.dumps(recs, indent=1))
    out = OUT / f"validate__{args.judge.replace(':', '-')}.json"
    metrics = build_metrics(ensure_judge(args.judge), ["faithfulness", "answer_relevancy"])
    rows = {r["id"]: r for r in asyncio.run(score(recs, metrics, out))}
    lab = [r for r in recs if r["group"] == "labelled" and rows[r["id"]].get("faithfulness") is not None]
    f = {r["id"]: rows[r["id"]]["faithfulness"] for r in lab}
    sup = [f[r["id"]] for r in lab if r["supported"]]
    uns = [f[r["id"]] for r in lab if not r["supported"]]
    ctrl = [rows[r["id"] + "-shuffled"]["faithfulness"] for r in lab
            if rows[r["id"] + "-shuffled"].get("faithfulness") is not None]
    print(json.dumps({
        "n_scored": len(lab), "mean_faithfulness_supported": float(np.mean(sup)) if sup else None,
        "mean_faithfulness_unsupported": float(np.mean(uns)) if uns else None,
        "auc_supported_vs_unsupported": auc(sup, uns), "n_supported": len(sup), "n_unsupported": len(uns),
        "mean_faithfulness_real_contexts": float(np.mean(list(f.values()))),
        "mean_faithfulness_shuffled_contexts": float(np.mean(ctrl)) if ctrl else None,
        "agree_at_0.5": float(np.mean([(f[r["id"]] >= 0.5) == r["supported"] for r in lab])),
    }, indent=1))


if __name__ == "__main__":
    main()
