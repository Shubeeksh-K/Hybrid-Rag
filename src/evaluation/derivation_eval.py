"""Evaluate derivation checking with and without evidence retrieval.

    uv run python -m src.evaluation.derivation_eval --report results.md
    uv run python -m src.evaluation.derivation_eval --conditions no-retrieval --limit 2

Correctness accuracy includes every example: unknown predictions count as misses.
Wrong-step accuracy uses only gold-incorrect examples, including abstentions as
misses, and requires the exact one-based first-error position. Coverage reports
the fraction with a decided correct/wrong classification.

The default comparison uses the same generation model and step-checking logic
for both conditions. Citations to unavailable sources reject explanations and
withhold verdicts; missing citations are flagged. The ungrounded baseline uses model knowledge
without sources. These are not formal proof checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from ..rag.derivation import check_derivation
from ..rag.llm import DEFAULT_MODEL, LLM, OllamaLLM
from ..retrieval.dense import PRESETS, DenseIndex
from ..retrieval.hybrid import Retriever

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "data/benchmark/derivations.json"
ERROR_TYPES = {"sign", "dropped factor", "wrong index", "wrong assumption", "other"}
CONDITIONS = ["retrieval", "no-retrieval"]


def load_examples(path: Path) -> list[dict]:
    examples = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(examples, list) or not examples:
        raise ValueError("The benchmark must be a nonempty JSON list.")
    seen = set()
    for example in examples:
        if not isinstance(example, dict):
            raise ValueError("Each benchmark example must be an object.")
        name = example.get("id")
        if not isinstance(name, str) or not name.strip() or name in seen:
            raise ValueError("Benchmark IDs must be nonempty unique strings.")
        seen.add(name)
        for field in ("title", "topic_section"):
            if not isinstance(example.get(field), str) or not example[field].strip():
                raise ValueError(f"{name}: {field} must be a nonempty string.")
        steps = example.get("steps")
        if (not isinstance(steps, list) or not steps
                or any(not isinstance(s, str) or not s.strip() for s in steps)):
            raise ValueError(f"{name}: steps must be a nonempty list of nonempty strings.")
        if type(example.get("is_correct")) is not bool:
            raise ValueError(f"{name}: is_correct must be a boolean.")
        wrong = example.get("wrong_step")
        error = example.get("error_type")
        if example["is_correct"]:
            if wrong is not None or error is not None:
                raise ValueError(f"{name}: a correct example must not label a wrong step or error type.")
        elif (type(wrong) is not int or not 1 <= wrong <= len(steps)
              or not isinstance(error, str) or error not in ERROR_TYPES):
            raise ValueError(f"{name}: provide a valid one-based wrong_step and error_type.")
    return examples


def evaluate(
    examples: list[dict], retriever: Retriever | None, llm: LLM, *,
    use_retrieval: bool = True, budget: int = 1500, k: int = 12, progress: bool = False,
) -> list[dict]:
    rows = []
    for index, example in enumerate(examples, 1):
        if progress:
            condition = "retrieval" if use_retrieval else "no-retrieval"
            print(f"{condition} [{index}/{len(examples)}] {example['id']}: checking derivation...",
                  file=sys.stderr, flush=True)
        row = {
            "id": example["id"], "is_correct": example["is_correct"],
            "wrong_step": example.get("wrong_step"), "error_type": example.get("error_type"),
            "predicted_correct": None, "predicted_wrong_step": None, "result": None, "error": None,
        }
        try:
            result = check_derivation(
                example["steps"], retriever, llm,
                topic=f"{example['title']} (section {example['topic_section']})",
                budget=budget, k=k, use_retrieval=use_retrieval, progress=progress,
            )
        except (OSError, ValueError, KeyError) as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            if progress:
                print(f"  Failed: {row['error']}", file=sys.stderr, flush=True)
        else:
            verdicts = [v.verdict for v in result.per_step_verdicts]
            if "incorrect" in verdicts:
                row["predicted_correct"] = False
            elif verdicts and all(v == "correct" for v in verdicts):
                row["predicted_correct"] = True
            row["predicted_wrong_step"] = result.first_wrong_step
            row["result"] = asdict(result)
            for saved, verdict in zip(row["result"]["per_step_verdicts"], result.per_step_verdicts):
                saved["grounded"] = verdict.grounded
        rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    wrong = [row for row in rows if not row["is_correct"]]
    decided = sum(row["predicted_correct"] is not None for row in rows)
    correct = sum(row["predicted_correct"] is row["is_correct"] for row in rows)
    located = sum(
        row["predicted_correct"] is False and row["predicted_wrong_step"] == row["wrong_step"]
        for row in wrong
    )
    return {
        "n": n, "n_incorrect": len(wrong),
        "correctness_accuracy": correct / n if n else None,
        "wrong_step_accuracy": located / len(wrong) if wrong else None,
        "coverage": decided / n if n else None,
        "unknown": n - decided,
        "runtime_errors": sum(row["error"] is not None for row in rows),
    }


def report(run: dict) -> str:
    def number(value):
        return "-" if value is None else f"{value:.3f}"

    lines = [
        "## Derivation checker evaluation", "",
        f"Generation model: `{run['model']}`; embedding model: `{run['embedding_model']}`.",
        f"Benchmark: `{run['benchmark']}`; SHA-256: `{run['benchmark_sha256']}`.",
        f"Output-token cap: {run['max_output_tokens'] or 'server default'}; "
        f"request timeout: {run['timeout']} seconds.",
        f"Examples evaluated: {run['n_examples']}; unreviewed: {run['unreviewed_examples']}.", "",
        "| Condition | N | Correct/wrong accuracy | Wrong-step accuracy | Coverage | Unknown | Runtime errors |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for condition, data in run["conditions"].items():
        s = data["all"]
        lines.append(
            f"| {condition} | {s['n']} | {number(s['correctness_accuracy'])} | "
            f"{number(s['wrong_step_accuracy'])} | {number(s['coverage'])} | "
            f"{s['unknown']} | {s['runtime_errors']} |"
        )
    lines += [
        "", "### By error type", "",
        "| Condition | Error type | N | Correct/wrong accuracy | Wrong-step accuracy |",
        "|---|---|---:|---:|---:|",
    ]
    for condition, data in run["conditions"].items():
        for error, s in data["by_error_type"].items():
            lines.append(
                f"| {condition} | {error} | {s['n']} | {number(s['correctness_accuracy'])} | "
                f"{number(s['wrong_step_accuracy'])} |"
            )
    lines += [
        "", "Correct/wrong accuracy counts unknowns and runtime failures as misses. "
        "Wrong-step accuracy is exact first-error matching over gold-incorrect examples only; "
        "unknown positions count as misses. '-' means there are no eligible examples.",
        "Coverage is the fraction with a decided correct/wrong classification. "
        "An unknown earlier step prevents confirming a later error as the first, "
        "even when that later error supports a wrong classification.",
        "Retrieval uses recursive chunks, full dense search, and equal hybrid weights. "
        "The no-retrieval baseline has no evidence or citation requirement.",
        "Citations to unavailable sources reject explanations and withhold verdicts in both conditions. "
        "Raw responses and citation diagnostics are saved; missing citations are flagged without suppressing verdicts. "
        "Decided verdicts and coverage do not imply grounded explanations.",
        "These scores measure agreement with the benchmark labels, not formal mathematical validity. "
        "Draft or missing review status means independent label review is still needed.",
        "", "Reproduce:", "", "```bash", run["command"], "```",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark", type=Path, default=BENCHMARK)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--embedding-model", choices=sorted(PRESETS), default="nomic")
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    ap.add_argument("--budget", type=int, default=1500)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--max-output-tokens", type=int,
                    help="Optional per-step generation cap; incomplete replies remain unknown.")
    ap.add_argument("--timeout", type=int, default=600, help="Ollama request timeout in seconds.")
    ap.add_argument("--limit", type=int, help="Evaluate only the first N examples for a smoke check.")
    ap.add_argument("--out", type=Path, default=ROOT / "data/processed/results_derivation.json")
    ap.add_argument("--report", type=Path, help="Append the evaluation tables to a Markdown report.")
    args = ap.parse_args()
    if (min(args.budget, args.k, args.timeout) <= 0
            or (args.limit is not None and args.limit <= 0)
            or (args.max_output_tokens is not None and args.max_output_tokens <= 0)):
        ap.error("Budgets, limits, and the request timeout must be positive.")
    if args.out.resolve() == args.benchmark.resolve():
        ap.error("--out must not overwrite the benchmark.")
    if args.report and args.report.resolve() in {args.benchmark.resolve(), args.out.resolve()}:
        ap.error("--report must differ from the benchmark and JSON output paths.")
    try:
        examples = load_examples(args.benchmark)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    examples = examples[:args.limit]
    unreviewed = sum(x.get("status") != "reviewed" for x in examples)
    if unreviewed:
        print(f"Warning: {unreviewed} examples are not marked reviewed; treat scores as provisional.",
              file=sys.stderr)

    retriever = None
    if "retrieval" in args.conditions:
        print(f"Loading recursive chunks and {args.embedding_model} embedding index...",
              file=sys.stderr, flush=True)
        retriever = Retriever("recursive")
        retriever.dense = DenseIndex(retriever.chunks, PRESETS[args.embedding_model](), "recursive")
    llm = OllamaLLM(args.model, timeout=args.timeout, max_output_tokens=args.max_output_tokens)
    run = {
        "model": args.model,
        "embedding_model": args.embedding_model if retriever is not None else None,
        "benchmark": str(args.benchmark.resolve()),
        "benchmark_sha256": hashlib.sha256(args.benchmark.read_bytes()).hexdigest(),
        "n_examples": len(examples), "unreviewed_examples": unreviewed,
        "budget": args.budget, "k": args.k,
        "max_output_tokens": args.max_output_tokens, "timeout": args.timeout,
        "command": shlex.join(["uv", "run", "python", "-m", "src.evaluation.derivation_eval",
                               *sys.argv[1:]]),
        "conditions": {},
    }
    for condition in dict.fromkeys(args.conditions):
        rows = evaluate(examples, retriever, llm, use_retrieval=condition == "retrieval",
                        budget=args.budget, k=args.k, progress=True)
        by_type = defaultdict(list)
        for row in rows:
            by_type["correct" if row["is_correct"] else row["error_type"]].append(row)
        run["conditions"][condition] = {
            "all": summarize(rows),
            "by_error_type": {t: summarize(group) for t, group in sorted(by_type.items())},
            "predictions": rows,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(run, indent=2), encoding="utf-8")
        print(f"Finished {condition}; saved {len(rows)} predictions to {args.out}", flush=True)

    markdown = report(run)
    print("\n" + markdown)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("a", encoding="utf-8") as handle:
            handle.write("\n\n" + markdown + "\n")
    if any(data["all"]["runtime_errors"] for data in run["conditions"].values()):
        ap.exit(1, "Evaluation finished with runtime errors; see the saved predictions.\n")


if __name__ == "__main__":
    main()
