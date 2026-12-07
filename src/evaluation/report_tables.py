"""Build the final results tables from the saved result files, so every number is regenerable.

    uv run python -m src.evaluation.report_tables > data/processed/final_tables.md

Reads data/processed/experiments/*.json, results_derivation_*.json, rag_runs/test_*.json,
ragas/*.json and the label files. Prints GitHub markdown.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..paths import BENCHMARK
from ..paths import PROCESSED as P
from .metrics import paired_bootstrap


def load(path: Path):
    """Read a JSON results file, or None if it does not exist."""
    return json.loads(path.read_text()) if path.exists() else None


def pct(x: float) -> str:
    """0.874 -> "87%"."""
    return f"{100 * x:.0f}%"


def retrieval_test() -> str:
    """Retrieval results on the held-out questions: original pipeline against the improved one."""
    res = load(P / "experiments/final.json")
    if not res:
        return ""
    base = res[0]["rows"]
    out = ["| Configuration | Hit @1k, formal | Hit @1k, plain | Uncut @1k (both) | Recall@5 | MRR |",
           "|---|---:|---:|---:|---:|---:|"]
    for r in res:
        s = r["summary"]
        out.append(f"| {r['label']} | {pct(s['formal']['hit@1000'])} | {pct(s['plain']['hit@1000'])} | "
                   f"{pct(s['balanced']['whole@1000'])} | {pct(s['balanced']['R@5'])} | {s['balanced']['MRR']:.2f} |")
    final = next((r for r in res if "rerank" in r["label"] and r["config"]["strategy"] == "recursive"), None)
    if final:
        out += ["", "Improved minus original on the held-out questions (paired bootstrap, 95% interval):", "",
                "| Metric | Change | 95% interval |", "|---|---:|---|"]
        for m, name in (("hit@1000", "Hit within 1,000 tokens"), ("whole@1000", "Uncut within 1,000 tokens"),
                        ("R@5", "Recall@5"), ("MRR", "MRR")):
            d, lo, hi = paired_bootstrap(base, final["rows"], m)
            out.append(f"| {name} | {100 * d:+.1f} pts | {100 * lo:+.1f} to {100 * hi:+.1f} |"
                       if m != "MRR" else f"| {name} | {d:+.3f} | {lo:+.3f} to {hi:+.3f} |")
    return "\n".join(out)


def derivations() -> str:
    """Derivation checker results, one row per checker and setting."""
    rows = [("Dev (25)", "gemma4:e4b (earlier choice)", P / "results_derivation_gemma4-e4b.json"),
            ("Dev (25)", "gemma4:12b (chosen)", P / "results_derivation_gemma4-12b.json"),
            ("Dev (25)", "gpt-oss:20b, low reasoning", P / "results_derivation_gpt-oss-20b_think-low.json"),
            ("Held-out (24)", "gemma4:e4b", P / "results_derivation_gemma4-e4b_derivations_test.json"),
            ("Held-out (24)", "gemma4:12b", P / "results_derivation_gemma4-12b_derivations_test.json")]
    out = ["| Set | Checker | Evidence | Right verdict | Inconclusive | Errors caught | Correct step located | False alarms |",
           "|---|---|---|---:|---:|---:|---:|---:|"]
    from .derivation_eval import metrics
    for sset, name, path in rows:
        d = load(path)
        if not d:
            continue
        for setting, r in d.items():
            m = metrics(r)
            out.append(f"| {sset} | {name} | {'yes' if setting == 'evidence' else 'no'} | {m['detection']}/{m['n']} | "
                       f"{m['inconclusive']}/{m['n']} | {m['caught']}/{m['n_wrong']} | {m['location']}/{m['n_wrong']} | "
                       f"{m['false_alarm']}/{m['n_correct']} |")
    return "\n".join(out)


def answers() -> str:
    """Citation-check counts and the human-reviewed comparison with reference answers."""
    names = [("orig-granite", "Original retrieval, granite4.2:8b (the original system)"),
             ("granite-newret", "Improved retrieval, granite4.2:8b"),
             ("qwen-oldret", "Original retrieval, qwen3.5:9b"),
             ("new-qwen", "Improved retrieval, qwen3.5:9b (the improved system)")]
    out = ["| System (60 held-out questions) | Passed citation check | Refused | Cut off |", "|---|---:|---:|---:|"]
    for key, label in names:
        d = load(P / f"rag_runs/test_{key}.json")
        if d:
            out.append(f"| {label} | {sum(r['grounded'] for r in d)}/{len(d)} | "
                       f"{sum(r['refused'] for r in d)} | {sum(r['done_reason'] == 'length' for r in d)} |")
    lab = load(BENCHMARK / "test_answer_labels.json")
    if lab:
        s = lab["summary"]
        out += ["", "Human-reviewed comparison against the reference answers, 20 questions:", "",
                "| System | Correct | Partly right | Wrong or no answer |", "|---|---:|---:|---:|"]
        for k, name in (("original", "Original system"), ("improved", "Improved system")):
            out.append(f"| {name} | {s[k]['correct']} | {s[k]['partial']} | {s[k]['wrong']} |")
        out.append(f"\nImproved better on {s['improved_better']}, worse on {s['improved_worse']} "
                   f"(exact sign test p = {s['sign_test_p']}).")
    return "\n".join(out)


def ragas() -> str:
    """Ragas scores for the original and the improved system, with paired intervals."""
    from .ragas_eval import ANSWER_METRICS, RETRIEVAL_METRICS

    rows = []
    for key, label in (("test_orig-granite", "Original system"), ("test_new-qwen", "Improved system")):
        d = load(P / f"ragas/{key}__every2__gemma4-12b.json")
        if d:
            rows.append((label, d))
    if not rows:
        return ""

    def block(title: str, metrics: list[str]) -> list[str]:
        """One Markdown table for a group of metrics, with paired intervals for the difference."""
        shown = [m for m in metrics if any(r.get(m) is not None for _, d in rows for r in d)]
        out = [f"**{title}**", "", "| Metric | " + " | ".join(label for label, _ in rows) + " | Difference (95% interval) |",
               "|---|" + "---:|" * len(rows) + "---|"]
        for m in shown:
            cells, series = [], []
            for _, d in rows:
                v = {r["id"]: r[m] for r in d if r.get(m) is not None}
                series.append(v)
                miss = len(d) - len(v)
                cells.append(f"{np.mean(list(v.values())):.2f}" + (f" ({miss} failed)" if miss else ""))
            both = sorted(set(series[0]) & set(series[1])) if len(series) == 2 else []
            diff = ""
            if both:
                d_, lo, hi = paired_bootstrap([{m: series[0][i]} for i in both], [{m: series[1][i]} for i in both], m)
                diff = f"{d_:+.2f} ({lo:+.2f} to {hi:+.2f})"
            out.append(f"| {m.replace('_', ' ')} | " + " | ".join(cells) + f" | {diff} |")
        return out + [""]

    n = len(rows[0][1])
    return "\n".join(block("Retrieval-side metrics (judge the retrieved passages)", RETRIEVAL_METRICS)
                     + block("Answer-side metrics (judge the generated answer)", ANSWER_METRICS)
                     + [f"{n} questions per system (every second held-out question)."])


def main() -> None:
    """Print every table as Markdown."""
    for title, body in (("Retrieval on the held-out questions", retrieval_test()),
                        ("Derivation checking", derivations()),
                        ("Answers on the held-out questions", answers()),
                        ("Ragas (local judge gemma4:12b, every second held-out question)", ragas())):
        if body:
            print(f"### {title}\n\n{body}\n")


if __name__ == "__main__":
    main()
