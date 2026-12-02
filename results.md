# Results

The previous derivation evaluation failed with HTTP 404 for every example and
does not provide accuracy evidence. The rerun below uses the citation-rejection
policy: explanations citing unavailable sources are rejected and their verdicts
become `unknown`.

## Findings and limitations

With `llama3.2:3b`, retrieval scored 24% correct/wrong accuracy and 7.7%
exact wrong-step accuracy, versus 36% and 15.4% without retrieval. Retrieval
did not improve agreement with the draft labels in this run.

Each condition evaluated all 25 examples, but one example per condition timed
out (retrieval: D25; no retrieval: D01). Among saved step responses, 34 with
retrieval and 15 without retrieval reached the 2,048-token output limit;
their verdicts were withheld. Invalid-source explanations were rejected for
five retrieval steps and one no-retrieval step. Missing citations are flagged,
not rejected, so accuracy and coverage do not establish groundedness. All 25
examples still require independent label review; these results are provisional.


## Derivation checker evaluation

Generation model: `llama3.2:3b`; embedding model: `nomic`.
Benchmark: `/Users/shreyak/Hybrid-Rag/data/benchmark/derivations.json`; SHA-256: `3061169589e9f2299bbe9102055e102f707aa80dfc4b404932ad5d1583c8d3da`.
Output-token cap: 2048; request timeout: 120 seconds.
Examples evaluated: 25; unreviewed: 25.

| Condition | N | Correct/wrong accuracy | Wrong-step accuracy | Coverage | Unknown | Runtime errors |
|---|---:|---:|---:|---:|---:|---:|
| retrieval | 25 | 0.240 | 0.077 | 0.480 | 13 | 1 |
| no-retrieval | 25 | 0.360 | 0.154 | 0.600 | 10 | 1 |

### By error type

| Condition | Error type | N | Correct/wrong accuracy | Wrong-step accuracy |
|---|---|---:|---:|---:|
| retrieval | correct | 12 | 0.000 | - |
| retrieval | dropped factor | 3 | 0.000 | 0.000 |
| retrieval | other | 1 | 1.000 | 0.000 |
| retrieval | sign | 6 | 0.667 | 0.167 |
| retrieval | wrong assumption | 2 | 0.500 | 0.000 |
| retrieval | wrong index | 1 | 0.000 | 0.000 |
| no-retrieval | correct | 12 | 0.000 | - |
| no-retrieval | dropped factor | 3 | 0.333 | 0.333 |
| no-retrieval | other | 1 | 1.000 | 0.000 |
| no-retrieval | sign | 6 | 0.833 | 0.000 |
| no-retrieval | wrong assumption | 2 | 0.500 | 0.000 |
| no-retrieval | wrong index | 1 | 1.000 | 1.000 |

Correct/wrong accuracy counts unknowns and runtime failures as misses. Wrong-step accuracy is exact first-error matching over gold-incorrect examples only; unknown positions count as misses. '-' means there are no eligible examples.
Coverage is the fraction with a decided correct/wrong classification. An unknown earlier step prevents confirming a later error as the first, even when that later error supports a wrong classification.
Retrieval uses recursive chunks, full dense search, and equal hybrid weights. The no-retrieval baseline has no evidence or citation requirement.
Citations to unavailable sources reject explanations and withhold verdicts in both conditions. Raw responses and citation diagnostics are saved; missing citations are flagged without suppressing verdicts. Decided verdicts and coverage do not imply grounded explanations.
These scores measure agreement with the benchmark labels, not formal mathematical validity. Draft or missing review status means independent label review is still needed.

Reproduce:

```bash
uv run python -m src.evaluation.derivation_eval --model llama3.2:3b --max-output-tokens 2048 --timeout 120 --report results.md
```
