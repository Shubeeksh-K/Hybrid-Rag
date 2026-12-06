# Alternatives

Everything we built and compared but did **not** choose for the final system. It is kept runnable so the comparisons in [results.md](results.md) and [../docs/final_approach.md](../docs/final_approach.md) can be reproduced. Nothing in `src/` or `app/` imports from here.

Run every command from the project root. The chunk files come from `python -m alternatives.chunking.run_all`.

| Folder | What is in it | Why it was not chosen |
|---|---|---|
| `chunking/fixed.py` | fixed 256-token windows | cuts equations in half (469 cut) |
| `chunking/section.py` | one chunk per section | chunks of thousands of tokens fill the context budget with one hit |
| `chunking/equation.py` | equation-aware chunks: equations are never split | no better than recursive chunks, 1.1x the chunks |
| `chunking/hierarchical.py` | section, derivation and leaf levels in one index | lowest hit rate; levels compete in one ranking |
| `retrieval/dense_matryoshka.py` | dense search with shortened vectors and a two-step "funnel"; nomic and mxbai embedding models | same accuracy as full vectors; faster only at millions of chunks (we have 1,191) |
| `retrieval/hybrid_modes.py` | every search mode: keyword, dense, symbol, hybrid, rank fusion | the final system always uses hybrid |
| `retrieval/pipeline_options.py` | the switchable pipeline used for the experiments (expansion, blending, weights) | the final pipeline has none of those switches |
| `retrieval/expand.py` | rewrite the question with technical terms before searching | lowered the formal-question hit rate on the development set |
| `evaluation/` | round-one and round-two experiments: chunker x search method, signal ablation, weight tuning, token budgets, funnel timing, cited-answer run | |
| `app/compare_app.py` | the round-one demo: one query through all five chunkers | the final demo shows the final system only |
| `tests/` | tests for the code above | |

Examples:

```bash
uv run python -m alternatives.chunking.run_all                        # all five chunk files
uv run python -m alternatives.evaluation.retrieval_eval --model nomic # chunker x method table
uv run python -m alternatives.evaluation.experiments --stage rerank   # compare pipeline variants on the development questions
uv run python -m alternatives.evaluation.funnel_timing
uv run streamlit run alternatives/app/compare_app.py
```

The old dense index needs `faiss-cpu`, which is why that dependency stays in `pyproject.toml`. The final system does not use it.

To run the answer comparison of the original system (granite4.2:8b, nomic embeddings) use `alternatives/evaluation/answer_runs.py`.
