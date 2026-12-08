# QFT-RAG: Hybrid Retrieval for Theoretical Physics

CS410 project. A question-answering system over LaTeX-heavy quantum field theory lecture notes. You ask a question in your own words or paste a formula; the system finds the right passages, answers with citations from a local language model, and can check the steps of a derivation.

The full explanation of how it works, step by step with examples and the reasons for every choice, is in **[docs/final_approach.md](docs/final_approach.md)**.

## The final system in one paragraph

The notes are parsed into text and equation blocks, cut into 256-token overlapping chunks (recursive splitting), and each chunk gets a plain-English description written by a local language model. A question is matched against the chunks three ways (keywords, mathematical symbols, meaning) and the scores are added; for queries without detected math symbols, a reranker reorders the best 40 results. The top passages, with a target budget of 1,500 tokens, go to a local model that answers with numbered citations, and a mechanical check verifies the citations. A second model checks derivation steps, using a separate keyword, symbol, and Nomic search for evidence.

## Data

Corpus: G. Date, *Lectures on Introduction to Quantum Field Theory*, [arXiv:2207.02243](https://arxiv.org/abs/2207.02243).
The notes are **not** stored in or redistributed by this repository. A script downloads them.

## Quick start

You need [uv](https://docs.astral.sh/uv/) (Python 3.12) and [Ollama](https://ollama.com) for the language models. Run the commands from the repository root with Ollama running. If you use the Ollama CLI without the desktop app, start `ollama serve` in a separate terminal.

**macOS GPU requirement:** PyTorch 2.15 requires **macOS 15 (Sequoia) or newer** for MPS GPU acceleration. The embedding models and reranker automatically select MPS when available. On macOS 14, PyTorch 2.15.0 can incorrectly report MPS as available and then crash with `MPSNDArray ... arrayViewWithShape:strides: unrecognized selector` ([upstream issue](https://github.com/pytorch/pytorch/issues/204594)). Upgrade macOS before using PyTorch 2.15 on the GPU; if staying on macOS 14, use `uv add 'torch==2.14.1'` instead.

```bash
uv sync
uv run python scripts/fetch_data.py                  # download the notes
uv run python -m src.parser.parser --report          # parse into sections, text and equations
uv run python -m src.parser.normalizer               # reduce formulas to symbol tokens
uv run python -m src.chunking.run                    # recursive chunks

ollama pull qwen3.5:9b                               # writes the descriptions and answers questions
ollama pull gemma4:12b                               # checks derivations
uv run python -m src.retrieval.enrich                # a description for every chunk (about 1 hour)
uv run python -m src.retrieval.build                 # embed the chunks once (a few minutes)
uv run streamlit run app/streamlit_app.py            # the demo
```

Building the index downloads Qwen3-Embedding-0.6B. The first search loads bge-reranker-v2-m3, and the first derivation check with evidence loads the Nomic embedder and builds its index. Allow time for the first Hugging Face downloads.

Memory: 24 GB is enough, but do not run a language model and the embedding models as separate heavy jobs at the same time (see `docs/final_approach.md`, "Running it").

## Demo

- **Search and ask:** the ranked passages with section, source line numbers and per-signal scores, plus a cited answer.
- **Check a derivation:** paste steps, one per line. The checker is experimental; see [alternatives/results.md](alternatives/results.md) for its accuracy.

## Command line

```bash
uv run python -m src.rag.answer "What does Noether's theorem say?"
uv run python -m src.rag.derivation --id D04
uv run python -m src.evaluation.retrieval_eval --split dev        # score the pipeline on the development questions
uv run python -m src.evaluation.report_tables                     # regenerate the results tables
uv run python -m src.evaluation.rag_run --split dev --out demo-smoke --every 40
```

Other evaluation commands are in [alternatives/results.md](alternatives/results.md).

## Layout

| Path | Contents |
|---|---|
| `src/parser` | LaTeX notes to sections, text blocks and equation blocks; formula normalizer |
| `src/chunking` | the chunk record, and the recursive chunker used by the final system |
| `src/retrieval` | keyword, symbol and dense search, hybrid combination, descriptions, reranker, the pipeline |
| `src/rag` | cited answering, derivation checker, local-model client |
| `src/evaluation` | metrics, evaluation of the final system, Ragas, results tables |
| `app/` | the Streamlit demo (final system only) |
| `alternatives/` | every method we compared and did not choose, kept runnable; see [alternatives/README.md](alternatives/README.md) |
| `scripts/` | downloads the notes; writes the benchmark questions and derivations |
| `data/benchmark/` | development questions (40 original, 10 student-style, 30 conversational), 60 frozen held-out questions with reference answers, 25 development and 24 held-out derivations |
| `tests/` | `uv run pytest` (also runs the tests under `alternatives/tests`) |

## Documents

- [docs/final_approach.md](docs/final_approach.md): the final approach, each step with an example, the alternatives and why they lost
- [docs/report.md](docs/report.md): final report
- [alternatives/results.md](alternatives/results.md): the full log of every comparison and how to reproduce it
- [docs/implementation.md](docs/implementation.md): notes for people changing the code
