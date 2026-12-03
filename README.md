# QFT-RAG: Hybrid Retrieval for Theoretical Physics

CS410 project. We compare **how to chunk** LaTeX-heavy physics lecture notes and **which search signals to combine** (BM25 keywords, dense embeddings, normalized math symbols), measured on a hand-labelled benchmark. On top of the retrieval sit grounded answers with citations, a derivation checker, and a Streamlit demo that shows all of it.

<!-- Screenshot of the demo: save it as docs/demo.png, then uncomment the next line. -->
<!-- ![QFT-RAG demo](docs/demo.png) -->

## What the demo does

Run `uv run streamlit run app/streamlit_app.py` (setup below) and open the page in a browser.

| Tab | What you see |
|---|---|
| **Search** | Top-k passages for a question or a LaTeX formula, with section path, `Final.tex` line numbers, per-signal scores (dense, BM25, symbol), and whether each passage fits the token budget. |
| **Compare chunkers** | The top passage from each of the five chunkers for the same query, side by side. |
| **Answer** | An answer written by a local LLM from the retrieved passages only, with `[n]` citations and a "grounded" badge (every sentence cites a source that exists). |
| **Check a derivation** | Enter steps of a derivation; the LLM judges each step against the notes and names the first wrong one. |

The sidebar selects the chunker, search method, dense mode, number of results, token budget and the LLM. Search and Compare work without an LLM; Answer and Check need Ollama (step 4 below).

## Quick start

You need:
- about 5 GB of free disk space (Python packages, embedding model, LLM),
- internet access for the first setup (arXiv source, Python packages, models),
- a current browser. Chrome, Firefox and Edge work; **Safari 17 shows a blank page**.

### 1. Install uv

[uv](https://docs.astral.sh/uv/) manages Python and the dependencies. It installs Python 3.12 itself if needed.

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Open a new terminal afterwards so that `uv` is on your `PATH`.

### 2. Get the code and the dependencies

```bash
git clone https://github.com/Shubeeksh-K/Hybrid-Rag.git
cd Hybrid-Rag
uv sync
```

### 3. Build the data

The lecture notes are not in this repository (see [Data and credit](#data-and-credit)). These commands download them from arXiv and build everything the demo reads. Run them in this order:

```bash
uv run python scripts/fetch_data.py                  # Final.tex -> data/raw/
uv run python -m src.parser.parser --report          # parsed document
uv run python -m src.parser.normalizer               # math symbols
uv run python -m src.chunking.run                    # five chunk files
uv run python -m src.retrieval.build --model nomic   # embeddings, ~15 min on a laptop CPU
```

The last step downloads the embedding model `nomic-ai/nomic-embed-text-v1.5` (about 520 MB) from Hugging Face once and caches it in `~/.cache/huggingface`. After that the demo runs offline.

### 4. Install a local LLM (for Answer and Check a derivation)

Install [Ollama](https://ollama.com/download), start it, and pull one model. Any Ollama model works; the demo lists every installed model in the sidebar.

```bash
ollama pull granite4.2:8b   # the project's default model; needs more than 8 GB of RAM
ollama pull llama3.2:3b     # 2 GB, fits on an 8 GB laptop; used for the derivation results in results.md
```

### 5. Run the demo

```bash
uv run streamlit run app/streamlit_app.py
```

The page opens at http://localhost:8501. The first start takes a few seconds while the embedding model loads.

## Command-line tools

Same pipeline without the UI. The `--model` flag picks the Ollama model (default `granite4.2:8b`).

```bash
uv run python -m src.rag.answer "What does Noether's theorem say?" --model llama3.2:3b

uv run python -m src.evaluation.retrieval_eval      # Recall@k / MRR per chunker and method
uv run python -m src.evaluation.budget_eval         # hit within a token budget
uv run python -m src.evaluation.tune                # weight tuning on dev, report on test
uv run python -m src.evaluation.ablation            # signal ablations
uv run python -m src.evaluation.derivation_eval --model llama3.2:3b
```

Results and the commands that produce them are in [results.md](results.md).

## Tests

```bash
uv run pytest
```

The tests use a fake LLM and a fake embedder, so they need neither Ollama nor the embedding model and finish in a few seconds. Parser, chunking and some retrieval tests read the data from step 3 and are skipped if it has not been built.

## Repository layout

```
app/
  streamlit_app.py     the demo (UI only)
  core.py              demo logic: search, budget, chunker comparison, LaTeX-to-KaTeX conversion
scripts/
  fetch_data.py        download the arXiv source into data/raw/
  build_benchmark.py   benchmark questions -> data/benchmark/questions.json
src/
  parser/              LaTeX -> sections and blocks; math symbol normalizer
  chunking/            fixed, recursive, section (baselines); equation, hierarchical (proposed)
  retrieval/           BM25, symbol index, dense (FAISS, Matryoshka shortlist), hybrid retriever
  evaluation/          retrieval, budget, tuning, ablation and derivation evaluation
  rag/                 Ollama client, grounded answering, derivation checker
data/benchmark/        questions.json (40 retrieval questions), derivations.json (25 derivations)
tests/
```

[implementation.md](implementation.md) explains every stage in detail.

## Notes on the demo

- **Formulas** are rendered with KaTeX, which Streamlit uses for `st.latex` and `$...$`. The notes use LaTeX that KaTeX does not support, so `app/core.py` converts it: `eqnarray` becomes `aligned`, the author's own macros are replaced, and font switches such as `{\em ...}` are unwrapped. Diagrams (TikZ, Feynman graphs) and formulas cut in half by a chunk boundary are shown as LaTeX source instead.
- **Off-topic questions still return results.** Scores are normalized per query, so the best match always gets 1.00 even if nothing is relevant.
- **The grounded badge is mechanical.** It checks that every sentence cites an existing source, not that the source supports the sentence.

## Data and credit

Corpus: G. Date, *Lectures on Introduction to Quantum Field Theory*, [arXiv:2207.02243](https://arxiv.org/abs/2207.02243). All lecture content belongs to the author.

The notes themselves are **not redistributed** in this repository. `data/raw/` and `data/processed/` are gitignored because they contain the author's text; everyone builds them locally with step 3. Please do not commit them or export passages from them.
