# QFT-RAG: implementation guide

Audience: teammates and their coding agents. Read this before changing anything.

- **What the system does and why each choice was made:** [final_approach.md](final_approach.md) (with examples and comparison tables).
- **Code you need to change:** this file.
- **Measurements:** [alternatives/results.md](../alternatives/results.md) (the full log of every comparison).

Last updated 2026-12-03, after the clean-up that split the final system (`src/`, `app/`) from the alternatives we compared (`alternatives/`).

---

## 1. Orientation

**Corpus.** G. Date, *Lectures on Introduction to Quantum Field Theory*, arXiv:2207.02243. One file, `Final.tex`, about 20,000 lines, metric `eta = diag(-1,1,1,1)`, many `eqnarray` environments.

**Data flow of the final system.**

```
Final.tex --parser--> data/processed/date_qft.json    (Document: Section > Block)
   --normalizer--> Block.symbols filled for equations
   --chunking.run--> data/processed/chunks_recursive.jsonl
   --retrieval.enrich--> data/processed/enrich_recursive.json     (a description per chunk)
   --retrieval.build--> data/processed/index/recursive+enrich__qwen3-1024.npy   (cached vectors)

question --> SearchPipeline.retrieve --> ranked chunks
                keyword + symbol + dense (HybridRetriever), then Reranker on the top 40
         --> pack_sources (1,500-token budget) --> Answerer (cited answer, citation check)
steps    --> DerivationChecker (evidence_searcher: keyword + symbol + nomic, then asks the model)
```

**What is and is not in git.** Code, tests, `data/benchmark/*` and the Markdown files are committed. `data/raw/` and `data/processed/` are ignored because they contain Date's text and text derived from it (including the chunk descriptions).

---

## 2. Repository map

```
src/
  paths.py                 every file location (ROOT, PROCESSED, BENCHMARK, chunk_file, description_file)
  parser/
    schema.py              Block, Section, Document (the shared data structure)
    parser.py              LaTeX -> Document
    normalizer.py          formulas -> canonical symbol tokens
  chunking/
    base.py                Chunk record, flattening, token counting, index_text, save/load
    recursive.py           the final chunker
    run.py                 builds chunks_recursive.jsonl
  retrieval/
    bm25.py                BM25 and the keyword index
    symbol.py              the symbol index
    dense.py               QwenEmbedder, NomicEmbedder (checker only), DenseIndex (cached vectors, cosine scores)
    hybrid.py              HybridRetriever (adds the three signals), Hit
    rerank.py              Reranker (cross-encoder)
    enrich.py              chunk descriptions (writes them; add_descriptions reads them)
    pipeline.py            SearchPipeline: hybrid search then reranking; Searcher interface
    build.py               embeds and caches the vectors
  rag/
    llm.py                 OllamaLLM, the LLM interface
    answer.py              packing, prompt, citation check, Answerer
    derivation.py          DerivationChecker
  evaluation/
    metrics.py             question sets, BlockIndex (hit@B, whole@B), summaries, paired bootstrap
    retrieval_eval.py      score the final pipeline on dev or test
    rag_run.py             run the whole system on questions and save records
    derivation_eval.py     score the derivation checker
    ragas_eval.py          Ragas metrics with a local judge
    ragas_validate.py      is the judge any good? (labelled answers + control)
    report_tables.py       regenerate every held-out table from saved results
app/
  streamlit_app.py         the demo (final system)
  render.py                LaTeX -> Markdown for display
alternatives/              everything compared and not chosen; see alternatives/README.md
scripts/                   fetch_data.py, build_benchmark.py, build_derivations*.py, build_heldout.py
tests/                     tests for src/ and app/ (alternatives/tests for alternatives/)
```

Nothing in `src/` or `app/` imports from `alternatives/`. `alternatives/` imports from `src/`.

---

## 3. The modules

### Parser (`src/parser`)
`Document` is a tree: `Section` (id like `3.2`, title, direct `blocks`, `children`) whose leaves are `Block`s (`text` or `equation`, with source line range; equations keep the original LaTeX and an `equation_id` like `3.2:eq4`). Block ids (`3.2:b17`) are position-based and **are the benchmark's gold labels**, so changing the parser can silently invalidate the benchmark: rebuild chunks, vectors and questions, and re-run the tests if block ids could change. The parser drops comments, figures, TikZ and the bibliography. `normalizer.py` reduces formulas to tokens at three levels (bare symbol, structure without index names, exact indices); `symbols_of_text` reads `$...$` and display maths from chunk text, `symbols_of_query` reads a question. It is a heuristic reader of LaTeX, not a TeX parser.

### Chunking (`src/chunking`)
`base.py` flattens the document into one string, remembering which block each character range came from (`Flat`, `Seg`), and builds a `Chunk` from a character range (`make_chunk`): text exactly as in the source, the section `header_path`, the ids of every block it touches, which equations it holds whole and which it cuts. `index_text(chunk)` is what search sees: heading path, then the description (if any), then the text. `recursive.py` splits at blank lines, then line breaks, then spaces up to 256 tokens and merges neighbours with 32 tokens of overlap. `Chunk.chunk_type` and `parent_id` are used only by the alternative chunkers.

### Retrieval (`src/retrieval`)
- `LexicalIndex` and `SymbolIndex` are BM25 over words and over symbol tokens.
- `DenseIndex(chunks, embedder, name)` embeds `index_text` of every chunk, caches the raw vectors under `data/processed/index/<name>__<embedder key>.npy` and recomputes them when the texts or the model change. `scores(query)` returns cosine similarity for every chunk.
- `HybridRetriever(chunks, dense).retrieve(query, k)` takes the best 50 chunks of each signal that finds anything, rescales each signal to 0..1 over those candidates and adds them with equal weight.
- `SearchPipeline.load()` loads chunks, descriptions, vectors and the reranker. `retrieve(query, k)` runs the hybrid search; unless the question contains mathematics it asks the `Reranker` to re-score the best 40 and returns the reranker's order.
- `Searcher` is the one-method interface (`retrieve(query, k) -> list[Hit]`) that the answerer, the derivation checker and the evaluation depend on, so tests can use a stand-in.

### Answering and checking (`src/rag`)
`Answerer(searcher, llm).ask(question)` retrieves 12 results, packs whole chunks with a target of 1,500 tokens (`pack_sources`) and asks the model for a cited answer; `verify` is the mechanical citation check (format only). The demo uses `answer_from` with its own passages. `DerivationChecker(llm, searcher).check(steps, title)` checks step 2 to n in order and stops at the first INVALID; with `searcher=None` it checks without evidence. Replies it cannot read are `unclear`, never `valid`.

### Evaluation (`src/evaluation`)
`metrics.py` documents Recall@5, MRR, hit@B and whole@B. `dev_questions()` and `test_questions()` are the only ways the code should read the question sets. **Never choose anything using `test_questions()`**; see section 4.

---

## 4. Rules that keep the results meaningful

1. **Held-out sets are frozen.** `data/benchmark/test_questions.json` (SHA-1 `293621c85f2723ad6d2de731084ff10aebca0a2f`) and `derivations_test.json` (SHA-1 `f623c0424465e1d5f81b0faf6125bf854b1a32be`) were reserved for final evaluation. All design choices were made on `questions.json`, `student_questions.json`, `dev_questions.json` and `derivations.json`. If you change something and re-measure on the test set, say that the test set has been seen.
2. **Gold labels are block ids**, never chunk ids, so every chunker is judged against the same truth.
3. **`index_text` is the only place the heading path and description are added**, the same for every chunker.
4. **Date's text stays out of git.**

Checklist before a change:

- [ ] Could block ids change? Rebuild chunks, descriptions, vectors and the benchmark; run the tests.
- [ ] Did you change search or the models? Re-measure on the development questions, not the test set.
- [ ] Did you compare chunkers? Look at hit@B and whole@B, not only Recall@k.
- [ ] Did `uv run pytest -q` pass?

---

## 5. Setup and commands

See the README quick start. Evaluation:

```bash
uv run python -m src.evaluation.retrieval_eval --split dev
uv run python -m src.evaluation.rag_run --split test --out final --retrieve-only   # search only, saved passages
uv run python -m src.evaluation.rag_run --split test --out final --model qwen3.5:9b
uv run python -m src.evaluation.derivation_eval --model gemma4:12b --file data/benchmark/derivations_test.json
uv run --group ragas python -m src.evaluation.ragas_eval data/processed/rag_runs/test_final.json --every 2
uv run python -m src.evaluation.report_tables  # reads saved results from data/processed/
```

The comparisons of the alternatives are reproduced with the commands in [alternatives/README.md](../alternatives/README.md).

---

## 6. Environment gotchas (each one cost time)

- **Memory (24 GB).** A language model, the Qwen3 embedder and the reranker together exhaust it and Ollama returns HTTP 500. Run `rag_run --retrieve-only` first, then each language model alone; `ollama stop <model>` between models.
- **Sleep.** macOS "maintenance sleep" stalls long jobs even with `caffeinate -i`; use a standalone `nohup caffeinate -dimsu -t 36000 &`.
- **Editor.** Background jobs started by an editor die when it closes; start long runs with `nohup ... &` and `disown`.
- **Ollama context.** Calls with a different `num_ctx` for the same model make Ollama reload it; keep it the same across jobs that share a model.
- **`transformers` is pinned `<5`**, `sentence-transformers<6`.
- **Torch and FAISS (alternatives only).** `alternatives/retrieval/dense_matryoshka.py` must import `torch` before `faiss` (the reverse order segfaults on macOS because both ship an OpenMP runtime). A code formatter that sorts imports will break this; the file marks the block with `# isort: off`. The final system does not use FAISS.
- **zsh** does not word-split `set -- $var`.
- `pytest` needs `pythonpath = ["."]` (set in `pyproject.toml`); scripts run with `PYTHONPATH=.`.

---

## 7. Known weaknesses and open work

- The 1,500-token context budget was never tuned.
- The clean-up rewrote the final pipeline (`src/retrieval/hybrid.py`, `dense.py`, `pipeline.py`). It was compared with the earlier code on the 80 development questions: identical top five results and metrics for all of them; positions 6 to 12 differ for 6 questions (a signal that finds nothing is now left out of the candidates). The held-out results were measured with the earlier code and not re-run.
- The derivation checker looks up evidence with its own search (`evidence_searcher()` in `src/rag/derivation.py`: keyword + symbol + nomic dense, no reranker), the setting its reported accuracy was measured with. The final pipeline's search as evidence gave 4 of 12 false alarms on the development set (against 1 of 12), so it is not used there. See [final_approach.md](final_approach.md), section C3.
- Conversational questions are still the weak spot (77% hit within 1,000 tokens on the held-out set).
- The demo's math rendering has been tested headlessly, not inspected in a browser.
- Symbolic algebra checks for derivation steps, and a completeness-aware metric across chunk boundaries, are open ideas.
