# QFT-RAG: Searching and Answering Questions over Theoretical-Physics Notes

CS410 final report. Team: Shubeeksh K (coordinator), Helen Vedder, Sanjay Malisetty, Shreya Khare.

This report presents the problem, the ideas we use, the system we built and what we measured. A step-by-step walk through the system with worked examples is in [final_approach.md](final_approach.md); for the code, see [implementation.md](implementation.md).

---

## 1. Summary

**The problem.** A student studying quantum field theory (QFT) wants to ask a question in their own words and get an answer taken from the lecture notes, with the passage cited. Ordinary search does this badly on physics notes, because the notes are mostly mathematics.

**What we built.** A system that (1) cuts the notes into pieces, (2) finds the pieces most relevant to a question by combining three kinds of search, (3) has a local language model write an answer in which every sentence cites a piece, and (4) separately checks a student's derivation step by step.

**What we found.**
- Combining word search, formula search and meaning search beat each of them alone.
- A short plain-English description added to every piece, a better embedding model and a reranker together raised the share of questions with a correct passage in the top five from 78% to 90% on 60 questions the team had set aside beforehand.
- Cutting the notes along their structure (equations kept whole, sections, nested levels) never beat plain overlapping pieces.
- Answers from a newer model followed the citation rules far more often (26 to 50 of 60), and an automatic judge rated them as more faithful to their sources (0.74 to 0.94).
- On the original derivation run, the larger model flagged an error in 1 of 12 correct derivations and located 10 of 12 planted errors.

---

## 2. Background

### 2.1 What retrieval-augmented generation is

A language model answers from what it learned in training, and it can invent details. **Retrieval-augmented generation (RAG)** reduces this: first *search* a collection of documents for the passages relevant to the question, then give those passages to the model and ask it to answer from them. The answer can then cite its sources, and a reader can check them.

A RAG system has two parts, and each can fail:

| Part | Job | Typical failure |
|---|---|---|
| **Retrieval** | find the right passages | the right passage is not among those found |
| **Generation** | write an answer from them | the answer says something the passages do not say |

This project is mostly about the first part, because the second cannot be good if the first fails.

### 2.2 Why physics notes are hard

Three ordinary RAG techniques each break on QFT notes:

- **Cutting into pieces.** Search works on pieces ("chunks") of a document. Cutting every N words splits long equations in half; half an equation answers nothing.
- **Keyword search** matches words. It treats `\partial_\mu \phi` and `\partial^\mu \varphi` as unrelated, though a physicist sees them as the same kind of expression.
- **Meaning search** (embeddings, below) turns a text into numbers so that similar meanings land close together. Models trained on ordinary text blur different symbols into one another.

Students also ask in their own words ("what operator takes free solutions to scattering solutions?") while the notes say "the Møller operators". Search has to bridge that gap.

### 2.3 Terms used in this report

| Term | Meaning |
|---|---|
| **Chunk** | one piece of the notes that search treats as a unit (here at most 256 tokens) |
| **Token** | the unit a language model counts; a word is about 1.3 tokens, a formula many more |
| **BM25** | the standard keyword scoring method: shared rare words count more |
| **Embedding** | a list of numbers representing a text's meaning; closeness of two lists = closeness of meaning |
| **Hybrid search** | adding the scores of several kinds of search |
| **Reranker** | a model that reads the question and a passage *together* and scores how well the passage answers it; slower but more accurate than embeddings |
| **Gold passage** | the part of the notes that truly answers a question (known because each question is built from it) |
| **Held-out set** | questions kept aside, never used to tune the system, and used for final evaluation |

A longer glossary is at the end of [final_approach.md](final_approach.md).

---

## 3. The notes, the questions and how we measured

### 3.1 The notes

The text is G. Date, *Lectures on Introduction to Quantum Field Theory* (arXiv:2207.02243), one LaTeX file of about 20,000 lines. Our parser reads it into 92 sections holding 1,485 text blocks and 651 equation blocks, with the original LaTeX preserved. Figures, comments and the bibliography are dropped. The notes are downloaded by a script and are not part of the repository.

### 3.2 The questions

A *benchmark* is a list of questions, each with its gold passage. Gold passages are blocks of the notes (a paragraph or an equation), not chunks, so every way of cutting the notes is judged against the same truth.

| Set | Size | Role |
|---|---:|---|
| Original questions | 40 | formal wording, formulas and concepts; used for development |
| Student-style questions | 10 | development |
| Extra conversational questions | 30 | development |
| **Held-out questions** | **60** (30 conversational, 30 formal), with reference answers | **used for final evaluation** |
| Derivations, development | 25 | choosing the derivation checker |
| **Derivations, held-out** | **24** (12 correct, 12 with one planted error) | **used for final evaluation** |

The held-out sets were written and fingerprinted before any improvement was tried, and every design choice was made on development data only. Numbers on development data are optimistic because we tuned on them; **held-out numbers are the ones to trust**.

### 3.3 The measures

| Measure | Plain meaning |
|---|---|
| **Recall@5** | share of questions where a gold passage is among the top 5 results |
| **MRR** | mean reciprocal rank of the first gold hit in the top 10, with misses scored zero |
| **Hit within 1,000 tokens** | a gold passage *starts* within the first 1,000 tokens of the retrieved text. Every method gets the same budget, so a method cannot win just by returning big chunks |
| **Uncut within 1,000 tokens** | the *whole* gold passage arrives intact inside one chunk within 1,000 tokens. This is the only measure that notices an equation being cut |

With 60 questions, one question is 1.7 percentage points, so we report a 95% interval from a paired bootstrap (resampling the questions). If an interval includes 0, the difference could be chance.

---

## 4. The system

```
 PREPARE (once)
   notes (LaTeX) -> parse -> normalise formulas -> cut into chunks
                  -> LLM writes a description of each chunk -> embed every chunk

 ANSWER (each question)
   question -> hybrid search (keyword + formula + meaning) -> rerank the best 40
            -> pick passages with a 1,500-token target -> local LLM writes a cited answer
            -> check that every sentence cites a real source

 CHECK A DERIVATION (optional)
   steps -> for each step: search the notes, ask a model "does this follow?"
         -> stop at the first step judged invalid
```

All models run on the local machine; nothing is sent to an outside service. For each step below, the choice was made by a measurement (section 5), except where noted.

### 4.1 Parsing and the formula normaliser

The parser keeps the notes' structure: section, then text blocks and equation blocks, each with a stable id (such as `10.1:b18`). The normaliser rewrites every formula into canonical tokens at three levels of detail: the bare symbols, the structure without index names, and the exact indices. A formula such as `\Omega_- = \lim_{t\to+\infty} U(-t)U_0(t)` thus becomes a set of tokens that another formula can share even if written differently. It is a heuristic reader of LaTeX, not a full TeX parser.

### 4.2 Chunking

Final choice: **recursive splitting**. Cut at blank lines first, then line breaks, then spaces, so no piece exceeds 256 tokens, and let neighbours overlap by 32 tokens. This gives 1,191 chunks, of which 145 cut an equation.

We compared four other chunkers (section 5.1). None beat this simple one, which is why it is final.

### 4.3 Chunk descriptions

A local model (qwen3.5:9b) writes, for every chunk, one or two plain-English sentences saying what it is about, plus three questions a student might ask that the chunk answers. The description is searched together with the chunk but is never shown to the user or to the answering model. It bridges the gap between a student's wording and the notes' wording.

### 4.4 Three searches, added together

| Signal | Matches | Strong at | Weak at |
|---|---|---|---|
| **Keyword** (BM25) | shared words | exact terms ("Klein-Gordon") | different wording |
| **Formula** (BM25 over normaliser tokens) | shared mathematical structure | formulas | questions without maths (then it stays silent) |
| **Meaning** (Qwen3-Embedding-0.6B, 1,024 numbers per text) | similar meaning | paraphrases | exact notation |

Each signal keeps its best 50 chunks, is rescaled to 0 to 1, and the three are added with equal weight. A signal that finds nothing is left out.

**Example.** The question *"What operator maps free solutions to scattering solutions?"* has no formula, so keyword and meaning search work; the right chunk (the one defining the Møller operators) comes second, behind a chunk about a related operator. For the formula `\Omega_- = \lim_{t\to+\infty} U(-t)U_0(t)`, meaning search scores the right chunk only 0.45 (its neighbour scores 1.00), but the formula signal scores it 1.00 and puts it first. Full tables are in [final_approach.md](final_approach.md), section B1.

### 4.5 Reranking

A reranker (bge-reranker-v2-m3) re-scores the best 40 results by reading each with the question and puts them in its own order. It is skipped for questions that contain a formula, where it ranked worse than the hybrid search.

### 4.6 Choosing what the model reads, and answering

Batch answering considers the top 12 results and the demo considers the top 10. Both aim for 1,500 source tokens by default and can go over that target to include a whole chunk. A local model (qwen3.5:9b, temperature 0) writes an answer in which every sentence must cite a passage as `[n]`. A mechanical check then verifies that every sentence has a citation and that each cited number exists. This checks the *format*, not whether the answer is true.

### 4.7 Derivation checker

Given a derivation as a list of steps, a model (gemma4:12b) judges steps 2 to n in order: given the earlier steps and passages retrieved for this step, does it follow? It stops at the first step it judges invalid. A reply that cannot be read is recorded as *unclear* and never as *valid*. Evidence is found by keyword, formula and meaning search with the original nomic embedding model and no reranker, the setting its accuracy was measured with (section 6.4).

### 4.8 The demo

`app/streamlit_app.py` shows ranked passages with their signal scores and rendered formulas, a cited answer with its citation check, and the experimental derivation checker.

---

## 5. How each choice was made

### 5.1 Chunking

Hybrid search with the original embedding model, 40 questions:

| Chunker | How it cuts | Chunks | Equations cut | Recall@5 | MRR | Hit @1,000 tokens |
|---|---|---:|---:|---:|---:|---:|
| Fixed | 256-token windows | 1,064 | 469 | .875 | .657 | .825 |
| **Recursive** | paragraph, line, word, up to 256 tokens | 1,191 | 145 | .850 | .661 | **.875** |
| Section | one chunk per section | 91 | 0 | **.975** | **.827** | .350 |
| Equation-aware | equations kept whole, grouped with nearby sentences | 1,315 | 0 | .825 | .572 | .800 |
| Hierarchical | section, derivation and small pieces together | 2,073 | 0 | .725 | .614 | .750 |

Section chunks lead on Recall@5 only because they are huge: with the same text budget they drop to 35%. Recursive chunks lead under the budget. Equation-aware chunks never cut an equation yet did not win, with or without descriptions, on development or held-out data. The one effect the "uncut" measure shows is against fixed windows: on formal development questions they deliver the whole gold passage 65% of the time, against 88% for recursive chunks.

### 5.2 Search signals

| Search (recursive chunks, 40 questions) | Recall@5 | MRR | Hit @1k |
|---|---:|---:|---:|
| Keyword only | .775 | .569 | .750 |
| Formula only | .450 | .396 | .450 |
| Meaning only | .575 | .428 | .600 |
| **All three, equal weights** | **.850** | **.661** | **.875** |
| Rank fusion of the three (alternative) | .750 | .503 | .750 |

Dropping any one signal lowers the hit rate (to .725, .850 or .800), so each earns its place. Adding the formula signal raised the hit rate on equation questions from .53 to .78. Weights tuned on half the questions did no better than equal weights on the other half.

### 5.3 The improvements, on held-out questions

Each row adds one change to the row above. These runs used 60 held-out questions and predate the retrieval refactor shipped in the demo.

| Configuration | Hit @1k formal | Hit @1k conversational | Uncut @1k | Recall@5 | MRR |
|---|---:|---:|---:|---:|---:|
| Original (recursive chunks, nomic embeddings) | 90% | 67% | 78% | 78% | 0.66 |
| + Qwen3 embeddings | 93% | 67% | 80% | 83% | 0.64 |
| + chunk descriptions | 100% | 77% | 85% | 90% | 0.72 |
| + reranker (**final**) | 100% | 77% | 87% | 90% | 0.80 |

Final minus original (paired bootstrap, 95% interval): Recall@5 +11.7 points (+1.7 to +21.7), MRR +0.137 (+0.035 to +0.237), hit within 1,000 tokens +10.0 points (0 to +20), uncut within 1,000 tokens +8.3 points (-1.7 to +18.3). The descriptions give most of the gain in hit rate; the reranker gives most of the gain in ranking. On the development questions the gain on conversational questions was larger (30% to 75%), partly because those questions were harder and partly because choices were tuned there.

### 5.4 Things we tried and dropped

- **Rewriting the question with an LLM** before searching: conversational +2.5 points, formal -5.
- **Re-weighting the three signals**, a larger candidate pool, or blending old and new scores: no gain.
- **Smaller embedding vectors** (a "Matryoshka" two-stage search: shortlist with 128 numbers, rescore with 768). It matched full-size search and was 1.6x faster at our 2,000 vectors, but at that size speed does not matter, so the final system uses full vectors. The code is kept in `alternatives/`.

---

## 6. Results on the held-out sets

### 6.1 Cited answers

These counts use the citation checker from the original run. The current checker also accepts grouped markers such as `[1, 2]` and checks sentences that start with lowercase letters.

| System (60 held-out questions) | Passed citation check |
|---|---:|
| Original retrieval, granite4.2:8b (the original system) | 26 |
| Improved retrieval, granite4.2:8b | 35 |
| Original retrieval, qwen3.5:9b | 49 |
| Improved retrieval, qwen3.5:9b (**final**) | 50 |

The check counts valid citation markers or the prescribed refusal. With original retrieval, switching from Granite to Qwen raised the pass count from 26 to 49. With Qwen fixed, improved retrieval raised it from 49 to 50.

A human reviewer compared both systems’ answers with the reference answers on 20 held-out questions. The comparison found 17 final-system answers correct, 2 partial and 1 wrong or unanswered, compared with 12 correct, 4 partial and 4 wrong or unanswered for the original system. Six pairs favored the final system and none favored the original (two-sided exact sign test, p = 0.03125).

### 6.2 Ragas, an automatic judge

Ragas is a toolkit that scores RAG output with a language model as judge. We ran ten of its metrics with a local judge (gemma4:12b; no outside service, telemetry off) on every second held-out question, 30 per system.

| Metric | Original | Final | Difference (95% interval) |
|---|---:|---:|---|
| *Retrieval side* | | | |
| Context recall | 0.85 | 0.90 | +0.05 (-0.07 to +0.17) |
| Context precision | 0.66 | 0.78 | +0.12 (+0.04 to +0.21) |
| Context relevance | 0.93 | 1.00 | +0.07 (+0.01 to +0.15) |
| Context entity recall | 0.15 | 0.11 | -0.04 (-0.15 to +0.05) |
| *Answer side* | | | |
| Faithfulness | 0.74 | 0.94 | +0.19 (+0.11 to +0.28) |
| Answer relevancy | 0.78 | 0.76 | -0.02 (-0.08 to +0.06) |
| Answer correctness | 0.43 | 0.46 | +0.03 (-0.04 to +0.11) |
| Factual correctness | 0.30 | 0.38 | +0.08 (-0.01 to +0.17) |
| Answer accuracy | 0.72 | 0.77 | +0.05 (-0.03 to +0.15) |
| Response groundedness | 0.99 | 1.00 | +0.01 (0.00 to +0.03) |

Faithfulness, context precision, and context relevance had paired intervals above zero at the reported precision. Both retrieval and the answering model changed in this comparison. In a 16-answer check, mean faithfulness fell from 0.91 with the original passages to 0.00 with passages from other questions. With the original passages, the judge averaged 0.96 on answers labeled supported and 0.87 on answers labeled unsupported. At a 0.5 threshold it agreed with 8 of the 16 labels.

### 6.3 Derivation checking

The figures below use the original evaluator, which credited a correct derivation when no invalid step was flagged, even if a step was unclear. The current evaluator counts those cases as inconclusive. The original results have yet to be rescored.

The derivation set has 25 development and 24 held-out examples, each either correct or with one planted error.

| Checker (held-out, with evidence) | Right verdict | Errors caught | Right step | False alarms on correct ones |
|---|---:|---:|---:|---:|
| gemma4:e4b (first model) | 17 / 24 | 11 / 12 | 8 / 12 | 6 / 12 |
| **gemma4:12b (final)** | **22 / 24** | 11 / 12 | 10 / 12 | **1 / 12** |

The original evaluator reported 22 of 24 with retrieved evidence and 19 of 24 without it. Reasoning models were tried on development data: gpt-oss:20b matched gemma4:12b but was slower, and qwen3.5:9b with reasoning was too slow to finish. A verdict is a hint, not a proof.

### 6.4 Evidence search for the derivation checker

We also tried the final pipeline's search (Qwen3 embeddings, descriptions, reranker) as the checker's evidence. On the 25 development derivations that caught more planted errors (12 of 13 against 9 to 10) but raised more false alarms (4 of 12 against 1 of 12), so the checker keeps the original nomic search, the setting the held-out figures were measured with.

---

## 7. Why the final system looks like this

| Choice | Reason |
|---|---|
| Plain recursive chunks | matched or beat every structure-aware chunker; far fewer cut equations than fixed windows |
| Descriptions written by an LLM | largest gain in hit rate, especially for conversational questions |
| Three signals, equal weights | each signal fails somewhere the others do not; nothing tuned beat equal weights |
| Reranker, except for formula questions | largest gain in ranking; worse than hybrid search on formula questions |
| 1,500-token context | default target for source text, selected without a budget sweep |
| qwen3.5:9b for answers | follows the citation format far better than the first model |
| gemma4:12b for derivations | false alarms fell from 6 of 12 to 1 of 12 |

---

## 8. Running it

```bash
uv sync
uv run python scripts/fetch_data.py                     # download the notes
uv run python -m src.parser.parser --report && uv run python -m src.parser.normalizer
uv run python -m src.chunking.run
ollama pull qwen3.5:9b && ollama pull gemma4:12b
uv run python -m src.retrieval.enrich                   # about 1 hour
uv run python -m src.retrieval.build                    # embed and cache the vectors
uv run streamlit run app/streamlit_app.py
uv run pytest                                           # 74 tests
```

The [implementation guide](implementation.md) lists the evaluation commands. To rebuild the held-out tables, run `uv run python -m src.evaluation.report_tables` with the original result JSONs under `data/processed/`. Those files are absent from a fresh checkout.

**Where things are.** `src/` and `app/` hold the final system only. `alternatives/` holds everything we compared and did not choose (the other chunkers, the two-stage embedding search, the experiment scripts and their full results log, `alternatives/results.md`). `docs/` holds this report, the step-by-step explanation and the implementation notes.

---

## 9. Limitations

- **Scale and scope.** The held-out sets hold 60 questions and 24 derivations from one source document, so one example changes an aggregate rate by about 1.7 percentage points for retrieval or 4.2 points for derivation verdicts.
- **Completeness.** The hit measures check that a gold passage starts in the retrieved text, not that all of it arrived; the uncut measure checks completeness, but only within one chunk.
- **Conversational questions** remain the hardest case (77% hit within 1,000 tokens on the held-out set).
- **Automatic judging.** The local judge gave high faithfulness scores to some answers labeled unsupported. The human-reviewed reference comparison covers 20 held-out questions.

## 10. Future work

A larger conversational benchmark; descriptions for the other chunkers; a hand-rated answer-quality study; symbolic checks for algebraic derivation steps; a completeness-aware measure across chunk boundaries.

## 11. Team contributions

All four members contributed equally, each leading one part of the system and reviewing the others.

| Member | Led | Work |
|---|---|---|
| Shubeeksh K (coordinator) | Pipeline architecture, corpus processing and integration | Designed the end-to-end pipeline architecture; developed the LaTeX parser and formula normaliser; implemented the five chunking strategies and their comparison; integrated the final pipeline; benchmarked and compared the RAG methods; compiled this report |
| Helen Vedder | Retrieval | Developed keyword, formula and dense meaning search with equal-weight hybrid scoring. Compared embedding models, added searchable chunk descriptions to improve student-style queries, and integrated the BGE reranker with a bypass for formula questions. Contributed the retrieval experiments that informed the final configuration. |
| Sanjay Malisetty | RAG evaluation and cited answering | Added 10 student-style questions and contributed to the held-out evaluation. Used Recall@5, MRR, and token-budget metrics to measure whether retrieval found a relevant passage and how much of it fit in the context window. Built the Phase B answer evaluation, reviewed a 16-answer sample against its cited passages, and contributed to the Ragas evaluation. During final demo testing, improved the citation check and clarified how the report counts inconclusive derivation results. |
| Shreya Khare | Derivation checker and demo | Developed labelled derivation examples and the evidence-based step checker, including retrieval-versus-no-retrieval evaluation and failure analysis. Built the Streamlit demo for passage search, cited answers and derivation checking, with rendered mathematics and source details. Added checker tests, documentation and guidance for running the application locally. |
