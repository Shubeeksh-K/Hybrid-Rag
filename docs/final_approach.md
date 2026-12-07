# The final approach, step by step

This document explains the system we ended with. Every step has the same four parts: **what it does**, **a small example**, **the alternatives we tried**, and **why this one won**. Where the choice was decided by measurements, a table shows them.

**Contents**

1. [The whole pipeline at a glance](#1-the-whole-pipeline-at-a-glance)
2. [How we measured (read this first)](#2-how-we-measured-read-this-first)
3. [Part A. Preparing the notes (done once)](#part-a-preparing-the-notes-done-once)
   - [A1. Parsing](#a1-parsing-latex-to-blocks) · [A2. Formula normalizer](#a2-formula-normalizer) · [A3. Chunking](#a3-chunking) · [A4. Chunk descriptions](#a4-chunk-descriptions) · [A5. Embeddings](#a5-embeddings-meaning-vectors)
4. [Part B. Answering a question](#part-b-answering-a-question)
   - [B1. Hybrid search](#b1-hybrid-search) · [B2. Reranking](#b2-reranking) · [B3. Choosing what the model reads](#b3-choosing-what-the-model-reads-packing) · [B4. The cited answer](#b4-the-cited-answer) · [B5. Query expansion (rejected)](#b5-query-rewriting-rejected)
5. [Part C. Checking a derivation](#part-c-checking-a-derivation)
6. [Part D. Evaluation](#part-d-evaluation)
7. [Summary of the final choices](#summary-of-the-final-choices)
8. [Limits](#limits-of-this-work)
9. [Running it](#running-it)
10. [Glossary](#glossary)

---

## 1. The whole pipeline at a glance

```
 PREPARE (once)
 ──────────────
 Lecture notes (LaTeX)
      │  A1 parse            sections → text blocks and equation blocks
      │  A2 normalize        each formula → canonical symbol tokens
      │  A3 chunk            256-token overlapping pieces (recursive splitting)  → 1,191 chunks
      │  A4 describe         a local LLM writes a plain-English description for every chunk
      │  A5 embed            every chunk (with its description) → a 1,024-number vector
      ▼
 ANSWER (every question)
 ───────────────────────
 Question ──► B1 hybrid search: keyword + symbol + meaning, scores added  → top 40
          ──► B2 reranker re-orders the 40 (skipped if the question has a formula)
          ──► B3 pick passages until a 1,500-token budget is used
          ──► B4 local LLM answers; every sentence must cite [n]; format check
 
 CHECK A DERIVATION (optional)
 ─────────────────────────────
 Steps ──► for each step: search the notes (B1) → LLM judges "does this step follow?" → stop at the first INVALID
```

Models used: **Qwen3-Embedding-0.6B** (meaning vectors), **bge-reranker-v2-m3** (reranker), **qwen3.5:9b** (descriptions and answers), **gemma4:12b** (derivation checker, and the Ragas judge). All run locally; nothing is sent to an outside service.

One example runs through the whole document: the passage of the notes that defines the **Møller operators** (section 10.1, scattering theory), because it contains an equation that tests every step. Questions we will ask it: *"What operator maps free solutions to scattering solutions?"* (plain) and `\Omega_- = \lim_{t\to+\infty} U(-t)U_0(t)` (formula).

---

## 2. How we measured (read this first)

Almost every choice below was made by a measurement, so the measurement needs to be understood.

**Questions.** A *benchmark* is a list of questions, each with the passages that answer it ("gold blocks"). Gold blocks are paragraphs or equations of the notes themselves, not chunks, so every chunking method is judged against the same truth.

| Set | Size | Used for |
|---|---:|---|
| Original questions | 40 (formal wording, formulas, concepts) | development |
| Student-style questions | 10 | development |
| Extra conversational questions | 30 | development |
| **Held-out questions** | **60** (30 conversational, 30 formal) with reference answers | **scored once, never used to choose anything** |
| Derivations, development | 25 | choosing the checker model |
| **Derivations, held-out** | **24** (12 correct, 12 with one planted error) | **scored once** |

The held-out sets were written and fingerprinted (SHA-1 of the question file) **before** any improvement was tried. "Development" numbers are therefore optimistic (choices were made on them); **held-out numbers are the ones to trust**.

**Metrics** (all 0 to 1, higher is better):

| Metric | Plain meaning |
|---|---|
| Recall@5 | Share of questions where a correct passage is in the top 5 results |
| MRR | Mean reciprocal rank of the first gold hit in the top 10, with misses scored zero |
| **hit@1k** | A correct passage **starts within the first 1,000 tokens** of the retrieved text. Every method gets the same text budget, so a method cannot win just by returning huge chunks |
| **uncut@1k** | The whole correct passage arrives **intact inside one chunk** within 1,000 tokens. This is the only metric that notices a chunker cutting an equation in half |

**Statistics.** With 60 questions, one question is 1.7 percentage points. We report a **95% interval** from a paired bootstrap (resampling questions). If an interval contains 0, the difference could be chance.

**Notes on the method.** Development results are optimistic; results are on one lecture-note source by one author.

---

# Part A. Preparing the notes (done once)

## A1. Parsing: LaTeX to blocks

**What it does.** Reads the single LaTeX source file (about 20,000 lines) and builds a tree: sections contain **text blocks** (one per paragraph) and **equation blocks** (original LaTeX kept exactly). Comments, figures and the bibliography are dropped.

**Example.** From `Final.tex`, lines 6544 to 6551:

```latex
Likewise, for an asymptotically outgoing solution, we have,
%
\[
\boxed{\Omega_- ~ = ~ \lim_{t \to +\infty} U(-t)U_0(t) ~ \mbox{and} ~
|\psi(t')\rangle = \Omega_-|\phi_{out}(t')\rangle ~ \forall ~ t'} \ .
\]
```

becomes two blocks of section `10.1 General scattering framework`:

| Block | Type | Content | Source lines |
|---|---|---|---|
| `10.1:b17` | text | "Likewise, for an asymptotically outgoing solution, we have," | 6544 |
| `10.1:b18` (`10.1:eq5`) | equation | `\boxed{\Omega_- ~ = ~ \lim ...}` | 6546 to 6551 |

Block ids are stable and position-based, which is how the benchmark points at "the right passage" without depending on any chunker.

**Result.** 92 sections (23 + 60 + 9 by level), 1,485 text blocks, **651 equations** (cross-checked against a raw count of math environments in the source: 651 = 651).

**Alternatives.** Splitting the raw text blindly, or converting the paper to plain text, would fuse equations into the prose and lose their boundaries. We did not build those; the later chunking comparison shows what happens when boundaries are ignored.

**Why this one.** Everything downstream needs to know *which paragraph or equation* a piece of text is. A parser that keeps the block structure is the only way to score all chunkers against the same gold passages and to know when an equation has been cut.

## A2. Formula normalizer

**What it does.** The same formula can be typed many ways: `\phi`, `\varphi`, `ϕ`; `\partial_\mu` or `\partial_\nu` (the index name is arbitrary). The normalizer reduces formulas to canonical **symbol tokens** so that equivalent notation matches.

**Example.**

| Input LaTeX | Symbol tokens |
|---|---|
| `\partial_\mu\phi\partial^\mu\phi` | `PARTIAL`, `PARTIAL[mu](PHI)`, `PARTIAL[_](PHI)`, `PHI`, `PARTIAL`, `PARTIAL^[mu](PHI)`, `PARTIAL^[_](PHI)`, `PHI` |
| `\partial_\nu\varphi\partial^\nu\varphi` | the same tokens with `nu` for `mu` (`PARTIAL[_](PHI)` is identical: the index is relabel-invariant) |
| the question `\Box\phi + m^2\phi = 0` | `BOX`, `BOX(PHI)`, `PHI`, `m`, `m^[2]`, `PHI` |

Each token exists at three levels of detail: the bare symbol (`PHI`), the structure without index names (`PARTIAL[_](PHI)`), and the exact indices (`PARTIAL[mu](PHI)`). Up and down indices stay different (`g[mu,nu]` is not `g^[mu,nu]`).

**Alternatives.** Compare formulas as raw text (this is what plain keyword search does) or with an embedding model alone. Raw text treats `\partial_\mu\phi` and `\partial^\mu\varphi` as unrelated strings; embedding models blur symbols. The tokens feed one of the three search signals (B1); the measurement of what they add is in B1.

**Why this one.** It is cheap, deterministic and explainable: the demo can show *which* symbols matched. It is a heuristic reader, not a full TeX parser (limit noted at the end).

## A3. Chunking

**What it does.** Search works on pieces called **chunks**. The final system uses **recursive splitting**: cut the text at the biggest natural break (a blank line, then a line break, then a space), cut any piece still over **256 tokens** at the next smaller break, then glue neighbouring pieces back together up to 256 tokens, repeating the last **32 tokens** at the start of the next chunk. Result: **1,191 chunks**. Each chunk keeps its raw LaTeX, its section heading path, and the ids of the blocks it touches.

**Example.** The same passage (the Møller operator, `10.1:eq5`, 67 tokens) under all five methods we compared:

| Method | What the equation's chunk looks like | Equation intact? |
|---|---|---|
| **Recursive (final)** | `recursive:0441`, 254 tokens: from "...\end{eqnarray*} Likewise, for an asymptotically outgoing solution, we have, `\[ \boxed{\Omega_- = ...} \]`" to the following paragraph | **yes** |
| Fixed windows | `fixed:0389` ends mid-equation: "...`\boxed{\Omega_- ~ = ~ \lim_{t \to +\infty} U(-t)U_0(t) ~ \mbox{and} ~ \|\psi(t')`"; `fixed:0390` begins "`\to +\infty} U(-t)U_0(t)...`" | **cut in two** (and duplicated by the overlap) |
| Section | `section:0036`: the whole section 10.1, **3,968 tokens** | yes, but buried |
| Equation-aware | `equation:0492`, 505 tokens: the equation plus the sentences around it | yes |
| Hierarchical | three chunks hold it: the section (3,968 tok), a derivation (672 tok), an equation piece (505 tok) | yes, but the levels compete in one ranking |

**How the five methods compare.**

Chunk statistics:

| Method | Chunks | Equations cut somewhere |
|---|---:|---:|
| Fixed windows (256 tok, 32 overlap) | 1,064 | **469** of 651 |
| **Recursive (256 tok, 32 overlap)** | **1,191** | 145 |
| Section (one chunk per section) | 91 | 0 |
| Equation-aware (equations atomic, with surrounding sentences) | 1,315 | 0 |
| Hierarchical (section, derivation and piece levels) | 2,073 | 0 |

Retrieval, round one (40 original questions, hybrid search with the original nomic embeddings, all chunkers under identical conditions):

| Chunker | Recall@5 | MRR | hit@1k |
|---|---:|---:|---:|
| Fixed | .875 | .657 | .825 |
| **Recursive** | .850 | .661 | **.875** |
| Section | **.975** | **.827** | **.350** |
| Equation-aware | .825 | .572 | .800 |
| Hierarchical | .725 | .614 | .750 |

Development questions, formal / conversational, hit@1k and uncut@1k (nomic, hybrid):

| Chunker | hit@1k | uncut@1k |
|---|---|---|
| Recursive | .88 / .30 | .78 / .30 |
| Fixed | .82 / .40 | .55 / .17 |
| Equation-aware | .80 / .35 | .78 / .33 |
| Hierarchical | .75 / .35 | .70 / .30 |
| Section | .35 / .28 | .33 / .25 |

Held-out questions (60), with the final stack (Qwen3 + descriptions + reranker) or the original stack:

| Setup | Hit@1k formal | Hit@1k conversational | Uncut@1k | Recall@5 | MRR |
|---|---:|---:|---:|---:|---:|
| **Recursive**, final stack | 100% | 77% | 87% | 90% | 0.80 |
| Equation-aware, final stack | 100% | 70% | 82% | 88% | 0.79 |
| Equation-aware, original stack | 97% | 70% | 82% | 85% | 0.66 |
| Fixed windows, original stack | 90% | 70% | **60%** | 82% | 0.62 |
| Recursive, original stack | 90% | 67% | 78% | 78% | 0.66 |

**Why recursive won.**

- **Section chunks look best on Recall@5 (.975) and are worst in practice (hit@1k .35).** A section is thousands of tokens, so "the answer is in there" is easy, but one chunk fills the whole context budget. Under the same text budget they lose badly. This is why the token-budget metric exists.
- **Fixed windows** cut 469 equations and have the lowest uncut rate (60% held-out; 55% / 17% on development). Their Recall@5 is competitive, which is exactly what the old metric could not see.
- **Equation-aware and hierarchical** are the "structure-aware" ideas we expected to win. They never beat plain recursive splitting, with or without descriptions, on development or held-out data (88% vs 90% Recall@5; 82% vs 87% uncut). They also cost more (1.1x and 1.7x the chunks) and hierarchical mixes three sizes in one ranking. Recursive splitting already keeps 506 of 651 equations whole and equations are rarely the only thing a question needs.
- Recursive splitting is the simplest method that is **never worst** and was best on the budgeted metrics.

---

## A4. Chunk descriptions

**What it does.** For every chunk, a local LLM (qwen3.5:9b) writes a short **plain-English description** and **three questions a student might ask** that the chunk answers. The description is stored with the chunk and **searched** (keywords and meaning vector) but is **never shown** to the user or to the answering model. The point: students rarely type LaTeX or the notes' own wording.

**Example.** `recursive:0213` (section 6, the boundary term in the variation of the action):

> *Chunk text (shortened):* "...The integration is over all of Minkowski space-time which has no boundary and hence the second term should be zero. In practice, such space-times extending to infinite coordinates are handled/defined putting the system in a large box and taking a limit..."
>
> *Description written by the model:* "This text explains how boundary terms vanish in Minkowski space-time by using large boxes or requiring fields to fade away at infinity. It states that demanding a stationary action leads to the Klein-Gordon equation, noting that different Lagrangians can produce identical equations of motion."
> 1. Why do we assume the boundary contribution is zero?
> 2. How does one handle space-times extending to infinite coordinates?
> 3. Can different Lagrangians yield the same equation of motion?

A student asking "why can I throw away the boundary term when I vary the action?" now shares words with something the index contains.

**Measured effect.** Recursive chunks, Qwen3 embeddings:

| Setup | Dev hit@1k formal / conv. | Dev Recall@5 | Held-out hit@1k formal / conv. | Held-out Recall@5 |
|---|---|---:|---|---:|
| Without descriptions | .93 / .38 | .62 | 93% / 67% | 83% |
| **With descriptions** | **.95 / .57** | **.76** | **100% / 77%** | **90%** |

It is the single largest gain for conversational questions (development: .38 to .57 before reranking; the full improved stack reaches .75).

**Alternatives.**

| Alternative | What happened |
|---|---|
| No descriptions (the original system) | The weakness it fixes: hit@1k fell from 88% (formal) to 30% (conversational) |
| Descriptions at **query** time (query expansion, B5) | Tried; rejected, see B5 |
| Descriptions for every chunker | Built only for the two worth keeping (recursive and equation-aware); equation-aware with descriptions still lost to recursive with descriptions |

**Why this one.** It pays its cost once, at preparation time (about an hour for 1,191 chunks on this laptop), adds nothing to the time of a question, and the model only needs to share *vocabulary* with a question, so even slightly wrong descriptions help. Risk: the descriptions can contain errors; they are never shown, only searched.

## A5. Embeddings (meaning vectors)

**What it does.** An **embedding model** turns a text into a list of numbers (here 1,024) so that texts with similar meaning get nearby vectors. Every chunk (heading + description + text) is embedded once and saved. A question is embedded when asked, and each chunk is scored by the **cosine similarity** of the two vectors (a dot product of length-1 vectors). We use **Qwen3-Embedding-0.6B** with **full 1,024-number vectors** and exact comparison against all chunks (the whole index is small, so this takes milliseconds). Questions get an instruction prefix the model was trained for ("Given a question about quantum field theory, retrieve passages from lecture notes that answer it").

**Example.** The question "What operator maps free solutions to scattering solutions?" and the chunk containing the sentence "The Ω± are called the Møller operators. They map free solutions to asymptotic solutions." share few words ("operator" vs "operators", "free", "solutions"). Their vectors are close because the *meaning* matches: in the real run (B1) this chunk scores 0.93 on meaning but only 0.64 on keywords.

**Alternatives and measurements.**

| Embedding model | Dev hit@1k formal / conv. | Dev Recall@5 | Held-out hit@1k formal / conv. | Held-out Recall@5, MRR |
|---|---|---:|---|---|
| nomic-embed-text-v1.5 (original) | .88 / .30 | .57 | 90% / 67% | 78%, .66 |
| mxbai-embed-large-v1 | about the same as nomic on the 40 original questions (hybrid hit@1k .875 vs .875; dense .625 vs .600) | | not run | |
| **Qwen3-Embedding-0.6B (final)** | **.93 / .38** | **.62** | **93% / 67%** | **83%, .64** |

Qwen3 gives a moderate improvement alone. Its bigger value shows up combined with descriptions and the reranker (A4, B2), where it was slightly better than nomic with the same additions (dev: nomic + descriptions .95 / .53, Recall@5 .74; Qwen3 + descriptions .95 / .57, Recall@5 .76).

**The Matryoshka "funnel" (rejected).** Some embedding models can be **shortened**: the first 128 of 768 numbers still carry most of the meaning ("Matryoshka" embeddings). A *funnel* first scores everything with the short vectors, keeps the best 100, and re-scores only those with the full vectors.

| Chunks searched | Full search | Funnel | Speed-up |
|---:|---:|---:|---:|
| 2,000 (about our size) | 0.089 ms | 0.055 ms | 1.6x |
| 100,000 | 5.4 ms | 0.94 ms | 5.8x |
| 1,000,000 | 52 ms | 8.7 ms | 6.0x |

(Synthetic vectors, search time only.) The funnel matched full search in Recall@5 for all five chunkers, so it loses nothing in accuracy, but at our size it saves **0.03 milliseconds** per question. It matters at millions of chunks; we have 1,191. We kept the code in `alternatives/` and removed it from the final system: it adds a second index and a tuning knob for no benefit here.

**Why this one.** Qwen3 is the strongest of the three on our questions, instruction-tuned for question-to-passage search, and runs on the laptop (0.6 billion parameters). Dense search alone is still weak on notation (best dense-only Recall@5 in round one: .73), which is why it is only one of three signals.

---

# Part B. Answering a question

## B1. Hybrid search

**What it does.** Three searches score every chunk, and their scores are added:

| Signal | Matches | Strong at | Weak at |
|---|---|---|---|
| **Keyword (BM25)** | shared words; rare words count more; long chunks get no unfair credit | exact terms ("Klein-Gordon", "Noether") | different wording |
| **Symbol (BM25 over normalizer tokens)** | shared mathematical structure (A2) | formulas | questions without maths (scores are all zero; the signal then abstains) |
| **Dense (meaning)** | similar meaning (A5) | paraphrases, conversational questions | exact notation |

The three scores are on different scales, so each is rescaled to 0 to 1 over the **candidate chunks** (the best 50 of each signal) and the three are added **with equal weight**. A signal that finds nothing (for example, symbols for a question with no formula) is left out.

**Example.** Question: *"What operator maps free solutions to scattering solutions?"* (no formula, so symbol abstains)

Each row shows the rescaled score of each signal (0 to 1) and the sum (a real run; the chunk that holds the answer is marked ★):

| Rank | Chunk (section 10.1) | Dense | Keyword | Symbol | Sum |
|---:|---|---:|---:|---:|---:|
| 1 | `recursive:0447`: "Thus the scattering operator is unitary... *The scattering operator S maps from free solutions to free solutions*" | 1.00 | 1.00 | (none) | 2.00 |
| 2 ★ | `recursive:0441`: "...The Ω± are called the Møller operators. They map free solutions to asymptotic solutions." | 0.93 | 0.64 | (none) | 1.56 |
| 3 | `recursive:0435`: why free evolution cannot approximate every solution | 0.72 | 0.65 | (none) | 1.37 |
| 4 | `recursive:0433` | 0.75 | 0.51 | (none) | 1.27 |
| 5 | `recursive:0432` | 0.64 | 0.58 | (none) | 1.22 |

The top result is a near miss that really is about "free solutions" and "scattering" (it is about the scattering operator S, not the Møller operators). The answer's chunk is second.

Now the **formula** question `\Omega_- = \lim_{t\to+\infty} U(-t)U_0(t)`: all three signals vote, and the symbol signal is what puts the right chunk first:

| Rank | Chunk | Dense | Keyword | Symbol | Sum |
|---:|---|---:|---:|---:|---:|
| 1 ★ | `recursive:0441` (holds the equation) | 0.45 | 0.92 | **1.00** | 2.37 |
| 2 | `recursive:0440` (defines Ω+, the twin equation) | 1.00 | 1.00 | 0.34 | 2.34 |
| 3 | `recursive:0439` | 0.67 | 0.79 | 0.49 | 1.95 |
| 4 | `recursive:0544` (section 11, a limit of U(-t)) | 0.68 | 0.73 | 0.44 | 1.85 |

Meaning alone gave the right chunk only 0.45 (its neighbour that defines Ω+ scored 1.00); the exact notation (symbol 1.00) put it first.

**Measured effect of combining.** Recursive chunks, nomic embeddings, 40 original questions:

| Search | Recall@5 | MRR | hit@1k |
|---|---:|---:|---:|
| Keyword only (BM25) | .775 | .569 | .750 |
| Symbol only | .450 | .396 | .450 |
| Dense only | .575 | .428 | .600 |
| **Hybrid (all three, equal weights)** | **.850** | **.661** | **.875** |
| Reciprocal rank fusion of the three (alternative) | .750 | .503 | .750 |

**What each signal adds** (hit@1k, recursive, ablation by dropping one signal):

| Signals used | hit@1k |
|---|---:|
| Dense + keyword (no symbols) | .725 |
| Keyword + symbol (no dense) | .850 |
| Dense + symbol (no keyword) | .800 |
| **All three** | **.875** |

Across chunkers, on equation questions the hit rate rose from **.53 to .78** when the symbol signal was added; on concept questions it stayed at .69. Every signal earns its place; none is redundant.

**Alternatives.**

| Alternative | What happened |
|---|---|
| **Reciprocal rank fusion** (combine rankings, not scores, with no weights) | Clearly worse (.75 vs .85 Recall@5); throws away how *much* better the top result is |
| **Tuned weights** (e.g. dense weight 2) | Without descriptions, a dense weight of 2 helped conversational questions a little on development data (hit@1k .38 to .47), but that gain disappeared once descriptions were added (.57 equal vs .62, then .75 vs .75 with the reranker). In round one, weights tuned on half the questions did **no better** than equal weights on the other half (hit .89 vs .89; routing math and prose questions to different weights was worse, .84). Equal weights avoid over-fitting |

**Why this one.** The three signals fail in different places, so adding them is robust; equal weights are the simplest rule that was never beaten.

## B2. Reranking

**What it does.** The first search scores the question and each chunk **separately** (fast, coarse). A **reranker** (bge-reranker-v2-m3, a "cross-encoder") reads the question and one chunk **together** and gives a more careful relevance score. It is slower, so it only re-orders the top **40** hybrid results, and its order replaces the hybrid order. **It is skipped when the question contains a formula**: on those, the keyword and symbol signals are more reliable than a general language model.

**Example.** For *"What operator maps free solutions to scattering solutions?"* the hybrid search puts several chunks of section 10.1 close together in its top 40; the reranker reads the question against each and lifts the chunk containing "The Ω± are called the Møller operators. They map free solutions to asymptotic solutions."

(Real run.) For the plain question the reranker kept the Møller chunk second and re-ordered what follows: `recursive:0450` (a summary of the scattering setup) moved from outside the top 5 to third, `recursive:0435` dropped from third to fourth. It did **not** promote the answer to first place here, so the reranker is a ranking aid, not a guarantee. For the formula question the reranker is skipped and the hybrid order stands.

**Measured effect.** Held-out (60 questions), staircase from the original system to the final one:

| Stage added | Hit@1k formal | Hit@1k conv. | Uncut@1k | Recall@5 | MRR |
|---|---:|---:|---:|---:|---:|
| Original (recursive, nomic, hybrid) | 90% | 67% | 78% | 78% | 0.66 |
| + Qwen3 embeddings | 93% | 67% | 80% | 83% | 0.64 |
| + chunk descriptions | 100% | 77% | 85% | 90% | 0.72 |
| **+ reranker (final)** | **100%** | **77%** | **87%** | **90%** | **0.80** |

Final minus original, with 95% intervals (paired bootstrap): Recall@5 **+11.7 points** (+1.7 to +21.7); MRR **+0.137** (+0.035 to +0.237); hit@1k +10.0 (0 to +20); uncut@1k +8.3 (-1.7 to +18.3). The descriptions give most of the gain in hit rate; the reranker gives most of the gain in ranking (MRR .72 to .80). On development questions the same stack lifted conversational hit@1k from 30% to 75% (optimistic: choices were made there).

**Alternatives (all measured on development questions only).**

| Alternative | Result | Decision |
|---|---|---|
| Rerank **every** question, including formulas | formal hit@1k .85, versus .93 when formula questions skip the reranker (Qwen3, no descriptions) | skip for formulas |
| Blend the reranker score with the hybrid score (weight 0.25, 0.5) | hit@1k .97/.75 at 0 and 0.25, .95/.70 at 0.5; no gain | reranker score alone |
| Rerank 20, 40 or 80 candidates | hit@1k .95/.50, .93/.53, .93/.50 (Qwen3, no descriptions): indistinguishable | 40 |
| No reranker | MRR .72 held-out | worse ranking |

**Why this one.** The reranker is the cheapest way to improve the *order* of a short candidate list; it only touches 40 chunks per question.

## B3. Choosing what the model reads (packing)

**What it does.** The answering model has a limited reading window (8,192 tokens in our setup), and more text does not mean a better answer. **Packing** walks down the ranked list and adds chunks until a **token budget of 1,500** is used, in order. A chunk that would push the total past 1.5 times the budget is skipped (so one very long chunk cannot crowd out the others). The packed chunks get numbers [1], [2], ... that the answer will cite.

**Example (real run, the plain question).** The reranked results have 238, 254, 236, 171, 241, 240 and 202 tokens. After the sixth the running total is 1,380, still under 1,500, so the seventh is added (1,582) and packing stops: **seven passages, 1,582 tokens**, numbered [1] to [7]. For the formula question seven passages of 254, 248, 241, 245, 239, 193 and 187 tokens (1,607 total) were used. A section-sized chunk of 3,968 tokens would be skipped once anything is already packed, because the total may not pass 2,250 (1.5 times the budget).

**Why 1,500?** It leaves room for the instructions, the question and a 768-token answer inside the model's 8,192-token window, and gives about six 250-token passages, enough for most questions to find all their evidence in the top few results (hit@1k is already 90 to 100%; hit@2k is higher). The demo has a slider so the budget can be changed.

**Alternatives.** A fixed top-k of chunks (e.g. always 5) ignores chunk size: with the section chunker it would send 15,000 tokens. A budget is the fair, size-independent rule, and it is the same rule the hit@B metric uses.

## B4. The cited answer

**What it does.** qwen3.5:9b gets the numbered passages and one instruction set: use **only** these sources; **every sentence must end with a citation** like [1] or [2][3]; keep LaTeX as written; if the sources do not contain the answer, reply exactly "Not found in the notes."; at most 6 sentences. Temperature 0 (repeatable). Afterwards a **mechanical check** verifies the *format*: every cited number exists, every sentence has a citation, or the answer is the plain refusal.

**Example (real run, the plain question, with the sources of B3).** The model's answer:

> The Moller operators, Ω±, map free solutions to asymptotic (scattering) solutions [2]. Specifically, Ω- maps an outgoing free solution to a full solution, while Ω+ maps an incoming free solution to a full solution [2]. These operators exist provided the system admits scattering states and weak asymptotic completeness holds [3]. The definition of an incoming or outgoing solution relies on the existence of such a mapping where the difference between the full solution and the free solution vanishes as time approaches ±∞ [7].

Check result: **grounded**. Every sentence cites a source that exists ([2], [3], [7]); no sentence is uncited. Source [2] is `recursive:0441`, the Møller chunk, so the first sentence is the right answer with the right citation. The check cannot tell whether [3] and [7] really support their sentences; a reader has to open them (the demo shows each cited passage).

For the formula question the model explains that the equation "defines the Moller operator for an asymptotically outgoing solution [1]" and also passes the check.

**What the check does and does not prove.** It proves the answer is traceable (every sentence points somewhere). It does **not** prove the cited passage *supports* the sentence. We also compared answers with reference answers (B4) and used Ragas to score support from retrieved passages (D).

**Alternatives and measurements.**

| Answering model | Passed citation check (dev subset, 20 questions) | Passed citation check (60 held-out, with the final retrieval) |
|---|---:|---:|
| granite4.2:8b (original) | 9 / 20 | 35 / 60 |
| **qwen3.5:9b (final)** | **14 / 20** | **50 / 60** |
| gpt-oss:20b (low reasoning) | 6 / 20 (fails the format around display equations) | not run |

Held-out, all four combinations of retrieval and model:

| System | Passed check | Refused | Cut off |
|---|---:|---:|---:|
| Original retrieval + granite (the original system) | 26 / 60 | 0 | 0 |
| Improved retrieval + granite | 35 / 60 | 0 | 0 |
| Original retrieval + qwen3.5:9b | 49 / 60 | 1 | 0 |
| **Improved retrieval + qwen3.5:9b (final)** | **50 / 60** | 0 | 0 |

With original retrieval, switching from Granite to Qwen increased citation-check passes from 26 to 49. A human reviewer compared both systems’ answers with the reference answers on 20 held-out questions.

| System | Correct | Partly right | Wrong or no answer |
|---|---:|---:|---:|
| Original system | 12 | 4 | 4 |
| **Improved system** | **17** | 2 | 1 |

The improved system was better on 6 questions and worse on none (exact sign test p = 0.031). Its one clear miss was an honest "not in the notes".

**Why this one.** It followed the citation instructions best, is the best of the models that fit the laptop, and runs with reasoning switched off (reasoning mode was tried and was too slow to finish).

## B5. Query rewriting (rejected)

**What it was.** Ask the LLM to rewrite the question with the technical terms a textbook would use, and search with the original plus the rewrite. The idea: bridge conversational wording and the notes' vocabulary at **question time**.

**Result (development).** Conversational hit@1k .75 to .78 (+3 points), formal .97 to .93 (-4 points); Recall@5 .86 to .85 and MRR .64 to .66 (no change). A gain on one style and a loss on the other, for an extra model call on every question.

**Why rejected.** The descriptions (A4) already bridge the vocabulary gap, once, at preparation time and for free at question time. The rewrite adds latency and noise. It remains as `alternatives/retrieval/expand.py`.

---

# Part C. Checking a derivation

## C1. What it is and why it exists

A student writes a multi-step derivation; the checker finds the **first step that does not follow**. It exists because derivations are where QFT students actually go wrong (a dropped sign, a missing factor of 2, a wrong index), and the notes are exactly the reference needed to catch them. It is also the one place where retrieval is used for *verification* rather than answering. The verdict is a **hint, not a proof**.

## C2. How it works

Step 1 states the premises and is taken as correct. For each later step *n*:

1. **Search** the notes with the title and step *n* (same search as B1; top 8, packed into 700 tokens).
2. Give gemma4:12b the earlier steps, the retrieved passages and the current step. It must redo the algebra and reply in a fixed format: `REASON: ...` and `VERDICT: VALID` or `INVALID`.
3. If INVALID, stop and report that step. A reply that cannot be read is recorded as **unclear** (never silently treated as valid), and citations to passages that were not provided are reported.

**Example (a real run, development example D04: conservation of the energy-momentum tensor).** The steps, with a dropped factor of 2 planted at step 3:

```
1. Premise: (□-m²)φ = 0,  L = -½ ∂^α φ ∂_α φ - ½ m² φ²,  T_μν = ∂_μφ ∂_νφ + η_μν L
2. ∂^μ T_μν = □φ ∂_νφ + ∂_μφ ∂^μ∂_νφ + ∂_ν L
3. ∂_ν L = -∂^α φ ∂_ν∂_α φ - ½ m² φ ∂_ν φ          ← planted error: should be - m² φ ∂_ν φ
4. Adding, ∂^μ T_μν = (□φ - ½ m² φ) ∂_νφ
5. On solutions of the field equation, ∂^μ T_μν = 0
```

gemma4:12b accepted step 2, then stopped at step 3: *"The factor of 1/2 in the second term of the step is incorrect because ∂/∂φ(-½m²φ²) = -m²φ."* It was shown passages from sections 6.2 ("Conserved Poincaré charges for scalar field solutions") and "Symmetries of the Action and Noether's theorem". It named the planted step exactly.

It does not always work. On D02 (Klein-Gordon from the action, with a sign error planted at step 3: integrating by parts gives `+□φ δφ`, not `-□φ δφ`) the same checker accepted every step, including the wrong one. It was one of the **3 planted errors it missed** on the development set (it caught 10 of 13; see the table). This is why the verdict is a hint, not a proof.

## C3. Measurements

The figures below use the original evaluator, which credited a correct derivation when no invalid step was flagged, even if a step was unclear. The current evaluator counts those cases as inconclusive. Those runs also predate the direct product-rule sign check for the supported free scalar variation. The original results have yet to be rescored.

| Set | Checker | Retrieved evidence | Right verdict | Errors caught | Right step found | False alarms on correct derivations |
|---|---|---|---:|---:|---:|---:|
| Dev (25) | gemma4:e4b (the earlier choice) | yes | 18 / 25 | 13 / 13 | 12 / 13 | 7 / 12 |
| Dev (25) | **gemma4:12b (chosen)** | yes | 21 / 25 | 10 / 13 | 10 / 13 | **1 / 12** |
| Dev (25) | gpt-oss:20b, low reasoning | yes | 21 / 25 | 11 / 13 | 10 / 13 | 2 / 12 |
| Held-out (24) | gemma4:e4b | yes | 17 / 24 | 11 / 12 | 8 / 12 | 6 / 12 |
| Held-out (24) | **gemma4:12b** | yes | **22 / 24** | 11 / 12 | 10 / 12 | **1 / 12** |
| Held-out (24) | gemma4:12b | no | 19 / 24 | 10 / 12 | 8 / 12 | 3 / 12 |

"Always say wrong" would get about half of the verdicts right; the false-alarm column is what the smaller model failed on. The larger model chosen on development data repeated its result on the 24 unseen derivations: 22 right, one false alarm in 12 correct derivations, versus 6 for the earlier model. **Retrieved evidence helps** (22 against 19 right verdicts). gpt-oss:20b matched on development but was slower; qwen3.5:9b in reasoning mode never finished on this laptop.

**Alternatives.** No evidence (above); a different model (above); granite4.2:8b (round one: 10 of 12 false alarms). Always-verify with a symbolic algebra program was left for future work.

**Evidence search.** The checker looks up its evidence with its own search (keyword + symbol + nomic dense, no reranker, `evidence_searcher()`), not with the final pipeline. This is the setting the 22 of 24 held-out figure was measured with. We also tried the final pipeline's search as evidence on the 25 development derivations: 20 of 25 right verdicts, 12 of 13 errors caught, but **4 of 12 false alarms**, against 1 of 12 with the nomic search (`results_derivation_gemma4-12b_finalretrieval_dev.json`). A re-run of the nomic setting after the clean-up gave 20 of 25 right verdicts, 9 of 13 caught, 9 of 13 at the right step and 1 of 12 false alarms (`results_derivation_gemma4-12b_nomicevidence_dev.json`); the small difference from the original 21 of 25 is run-to-run variation of the model on 25 examples. Since false alarms are what we are trying to avoid, the checker keeps the nomic search.

---

# Part D. Evaluation

## D1. Retrieval and answer metrics

See section 2 for the retrieval metrics and the held-out discipline. The answer-side measurements are the citation check, the human-reviewed comparison against reference answers (B4), and Ragas below.

## D2. Ragas

**What it is.** Ragas is an open library of **LLM-judged** metrics for RAG systems. Instead of hand-labelled gold passages, a judge model reads the question, the retrieved passages, the answer and a reference answer and scores things like "is each claim of the answer supported by the passages?". We run it with a **local judge (gemma4:12b)**, a different model family from the answering model; nothing leaves the laptop and Ragas telemetry is off.

**Why it is a complement, not the main metric.** It is expensive (10 to 30 judge calls per answer and metric, about 80 seconds per answer for four metrics here), and a small judge is lenient. The retrieval metrics above are cheaper and more exact; Ragas adds judgments of the *answer*, which the retrieval metrics cannot give.

**Ten metrics, 30 held-out questions per system** (every second question), original system versus the final one:

| Metric | Original | Final | Difference (95% interval) |
|---|---:|---:|---|
| **Retrieval side** (judge the passages) | | | |
| Context recall (is the reference answer's content in the passages?) | 0.85 | 0.90 | +0.05 (-0.07 to +0.17) |
| Context precision (useful passages ranked above useless ones) | 0.66 | 0.78 | **+0.12 (+0.04 to +0.21)** |
| Context relevance (are the passages relevant to the question?) | 0.93 | 1.00 | **+0.07 (+0.01 to +0.15)** |
| Context entity recall (are the reference's named entities present?) | 0.15 | 0.11 | -0.04 (-0.15 to +0.05) |
| **Answer side** (judge the answer) | | | |
| Faithfulness (is each claim supported by the passages?) | 0.74 | 0.94 | **+0.19 (+0.11 to +0.28)** |
| Answer relevancy (does it address the question?) | 0.78 | 0.76 | -0.02 (-0.08 to +0.06) |
| Answer correctness (agreement with the reference) | 0.43 | 0.46 | +0.03 (-0.04 to +0.11) |
| Factual correctness (claim-level agreement with the reference) | 0.30 | 0.38 | +0.08 (-0.01 to +0.17) |
| Answer accuracy (judge's rating against the reference) | 0.72 | 0.77 | +0.05 (-0.03 to +0.15) |
| Response groundedness (is the answer grounded in the passages?) | 0.99 | 1.00 | +0.01 (0.00 to +0.03) |

**Reading it.** Three differences are clear: **faithfulness** (+0.19: the answers stick to their sources), **context precision** and **context relevance** (better retrieval puts useful passages first). The rest are within noise at 30 questions. Two metrics cannot discriminate: response groundedness and context relevance sit at or near 1.0 for both systems (ceiling), and context entity recall is uninformative because our reference answers are plain sentences with few named entities. Context utilization and noise sensitivity were not run (they overlap with context precision and cost more).

In the 16-answer check, mean faithfulness fell from 0.91 with the original passages to 0.00 with passages from other questions. The judge scored answers labeled supported at 0.96 and those labeled unsupported at 0.87 (AUC 0.68). At the 0.5 threshold, it agreed with 8 of 16 labels.

---

# Summary of the final choices

| Step | Final choice | Main alternative(s) tried | Deciding evidence |
|---|---|---|---|
| Parsing | block tree, equations kept verbatim | none built | 651 equations cross-checked |
| Chunking | recursive, 256 tokens, 32 overlap | fixed, section, equation-aware, hierarchical | hit@1k, uncut@1k; structure-aware never won |
| Descriptions | LLM-written, searched not shown | none; query rewriting | conversational hit@1k +19 pts (dev), +10 (held-out) |
| Embedding | Qwen3-Embedding-0.6B, full vectors | nomic, mxbai, Matryoshka funnel | accuracy; funnel saves 0.03 ms at our size |
| Search signals | keyword + symbol + dense, equal weights | single signals, rank fusion, tuned weights | Recall@5 .85 vs ≤ .78; equal weights never beaten |
| Reranker | bge-reranker-v2-m3 on top 40, not for formulas | no reranker, all questions, blended, other pool sizes | MRR .72 to .80; formula questions worse if reranked |
| Packing | 1,500-token budget | fixed top-k | leaves room for instructions and answer |
| Answering | qwen3.5:9b, cited, format-checked | granite4.2:8b, gpt-oss:20b | citation check 50 vs 35 of 60; human-reviewed labels 17 vs 12 correct of 20 |
| Derivation checker | gemma4:12b with retrieved evidence | gemma4:e4b, granite, gpt-oss, no evidence | false alarms 1 vs 6 of 12; verdicts 22 vs 17 of 24 |
| Evaluation | held-out sets + paired intervals + Ragas | | |

**Headline held-out results.** Recall@5 78% to 90%; MRR 0.66 to 0.80; hit within 1,000 tokens (conversational) 67% to 77%; citation check 26 to 50 of 60; Ragas faithfulness 0.74 to 0.94; derivation verdicts 17 to 22 of 24.

---

# Limits of this work

- **Scale and scope.** The held-out sets hold 60 questions and 24 derivations from one source document, so one question moves a result by 1.7 points and some intervals include zero.
- **Completeness.** The hit measures check that a gold passage starts in the retrieved text, not that all of it arrived; the uncut measure checks completeness, but only within one chunk.
- **Conversational questions** remain the hardest case (77% hit within 1,000 tokens on the held-out set).
- **Citation check and Ragas.** The citation check measures format. Ragas gave high faithfulness scores to some unsupported answers, and the 20-question reference comparison provides a human-reviewed check.

---

# Running it

**macOS compatibility:** GPU acceleration with PyTorch 2.15 requires **macOS 15 (Sequoia) or newer**. The embedding models and reranker select Apple's MPS backend automatically. On macOS 14, PyTorch 2.15.0 may still report MPS as available but abort with `MPSNDArray ... arrayViewWithShape:strides: unrecognized selector` ([upstream issue](https://github.com/pytorch/pytorch/issues/204594)). Upgrade macOS for PyTorch 2.15 GPU use, or pin `torch==2.14.1` with `uv add 'torch==2.14.1'` if remaining on macOS 14. This compatibility requirement is separate from the memory precautions below.

```bash
uv sync
uv run python scripts/fetch_data.py                  # download the notes
uv run python -m src.parser.parser --report          # A1
uv run python -m src.parser.normalizer               # A2
uv run python -m src.chunking.run                    # A3
ollama pull qwen3.5:9b && ollama pull gemma4:12b
uv run python -m src.retrieval.enrich                # A4 (about 1 hour)
uv run python -m src.retrieval.build                 # A5 (a few minutes)
uv run streamlit run app/streamlit_app.py            # B and C in the demo
```

Memory on a 24 GB laptop: the embedding model, the reranker and a 9 to 12 billion parameter language model together are too much for long batch jobs. For evaluation runs: search first (`rag_run --retrieve-only`, saved passages), then run each language model alone. Long jobs also need the machine kept awake (`caffeinate`) and should be started so that closing the editor does not stop them.

To reproduce every comparison in this document, see [`alternatives/README.md`](../alternatives/README.md) and [`alternatives/results.md`](../alternatives/results.md).

# Glossary

| Term | Meaning |
|---|---|
| Block | one paragraph of text or one display equation of the notes |
| Chunk | a piece of the notes that search returns (here about 256 tokens) |
| Token | a word piece; the unit models read (about ¾ of a word; LaTeX uses many) |
| Embedding | a list of numbers representing a text's meaning; similar meaning gives nearby vectors |
| Cosine similarity | how closely two vectors point the same way (1 = identical direction) |
| BM25 | a classic keyword score that favours rare shared words |
| Hybrid search | adding the scores of several searches |
| Reranker (cross-encoder) | a model that reads a question and a passage together to score relevance |
| Gold block | a block that a person marked as containing the answer |
| Held-out | questions kept aside and used once, to report final results |
| Paired bootstrap | resampling questions to see how uncertain a difference is |
| Faithfulness | (Ragas) share of an answer's claims that are supported by the retrieved passages |
| Matryoshka embedding | an embedding whose first N numbers are themselves a usable shorter embedding |
