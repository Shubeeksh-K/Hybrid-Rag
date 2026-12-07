# Results

Two rounds. **Round 2** (below) tries to fix the weaknesses round 1 found, and is measured on questions that were frozen before any experiment ran. **Round 1** (further down, "Phase B") is the earlier work, kept as it was.

## Round 2: improving the pipeline, measured on held-out questions

### What was tried and why

Round 1 left two problems: conversational questions retrieved badly (hit within 1,000 tokens fell from 88% to 30%), and the derivation checker raised false alarms on 7 of 12 correct derivations. Round 2 tried, one stage at a time, a better embedding model, LLM-written chunk descriptions, a cross-encoder reranker, query expansion, new score weights, different chunkers, better answering models and better checking models.

### Honest method

- **Frozen test set.** 60 new questions (30 conversational, 30 formal or equation) with reference answers, and 24 new derivations (12 correct, 12 with one planted error), were written and hashed **before** any new experiment. File hash of the question set: `293621c8…`. They share no gold passage with the development questions or with each other.
- **Choices on development questions only.** Everything was chosen on 80 development questions (the 40 original, 10 student-style and 30 new conversational) and on the 25 earlier derivations. Development numbers below are therefore optimistic; the held-out numbers are the ones to trust.
- **Metrics.** *Hit within 1,000 tokens* (a gold passage starts inside the first 1,000 tokens of retrieved context), *uncut within 1,000 tokens* (the whole gold passage arrives inside one chunk; new this round, and the first metric that can see a chunker cutting an equation), Recall@5 and MRR.

### What changed in the pipeline

| Stage | Before | After |
|---|---|---|
| Embedding model | nomic-embed-text-v1.5 | Qwen3-Embedding-0.6B |
| Chunk text indexed | the chunk | the chunk plus an LLM-written plain-English description and three student-style questions (not shown to users) |
| Re-ranking | none | `bge-reranker-v2-m3` over the top 40, skipped for queries that contain a formula |
| Answering model | granite4.2:8b | qwen3.5:9b |
| Derivation checker | gemma4:e4b | gemma4:12b |
| Rejected on development questions | | query expansion, new score weights, a bigger candidate pool, blending old and new scores |

### Development results (80 questions; choices were made here)

Hit within 1,000 tokens, recursive chunks:

| Setup | Formal (40) | Conversational (40) | Average |
|---|---:|---:|---:|
| Original (nomic, hybrid) | 88% | 30% | 59% |
| + Qwen3 embeddings | 93% | 38% | 65% |
| + chunk descriptions | 95% | 58% | 76% |
| + reranker (not for formula queries) | 98% | 75% | 86% |
| + query expansion (rejected) | 93% | 78% | 85% |

Chunkers under the improved setup (hit within 1,000 tokens, formal / conversational; uncut within 1,000 tokens, formal / conversational):

| Chunker | Hit | Uncut |
|---|---|---|
| Recursive, with descriptions | 98% / 75% | 93% / 65% |
| Equation-aware, with descriptions | 93% / 65% | 90% / 63% |
| Recursive, no descriptions | 95% / 50% | 88% / 43% |
| Equation-aware, no descriptions | 88% / 48% | 85% / 45% |
| Fixed windows, no descriptions | 93% / 53% | 65% / 35% |
| Hierarchical, no descriptions | 78% / 48% | 73% / 45% |
| Section, no descriptions | 38% / 25% | 33% / 25% |

Descriptions were only built for the two chunkers worth keeping (recursive and equation-aware). The comparison with fixed windows is the one place the new "uncut" metric shows an effect the old metric hid: on formal questions fixed windows deliver the whole gold passage 65% of the time against 88% for recursive chunks, because they cut equations.

### Held-out results (60 questions used for final evaluation)

| Configuration | Hit @1k, formal | Hit @1k, plain | Uncut @1k (both) | Recall@5 | MRR |
|---|---:|---:|---:|---:|---:|
| recursive + nomic | 90% | 67% | 78% | 78% | 0.66 |
| recursive + qwen3 | 93% | 67% | 80% | 83% | 0.64 |
| recursive + qwen3 + enrich | 100% | 77% | 85% | 90% | 0.72 |
| recursive + qwen3 + enrich + rerank(b=0,prose-only) | 100% | 77% | 87% | 90% | 0.80 |
| equation + qwen3 + enrich + rerank(b=0,prose-only) | 100% | 70% | 82% | 88% | 0.79 |
| fixed + nomic | 90% | 70% | 60% | 82% | 0.62 |
| equation + nomic | 97% | 70% | 82% | 85% | 0.66 |

Improved minus original on the held-out questions (paired bootstrap, 95% interval):

| Metric | Change | 95% interval |
|---|---:|---|
| Hit within 1,000 tokens | +10.0 pts | +0.0 to +20.0 |
| Uncut within 1,000 tokens | +8.3 pts | -1.7 to +18.3 |
| Recall@5 | +11.7 pts | +1.7 to +21.7 |
| MRR | +0.137 | +0.035 to +0.237 |

How to read it: on questions the system had never been tuned on, the improved pipeline raised Recall@5 by 12 points and MRR by 0.14, both with intervals that exclude zero. The gain in hit rate within 1,000 tokens is +10 points but the interval touches zero (n = 60). Most of the gain in hit rate comes from the chunk descriptions (80% to 88% on top of Qwen3 embeddings); the reranker mainly improves ranking (MRR 0.72 to 0.80). The held-out conversational questions turned out easier than the development ones (the original pipeline scores 67% on them against 30% on the development set), so the headline gain on held-out data is smaller than on development data.

Structure-aware chunking again did not win: equation-aware chunks with the full improved stack scored slightly below recursive chunks (88% against 90% Recall@5, 82% against 87% uncut).

### Answers (held-out, 60 questions)

| System (60 held-out questions) | Passed citation check | Refused | Cut off |
|---|---:|---:|---:|
| Original retrieval, granite4.2:8b (the original system) | 26/60 | 0 | 0 |
| Improved retrieval, granite4.2:8b | 35/60 | 0 | 0 |
| Original retrieval, qwen3.5:9b | 49/60 | 1 | 0 |
| Improved retrieval, qwen3.5:9b (the improved system) | 50/60 | 0 | 0 |

Human-reviewed comparison against the reference answers, 20 questions:

| System | Correct | Partly right | Wrong or no answer |
|---|---:|---:|---:|
| Original system | 12 | 4 | 4 |
| Improved system | 17 | 2 | 1 |

Improved better on 6, worse on 0 (exact sign test p = 0.031).

With original retrieval, switching from Granite to Qwen raised citation-check passes from 26 to 49. A human reviewer compared both systems’ answers with the reference answers and confirmed 17 of 20 correct for the improved system and 12 of 20 for the original. The labels are in `data/benchmark/test_answer_labels.json`.

### Ragas

Ten Ragas metrics, scored by a local judge (gemma4:12b; nothing sent to any outside service, telemetry off) on every second held-out question, 30 per system. Four judge the retrieved passages and six judge the answer.

| Metric | Original system | Improved system | Difference (95% interval) |
|---|---:|---:|---|
| context recall | 0.85 | 0.90 | +0.05 (-0.07 to +0.17) |
| context precision | 0.66 | 0.78 | +0.12 (+0.04 to +0.21) |
| context entity recall | 0.15 | 0.11 | -0.04 (-0.15 to +0.05) |
| context relevance | 0.93 | 1.00 | +0.07 (+0.01 to +0.15) |

**Answer-side metrics (judge the generated answer)**

| Metric | Original system | Improved system | Difference (95% interval) |
|---|---:|---:|---|
| faithfulness | 0.74 | 0.94 | +0.19 (+0.11 to +0.28) |
| answer relevancy | 0.78 | 0.76 | -0.02 (-0.08 to +0.06) |
| answer correctness | 0.43 | 0.46 | +0.03 (-0.04 to +0.11) |
| factual correctness | 0.30 | 0.38 | +0.08 (-0.01 to +0.17) |
| answer accuracy | 0.72 | 0.77 | +0.05 (-0.03 to +0.15) |
| response groundedness | 0.99 | 1.00 | +0.01 (+0.00 to +0.03) |

30 questions per system (every second held-out question).

How to read it:

- **Clear gains:** faithfulness (+0.19), context precision (+0.12) and context relevance (+0.07) have intervals that exclude zero. Better retrieval puts more useful passages higher, and the answering model keeps closer to them.
- **No clear change:** context recall, answer relevancy, answer correctness, factual correctness and answer accuracy all moved in the improved system's favour except answer relevancy, but with intervals that include zero at n = 30. Answer correctness and factual correctness compare against a one-sentence reference, so both stay low for any system that explains in more words.
- **Ceiling effects:** response groundedness is about 1.0 for both systems and context relevance 0.93 to 1.00. They cannot tell the systems apart.
- **Context entity recall is not informative here** (0.15 and 0.11): our reference answers are plain sentences with few named entities, so there is little for it to measure. Ignore it.
- Context utilization and noise sensitivity were not run (cost, and overlap with precision).

Two checks on the judge itself (`src/evaluation/ragas_validate.py`, 16 answers I had labelled plus a control, run for faithfulness):

- It is a sound detector of irrelevant context: the same answers scored against another question's passages got faithfulness **0.00**, against 0.91 for the real passages.
- It is a poor detector of subtly wrong answers: answers I labelled supported scored 0.96 and unsupported 0.87 (AUC 0.68), and its faithfulness agreed with my label on only 8 of 16 answers. The judge gave high scores even to some unsupported answers.

### Derivation checking

The figures below use the original evaluator, which credited a correct derivation when no invalid step was flagged, even if a step was unclear. The current evaluator counts those cases as inconclusive. Those runs also predate the direct product-rule sign check for the supported free scalar variation. The original results have yet to be rescored.

| Set | Checker | Evidence | Right verdict | Errors caught | Correct step located | False alarms |
|---|---|---|---:|---:|---:|---:|
| Dev (25) | gemma4:e4b (earlier choice) | yes | 18/25 | 13/13 | 12/13 | 7/12 |
| Dev (25) | gemma4:e4b (earlier choice) | no | 16/25 | 12/13 | 8/13 | 8/12 |
| Dev (25) | gemma4:12b (chosen) | yes | 21/25 | 10/13 | 10/13 | 1/12 |
| Dev (25) | gpt-oss:20b, low reasoning | yes | 21/25 | 11/13 | 10/13 | 2/12 |
| Held-out (24) | gemma4:e4b | yes | 17/24 | 11/12 | 8/12 | 6/12 |
| Held-out (24) | gemma4:e4b | no | 13/24 | 10/12 | 6/12 | 9/12 |
| Held-out (24) | gemma4:12b | yes | 22/24 | 11/12 | 10/12 | 1/12 |
| Held-out (24) | gemma4:12b | no | 19/24 | 10/12 | 8/12 | 3/12 |

The model chosen on the 25 development derivations (gemma4:12b) was run once on 24 new ones. It gave the right verdict on 22, found 11 of 12 planted errors, located the exact step in 10 and raised one false alarm on 12 correct derivations. The earlier model (gemma4:e4b) raised 6 false alarms on the same set. Retrieved evidence helps (22 against 19 right verdicts). Reasoning modes were tried (qwen3.5:9b, gpt-oss:20b at low effort); gpt-oss matched gemma4:12b on the development set but was slower, and qwen3.5:9b with reasoning was too slow to finish on this machine.

### What this does not show

- Sixty held-out questions is small: one question is 1.7 points. Several intervals touch zero.
- The held-out conversational questions were easier than the development ones (the original pipeline already scores 67% on them), so the held-out gain is smaller than the development gain; neither is a measure of how real students phrase questions.
- The chunk descriptions were written by a local model reading the notes; they can contain errors, and retrieval benefits even when they are slightly wrong because they only need to share vocabulary with the question.
- The answering model and the judge came from different families, but the answers were judged by a small local model, not a person.

### Reproduce round 2

The comparisons (stages, alternatives) live in `alternatives/`; the final system is scored with `src/`.

```bash
shasum data/benchmark/test_questions.json data/benchmark/derivations_test.json             # fingerprint the checked-in sets
uv run python -m alternatives.chunking.run_all
uv run python -m src.retrieval.enrich --strategies recursive equation
uv run python -m alternatives.evaluation.experiments --stage embed                            # repeat with another stage for other dev runs
uv run python -m alternatives.evaluation.experiments --final --name final --configs '{}' '{"embedder":"qwen3"}' '{"embedder":"qwen3","enrich":true}' '{"embedder":"qwen3","enrich":true,"rerank":true,"rerank_math":false}' '{"strategy":"equation","embedder":"qwen3","enrich":true,"rerank":true,"rerank_math":false}' '{"strategy":"fixed"}' '{"strategy":"equation"}'
uv run python -m alternatives.evaluation.answer_runs --split test --pipeline '{"embedder":"qwen3","enrich":true,"rerank":true,"rerank_math":false}' --out new-qwen --retrieve-only
uv run python -m alternatives.evaluation.answer_runs --split test --sources new-qwen --model qwen3.5:9b --out new-qwen
uv run python -m src.evaluation.derivation_eval --model gemma4:12b --file data/benchmark/derivations_test.json
uv run --group ragas python -m src.evaluation.ragas_validate
uv run --group ragas python -m src.evaluation.ragas_eval data/processed/rag_runs/test_new-qwen.json --every 2
uv run python -m src.evaluation.report_tables          # reads the saved run files
```

The final system alone: `uv run python -m src.evaluation.retrieval_eval --split dev` and `src.evaluation.rag_run`. They were written after the held-out numbers above (the experiment scripts moved to `alternatives/`). The rewritten final pipeline was checked against the pre-clean-up one on the 80 development questions only: identical top five results for all 80, identical metrics; positions 6 to 12 differ for 6 questions because a search signal that finds nothing is now left out of the candidate set. The held-out tables above were not re-run.

---

# Round 1 (Phase B)

## Retrieval on the original 40 questions

Nomic results with full vectors. MRR measures the first gold hit within the top ten. Hit@1k is the fraction of questions with a gold block starting within the estimated 1,000-token context.

| Chunker | Hybrid R@5 | Hybrid MRR | Hybrid hit@1k | Dense R@5 | Dense hit@1k |
|---|---:|---:|---:|---:|---:|
| Fixed | .875 | .657 | .825 | .725 | .675 |
| Recursive | .850 | .661 | .875 | .575 | .600 |
| Section | .975 | .827 | .350 | .675 | .225 |
| Equation-aware | .825 | .572 | .800 | .500 | .525 |
| Hierarchical | .725 | .614 | .750 | .525 | .500 |

Section chunking led on Recall@5 and ranked last under the token budget. Recursive chunks returned gold context for 35 of 40 questions within 1,000 tokens. Full and funnel dense search had the same Recall@5 for all five chunkers.

The Mixedbread rerun used its full 1,024-dimensional vector. The dense hit rate stayed below the hybrid hit rate for every chunker with either model.

| Chunker | Mixedbread dense R@5 | Dense MRR | Dense hit@1k | Hybrid R@5 | Hybrid MRR | Hybrid hit@1k |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | .675 | .528 | .650 | .900 | .726 | .900 |
| Recursive | .625 | .493 | .625 | .875 | .652 | .875 |
| Section | .600 | .495 | .225 | .925 | .845 | .350 |
| Equation-aware | .600 | .472 | .600 | .850 | .560 | .850 |
| Hierarchical | .650 | .494 | .550 | .850 | .594 | .700 |

Mixedbread improved full-vector dense Recall@5 for three chunkers and reduced it for two. With hybrid retrieval, fixed edged ahead of recursive under the 1,000-token budget by one question (36/40 vs 35/40).

## Signal ablation

Hit@1k with Nomic hybrid search. Each dropped signal has weight zero. Candidate selection stays shared across the ablations.

| Chunker | Dense + BM25 | BM25 + symbol | Dense + symbol | All three |
|---|---:|---:|---:|---:|
| Fixed | .725 | .800 | .775 | .825 |
| Recursive | .725 | .850 | .800 | .875 |
| Section | .275 | .350 | .350 | .350 |
| Equation-aware | .725 | .775 | .725 | .800 |
| Hierarchical | .750 | .725 | .675 | .750 |

Across chunkers, the equation-query hit rate rose from .53 with dense + BM25 to .78 when symbol scoring was added. Concept queries stayed at .69.

## Student-style questions

The ten new prompts use conversational wording and share topics with the original benchmark. With Nomic hybrid search, they produced the following results. The pooled rate weights the original and student results by their 40 and 10 questions, respectively.

| Chunker | Student R@5 | Student MRR | Student hit@1k | Pooled hit@1k |
|---|---:|---:|---:|---:|
| Fixed | .300 | .267 | .300 | .720 |
| Recursive | .300 | .233 | .300 | .760 |
| Section | .800 | .561 | .200 | .320 |
| Equation-aware | .100 | .100 | .100 | .660 |
| Hierarchical | .100 | .068 | .000 | .600 |

Fixed and recursive tied on the new prompts at three budget hits each. The original ordering under the token budget holds when pooling all 50 questions. Section still leads on Recall@5.

## Retrieval failure audit

The ranks below are the first labeled hit with Nomic full-vector hybrid search. A dash means the labeled passage was absent from the top ten. The audit also checks whether the retrieved passages answer the question.

| Question | Fixed | Recursive | Section | Equation | Hierarchical | Diagnosis |
|---|---:|---:|---:|---:|---:|---|
| Q37 | — | — | 8 | — | — | Prose-to-equation retrieval miss. The mode-energy integral is in `6.2:b22`. The direct LaTeX query for the same equation (Q20) ranked it first in four strategies and second in equation-aware. |
| Q01 | — | — | 1 | — | — | Wrong passage. Most strategies prefer the action-formulation introduction around `6:b10`. The variation and boundary-term argument are later in `6:b16–b18`. |
| Q07 | 5 | 9 | 1 | 10 | — | Potentially incomplete gold. `21:b22` states the normal-ordering-plus-contractions version of the theorem and occurs in high-ranking results. The current gold includes the heading `11.1:b14` and the explicit expansion `11.1:b15`. |
| Q12 | 2 | 9 | 3 | 10 | — | Wrong passage. Several top chunks contain the conclusion at `20.2:b28` but lack the time slicing and intermediate steps. The top section result (§21.2) is the field-theory treatment. |
| Q14 | 2 | 6 | 1 | 9 | 10 | Within-section ranking error. Shorter chunks often rank later mentions of the beta function ahead of the defining equations in `22.2:b6` and `22.2:b8`. |
| Q29 | — | 4 | 4 | 9 | — | Wrong passage. Standard oscillator brackets in §7 and mode occupation numbers in `9.2:b7` share notation with the requested bracket in `7.2:b37`. |
| Q34 | — | 9 | 1 | 6 | 2 | Wrong passage. `6:b10` sets up the scalar action. The change of variables and invariant integration measure are in `6:b15`. |

## Funnel timing

Median top-five search time in milliseconds on local macOS, over 25 synthetic queries at each size. Both indexes use exact FAISS inner-product search on normalized vectors. The funnel retrieves 100 candidates at 128 dimensions and rescores them at 768. Timing includes ranking and excludes index construction and query embedding.

| Vectors | Full | Short | Funnel | Full / funnel |
|---:|---:|---:|---:|---:|
| 2,000 | 0.089 | 0.017 | 0.055 | 1.61× |
| 100,000 | 5.421 | 0.859 | 0.941 | 5.76× |
| 1,000,000 | 52.047 | 8.467 | 8.713 | 5.97× |

At corpus scale the median saving was 0.034 ms per synthetic query. At a million vectors the funnel took about one-sixth of the full search time. These measurements cover search latency only.

## Grounded answering

The live Granite run completed all 40 questions for each chunker. The earlier Q02 smoke test passed the mechanical check for both chunkers.

| Chunker | Completed | Mechanically grounded | Refused | Hit generation limit |
|---|---:|---:|---:|---:|
| Recursive | 40 | 21 (52.5%) | 0 | 10 |
| Equation-aware | 40 | 19 (47.5%) | 0 | 8 |

All 80 answers had nonempty text. The table reports the reviewed labels for the same 16-answer sample. The labels were checked against the cited passages and confirmed by a human reviewer.

| Chunker | Mechanical citation check | Supported by citations | Correct and complete | Unnecessary refusals |
|---|---:|---:|---:|---:|
| Recursive | 2/8 | 2/8 | 2/8 | 0/8 |
| Equation-aware | 2/8 | 3/8 | 4/8 | 0/8 |

Across the sample, 4/16 passed the mechanical check and 5/16 were judged supported. The support rubric considers the cited passages together and checks whether they back every substantive claim.

### Rerun with a longer answer limit

The 256-token limit above cut off some answers, so the 40 questions were rerun with a 768-token limit (`answer_eval` now defaults to this). Only one of the 80 answers reached the limit.

| Chunker | Mechanically grounded | Refused | Hit generation limit |
|---|---:|---:|---:|
| Recursive | 24 / 40 | 0 | 0 |
| Equation-aware | 26 / 40 | 0 | 1 |

The same eight question IDs were labelled again on the new answers. Per-answer labels and reasons are in `data/benchmark/answer_labels.json`.

| Chunker | Mechanical citation check | Supported by citations | Correct and complete |
|---|---:|---:|---:|
| Recursive | 3 / 8 | 3 / 8 | 3 / 8 |
| Equation-aware | 3 / 8 | 4 / 8 | 6 / 8 |

The mechanical check and support disagree on individual answers even where the totals match: some answers pass the check but make an unsupported claim, and others fail it only because of how citations were placed. Sixteen answers are too few to rank the two chunkers.

## Derivation checking

25 examples (`data/benchmark/derivations.json`): 12 correct and 13 with one planted error. The checker judges one step at a time and stops at the first step it rejects.

| Model | Evidence | Right "has an error" call | Errors flagged | Correct step located | False alarms on correct derivations |
|---|---|---:|---:|---:|---:|
| granite4.2:8b | retrieved passages | 15 / 25 | 13 / 13 | 6 / 13 | 10 / 12 |
| granite4.2:8b | none | 14 / 25 | 10 / 13 | 5 / 13 | 8 / 12 |
| gemma4:e4b | retrieved passages | 18 / 25 | 13 / 13 | 12 / 13 | 7 / 12 |
| gemma4:e4b | none | 16 / 25 | 12 / 13 | 8 / 13 | 8 / 12 |

For comparison, always answering "has an error" is right 13 / 25 times.

- Both models raise too many false alarms for the checker to be trusted. The false alarms examined invent algebra mistakes in valid steps.
- `gemma4:e4b` is much better at finding the planted step, and retrieved evidence helped it (12 vs 8). With granite the effect of evidence was one example.
- `gemma4:e4b` was chosen as the default after seeing these results, so its score is optimistic: there is no separate held-out set.
- The prompt was written before the run and not tuned on these examples. Single run per setting.

## Reproduction

Build the corpus and chunks as in the README (the five chunk files come from `alternatives.chunking.run_all`). The commands below reproduce the measurements. [Setup and commands](../README.md#quick-start)

```bash
uv run pytest -q
uv run python -m alternatives.evaluation.funnel_timing

uv run python -m alternatives.chunking.run_all     # all five chunk files
for model in nomic mxbai; do                      # each run embeds and caches the vectors on first use
    uv run python -m alternatives.evaluation.retrieval_eval --model "$model" --out "data/processed/results_${model}_retrieval.json"
    uv run python -m alternatives.evaluation.budget_eval --model "$model" --out "data/processed/results_${model}_budget.json"
done
uv run python -m alternatives.evaluation.ablation
uv run python -m alternatives.evaluation.retrieval_eval --questions data/benchmark/student_questions.json --out data/processed/results_student_retrieval.json
uv run python -m alternatives.evaluation.budget_eval --questions data/benchmark/student_questions.json --out data/processed/results_student_budget.json

uv run python -m alternatives.evaluation.answer_eval --ids Q02 --out data/processed/answers_smoke.json
uv run python -m alternatives.evaluation.answer_eval                     # 768-token limit (rerun table)
uv run python -m alternatives.evaluation.answer_eval --num-predict 256   # first run

# the derivation checker looks up evidence with the original (nomic) search, as in round one;
# model output varies slightly between runs, so the numbers can differ by an example or two
uv run python -m src.evaluation.derivation_eval --model gemma4:e4b
uv run python -m src.evaluation.derivation_eval --model granite4.2:8b
```

The answer runs use local Ollama with `granite4.2:8b` and thinking disabled. The first run used a 256-token generation limit. The JSON records Ollama's stop reason so length-limited answers can be identified. Review the same eight question IDs from both strategies for a 16-answer sample (Q01, Q07, Q09, Q12, Q15, Q24, Q34, Q37). Mark a generated answer as supported if every claim follows from its cited passage, and as correct if it answers the question accurately and completely. Track refusals separately as missed answers on this corpus-answerable benchmark. Compare mechanical and human support rates on the same reviewed responses and include the denominators.

## Interpretation limits

A chunk hit can include only part of a gold block. The token-budget metric estimates where each block starts, and hierarchical retrieval ranks sections, derivation groups, and leaves together. Each of the 40 original questions is worth 2.5 percentage points. Each of the ten student-style questions is worth 10 points, and those anchors have had only an AI second check. The mechanical citation check also accepts refusals, so its rate alone cannot measure answer quality.

## Verification

The corpus rebuilt with 651 equations and the existing test suite passed all 40 tests. The original benchmark regenerated byte-for-byte. The answer output contains each original question exactly once per chunker, with numbered sources, line ranges, and citation verdicts. The new question anchors were later re-checked with no changes. The student-question, original token-budget and funnel timing tables were reproduced afterwards (timings vary slightly between runs).
