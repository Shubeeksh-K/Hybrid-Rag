"""Comparison demo: the same query through all five chunkers and every search method.

    uv run streamlit run alternatives/app/compare_app.py

This is the round-one demo, kept as an alternative to the final app (app/streamlit_app.py). It uses the
original retrieval (nomic embeddings, hybrid search) and, where descriptions exist, the improved pipeline
for the recursive and equation-aware chunkers. Needs the chunk files built by
`python -m alternatives.chunking.run_all` and the nomic embeddings built by
`python -m alternatives.evaluation.retrieval_eval`.
"""
from __future__ import annotations

import sys
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from alternatives.retrieval.dense_matryoshka import PRESETS, DenseIndex  # noqa: E402  (imports torch before faiss)
from alternatives.retrieval.hybrid_modes import Retriever  # noqa: E402
from alternatives.retrieval.pipeline_options import Pipeline  # noqa: E402
from app.render import to_markdown  # noqa: E402
from src.rag.answer import Answerer, pack_sources  # noqa: E402
from src.rag.llm import DEFAULT_MODEL, OllamaLLM  # noqa: E402

STRATEGIES = ["recursive", "fixed", "equation", "hierarchical", "section"]
ENRICHED = ["recursive", "equation"]          # chunkers that have LLM-written descriptions
MODES = ["hybrid", "bm25", "dense", "symbol", "rrf"]
IMPROVED = "Improved: Qwen3 embeddings + descriptions + reranker"
ORIGINAL = "Original: nomic embeddings, hybrid search"


@st.cache_resource(show_spinner="Loading embedding model...")
def embedder():
    """The original embedding model, loaded once."""
    return PRESETS["nomic"]()


@st.cache_resource(show_spinner="Building index...")
def retriever(strategy: str) -> Retriever:
    """Original hybrid retriever for one chunker, loaded once."""
    r = Retriever(strategy)
    r.dense = DenseIndex(r.chunks, embedder(), strategy)
    return r


@st.cache_resource(show_spinner="Loading the improved pipeline (embedder, descriptions, reranker)...")
def improved_pipeline(strategy: str) -> Pipeline:
    """The improved pipeline for one chunker, loaded once."""
    from dataclasses import replace

    from alternatives.retrieval.pipeline_options import IMPROVED, build
    return build(replace(IMPROVED, strategy=strategy))


def show_chunk(chunk, rendered: bool):
    """Display one chunk as rendered maths or raw LaTeX."""
    st.caption(f"{chunk.header_path} | Final.tex L{chunk.line_start}-{chunk.line_end} | {chunk.n_tokens} tokens")
    if rendered:
        st.markdown(to_markdown(chunk.text))
    else:
        st.code(chunk.text, language="latex")


def matches(r, query: str, k: int, mode: str, dense_mode: str):
    """Retrieve, dropping zero-score keyword/symbol results (they are not matches)."""
    if isinstance(r, Pipeline):                 # the improved pipeline is always hybrid + rerank
        return r.retrieve(query, k=k)
    hits = r.retrieve(query, k=k, mode=mode, dense_mode=dense_mode, with_parent=False)
    return [h for h in hits if h.score > 0] if mode in ("bm25", "symbol") else hits


def ollama_error(e: Exception, name: str):
    """Tell the user how to fix a missing local model."""
    st.error(f"Could not reach the local model ({e}). Start Ollama and run `ollama pull {name}`.")


st.set_page_config(page_title="QFT-RAG", layout="wide")
st.title("QFT-RAG: retrieval over quantum field theory notes")

missing = [s for s in STRATEGIES if not (ROOT / f"data/processed/chunks_{s}.jsonl").exists()]
if missing:
    st.error("Corpus not built yet. Follow the setup steps in README.md.")
    st.stop()

with st.sidebar:
    pipeline_name = st.radio("Retrieval pipeline", [IMPROVED, ORIGINAL],
                             help="The improved one needs descriptions built with `python -m src.retrieval.enrich` "
                                  "and the Qwen3 and reranker models; it is available for recursive and equation chunks.")
    strategy = st.selectbox("Chunker", STRATEGIES)
    use_improved = pipeline_name == IMPROVED and strategy in ENRICHED and \
        (ROOT / f"data/processed/enrich_{strategy}.json").exists()
    if pipeline_name == IMPROVED and not use_improved:
        st.caption("Improved pipeline not available for this chunker; using the original.")
    mode = st.selectbox("Search method", MODES, disabled=use_improved)
    dense_mode = st.selectbox("Dense mode", ["full", "funnel", "short"],
                              help="funnel = 128-d shortlist of 100, rescored at 768-d")
    budget = st.slider("Context budget (tokens)", 500, 4000, 1500, 250)
    model = st.text_input("Answering model", DEFAULT_MODEL)
    rendered = st.toggle("Render math", value=True)
    st.caption("Source: G. Date, arXiv:2207.02243. Passages are shown for local use only.")

tab_search, tab_compare = st.tabs(["Search and ask", "Compare chunkers"])

with tab_search:
    query = st.text_input("Question or LaTeX expression", "How is the Klein-Gordon equation derived from an action?")
    ask = st.button("Answer with citations", type="primary")
    if query.strip():
        r = improved_pipeline(strategy) if use_improved else retriever(strategy)
        hits = matches(r, query, 10, mode, dense_mode)
        left, right = st.columns(2)
        with right:
            st.subheader("Answer")
            if ask and not hits:
                st.info("Nothing retrieved, so there is nothing to answer from.")
            elif ask:
                try:
                    # answer from exactly the chunker, method and budget chosen in the sidebar
                    sources = pack_sources(hits, budget)
                    a = Answerer(r, OllamaLLM(model, think=False, num_predict=768), budget=budget).answer_from(query, sources)
                    st.markdown(to_markdown(a.text))
                    if a.refused:
                        st.info("The model found no answer in these passages.")
                    elif a.grounded:
                        st.success("Citation check passed: every sentence cites a provided source. "
                                   "This does not prove the source supports it.")
                    else:
                        st.warning(f"Citation check failed: {len(a.uncited_sentences)} uncited sentence(s), "
                                   f"invalid citations {a.invalid_citations}.")
                    for s in a.sources:
                        with st.expander(f"[{s.n}] {s.header}" + ("  (cited)" if s.n in a.cited else "")):
                            st.code(s.text, language="latex")
                except (urllib.error.URLError, TimeoutError) as e:
                    ollama_error(e, model)
            else:
                st.caption("Press the button to generate an answer from these passages.")
        with left:
            st.subheader("Retrieved passages")
            if not hits:
                st.info("No matches. The symbol method needs math in the query.")
            for h in hits[:5]:
                label = f"{h.rank}. {h.chunk.header_path.split(' > ')[-1]}  (score {h.score:.2f})"
                with st.expander(label, expanded=h.rank == 1):
                    if h.signals:
                        st.caption("normalized signals: " + ", ".join(f"{k} {v:.2f}" for k, v in h.signals.items()))
                    show_chunk(h.chunk, rendered)

with tab_compare:
    st.write("The same query through all five chunkers, using the sidebar's search method. "
             "Watch the token counts: a large chunk matches more easily.")
    cq = st.text_input("Query", r"\gamma^{\mu}\gamma^{\nu} + \gamma^{\nu}\gamma^{\mu}", key="cq")
    if st.button("Compare") and cq.strip():
        for col, s in zip(st.columns(len(STRATEGIES)), STRATEGIES):
            with col:
                st.markdown(f"**{s}**")
                use_imp = use_improved and s in ENRICHED
                top = matches(improved_pipeline(s) if use_imp else retriever(s), cq, 1, mode, dense_mode)
                if top:
                    show_chunk(top[0].chunk, rendered)
                else:
                    st.caption("no match")
