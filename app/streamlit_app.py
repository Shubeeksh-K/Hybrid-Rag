"""QFT-RAG demo.  Run from the repo root:

    uv run streamlit run app/streamlit_app.py

Needs the rebuilt data (data/processed, see README) and, for answers and the
derivation checker, a running Ollama server.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Streamlit puts app/ on sys.path, not the repo root; the imports below need the root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from app.core import DENSE_MODES, MODES, STRATEGIES, STRATEGY_INFO, build_retriever  # noqa: E402
from src.retrieval.dense import PRESETS  # noqa: E402

st.set_page_config(page_title="QFT-RAG", layout="wide")


# ---------------------------------------------------------------- cached resources
# One embedder for the whole session, shared by all five retrievers; each
# retriever is built once per chunker. Without caching, every widget change
# would reload the model (Streamlit reruns the script top to bottom).

@st.cache_resource(show_spinner="Loading the embedding model...")
def get_embedder():
    return PRESETS["nomic"]()


@st.cache_resource(show_spinner="Loading the index...")
def get_retriever(strategy: str):
    return build_retriever(strategy, get_embedder())


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.header("Retrieval settings")
    strategy = st.selectbox("Chunker", STRATEGIES, help="How the notes are split into retrievable chunks.")
    st.caption(STRATEGY_INFO[strategy])
    mode = st.selectbox("Search method", MODES,
                        help="hybrid: weighted sum of normalized signals; rrf: reciprocal rank fusion.")
    dense_mode = st.selectbox("Dense mode", DENSE_MODES,
                              help="full: 768-d; short: 128-d; funnel: 128-d shortlist rescored at 768-d "
                                   "(Matryoshka embeddings).")
    k = st.slider("Results (k)", 1, 20, 5)
    budget = st.slider("Token budget", 250, 4000, 1500, step=250,
                       help="How many tokens of retrieved text a reader (or the LLM) gets.")

# ---------------------------------------------------------------- page

st.title("QFT-RAG")
st.caption("Hybrid retrieval over G. Date, *Lectures on Introduction to Quantum Field Theory* (arXiv:2207.02243).")

try:
    retriever = get_retriever(strategy)
except FileNotFoundError as exc:
    st.error(f"Missing data: {exc}. Rebuild data/processed with the commands in the README.")
    st.stop()

st.caption(f"Index `{strategy}`: {len(retriever.chunks):,} chunks.")

tab_search, tab_compare, tab_answer, tab_derivation = st.tabs(
    ["Search", "Compare chunkers", "Answer", "Check a derivation"])

with tab_search:
    st.info("Coming next: ranked chunks with section path, line range and per-signal scores.")
with tab_compare:
    st.info("Coming soon: one query through all five chunkers, top hit of each.")
with tab_answer:
    st.info("Coming soon: grounded answer with citations.")
with tab_derivation:
    st.info("Coming soon: step-by-step derivation check.")
