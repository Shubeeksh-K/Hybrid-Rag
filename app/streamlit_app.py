"""QFT-RAG demo: ask questions about the lecture notes, and check derivations.

    uv run streamlit run app/streamlit_app.py

Needs the files built by the setup steps in README.md (parsed notes, chunks, descriptions). The
"answer" and "derivation" features also need a running Ollama server with the models pulled.
The older comparison demo (all chunkers, original pipeline) is alternatives/app/compare_app.py.
"""
from __future__ import annotations

import json
import sys
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.render import to_markdown  # noqa: E402
from src.paths import chunk_file, description_file  # noqa: E402
from src.rag.answer import CONTEXT_TOKENS, Answerer, pack_sources  # noqa: E402
from src.rag.derivation import (  # noqa: E402
    CHECK_MODEL,
    DERIVATIONS,
    DerivationChecker,
    evidence_searcher,
)
from src.rag.llm import DEFAULT_MODEL, OllamaLLM  # noqa: E402
from src.retrieval.pipeline import STRATEGY, SearchPipeline  # noqa: E402


@st.cache_resource(show_spinner="Loading the search pipeline (embedding model, reranker, index)...")
def pipeline() -> SearchPipeline:
    """The final search pipeline, loaded once per session."""
    return SearchPipeline.load()


def show_chunk(chunk, rendered: bool) -> None:
    """Display one chunk, as rendered maths or as raw LaTeX."""
    st.caption(f"{chunk.header_path} | Final.tex L{chunk.line_start}-{chunk.line_end} | {chunk.n_tokens} tokens")
    if rendered:
        st.markdown(to_markdown(chunk.text))
    else:
        st.code(chunk.text, language="latex")


def ollama_error(error: Exception, model: str) -> None:
    """Tell the user how to fix a missing local model."""
    st.error(f"Could not reach the local model ({error}). Start Ollama and run `ollama pull {model}`.")


def answer_panel(query: str, hits, budget: int, model: str) -> None:
    """Generate and display a cited answer from the retrieved passages."""
    if not hits:
        st.info("Nothing retrieved, so there is nothing to answer from.")
        return
    try:
        answerer = Answerer(pipeline(), OllamaLLM(model, think=False, num_predict=768), budget=budget)
        answer = answerer.answer_from(query, pack_sources(hits, budget))
    except (urllib.error.URLError, TimeoutError) as error:
        ollama_error(error, model)
        return
    st.markdown(to_markdown(answer.text))
    if answer.refused:
        st.info("The model found no answer in these passages.")
    elif answer.grounded:
        st.success("Citation check passed: every sentence cites a provided source. "
                   "This does not prove the source supports it.")
    else:
        st.warning(f"Citation check failed: {len(answer.uncited_sentences)} uncited sentence(s), "
                   f"invalid citations {answer.invalid_citations}.")
    for s in answer.sources:
        with st.expander(f"[{s.n}] {s.header}" + ("  (cited)" if s.n in answer.cited else "")):
            st.code(s.text, language="latex")


def search_tab(budget: int, model: str, rendered: bool) -> None:
    """Search the notes and, on request, answer with citations."""
    query = st.text_input("Question or LaTeX expression", "How is the Klein-Gordon equation derived from an action?")
    ask = st.button("Answer with citations", type="primary")
    if not query.strip():
        return
    hits = pipeline().retrieve(query, k=10)
    left, right = st.columns(2)
    with right:
        st.subheader("Answer")
        if ask:
            answer_panel(query, hits, budget, model)
        else:
            st.caption("Press the button to generate an answer from these passages.")
    with left:
        st.subheader("Retrieved passages")
        for hit in hits[:5]:
            label = f"{hit.rank}. {hit.chunk.header_path.split(' > ')[-1]}  (score {hit.score:.2f})"
            with st.expander(label, expanded=hit.rank == 1):
                st.caption("signals: " + ", ".join(f"{k} {v:.2f}" for k, v in hit.signals.items()))
                show_chunk(hit.chunk, rendered)


@st.cache_resource(show_spinner="Loading the derivation checker's search ...")
def evidence_search():
    """The search the derivation checker uses to find evidence (loaded once)."""
    # On macOS, the evidence model shares memory with the search models and Ollama.
    return evidence_searcher(device="cpu" if sys.platform == "darwin" else None)


def derivation_tab(check_model: str) -> None:
    """Check a derivation step by step."""
    st.write("One step per line. The first line states the premises and is taken as correct.")
    st.warning("Experimental. Check the explanations before relying on a verdict.")
    examples = json.loads(DERIVATIONS.read_text(encoding="utf-8"))
    pick = st.selectbox("Load an example", [e["id"] for e in examples],
                        format_func=lambda i: f"{i}: {next(e['title'] for e in examples if e['id'] == i)}")
    example = next(e for e in examples if e["id"] == pick)
    title = st.text_input("Title", example["title"], key=f"title-{pick}")
    text = st.text_area("Steps", "\n".join(example["steps"]), height=200, key=f"steps-{pick}")
    steps = [line.strip() for line in text.splitlines() if line.strip()]
    for i, step in enumerate(steps, 1):
        st.markdown(f"**{i}.** {to_markdown(step)}")
    evidence = st.checkbox("Use retrieved passages as evidence", value=True)
    if not st.button("Check"):
        return
    if len(steps) < 2:
        st.error("Enter a premise and at least one step.")
        return
    try:
        with st.spinner("Checking step by step..."):
            checker = DerivationChecker(OllamaLLM(check_model, think=False, num_predict=900),
                                        evidence_search() if evidence else None)
            result = checker.check(steps, title)
    except (urllib.error.URLError, TimeoutError) as error:
        ollama_error(error, check_model)
        return
    if result.first_wrong_step:
        st.error(f"First step flagged: {result.first_wrong_step}.")
    elif result.unclear_steps:
        st.warning(f"No step judged wrong, but steps {result.unclear_steps} got no clear verdict.")
    else:
        st.success("No step was judged wrong. This is not a proof of correctness.")
    for s in result.steps:
        with st.expander(f"Step {s.step}: {s.verdict}"):
            st.markdown(to_markdown(s.reason))


st.set_page_config(page_title="QFT-RAG", layout="wide")
st.title("QFT-RAG: retrieval over quantum field theory notes")

if not (chunk_file(STRATEGY).exists() and description_file(STRATEGY).exists()):
    st.error("The notes have not been prepared yet. Follow the setup steps in README.md.")
    st.stop()

with st.sidebar:
    budget = st.slider("Context budget (tokens)", 500, 4000, CONTEXT_TOKENS, 250)
    model = st.text_input("Answering model", DEFAULT_MODEL)
    check_model = st.text_input("Derivation checking model", CHECK_MODEL)
    rendered = st.toggle("Render math", value=True)
    st.caption("Source: G. Date, arXiv:2207.02243. Passages are shown for local use only.")

tab_search, tab_check = st.tabs(["Search and ask", "Check a derivation"])
with tab_search:
    search_tab(budget, model, rendered)
with tab_check:
    derivation_tab(check_model)
