"""QFT-RAG demo.  Run from the repo root:

    uv run streamlit run app/streamlit_app.py

Needs the rebuilt data (data/processed, see README) and, for answers and the
derivation checker, a running Ollama server.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Streamlit puts app/ on sys.path, not the repo root; the imports below need the root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Once the embedding model is downloaded, load it from the local cache only. Otherwise
# every start asks huggingface.co for updates and waits (or hangs) on a slow network.
# Must be set before Hugging Face libraries are imported; a fresh machine still downloads.
_HF_HUB = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
if all((_HF_HUB / f"models--nomic-ai--{m}").exists() for m in ("nomic-embed-text-v1.5", "nomic-bert-2048")):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import streamlit as st  # noqa: E402

from app import core  # noqa: E402
from app.core import DENSE_MODES, MODES, STRATEGIES, STRATEGY_INFO, build_retriever  # noqa: E402
from src.rag.answer import Answerer  # noqa: E402
from src.rag.derivation import check_derivation  # noqa: E402
from src.rag.llm import OllamaLLM  # noqa: E402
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
    show_source = st.checkbox("Show LaTeX source", help="Show passages as raw LaTeX instead of rendered math.")

    st.header("Language model")
    models = core.ollama_models()
    model = None
    if models is None:
        st.error("Ollama is not running. Start the Ollama app (or `ollama serve`), then reload the page.")
    elif not models:
        st.error(f"Ollama has no models installed. Run `ollama pull {core.DEFAULT_MODEL}`.")
    else:
        model = st.selectbox("Model", models, index=models.index(core.pick_model(models)),
                             help=f"Used for answers and derivation checks. {core.DEFAULT_MODEL} fits in 8 GB "
                                  "of RAM; larger models answer better but slower.")

EXAMPLES = [
    "What does Noether's theorem say?",
    "How is the Feynman propagator defined?",
    r"(\Box - m^2)\phi = 0",
    "Ward identity in QED",
]


# ---------------------------------------------------------------- display helpers

def render_passage(text: str) -> None:
    """Draw a chunk: prose as markdown, display math with KaTeX, the rest raw."""
    if show_source:
        st.code(text, language="latex")
        return
    for seg in core.segments(text):
        if not seg.renderable:
            st.code(seg.content, language="latex")
        elif seg.kind == "math":
            st.latex(seg.content)
        else:
            st.markdown(seg.content)


def chunk_facts(c) -> str:
    facts = [f"`{c.chunk_id}`", c.chunk_type, f"Final.tex L{c.line_start}\u2013{c.line_end}", f"{c.n_tokens} tokens"]
    if c.cut_equation_ids:
        facts.append(f"cuts {len(c.cut_equation_ids)} equation(s)")
    return " \u00b7 ".join(facts)


def render_hit(row: core.BudgetRow, expanded: bool) -> None:
    h, c = row.hit, row.hit.chunk
    with st.container(border=True):
        head, score = st.columns([5, 1])
        head.markdown(f"**#{h.rank}** \u00a0 {core.heading(c.header_path)}")
        score.markdown(f"score **{h.score:.3f}**")
        st.caption(chunk_facts(c) + ("" if row.within_budget else " \u00b7 **beyond the token budget**"))
        if h.signals:  # hybrid only: normalized per-signal scores
            for col, name in zip(st.columns(len(core.SIGNALS)), core.SIGNALS):
                v = h.signals.get(name)
                col.progress(min(max(v or 0.0, 0.0), 1.0), text=f"{name} {v:.2f}" if v is not None else f"{name} \u2013")
        if h.parent is not None:
            st.caption(f"Parent ({h.parent.chunk_type}): {core.heading(h.parent.header_path)}, "
                       f"L{h.parent.line_start}\u2013{h.parent.line_end}, {h.parent.n_tokens} tokens")
        with st.expander("Passage", expanded=expanded):
            render_passage(c.text)


def render_compare_card(row: core.CompareRow) -> None:
    h = row.hit
    with st.container(border=True):
        st.markdown(f"**{row.strategy}** \u00a0 <small>{STRATEGY_INFO[row.strategy]}</small>",
                    unsafe_allow_html=True)
        if h is None:
            st.caption("No result.")
            return
        c = h.chunk
        st.markdown(core.heading(c.header_path))
        st.caption(chunk_facts(c) + f" \u00b7 score {h.score:.3f}")
        with st.expander("Passage"):
            render_passage(c.text)


def render_answer(a, n_sources: int) -> None:
    """The answer, a grounded / not grounded badge, and the numbered sources."""
    if a.refused:
        st.info("**Not found in the notes.** The model found no support for an answer in the retrieved sources.")
    else:
        st.markdown(core.mark_citations(a.text, n_sources))
    if a.grounded:
        st.success("**Grounded:** every sentence cites a source that exists." if not a.refused
                   else "**Grounded:** the refusal is the expected answer when the sources do not cover a question.")
    else:
        problems = []
        if not a.cited:
            problems.append("no citations")
        if a.invalid_citations:
            problems.append("cites sources that do not exist: " + ", ".join(f"[{n}]" for n in a.invalid_citations))
        if a.uncited_sentences:
            problems.append(f"{len(a.uncited_sentences)} sentence(s) without a citation")
        st.error("**Not grounded:** " + "; ".join(problems) + ".")
        for sent in a.uncited_sentences:
            st.caption(f"Uncited: {sent}")
    st.caption("The check is mechanical: it confirms each citation exists, not that the source supports the "
               "sentence. Compare with the sources below. The demo also reads [1, 2] as [1][2]; the evaluation "
               "in results.md accepts only [1][2].")

    st.markdown(f"**Sources** ({len(a.sources)}, {sum(s.tokens for s in a.sources)} tokens; "
                "\u2605 = cited)")
    for src in a.sources:
        star = "\u2605 " if src.n in a.cited else ""
        label = f"{star}[{src.n}] {core.heading(src.header)} \u00b7 L{src.lines[0]}\u2013{src.lines[1]} \u00b7 {src.tokens} tokens"
        with st.expander(label):
            render_passage(src.text)


VERDICT_ICON = {"correct": "\u2705", "incorrect": "\u274c", "unknown": "\u2754"}


def render_derivation(steps: list[str], result, baseline: bool, model: str, example: dict | None) -> None:
    kind = core.verdict_kind(result)
    n_src = len(result.sources)
    summary = core.mark_citations(result.explanation, n_src)
    {"wrong": st.error, "correct": st.success, "unknown": st.warning}[kind](summary)
    st.caption(f"{model}, {'no retrieval (baseline)' if baseline else f'{n_src} sources from the notes'}. "
               "Verdicts are the model's judgement, not a proof. Citations are checked to exist, not to support "
               "the claim; unknown means the model could not decide or its answer was rejected.")

    for v in result.per_step_verdicts:
        with st.container(border=True):
            st.markdown(f"{VERDICT_ICON.get(v.verdict, '')} **Step {v.step_number}** \u00a0 "
                        f"{core.step_markdown(steps[v.step_number - 1])}")
            st.markdown(core.mark_citations(v.explanation, n_src))
            notes = []
            if not baseline and not v.grounded:
                notes.append("not grounded" + (f": {len(v.uncited_sentences)} uncited sentence(s)"
                                               if v.uncited_sentences else ""))
            if v.invalid_citations:
                notes.append("cited unavailable sources " + ", ".join(f"[{n}]" for n in v.invalid_citations))
            if notes:
                st.caption("; ".join(notes))
            if v.raw_response:
                with st.expander("Raw model response"):
                    st.code(v.raw_response, language="json")

    if result.sources:
        st.markdown(f"**Sources** ({n_src})")
        for src in result.sources:
            with st.expander(f"[{src.n}] {core.heading(src.header)} \u00b7 L{src.lines[0]}\u2013{src.lines[1]}"):
                render_passage(src.text)

    if example:
        with st.expander("Benchmark label for this example (draft, not yet reviewed)"):
            if example["is_correct"]:
                st.markdown("Expected: **correct derivation**.")
            else:
                st.markdown(f"Expected: **step {example['wrong_step']} is wrong** ({example['error_type']}).")
            st.markdown(core.step_markdown(example.get("explanation", "")))


# ---------------------------------------------------------------- page

st.title("QFT-RAG")
st.caption("Hybrid retrieval over G. Date, *Lectures on Introduction to Quantum Field Theory* (arXiv:2207.02243).")

try:
    retriever = get_retriever(strategy)
except FileNotFoundError as exc:
    st.error(f"Missing data: {exc}. Rebuild data/processed with the commands in the README.")
    st.stop()

st.caption(f"Index `{strategy}`: {len(retriever.chunks):,} chunks.")

if "query" not in st.session_state:
    st.session_state.query = EXAMPLES[0]
st.text_input("Question or LaTeX", key="query",
              help="Plain English, LaTeX, or both. Math in the query switches on the symbol signal.")
for col, ex in zip(st.columns(len(EXAMPLES)), EXAMPLES):
    col.button(ex, width="stretch", on_click=lambda ex=ex: st.session_state.update(query=ex))
query = st.session_state.query

tab_search, tab_compare, tab_answer, tab_derivation = st.tabs(
    ["Search", "Compare chunkers", "Answer", "Check a derivation"])

with tab_search:
    try:
        hits = core.search(retriever, query, k=k, mode=mode, dense_mode=dense_mode)
    except ValueError as exc:
        st.error(str(exc))
        hits = []
    if not query.strip():
        st.info("Type a question above.")
    elif not hits:
        st.warning("No results.")
    else:
        rows = core.with_budget(hits, budget)
        n_in = sum(r.within_budget for r in rows)
        st.caption(f"{mode} search" + (f", dense mode {dense_mode}" if mode in ("hybrid", "rrf", "dense") else "")
                   + f". A reader with {budget} tokens reaches the first {n_in} of {len(rows)} results.")
        for i, row in enumerate(rows):
            render_hit(row, expanded=(i == 0))
with tab_compare:
    st.caption("The same query and search settings for all five chunkers; only the way the notes were "
               "split differs. (The chunker selected in the sidebar is ignored here.)")
    if not st.session_state.get("compare_on"):
        # Loading all five indexes takes a while the first time, so only on request.
        st.button("Compare all five chunkers", type="primary",
                  on_click=lambda: st.session_state.update(compare_on=True))
    elif not query.strip():
        st.info("Type a question above.")
    else:
        with st.spinner("Searching all five indexes..."):
            rows = core.compare({s: get_retriever(s) for s in STRATEGIES}, query, mode=mode, dense_mode=dense_mode)
        found = [r for r in rows if r.hit]
        table = []
        for r in rows:
            c = r.hit.chunk if r.hit else None
            agrees = [o.strategy for o in found if r.hit and o is not r and core.shared_lines(r.hit, o.hit)]
            table.append({
                "chunker": r.strategy,
                "chunks in index": r.n_chunks,
                "top hit": core.heading(c.header_path).split(" > ")[-1] if c else "\u2013",
                "lines": f"{c.line_start}\u2013{c.line_end}" if c else "\u2013",
                "tokens": c.n_tokens if c else None,
                f"fits {budget}-token budget": (c.n_tokens <= budget) if c else None,
                "cut equations": len(c.cut_equation_ids) if c else None,
                "same lines as": ", ".join(agrees) or "\u2013",
            })
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption("Bigger chunks contain the answer more often but cost more reading, which is why the project "
                   "also scores hits within a token budget. The hierarchical index mixes section, derivation and "
                   "leaf chunks, so its top hit can be a whole section.")
        for r in rows:
            render_compare_card(r)
with tab_answer:
    if model is None:
        st.warning("Answering needs a running Ollama server with a model (see the sidebar).")
    else:
        st.caption(f"Answers come only from the notes: chunker `{strategy}` (sidebar), hybrid search with full "
                   f"dense vectors (fixed in the answer pipeline), up to {budget} tokens of sources.")
        settings = (query, strategy, model, budget)
        if st.button("Answer", type="primary", disabled=not query.strip()):
            with st.spinner(f"Asking {model}... (about 30 s on a laptop)"):
                try:
                    a = core.accept_citation_lists(
                        Answerer(retriever, OllamaLLM(model, timeout=300), budget).ask(query))
                except Exception as exc:  # network, timeout, model errors: show, don't crash the page
                    st.error(f"The model call failed: {exc}")
                else:
                    st.session_state.answer = (settings, a)
        if "answer" in st.session_state:
            asked, a = st.session_state.answer
            if asked != settings:
                st.caption(f"Answer to an earlier question or settings: \u201c{asked[0]}\u201d "
                           f"({asked[1]}, {asked[2]}, {asked[3]} tokens). Press Answer to update.")
            render_answer(a, len(a.sources))
with tab_derivation:
    st.caption("Enter a derivation, one step per line. Each step is checked against passages retrieved from "
               "the notes (recursive chunks, hybrid search, as the checker requires), and the first wrong step "
               "is reported.")
    examples = core.load_examples()
    by_label = {f"{e['id']}: {e['title']}": e for e in examples}

    def load_example():
        e = by_label.get(st.session_state.deriv_example)
        # "(write your own)" clears the fields instead of keeping the last example.
        st.session_state.deriv_steps = "\n".join(e["steps"]) if e else ""
        st.session_state.deriv_topic = core.example_topic(e) if e else ""

    st.selectbox("Start from an example", ["(write your own)"] + list(by_label), key="deriv_example",
                 on_change=load_example, help="The team's benchmark derivations; about half contain a planted error.")
    st.text_input("Topic", key="deriv_topic", placeholder=core.DEFAULT_TOPIC,
                  help="Added to every retrieval query to find the right part of the notes.")
    st.text_area("Steps (one per line, LaTeX allowed)", key="deriv_steps", height=180,
                 placeholder="S[\\phi]=\\int d^4x\\,[-\\tfrac12\\partial_\\mu\\phi\\partial^\\mu\\phi-\\tfrac12m^2\\phi^2]\n"
                             "\\delta S=\\int d^4x\\,(\\Box\\phi-m^2\\phi)\\delta\\phi\n(\\Box-m^2)\\phi=0")
    steps = core.parse_steps(st.session_state.get("deriv_steps") or "")
    topic = (st.session_state.get("deriv_topic") or "").strip() or core.DEFAULT_TOPIC
    baseline = st.checkbox("Without retrieval (baseline)",
                           help="Let the model judge from its own knowledge, with no sources. The evaluation "
                                "compares both conditions.")

    if steps:
        with st.expander(f"Preview ({len(steps)} step{'s' if len(steps) != 1 else ''})"):
            for i, step in enumerate(steps, 1):
                st.markdown(f"**{i}.** {core.step_markdown(step)}")

    if model is None:
        st.warning("Checking needs a running Ollama server with a model (see the sidebar).")
    elif st.button("Check derivation", type="primary", disabled=not steps):
        st.caption(f"One model call per step; with {model} on a laptop this takes about a minute per step.")
        bar = st.progress(0.0, text="Retrieving evidence...")

        def tick(n):
            bar.progress((n - 1) / len(steps), text=f"Checking step {n} of {len(steps)} with {model}...")

        try:
            llm = core.ProgressLLM(OllamaLLM(model, timeout=300, max_output_tokens=2048), tick)
            result = check_derivation(steps, None if baseline else get_retriever("recursive"), llm,
                                      topic=topic, use_retrieval=not baseline)
        except Exception as exc:  # network, timeout, model errors: show, don't crash the page
            bar.empty()
            st.error(f"The check failed: {exc}")
        else:
            bar.empty()
            st.session_state.derivation = (steps, topic, baseline, model, result,
                                           by_label.get(st.session_state.deriv_example))

    if "derivation" in st.session_state:
        d_steps, d_topic, d_base, d_model, result, example = st.session_state.derivation
        if d_steps != steps:
            st.caption("Result for an earlier derivation. Press Check derivation to update.")
        render_derivation(d_steps, result, d_base, d_model, example)
