"""Demo logic without Streamlit, so it can be tested with fakes.

The Streamlit page (streamlit_app.py) only wires inputs to these functions and
draws the results. Nothing here loads a model on import: the embedder and the
retrievers are built by the caller (and cached there).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from src.retrieval.dense import DenseIndex, Embedder
from src.retrieval.hybrid import Hit, Retriever

ROOT = Path(__file__).resolve().parents[1]

# Order shown in the UI: recursive first (default for answering), proposed methods last.
STRATEGIES = ["recursive", "fixed", "section", "equation", "hierarchical"]
MODES = ["hybrid", "rrf", "bm25", "dense", "symbol"]
DENSE_MODES = ["full", "funnel", "short"]
SIGNALS = ["dense", "bm25", "symbol"]

STRATEGY_INFO = {
    "recursive": "Baseline: split on paragraphs/lines, merge to 256 tokens (RAG-library default).",
    "fixed": "Baseline: 256-token windows with 32 overlap, structure-blind.",
    "section": "Baseline: one chunk per section.",
    "equation": "Proposed: equations atomic, grouped, with surrounding sentences.",
    "hierarchical": "Proposed: section > derivation > leaf, all levels in one index.",
}


def build_retriever(strategy: str, embedder: Embedder | None) -> Retriever:
    """Load one chunk file and its indexes. Dense uses the cached embeddings."""
    r = Retriever(strategy)
    if embedder is not None:
        r.dense = DenseIndex(r.chunks, embedder, strategy)
    return r


# ---------------------------------------------------------------- search

def search(r: Retriever, query: str, k: int = 5, mode: str = "hybrid",
           dense_mode: str = "full", weights: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> list[Hit]:
    if not query.strip():
        return []
    if mode == "dense" and r.dense is None:
        raise ValueError("Dense search needs the embedding model.")
    return r.retrieve(query, k=k, mode=mode, dense_mode=dense_mode, weights=weights, with_parent=True)


@dataclass
class BudgetRow:
    hit: Hit
    cumulative_tokens: int
    within_budget: bool


def with_budget(hits: list[Hit], budget: int) -> list[BudgetRow]:
    """Mark which ranked chunks a reader with `budget` tokens gets to see.

    Mirrors the evaluation's budget view: chunks are read in rank order; the
    chunk that crosses the budget is still (partly) read, later ones are not.
    """
    rows, total = [], 0
    for h in hits:
        within = total < budget
        total += h.chunk.n_tokens
        rows.append(BudgetRow(h, total, within))
    return rows


@dataclass
class CompareRow:
    strategy: str
    hit: Hit | None
    n_chunks: int


def compare(retrievers: dict[str, Retriever], query: str, mode: str = "hybrid",
            dense_mode: str = "full") -> list[CompareRow]:
    """Run one query through every chunker and keep each one's top hit.

    Every retriever gets the same query and settings, so the only difference
    between rows is how the notes were split.
    """
    rows = []
    for s, r in retrievers.items():
        hits = search(r, query, k=1, mode=mode, dense_mode=dense_mode)
        rows.append(CompareRow(s, hits[0] if hits else None, len(r.chunks)))
    return rows


def shared_lines(a: Hit, b: Hit) -> bool:
    """Do two hits cover overlapping lines of Final.tex?"""
    return a.chunk.line_start <= b.chunk.line_end and b.chunk.line_start <= a.chunk.line_end


# ---------------------------------------------------------------- LaTeX display

@dataclass
class Segment:
    kind: str             # "text" | "math"
    content: str          # text: markdown with inline $...$; math: KaTeX source, or raw LaTeX if not renderable
    renderable: bool = True


# Display-math environments the chunkers write (see chunking/base.flatten).
_DISPLAY = re.compile(
    r"\\begin\{(equation\*?|eqnarray\*?|align\*?|gather\*?|multline\*?|array)\}(.*?)\\end\{\1\}"
    r"|(?<!\\)\\\[(.*?)(?<!\\)\\\]",
    re.DOTALL,
)
# Things KaTeX cannot draw at all (Date's Feynman diagrams are TikZ).
_UNRENDERABLE = re.compile(
    r"\\begin\{(tikzpicture|feynman|picture|figure|table|tabular)\}|\\(diagram|vertex|draw)\b")
# Date's own macros (Final.tex preamble) mapped to KaTeX equivalents.
_MACROS = [
    (re.compile(r"\\[Cc]ase\{"), r"\\tfrac{"),
    (re.compile(r"\\dsl\b"), r"\\not"),               # Dirac slash: \dsl{k} -> \not{k}
    (re.compile(r"\\circled\b"), r"\\textcircled"),   # TikZ macro in Date's preamble
    (re.compile(r"\\(em|it|bf|rm)\b\s*"), ""),          # old font switches inside \mbox{...}
    (re.compile(r"\\lP\b"), r"\\ell_{\\mathrm P}"),
    (re.compile(r"\\cal\b"), r"\\mathcal"),
    (re.compile(r"\\mbox\b"), r"\\text"),
    (re.compile(r"\\cite\{[^{}]*\}"), "[ref]"),
    (re.compile(r"(?<!\\)\\\n"), "~\n"),               # backslash-newline is a control space in TeX
]
_DROP = re.compile(r"\\label\{[^{}]*\}|\\nonumber\b|\\notag\b")
# Half an equation, left over where fixed/recursive chunking cut one.
_ENVS = r"(?:equation|eqnarray|align|gather|multline|array)\*?"
_CUT_END = re.compile(r"\\end\{" + _ENVS + r"\}|(?<!\\)\\\]")
_CUT_BEGIN = re.compile(r"\\begin\{" + _ENVS + r"\}|(?<!\\)\\\[")


def _drop_second_ampersand(row: str) -> str:
    """eqnarray rows are `lhs & op & rhs`; aligned wants `lhs &op rhs`.

    Only ampersands at the row's top level count, not those inside braces or a
    nested environment such as an array.
    """
    out, depth, env, seen, i = [], 0, 0, 0, 0
    while i < len(row):
        if row.startswith("\\begin{", i):
            env += 1
        elif row.startswith("\\end{", i):
            env -= 1
        ch = row[i]
        if ch == "\\" and i + 1 < len(row):  # escaped character such as \& or \{
            out.append(row[i:i + 2])
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif ch == "&" and depth == 0 and env == 0:
            seen += 1
            if seen == 2:
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _split_rows(body: str) -> list[str]:
    """Split on row breaks (\\\\) at brace depth 0 only."""
    rows, depth, start, i = [], 0, 0, 0
    while i < len(body):
        if body.startswith("\\\\", i) and depth == 0:
            rows.append(body[start:i])
            i += 2
            start = i
            continue
        if body[i] == "\\":  # skip escaped character (\{ \} \&)
            i += 2
            continue
        depth += {"{": 1, "}": -1}.get(body[i], 0)
        i += 1
    rows.append(body[start:])
    return rows


def to_katex(env: str, body: str) -> str | None:
    """Convert one display-math block to something st.latex can draw, or None."""
    if _UNRENDERABLE.search(body):
        return None
    body = _DROP.sub("", body)
    for pat, rep in _MACROS:
        body = pat.sub(rep, body)
    base = env.rstrip("*")
    if base == "eqnarray":
        rows = _split_rows(body)
        body = "\\begin{aligned}" + "\\\\".join(_drop_second_ampersand(r) for r in rows) + "\\end{aligned}"
    elif base in ("align", "multline"):
        body = "\\begin{aligned}" + body + "\\end{aligned}"
    elif base == "gather":
        body = "\\begin{gathered}" + body + "\\end{gathered}"
    elif base == "array":
        body = "\\begin{array}" + body + "\\end{array}"
    body = body.strip()
    depth = _brace_depth(body)
    if depth < 0:
        return None
    return (body + "}" * depth) or None  # a few source equations lose a closing brace


def _brace_depth(s: str) -> int:
    """Unclosed { minus }, ignoring escaped braces. Negative if a } has no partner."""
    depth, i = 0, 0
    while i < len(s):
        if s[i] == "\\":
            i += 2
            continue
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth < 0:
                return -1
        i += 1
    return depth


def _prose(text: str) -> str:
    """Prose with inline $...$ for st.markdown: drop LaTeX-only markup, keep the math."""
    text = _DROP.sub("", text)
    text = re.sub(r"\\(emph|textit|textbf|text)\{([^{}]*)\}", r"\2", text)
    text = re.sub(r"\\(cite|ref|eqref)\{[^{}]*\}", "[ref]", text)
    text = re.sub(r"(?<!\\)~", " ", text)
    text = text.replace("``", "\u201c").replace("''", "\u201d")
    # Markdown would turn these into lists, quotes or headings at line starts.
    text = re.sub(r"^(\s*)([#>*+-])", r"\1\\\2", text, flags=re.MULTILINE)
    return text.strip()


def heading(path: str) -> str:
    """A header_path for display: LaTeX quotes and ties replaced, inline math kept."""
    return re.sub(r"(?<!\\)~", " ", path).replace("``", "\u201c").replace("''", "\u201d")


def segments(text: str) -> list[Segment]:
    """Split a chunk into prose and display-math pieces for rendering."""
    def prose_or_raw(piece: str) -> list[Segment]:
        """Prose, except the half equation where a chunk boundary cut one: that stays raw.

        A chunk can start inside an equation (text up to an \\end{...} is a tail)
        or stop inside one (text from a \\begin{...} on is a head).
        """
        segs = []
        tail = list(_CUT_END.finditer(piece))
        if tail:
            segs.append(Segment("math", piece[:tail[-1].end()].strip(), False))
            piece = piece[tail[-1].end():]
        head = _CUT_BEGIN.search(piece)
        rest = piece[head.start():] if head else ""
        piece = piece[:head.start()] if head else piece
        if piece.strip():
            segs.append(Segment("text", _prose(piece)))
        if rest.strip():
            segs.append(Segment("math", rest.strip(), False))
        return segs

    out, pos = [], 0
    for m in _DISPLAY.finditer(text):
        if text[pos:m.start()].strip():
            out.extend(prose_or_raw(text[pos:m.start()]))
        env, body = (m.group(1), m.group(2)) if m.group(1) else ("equation", m.group(3))
        k = to_katex(env, body)
        out.append(Segment("math", k) if k else Segment("math", m.group(0), False))
        pos = m.end()
    if text[pos:].strip():
        out.extend(prose_or_raw(text[pos:]))
    if any(s.kind == "text" and _UNRENDERABLE.search(s.content) for s in out):
        # A diagram outside any math environment: show the whole chunk raw.
        return [Segment("text", text, False)]
    return out
