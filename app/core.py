"""Demo logic without Streamlit, so it can be tested with fakes.

The Streamlit page (streamlit_app.py) only wires inputs to these functions and
draws the results. Nothing here loads a model on import: the embedder and the
retrievers are built by the caller (and cached there).
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from src.rag.answer import Answer, verify
from src.rag.llm import LLM, OLLAMA_URL
from src.retrieval.dense import DenseIndex, Embedder
from src.retrieval.hybrid import Hit, Retriever

ROOT = Path(__file__).resolve().parents[1]
DERIVATIONS = ROOT / "data/benchmark/derivations.json"

# Order shown in the UI: recursive first (default for answering), proposed methods last.
STRATEGIES = ["recursive", "fixed", "section", "equation", "hierarchical"]
MODES = ["hybrid", "rrf", "bm25", "dense", "symbol"]
DENSE_MODES = ["full", "funnel", "short"]
SIGNALS = ["dense", "bm25", "symbol"]
DEFAULT_MODEL = "llama3.2:3b"  # fits in 8 GB RAM; the code-wide default granite4.2:8b needs more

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

def search(r: Retriever, query: str, k: int = 5, mode: str = "hybrid", dense_mode: str = "full") -> list[Hit]:
    if not query.strip():
        return []
    if mode == "dense" and r.dense is None:
        raise ValueError("Dense search needs the embedding model.")
    return r.retrieve(query, k=k, mode=mode, dense_mode=dense_mode, with_parent=True)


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


# ---------------------------------------------------------------- LaTeX display
# Streamlit draws math with KaTeX, which knows only part of LaTeX. These helpers
# turn a chunk's raw LaTeX into prose (markdown with inline $...$) and display
# math KaTeX can draw; anything else is shown raw rather than as a KaTeX error.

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
# Macros from Date's preamble (and \slashed from the team's steps) mapped to KaTeX equivalents.
_MACROS = [
    (re.compile(r"\\[Cc]ase\{"), r"\\tfrac{"),
    (re.compile(r"\\(dsl|slashed)\b"), r"\\not"),     # Dirac slash
    (re.compile(r"\\circled\b"), r"\\textcircled"),
    (re.compile(r"\\cross\b"), r"\\bar"),             # Date's slashed letter (like hbar); bar is close
    (re.compile(r"\\lP\b"), r"\\ell_{\\mathrm P}"),
    (re.compile(r"\\cal\b"), r"\\mathcal"),
    (re.compile(r"\\mbox\b"), r"\\text"),
    (re.compile(r"\\cite\{[^{}]*\}"), "[ref]"),
    (re.compile(r"\\hfill\b"), ""),
    (re.compile(r"(?<!\\)\\\n"), "~\n"),               # backslash-newline is a control space in TeX
]
_DROP = re.compile(r"\\label\{[^{}]*\}|\\nonumber\b|\\notag\b")
# Old-style font switches, {\em words}: unwrapped in prose and math alike.
_FONT_SWITCH = re.compile(r"\{\\(?:em|it|bf|sl|rm|sc)\b\s*")
# Text-formatting commands, unwrapped in prose only (\text is needed inside math).
_TEXT_COMMAND = re.compile(r"\\(?:emph|textit|textbf|text|underline)\{")
# Half an equation, left over where fixed/recursive chunking cut one.
_ENVS = r"(?:equation|eqnarray|align|gather|multline|array)\*?"
_CUT_END = re.compile(r"\\end\{" + _ENVS + r"\}|(?<!\\)\\\]")
_CUT_BEGIN = re.compile(r"\\begin\{" + _ENVS + r"\}|(?<!\\)\\\[")
_DOLLAR = r"(?<!\\)\$"


def _tokens(s: str):
    """Yield (index, token, depth): an escaped pair like \\{ or \\\\ is one token;
    depth is the brace depth before the token. Shared by the brace-aware helpers."""
    depth, i = 0, 0
    while i < len(s):
        tok = s[i:i + 2] if s[i] == "\\" else s[i]
        yield i, tok, depth
        depth += {"{": 1, "}": -1}.get(tok, 0)
        i += len(tok)


def _balanced(s: str) -> bool:
    """Every { has its } (escaped braces ignored)."""
    depth = 0
    for _, tok, _ in _tokens(s):
        depth += {"{": 1, "}": -1}.get(tok, 0)
        if depth < 0:
            return False
    return depth == 0


def _unwrap(text: str, opener: re.Pattern) -> str:
    """Replace each `opener ... }` group by its content, matching nested braces.

    If a chunk boundary cut the group, the opener is dropped and the rest kept.
    """
    out, pos = [], 0
    for m in opener.finditer(text):
        if m.start() < pos:
            continue  # inside a group already handled
        end = next((m.end() + i for i, tok, d in _tokens(text[m.end():]) if tok == "}" and d == 0), None)
        inner = text[m.end():end] if end is not None else text[m.end():]
        out.append(text[pos:m.start()] + _unwrap(inner, opener))
        pos = end + 1 if end is not None else len(text)
    return "".join(out) + text[pos:]


def _eqnarray_to_aligned(body: str) -> str:
    """eqnarray rows are `lhs & op & rhs`; aligned wants `lhs &op rhs`.

    Rows split at top-level \\\\ only, and only a row's top-level ampersands
    count (not those inside braces or a nested environment such as an array).
    """
    rows, row, env, amps = [], [], 0, 0
    for i, tok, depth in _tokens(body):
        if body.startswith("\\begin{", i):
            env += 1
        elif body.startswith("\\end{", i):
            env -= 1
        if tok == "\\\\" and depth == 0 and env == 0:
            rows.append("".join(row))
            row, amps = [], 0
            continue
        if tok == "&" and depth == 0 and env == 0:
            amps += 1
            if amps == 2:
                continue
        row.append(tok)
    rows.append("".join(row))
    return "\\begin{aligned}" + "\\\\".join(rows) + "\\end{aligned}"


def _katex_macros(body: str) -> str:
    body = _unwrap(_DROP.sub("", body), _FONT_SWITCH)
    for pat, rep in _MACROS:
        body = pat.sub(rep, body)
    return body


def to_katex(env: str, body: str) -> str | None:
    """Convert one display-math block to something st.latex can draw, or None."""
    if _UNRENDERABLE.search(body):
        return None
    body = _katex_macros(body)
    base = env.rstrip("*")
    if base == "eqnarray":
        body = _eqnarray_to_aligned(body)
    elif base in ("align", "multline"):
        body = "\\begin{aligned}" + body + "\\end{aligned}"
    elif base == "gather":
        body = "\\begin{gathered}" + body + "\\end{gathered}"
    elif base == "array":
        body = "\\begin{array}" + body + "\\end{array}"
    body = body.strip()
    return body if body and _balanced(body) else None  # a few source equations lose a brace


def _escape_stray_dollar(text: str) -> str:
    """A chunk boundary can cut an inline formula, leaving one unpaired $: escape it.

    Heuristic: if the text before the first $ looks like math, the chunk starts
    inside a formula and that $ is the stray one; otherwise the chunk ends inside one.
    """
    marks = [m.start() for m in re.finditer(_DOLLAR, text)]
    if len(marks) % 2 == 0:
        return text
    stray = marks[0] if re.search(r"[\\^_{}=]", text[:marks[0]]) else marks[-1]
    return text[:stray] + "\\" + text[stray:]


def fix_inline_math(text: str) -> str:
    """Make each $...$ drawable: Date's macros translated, unbalanced ones shown as text.

    Newlines inside a formula become spaces: they mean nothing in TeX, but markdown
    reads a continuation line such as "- m^2" as a list item and tears the formula apart.
    A trailing control space ("\\ " before the closing $) is dropped: the markdown math
    parser trims the space and KaTeX then fails on the lone backslash.
    """
    def fix(m: re.Match) -> str:
        body = re.sub(r"\s*\n\s*", " ", _katex_macros(m.group(1))).strip()
        body = re.sub(r"(?<!\\)\\$", "", body).rstrip()
        return "$" + body + "$" if _balanced(body) else "\\$" + m.group(1) + "\\$"
    return re.sub(_DOLLAR + r"(.+?)" + _DOLLAR, fix, _escape_stray_dollar(text), flags=re.DOTALL)


def _prose(text: str) -> str:
    """Prose with inline $...$ for st.markdown: drop LaTeX-only markup, keep the math."""
    text = _unwrap(_unwrap(_DROP.sub("", text), _FONT_SWITCH), _TEXT_COMMAND)
    text = re.sub(r"\\(cite|ref|eqref)\{[^{}]*\}", "[ref]", text)
    text = re.sub(r"(?<!\\)~", " ", text)
    text = text.replace("``", "\u201c").replace("''", "\u201d")
    # Markdown would turn these into lists, quotes or headings at line starts;
    # escape them outside inline math only (inside, "\-" would break the formula).
    parts = re.split("(" + _DOLLAR + ".+?" + _DOLLAR + ")", _escape_stray_dollar(text), flags=re.DOTALL)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"^(\s*)([#>*+-])", r"\1\\\2", parts[i], flags=re.MULTILINE)
    return fix_inline_math("".join(parts)).strip()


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


# ---------------------------------------------------------------- answering (Ollama)

def ollama_models(url: str = OLLAMA_URL, timeout: float = 2.0) -> list[str] | None:
    """Installed model names, or None if the Ollama server is not reachable."""
    try:
        with urllib.request.urlopen(f"{url}/api/tags", timeout=timeout) as resp:
            data = json.loads(resp.read())
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return sorted(m["name"] for m in data.get("models", []))


def pick_model(models: list[str]) -> str:
    """Prefer the 8 GB-friendly default, else the first installed model."""
    if DEFAULT_MODEL in models:
        return DEFAULT_MODEL
    return models[0] if models else DEFAULT_MODEL


def mark_citations(text: str, n_sources: int) -> str:
    """Bold valid citations like [2]; strike citations to sources that do not exist.

    A run such as [1][2] is bolded as one group, since "**[1]****[2]**" is not
    reliable markdown. Inline math gets the same macro fixes as the passages.
    """
    def rep(m: re.Match) -> str:
        nums = [int(n) for n in re.findall(r"\d+", m.group(0))]
        if all(1 <= n <= n_sources for n in nums):
            return "**" + m.group(0) + "**"
        return " ".join(f"**[{n}]**" if 1 <= n <= n_sources else f"~~[{n}]~~" for n in nums)
    return re.sub(r"(?:\[\d+\])+", rep, fix_inline_math(text))


_CITATION_LIST = re.compile(r"\[(\d+(?:\s*,\s*\d+)+)\]")


def split_citation_lists(text: str) -> str:
    """Rewrite "[1, 6]" as "[1][6]", the citation format the answer prompt asks for."""
    return _CITATION_LIST.sub(lambda m: "".join(f"[{n}]" for n in re.findall(r"\d+", m.group(1))), text)


def accept_citation_lists(a: Answer) -> Answer:
    """Re-check an answer with "[1, 6]" read as "[1][6]".

    Small models often write citations as a list instead of the format the prompt asks
    for, and the mechanical check in src/rag/answer.py then finds no citation at all.
    The demo is lenient about this; the evaluation in results.md keeps the strict check.
    """
    text = split_citation_lists(a.text)
    if text == a.text:
        return a
    cited, invalid, uncited, refused = verify(text, len(a.sources))
    return replace(a, text=text, cited=cited, invalid_citations=invalid, uncited_sentences=uncited,
                   refused=refused)


# ---------------------------------------------------------------- derivation checker

DEFAULT_TOPIC = "Quantum field theory"


def parse_steps(text: str) -> list[str]:
    """One step per non-empty line; a leading "1." or "2)" numbering is dropped."""
    steps = []
    for line in text.splitlines():
        line = re.sub(r"^\s*\d+\s*[.)]\s*", "", line).strip()
        if line:
            steps.append(line)
    return steps


def load_examples(path: Path = DERIVATIONS) -> list[dict]:
    """The team's benchmark derivations (written in their own words, safe to show)."""
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def example_topic(example: dict) -> str:
    """The topic string the derivation evaluation passes for an example."""
    return f"{example['title']} (section {example['topic_section']})"


# The checker's model answers in JSON and often writes LaTeX with single backslashes,
# so json.loads turns \frac, \theta, \beta, \rho into control characters ("rac", " heta").
_JSON_ESCAPES = {"\f": "\\f", "\t": "\\t", "\b": "\\b", "\r": "\\r"}
# \n is also a real line break; restore it only before the TeX commands it most likely was.
_LOST_N = re.compile(r"\n(?=(?:abla|eq|ot|u|i|e|orm|ewline|onumber)(?![A-Za-z]))")


def repair_json_escapes(text: str) -> str:
    """Undo JSON escapes that ate the backslash of a LaTeX command in a model explanation."""
    for ch, rep in _JSON_ESCAPES.items():
        text = text.replace(ch, rep)
    return _LOST_N.sub(r"\\n", text)


class ProgressLLM(LLM):
    """Wraps an LLM and reports each call, so the page can show "step i of n"."""

    def __init__(self, inner: LLM, on_call: Callable[[int], None]):
        self.inner, self.on_call, self.calls = inner, on_call, 0

    def _tick(self) -> None:
        self.calls += 1
        self.on_call(self.calls)

    def chat(self, system: str, user: str) -> str:
        self._tick()
        return self.inner.chat(system, user)

    def chat_json(self, system: str, user: str, schema: dict) -> str:
        self._tick()
        return self.inner.chat_json(system, user, schema)


def verdict_kind(result) -> str:
    """"wrong" (an incorrect step found), "correct" (all steps judged correct) or "unknown"."""
    if result.first_wrong_step is not None:
        return "wrong"
    if all(v.verdict == "correct" for v in result.per_step_verdicts):
        return "correct"
    return "unknown"


# Plain words, including hyphenated ones like "four-dimensional" (else they would be set as math).
_PROSE_WORD = re.compile(r"^\(?[A-Za-z]{2,}(?:-[A-Za-z]{2,})*[.,;:)]?$|^(a|A)$")


def step_markdown(step: str) -> str:
    """Render a derivation step (prose mixed with undelimited LaTeX) as markdown.

    Steps are written like "Integrating by parts gives \\delta S=\\int ...":
    runs of plain words stay prose, everything else becomes inline math. A step
    that already uses $...$ is left as it is.
    """
    if "$" in step:
        return fix_inline_math(step)
    out, math = [], []
    for tok in step.split():
        if _PROSE_WORD.match(tok):
            if math:
                out.append("$" + " ".join(math) + "$")
                math = []
            out.append(tok)
        else:
            math.append(tok)
    if math:
        out.append("$" + " ".join(math) + "$")
    return fix_inline_math(" ".join(out))
