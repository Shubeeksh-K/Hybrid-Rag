"""Tests for the demo logic (app/core.py). No models, no data files."""
import pytest

from app import core
from src.chunking.base import Chunk
from src.chunking.run import STRATEGIES as CHUNKERS
from src.retrieval.build import ALL as EMBEDDED
from src.retrieval.hybrid import Retriever


def chunk(i, text):
    return Chunk(chunk_id=f"c{i}", strategy="t", text=text, header_path="1 Intro", section_id="1",
                 block_ids=[f"1:b{i}"], line_start=i, line_end=i, n_tokens=20)


def test_demo_offers_exactly_the_built_chunkers():
    assert sorted(core.STRATEGIES) == sorted(CHUNKERS) == sorted(EMBEDDED)
    assert set(core.STRATEGY_INFO) == set(core.STRATEGIES)


def test_every_non_dense_mode_is_accepted_by_the_retriever():
    r = Retriever("t", chunks=[chunk(1, r"The Klein-Gordon equation \Box\phi = m^2\phi."),
                               chunk(2, "Wick contractions.")])
    for mode in core.MODES:
        if mode != "dense":
            assert r.retrieve(r"Klein-Gordon \Box\phi", k=1, mode=mode)[0].chunk.chunk_id == "c1"


def test_search_ignores_empty_query_and_needs_embedder_for_dense():
    r = Retriever("t", chunks=[chunk(1, "Noether current."), chunk(2, "Wick contractions.")])
    assert core.search(r, "   ") == []
    with pytest.raises(ValueError):
        core.search(r, "Noether", mode="dense")


def test_budget_counts_the_crossing_chunk_but_not_later_ones():
    r = Retriever("t", chunks=[chunk(i, f"Noether current number {i}.") for i in range(1, 5)])
    rows = core.with_budget(core.search(r, "Noether current", k=4), budget=30)   # chunks are 20 tokens
    assert [row.cumulative_tokens for row in rows] == [20, 40, 60, 80]
    assert [row.within_budget for row in rows] == [True, True, False, False]


# ---------------------------------------------------------------- LaTeX display

def nospace(s):
    return "".join(s.split())


def test_eqnarray_becomes_aligned_with_one_ampersand_per_row():
    k = core.to_katex("eqnarray*", r"a & = & b \label{x}\\ c & = & \frac{d}{e} \nonumber")
    assert nospace(k) == r"\begin{aligned}a&=b\\c&=\frac{d}{e}\end{aligned}"


def test_ampersands_inside_nested_array_are_kept():
    row = r"M & = & \left(\begin{array}{cc} 1 & 0 \\ 0 & 1 \end{array}\right)"
    k = core.to_katex("eqnarray", row)
    assert r"\begin{array}{cc} 1 & 0 \\ 0 & 1 \end{array}" in k
    assert nospace(k).startswith(r"\begin{aligned}M&=\left(")


def test_date_macros_and_source_quirks_are_translated():
    k = core.to_katex("equation", "\\dsl{\\hat k} + \\Case{1}{2} \\mbox{{\\em and}} \\circled{1} \\langle a\\\n")
    assert k == "\\not{\\hat k} + \\tfrac{1}{2} \\text{{and}} \\textcircled{1} \\langle a~"
    assert core.to_katex("equation", r"\boxed{ G = 1") == r"\boxed{ G = 1}"   # missing brace closed
    assert core.to_katex("equation", r"a } b") is None


def test_diagrams_are_not_sent_to_katex():
    assert core.to_katex("equation", r"\begin{tikzpicture} \vertex (a); \end{tikzpicture}") is None
    segs = core.segments("Text.\n\n\\begin{tikzpicture}\\draw (0,0);\\end{tikzpicture}")
    assert segs == [core.Segment("text", "Text.\n\n\\begin{tikzpicture}\\draw (0,0);\\end{tikzpicture}", False)]


def test_segments_split_prose_and_display_math():
    text = ("The action is \\emph{local}, see \\cite{Date}:\n\n"
            "\\begin{equation}\n\\label{eq:S}\nS = \\int d^4x\\, \\mathcal{L}\n\\end{equation}\n\n"
            "with $\\mathcal{L}$ the Lagrangian~density.")
    segs = core.segments(text)
    assert [s.kind for s in segs] == ["text", "math", "text"]
    assert segs[0].content == "The action is local, see [ref]:"
    assert segs[1] == core.Segment("math", r"S = \int d^4x\, \mathcal{L}")
    assert segs[2].content == "with $\\mathcal{L}$ the Lagrangian density."


def test_line_break_bracket_is_not_display_math():
    segs = core.segments(r"\begin{eqnarray} a & = & b \\[2pt] c & = & d \end{eqnarray}")
    assert len(segs) == 1 and segs[0].renderable and r"\\[2pt]" in segs[0].content


def test_equation_cut_by_a_chunk_boundary_stays_raw_but_prose_renders():
    # A fixed/recursive chunk can start inside one equation and stop inside another.
    text = "x & = & y \\end{eqnarray}\n\nSo the field is free.\n\n\\begin{eqnarray}\nz & = &"
    segs = core.segments(text)
    assert [(s.kind, s.renderable) for s in segs] == [("math", False), ("text", True), ("math", False)]
    assert segs[1].content == "So the field is free."


def test_heading_replaces_latex_quotes():
    assert core.heading("3 Representations: ``field representations''") == "3 Representations: “field representations”"


# ---------------------------------------------------------------- compare chunkers

def test_compare_runs_the_same_query_through_every_chunker():
    small = Retriever("a", chunks=[chunk(1, "Noether current is conserved."), chunk(2, "Wick contractions.")])
    big = Retriever("b", chunks=[chunk(3, "Wick contractions. Noether current is conserved. More text.")])
    rows = core.compare({"a": small, "b": big}, "Noether current")
    assert [(r.strategy, r.hit.chunk.chunk_id, r.n_chunks) for r in rows] == [("a", "c1", 2), ("b", "c3", 1)]
    assert all(r.hit.rank == 1 for r in rows)


def test_compare_with_empty_query_gives_rows_without_hits():
    rows = core.compare({"a": Retriever("a", chunks=[chunk(1, "x")])}, "  ")
    assert rows[0].hit is None


def test_shared_lines_detects_overlapping_source_spans():
    def hit(start, end):
        c = chunk(start, "x")
        c.line_start, c.line_end = start, end
        return core.Hit(1, 1.0, c)
    assert core.shared_lines(hit(10, 20), hit(20, 30))
    assert not core.shared_lines(hit(10, 19), hit(20, 30))
