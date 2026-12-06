from app.render import to_markdown


def test_eqnarray_becomes_aligned_without_labels():
    md = to_markdown(r"\begin{eqnarray}\label{x} a & = & \cal{L} \nonumber \\ b & = & c\end{eqnarray}")
    assert "$$" in md and r"\begin{aligned}" in md and r"\mathcal{L}" in md
    assert "label" not in md and "nonumber" not in md and "& = &" not in md


def test_inline_macros_and_emphasis():
    md = to_markdown(r"The {\em propagator} is $\dsl{p}$.")
    assert "*propagator*" in md and r"\not" in md
