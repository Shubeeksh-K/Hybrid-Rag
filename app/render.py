"""Turn raw LaTeX chunk text into Markdown that Streamlit (KaTeX) can mostly display.

Best effort only: the raw LaTeX view is always available next to it.
"""
from __future__ import annotations

import re

_ENV = re.compile(r"\\begin\{(equation|eqnarray|align|gather|multline)(\*?)\}(.*?)\\end\{\1\2\}", re.DOTALL)
_BRACKET = re.compile(r"\\\[(.*?)\\\]", re.DOTALL)
_MACROS = [(r"\\dsl\b", r"\\not "), (r"\\Case\b", r"\\tfrac"), (r"\\cal\{", r"\\mathcal{"),
           (r"\\label\{[^}]*\}", ""), (r"\\nonumber\b", ""), (r"\\mbox\b", r"\\text")]


def fix_macros(math: str) -> str:
    """Replace the notes' custom LaTeX macros with ones the browser's math renderer knows."""
    for pat, rep in _MACROS:
        math = re.sub(pat, rep, math)
    return math


def _display(env: str, body: str) -> str:
    """Turn the body of one display-equation environment into a `$$ ... $$` block."""
    body = fix_macros(body).strip()
    if env == "eqnarray":                      # a & = & b  ->  a &= b
        body = re.sub(r"&\s*([^&\\]{0,12}?)\s*&", r"&\1 ", body)
    if env in ("eqnarray", "align", "gather", "multline"):
        body = re.sub(r"\\\\\s*$", "", body)
        body = "\\begin{aligned}\n" + body + "\n\\end{aligned}"
    body = re.sub(r"\n\s*\n", "\n", body)
    return f"\n\n$$\n{body}\n$$\n\n"


def to_markdown(text: str) -> str:
    """Convert a chunk of LaTeX-flavoured text into Markdown with `$...$` and `$$...$$` maths."""
    text = _ENV.sub(lambda m: _display(m.group(1), m.group(3)), text)
    text = _BRACKET.sub(lambda m: _display("equation", m.group(1)), text)
    text = re.sub(r"\$[^$]+\$", lambda m: fix_macros(m.group(0)), text)
    return re.sub(r"\{\\em\s+([^{}$]*)\}", r"*\1*", text)
