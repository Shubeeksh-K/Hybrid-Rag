"""Tests of the final chunking method (recursive). Need the source: `uv run python scripts/fetch_data.py`."""
import pytest

from src.chunking.base import CHUNK_TOKENS, block_text, count_tokens, flatten
from src.chunking.recursive import chunk_recursive
from src.parser.parser import DEFAULT_SRC, parse

pytestmark = pytest.mark.skipif(not DEFAULT_SRC.exists(), reason="source not fetched")


@pytest.fixture(scope="module")
def doc():
    return parse()


@pytest.fixture(scope="module")
def flat(doc):
    return flatten(doc)


def covers_everything(chunks, flat):
    """Every character of the flattened text lies in some chunk."""
    covered = set()
    for c in chunks:
        i = flat.text.index(c.text)
        covered.update(range(i, i + len(c.text)))
    return all(flat.text[i].isspace() or i in covered for i in range(len(flat.text)))


def test_recursive_respects_limit_and_coverage(doc, flat):
    chunks = chunk_recursive(doc)
    assert all(c.n_tokens <= CHUNK_TOKENS for c in chunks)
    assert covers_everything(chunks, flat)


def test_recursive_keeps_small_equations_whole(doc):
    chunks = chunk_recursive(doc)
    intact = {e for c in chunks for e in c.equation_ids}
    for _, b in doc.iter_equations():
        if count_tokens(block_text(b)) <= CHUNK_TOKENS:
            assert b.equation_id in intact


def test_header_path_and_spans(doc):
    for c in chunk_recursive(doc):
        assert c.header_path.split(" > ")[-1].startswith(c.section_id)
        assert c.line_start <= c.line_end
