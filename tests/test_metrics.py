"""Tests of the retrieval metrics."""
from src.evaluation.metrics import BlockIndex, paired_bootstrap, summarize
from src.retrieval.hybrid import Hit
from tests.fakes import make_chunk


def test_whole_requires_the_uncut_block_inside_the_budget():
    blocks = BlockIndex({"a": "alpha beta", "b": "gamma delta"}, {"a": 5, "b": 5})
    full = Hit(1, 1.0, make_chunk(1, "alpha beta gamma delta", 10, ["a", "b"]))
    assert blocks.whole([full], 10) == {"a", "b"}
    assert blocks.whole([full], 7) == {"a"}                    # b ends after the budget
    cut = Hit(1, 1.0, make_chunk(2, "alpha beta gamma", 8, ["a", "b"]))
    assert blocks.whole([cut], 20) == {"a"}                    # b is cut by the chunker


def test_seen_counts_blocks_that_start_within_the_budget():
    blocks = BlockIndex({"a": "alpha", "b": "beta"}, {"a": 5, "b": 5})
    hit = Hit(1, 1.0, make_chunk(1, "alpha beta", 10, ["a", "b"]))
    assert blocks.seen([hit], 4) == {"a"} and blocks.seen([hit], 6) == {"a", "b"}


def test_summary_balances_styles_and_bootstrap_sign():
    rows = [{"id": 1, "group": "formal", "rank": 1, "hit": 1.0},
            {"id": 2, "group": "formal", "rank": 1, "hit": 1.0},
            {"id": 3, "group": "plain", "rank": None, "hit": 0.0}]
    s = summarize(rows)
    assert s["balanced"]["hit"] == 0.5 and s["formal"]["n"] == 2
    diff, low, high = paired_bootstrap([{"m": 0.0}] * 10, [{"m": 1.0}] * 10, "m")
    assert diff == low == high == 1.0
