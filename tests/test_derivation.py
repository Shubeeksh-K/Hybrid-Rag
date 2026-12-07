import json

import pytest

from src.evaluation.derivation_eval import metrics
from src.rag.derivation import DERIVATIONS, DerivationChecker, parse_reply
from tests.fakes import FakeLLM

OK, BAD = "REASON: follows.\nVERDICT: VALID", "REASON: sign error [3].\nVERDICT: INVALID"


def test_parse_reply():
    assert parse_reply(OK) == ("valid", "follows.")
    assert parse_reply("**REASON:** x\n**VERDICT:** INVALID")[0] == "invalid"
    assert parse_reply("I think it is fine")[0] == "unclear"


def test_stops_at_first_invalid_and_flags_bad_citation():
    llm = FakeLLM([OK, BAD, OK])
    res = DerivationChecker(llm).check(["p", "a", "b", "c"])
    assert res.first_wrong_step == 3 and len(llm.calls) == 2
    assert res.steps[-1].invalid_citations == [3]


def test_prompt_shows_only_earlier_steps():
    llm = FakeLLM([OK])
    DerivationChecker(llm).check(["premise", "second", "third"])
    assert "third" not in llm.calls[0][1] and "CURRENT step 2. second" in llm.calls[0][1]


def test_unclear_is_recorded_not_flagged():
    res = DerivationChecker(FakeLLM(["dunno"])).check(["p", "a"])
    assert res.first_wrong_step is None and res.unclear_steps == [2]


def test_needs_two_steps():
    with pytest.raises(ValueError):
        DerivationChecker(FakeLLM([OK])).check(["p"])


def test_example_file_is_consistent():
    ex = json.loads(DERIVATIONS.read_text(encoding="utf-8"))
    assert len(ex) == 25 and len({e["id"] for e in ex}) == 25
    for e in ex:
        assert e["is_correct"] == (e["wrong_step"] is None)
        if not e["is_correct"]:
            assert 2 <= e["wrong_step"] <= len(e["steps"]) and e["explanation"] and e["error_type"]


def test_metrics():
    rows = [{"label": None, "found": None, "unclear": []}, {"label": 3, "found": 3, "unclear": []},
            {"label": 2, "found": 4, "unclear": [3]}, {"label": None, "found": 2, "unclear": []}]
    m = metrics(rows)
    assert (m["detection"], m["caught"], m["location"], m["false_alarm"]) == (3, 2, 1, 1)


def test_metrics_distinguishes_inconclusive_from_correct():
    scores = metrics([
        {"label": None, "found": None, "unclear": [2]},
        {"label": None, "found": None, "unclear": []},
        {"label": 3, "found": 3, "unclear": [2]},
        {"label": 3, "found": None, "unclear": [3]},
    ])
    assert scores["detection"] == 2
    assert scores["inconclusive"] == 2
    assert scores["false_alarm"] == 0


def test_scalar_product_rule_checks_sign_before_model():
    correct, wrong = json.loads(DERIVATIONS.read_text(encoding="utf-8"))[:2]
    correct_result = DerivationChecker(FakeLLM([OK])).check(correct["steps"][:3])
    wrong_result = DerivationChecker(FakeLLM([OK])).check(wrong["steps"])
    assert correct_result.steps[-1].verdict == "valid"
    assert wrong_result.first_wrong_step == 3
    assert "coefficient" in wrong_result.explanation
