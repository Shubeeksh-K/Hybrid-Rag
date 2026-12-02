import json

import numpy as np
import pytest

from src.chunking.base import Chunk
from src.rag.answer import REFUSAL
from src.rag.derivation import VERDICT_FORMAT, check_derivation
from src.rag.llm import FakeLLM, IncompleteResponseError
from src.retrieval.dense import DenseIndex
from src.retrieval.hybrid import Hit, Retriever


def hit(i=1, score=1.0):
    chunk = Chunk(
        chunk_id=f"recursive:{i}", strategy="recursive",
        text="Vary the scalar action and integrate by parts to obtain the field equation.",
        header_path="6 Relativistic Actions", section_id="6", block_ids=[f"6:b{i}"],
        line_start=i, line_end=i, n_tokens=20,
    )
    return Hit(rank=1, score=score, chunk=chunk)


class StubRetriever:
    strategy = "recursive"

    def __init__(self, *batches):
        self.batches = batches
        self.calls = []

    def retrieve(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return self.batches[min(len(self.calls) - 1, len(self.batches) - 1)]


def reply(verdict="correct", explanation="This follows from the scalar action [1]."):
    return json.dumps({"verdict": verdict, "explanation": explanation})


def test_checks_all_steps_with_topic_and_equal_weight_recursive_hybrid():
    retriever = StubRetriever([hit()])
    llm = FakeLLM([reply()])
    steps = ["Define the scalar action.", "Vary it with fixed boundary data."]

    result = check_derivation(steps, retriever, llm, topic="Klein-Gordon", budget=100, k=3)

    assert result.first_wrong_step is None
    assert [v.verdict for v in result.per_step_verdicts] == ["correct", "correct"]
    assert [v.step_number for v in result.per_step_verdicts] == [1, 2]
    assert len(result.sources) == 1
    assert all(v.cited == [1] for v in result.per_step_verdicts)
    assert all(v.grounded for v in result.per_step_verdicts)
    for (query, kwargs), step in zip(retriever.calls, steps):
        assert "Klein-Gordon" in query and step in query
        assert kwargs == {
            "k": 3, "mode": "hybrid", "dense_mode": "full",
            "weights": (1.0, 1.0, 1.0), "with_parent": False,
        }
    assert steps[1] not in llm.calls[0][1]
    assert steps[0] in llm.calls[1][1] and steps[1] in llm.calls[1][1]
    assert "[1] (section: 6 Relativistic Actions)" in llm.calls[0][1]


def test_runs_with_real_hybrid_retriever_and_fake_embeddings():
    class FakeEmbedder:
        key, layer_norm = "derivation-test", False

        def embed(self, texts, kind):
            return np.ones((len(texts), 128), dtype=np.float32)

    retriever = Retriever("recursive", chunks=[hit().chunk])
    retriever.dense = DenseIndex(
        retriever.chunks, FakeEmbedder(), "recursive", cache=False,
    )
    result = check_derivation(
        ["Define the scalar action.", "Vary the scalar action."],
        retriever, FakeLLM([reply()]), topic="Scalar field",
    )

    assert result.first_wrong_step is None
    assert [v.verdict for v in result.per_step_verdicts] == ["correct", "correct"]
    assert result.sources[0].chunk_id == "recursive:1"


def test_reports_first_wrong_step_but_returns_every_step_verdict():
    llm = FakeLLM([
        reply(), reply("incorrect", "The variation loses a factor of two [1]."),
        reply("incorrect", "This step introduces a separate sign error [1]."), reply(),
    ])
    result = check_derivation(["Setup", "Variation", "Rearrangement", "Conclusion"],
                              StubRetriever([hit()]), llm)

    assert result.first_wrong_step == 2
    assert len(result.per_step_verdicts) == 4
    assert "factor of two" in result.explanation
    assert len(llm.calls) == 4


def test_unknown_earlier_step_prevents_claiming_later_error_is_first():
    llm = FakeLLM([
        reply("unknown", "The setup is not covered by the supplied passage."),
        reply("incorrect", "The contraction has inconsistent free indices [1]."),
    ])
    result = check_derivation(["Setup", "Contraction"], StubRetriever([hit()]), llm)

    assert result.first_wrong_step is None
    assert result.per_step_verdicts[1].verdict == "incorrect"
    assert result.explanation.startswith("Inconclusive:")


def test_sources_have_stable_global_ids_but_citations_are_scoped_to_each_step():
    retriever = StubRetriever([hit(1)], [hit(2)], [hit(1)])
    llm = FakeLLM([
        reply(), reply("incorrect", "This is wrong according to an earlier source [1]."), reply(),
    ])
    result = check_derivation(["Setup", "Variation", "Boundary"], retriever, llm)

    assert [(s.n, s.chunk_id) for s in result.sources] == [(1, "recursive:1"), (2, "recursive:2")]
    assert [s.n for s in result.per_step_verdicts[1].sources] == [2]
    assert result.per_step_verdicts[1].verdict == "unknown"
    assert result.per_step_verdicts[1].cited == [1]
    assert result.per_step_verdicts[1].invalid_citations == [1]
    assert not result.per_step_verdicts[1].grounded
    assert result.first_wrong_step is None
    assert result.per_step_verdicts[2].cited == [1]
    assert "[2] (section:" in llm.calls[1][1]
    assert "[1] (section:" not in llm.calls[1][1]


def test_accepts_current_source_with_a_nonconsecutive_global_id():
    llm = FakeLLM([reply(), reply("incorrect", "The integration sign is wrong [2].")])
    result = check_derivation(["Setup", "Integration"],
                              StubRetriever([hit(1)], [hit(2)]), llm)

    assert result.first_wrong_step == 2
    assert result.per_step_verdicts[1].cited == [2]
    assert result.per_step_verdicts[1].grounded


@pytest.mark.parametrize("text", [
    "This is not JSON.",
    '{"verdict": "incorrect"}',
    '{"verdict": "maybe", "explanation": "Perhaps [1]."}',
    '{"verdict": "incorrect", "explanation": 4}',
    '{"verdict": "correct", "explanation": ""}',
    '["incorrect", "A sign error [1]."]',
])
def test_malformed_model_output_is_unknown_not_a_physics_error(text):
    result = check_derivation(["Setup"], StubRetriever([hit()]), FakeLLM([text]))

    assert result.first_wrong_step is None
    assert result.per_step_verdicts[0].verdict == "unknown"
    assert "withheld" in result.per_step_verdicts[0].explanation


@pytest.mark.parametrize("explanation,cited,invalid,uncited", [
    ("There is a sign error.", [], [], ["There is a sign error."]),
    ("The first assertion is unsupported. The second follows [1].",
     [1], [], ["The first assertion is unsupported."]),
])
def test_keeps_verdict_and_flags_citation_problems(explanation, cited, invalid, uncited, capsys):
    result = check_derivation(["Setup"], StubRetriever([hit()]),
                              FakeLLM([reply("incorrect", explanation)]), progress=True)

    step = result.per_step_verdicts[0]
    assert result.first_wrong_step == 1
    assert step.verdict == "incorrect" and step.explanation == explanation
    assert step.cited == cited and step.invalid_citations == invalid
    assert step.uncited_sentences == uncited
    assert not step.grounded
    assert "incorrect. NOT GROUNDED" in capsys.readouterr().err
    assert "ungrounded" in result.explanation


@pytest.mark.parametrize("verdict", ["correct", "incorrect", "unknown"])
@pytest.mark.parametrize("explanation,invalid", [
    ("There is a sign error [99].", [99]),
    ("There is a sign error [0].", [0]),
    ("The setup follows [1], but the sign is wrong [99].", [99]),
])
def test_rejects_explanations_with_unavailable_sources(verdict, explanation, invalid):
    text = reply(verdict, explanation)
    result = check_derivation(["Setup"], StubRetriever([hit()]), FakeLLM([text]))

    step = result.per_step_verdicts[0]
    assert result.first_wrong_step is None
    assert step.verdict == "unknown"
    assert step.explanation != explanation
    assert "explanation rejected and verdict withheld" in step.explanation
    assert step.raw_response == text
    assert step.invalid_citations == invalid
    assert not step.grounded
    assert explanation not in result.explanation


def test_missing_citations_do_not_block_later_first_error():
    llm = FakeLLM([
        reply("correct", "The setup is consistent."),
        reply("incorrect", "The variation drops a factor."),
    ])
    result = check_derivation(["Setup", "Variation"], StubRetriever([hit()]), llm)

    assert result.first_wrong_step == 2
    assert [v.verdict for v in result.per_step_verdicts] == ["correct", "incorrect"]
    assert all(not v.grounded for v in result.per_step_verdicts)


def test_explicit_refusal_does_not_count_as_a_physics_error():
    result = check_derivation(["Setup"], StubRetriever([hit()]),
                              FakeLLM([reply("incorrect", REFUSAL)]))

    assert result.first_wrong_step is None
    assert result.per_step_verdicts[0].verdict == "unknown"
    assert result.per_step_verdicts[0].refused


def test_accepts_explicit_insufficient_evidence_without_a_citation():
    result = check_derivation(["Setup"], StubRetriever([hit()]),
                              FakeLLM([reply("unknown", REFUSAL)]))

    assert result.per_step_verdicts[0].verdict == "unknown"
    assert result.per_step_verdicts[0].explanation == REFUSAL


def test_accepts_fenced_json_from_a_model():
    llm = FakeLLM(["```json\n" + reply() + "\n```"])
    result = check_derivation(["Setup"], StubRetriever([hit()]), llm)

    assert result.per_step_verdicts[0].verdict == "correct"


def test_requests_structured_verdict_and_preserves_latex_response():
    text = reply("correct", r"The variation contains $\partial_\mu\phi$ [1].")

    class StructuredLLM(FakeLLM):
        def chat_json(self, system, user, schema):
            assert schema == VERDICT_FORMAT
            return self.chat(system, user)

    result = check_derivation(["Vary the field."], StubRetriever([hit()]), StructuredLLM([text]))

    assert result.per_step_verdicts[0].verdict == "correct"
    assert result.per_step_verdicts[0].raw_response == text
    assert r"\partial_\mu\phi" in result.per_step_verdicts[0].explanation


def test_unknown_progress_includes_reason_and_preserves_rejected_response(capsys):
    text = r'{"verdict":"correct","explanation":"The field is \phi [1]."}'
    result = check_derivation(["Setup"], StubRetriever([hit()]), FakeLLM([text]), progress=True)

    assert result.per_step_verdicts[0].verdict == "unknown"
    assert result.per_step_verdicts[0].raw_response == text
    assert "invalid JSON; verdict withheld" in capsys.readouterr().err


def test_truncated_output_is_unknown_and_does_not_abort_remaining_steps():
    text = reply()

    class TruncatedLLM(FakeLLM):
        def chat_json(self, system, user, schema):
            raise IncompleteResponseError("Output limit reached; verdict withheld.", text)

    result = check_derivation(["Setup", "Variation"], StubRetriever([hit()]), TruncatedLLM([]))

    assert result.first_wrong_step is None
    assert [v.verdict for v in result.per_step_verdicts] == ["unknown", "unknown"]
    assert all(v.raw_response == text and not v.cited for v in result.per_step_verdicts)
    assert all("Output limit" in v.explanation for v in result.per_step_verdicts)


def test_explicit_no_retrieval_baseline_checks_steps_without_sources():
    llm = FakeLLM([
        reply("correct", "The setup is consistent."),
        reply("incorrect", "The mass variation loses a factor of two."),
    ])
    result = check_derivation(["Setup", "Variation"], None, llm, use_retrieval=False)

    assert result.first_wrong_step == 2
    assert result.sources == []
    assert all(v.sources == [] and v.cited == [] for v in result.per_step_verdicts)
    assert "no-retrieval baseline" in llm.calls[0][0]
    assert "The setup is consistent." == result.per_step_verdicts[0].explanation


def test_no_retrieval_baseline_rejects_invented_citations():
    result = check_derivation(["Setup"], None, FakeLLM([reply()]), use_retrieval=False)

    assert result.first_wrong_step is None
    assert result.per_step_verdicts[0].verdict == "unknown"
    assert result.per_step_verdicts[0].invalid_citations == [1]
    assert not result.per_step_verdicts[0].grounded


@pytest.mark.parametrize("hits", [[], [hit(score=0.0)]])
def test_no_usable_evidence_does_not_call_the_model(hits):
    llm = FakeLLM([])
    result = check_derivation(["Setup"], StubRetriever(hits), llm)

    assert result.first_wrong_step is None
    assert result.per_step_verdicts[0].verdict == "unknown"
    assert result.sources == []
    assert not llm.calls


@pytest.mark.parametrize("steps", [[], "one multiline string", [""], ["  "], [None]])
def test_rejects_missing_or_invalid_steps(steps):
    with pytest.raises(ValueError, match="nonempty"):
        check_derivation(steps, StubRetriever([hit()]), FakeLLM([]))


def test_rejects_nonrecursive_chunks():
    retriever = StubRetriever([hit()])
    retriever.strategy = "section"
    with pytest.raises(ValueError, match="recursive"):
        check_derivation(["Setup"], retriever, FakeLLM([]))


@pytest.mark.parametrize("options", [{"budget": 0}, {"k": 0}, {"topic": " "}])
def test_rejects_invalid_retrieval_options(options):
    with pytest.raises(ValueError):
        check_derivation(["Setup"], StubRetriever([hit()]), FakeLLM([]), **options)
