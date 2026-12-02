import json
import sys

import pytest

from src.evaluation import derivation_eval
from src.rag.derivation import CheckResult, StepVerdict
from src.rag.llm import FakeLLM


def example(name="D01", correct=True):
    return {
        "id": name, "title": "Scalar action", "topic_section": "6",
        "steps": ["Define the scalar action."], "is_correct": correct,
        "wrong_step": None if correct else 1,
        "error_type": None if correct else "sign",
        "explanation": "REFERENCE EXPLANATION MUST NOT REACH THE MODEL",
        "gold_blocks": ["REFERENCE ANCHOR MUST NOT REACH THE MODEL"],
        "status": "draft", "reviewer": None,
    }


def test_evaluate_baseline_keeps_reference_answers_out_of_prompts():
    llm = FakeLLM([
        json.dumps({"verdict": "correct", "explanation": "The setup is consistent."}),
        json.dumps({"verdict": "incorrect", "explanation": "The kinetic sign is inconsistent."}),
    ])
    rows = derivation_eval.evaluate(
        [example(), example("D02", False)], None, llm, use_retrieval=False,
    )

    assert [r["predicted_correct"] for r in rows] == [True, False]
    assert rows[1]["predicted_wrong_step"] == 1
    assert rows[1]["result"]["per_step_verdicts"][0]["verdict"] == "incorrect"
    saved = rows[1]["result"]["per_step_verdicts"][0]
    assert saved["grounded"] is False
    assert saved["uncited_sentences"] == ["The kinetic sign is inconsistent."]
    for system, user in llm.calls:
        assert "Scalar action (section 6)" in user
        assert "REFERENCE" not in system + user
        assert "is_correct" not in user and "wrong_step" not in user
    assert derivation_eval.summarize(rows)["correctness_accuracy"] == 1.0
    assert derivation_eval.summarize(rows)["wrong_step_accuracy"] == 1.0


def test_progress_is_visible_before_the_model_responds(capsys):
    class ObservedLLM(FakeLLM):
        def chat(self, system, user):
            output = capsys.readouterr().err
            assert "no-retrieval [1/1] D01" in output
            assert "Step 1: waiting for model response" in output
            return super().chat(system, user)

    llm = ObservedLLM([json.dumps({"verdict": "correct", "explanation": "Valid setup."})])
    derivation_eval.evaluate([example()], None, llm, use_retrieval=False, progress=True)
    assert "Step 1: correct." in capsys.readouterr().err


def test_rejected_citations_count_as_abstentions_and_preserve_diagnostics():
    text = json.dumps({"verdict": "incorrect", "explanation": "The sign is wrong [99]."})
    rows = derivation_eval.evaluate(
        [example(correct=False)], None, FakeLLM([text]), use_retrieval=False,
    )

    assert rows[0]["predicted_correct"] is None
    assert rows[0]["predicted_wrong_step"] is None
    step = rows[0]["result"]["per_step_verdicts"][0]
    assert step["raw_response"] == text
    assert step["invalid_citations"] == [99]
    assert step["grounded"] is False
    summary = derivation_eval.summarize(rows)
    assert summary["unknown"] == 1
    assert summary["correctness_accuracy"] == 0.0
    assert summary["wrong_step_accuracy"] == 0.0
    assert summary["runtime_errors"] == 0


def test_metrics_count_abstentions_as_misses_and_do_not_confuse_none_with_correct():
    rows = [
        {"is_correct": True, "wrong_step": None, "predicted_correct": True,
         "predicted_wrong_step": None, "error": None},
        {"is_correct": True, "wrong_step": None, "predicted_correct": None,
         "predicted_wrong_step": None, "error": "OSError: server unavailable"},
        {"is_correct": False, "wrong_step": 2, "predicted_correct": False,
         "predicted_wrong_step": 2, "error": None},
        {"is_correct": False, "wrong_step": 2, "predicted_correct": False,
         "predicted_wrong_step": None, "error": None},
    ]
    summary = derivation_eval.summarize(rows)

    assert summary == {
        "n": 4, "n_incorrect": 2, "correctness_accuracy": 0.75,
        "wrong_step_accuracy": 0.5, "coverage": 0.75, "unknown": 1, "runtime_errors": 1,
    }
    assert derivation_eval.summarize(rows[:2])["wrong_step_accuracy"] is None
    assert derivation_eval.summarize([])["correctness_accuracy"] is None


def test_unknown_before_detected_error_is_wrong_classification_without_known_first_step(monkeypatch):
    result = CheckResult(None, [
        StepVerdict(1, "unknown", "Insufficient evidence.", []),
        StepVerdict(2, "incorrect", "The sign is inconsistent.", []),
    ], "Inconclusive first-error location.", [])
    monkeypatch.setattr(derivation_eval, "check_derivation", lambda *args, **kwargs: result)
    item = example(correct=False)
    item["steps"].append("Vary the action.")
    item["wrong_step"] = 2

    rows = derivation_eval.evaluate([item], None, FakeLLM([]), use_retrieval=False)

    assert rows[0]["predicted_correct"] is False
    assert rows[0]["predicted_wrong_step"] is None
    assert derivation_eval.summarize(rows)["correctness_accuracy"] == 1.0
    assert derivation_eval.summarize(rows)["wrong_step_accuracy"] == 0.0


def test_runtime_failure_is_saved_and_remaining_examples_are_evaluated(monkeypatch):
    def check(steps, *args, **kwargs):
        if steps[0] == "Fail":
            raise OSError("Local model unavailable")
        return CheckResult(None, [StepVerdict(1, "correct", "Valid.", [])], "Valid.", [])

    monkeypatch.setattr(derivation_eval, "check_derivation", check)
    first = example()
    first["steps"] = ["Fail"]
    rows = derivation_eval.evaluate(
        [first, example("D02")], None, FakeLLM([]), use_retrieval=False,
    )

    assert rows[0]["predicted_correct"] is None and rows[0]["result"] is None
    assert "Local model unavailable" in rows[0]["error"]
    assert rows[1]["predicted_correct"] is True
    assert derivation_eval.summarize(rows)["runtime_errors"] == 1


@pytest.mark.parametrize("change", [
    {"is_correct": "false"},
    {"is_correct": False, "wrong_step": None, "error_type": "sign"},
    {"is_correct": False, "wrong_step": True, "error_type": "sign"},
    {"is_correct": False, "wrong_step": 2, "error_type": "sign"},
    {"is_correct": False, "wrong_step": 1, "error_type": "unspecified"},
    {"is_correct": True, "wrong_step": 1},
])
def test_loader_rejects_invalid_ground_truth(tmp_path, change):
    item = example()
    item.update(change)
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps([item]))

    with pytest.raises(ValueError):
        derivation_eval.load_examples(path)


def test_loader_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps([example(), example()]))
    with pytest.raises(ValueError, match="unique"):
        derivation_eval.load_examples(path)


@pytest.mark.parametrize("flag", ["--max-output-tokens", "--timeout"])
@pytest.mark.parametrize("value", ["0", "-1"])
def test_cli_rejects_nonpositive_generation_limits(monkeypatch, flag, value):
    monkeypatch.setattr(sys, "argv", ["derivation_eval", flag, value])

    with pytest.raises(SystemExit) as caught:
        derivation_eval.main()
    assert caught.value.code == 2


def test_cli_saves_predictions_tables_and_appends_report_without_loading_retrieval(
    tmp_path, monkeypatch, capsys,
):
    benchmark = tmp_path / "benchmark.json"
    benchmark.write_text(json.dumps([example(), example("D02", False)]))
    out = tmp_path / "outputs" / "results.json"
    report = tmp_path / "results.md"
    report.write_text("# Existing project results\n")
    llm = FakeLLM([json.dumps({"verdict": "correct", "explanation": "Valid setup."})])
    settings = {}

    def make_llm(model, **kwargs):
        settings.update(kwargs)
        return llm

    monkeypatch.setattr(derivation_eval, "OllamaLLM", make_llm)

    def unexpected_retrieval(*args, **kwargs):
        pytest.fail("The no-retrieval baseline must not load a retriever or embedding model.")

    monkeypatch.setattr(derivation_eval, "Retriever", unexpected_retrieval)
    monkeypatch.setattr(derivation_eval, "DenseIndex", unexpected_retrieval)
    monkeypatch.setattr(sys, "argv", [
        "derivation_eval", "--benchmark", str(benchmark), "--conditions", "no-retrieval",
        "--limit", "1", "--out", str(out), "--report", str(report),
        "--max-output-tokens", "512", "--timeout", "120",
    ])
    derivation_eval.main()

    saved = json.loads(out.read_text())
    assert saved["n_examples"] == 1 and saved["embedding_model"] is None
    assert len(saved["benchmark_sha256"]) == 64
    assert settings == {"max_output_tokens": 512, "timeout": 120}
    assert saved["max_output_tokens"] == 512 and saved["timeout"] == 120
    data = saved["conditions"]["no-retrieval"]
    assert data["all"]["correctness_accuracy"] == 1.0
    assert data["by_error_type"]["correct"]["wrong_step_accuracy"] is None
    assert data["predictions"][0]["id"] == "D01"
    assert report.read_text().startswith("# Existing project results")
    assert "### By error type" in report.read_text()
    assert "--conditions no-retrieval" in report.read_text()
    assert "provisional" in capsys.readouterr().err
