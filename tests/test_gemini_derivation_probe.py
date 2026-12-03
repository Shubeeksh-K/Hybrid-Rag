import json
import sys
from io import BytesIO
from urllib.error import HTTPError

import pytest

from src.chunking.base import Chunk
from src.rag.derivation import VERDICT_FORMAT, check_derivation
from src.retrieval.hybrid import Retriever


probe = pytest.importorskip("scripts.gemini_derivation_probe")


def response(text, reason="STOP"):
    return {
        "candidates": [{
            "finishReason": reason,
            "content": {"parts": [{"thought": True, "text": "Not the final answer."}, {"text": text}]},
        }],
        "usageMetadata": {"totalTokenCount": 100},
    }


def test_gemini_sends_schema_and_preserves_response_without_logging_credentials(monkeypatch):
    text = json.dumps({"verdict": "incorrect", "explanation": "Squaring -i gives -1."})

    def respond(request, timeout):
        assert request.full_url == f"{probe.API}/gemini-test:generateContent"
        assert request.get_header("X-goog-api-key") == "test-key"
        body = json.loads(request.data)
        assert body["systemInstruction"]["parts"][0]["text"] == "System"
        assert body["contents"][0]["parts"][0]["text"] == "Sources and current step"
        assert body["generationConfig"] == {
            "temperature": 0.0, "maxOutputTokens": 2048,
            "responseMimeType": "application/json", "responseJsonSchema": VERDICT_FORMAT,
        }
        assert timeout == 60 and "test-key" not in request.full_url
        return BytesIO(json.dumps(response(text)).encode())

    monkeypatch.setattr("urllib.request.urlopen", respond)
    llm = probe.GeminiLLM("gemini-test", "test-key", max_output_tokens=2048, timeout=60)
    assert llm.chat_json("System", "Sources and current step", VERDICT_FORMAT) == text
    assert llm.calls[0]["response"]["usageMetadata"]["totalTokenCount"] == 100
    assert "test-key" not in json.dumps(llm.calls)


@pytest.mark.parametrize("reason", ["MAX_TOKENS", "CONTINUATION"])
def test_gemini_truncation_remains_unknown_in_existing_checker(monkeypatch, reason):
    text = '{"verdict":"incorrect","explanation":"A sign error."}'
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: BytesIO(json.dumps(response(text, reason)).encode()))
    llm = probe.GeminiLLM("gemini-test", "test-key")
    result = check_derivation(["Check the sign."], None, llm, use_retrieval=False)
    assert result.per_step_verdicts[0].verdict == "unknown"
    assert result.per_step_verdicts[0].raw_response == text
    assert llm.calls[0]["response"]["candidates"][0]["finishReason"] == reason


@pytest.mark.parametrize("data", [
    {"promptFeedback": {"blockReason": "SAFETY"}},
    response("", "STOP"),
    response("Partial answer.", "SAFETY"),
])
def test_gemini_does_not_accept_blocked_or_empty_output(monkeypatch, data):
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: BytesIO(json.dumps(data).encode()))
    llm = probe.GeminiLLM("gemini-test", "test-key")
    with pytest.raises(ValueError, match="no .*answer"):
        llm.chat("System", "Question")
    assert llm.calls[0]["response"] == data


def test_gemini_http_errors_do_not_expose_key(monkeypatch):
    def fail(request, timeout):
        body = BytesIO(json.dumps({"error": {"message": "Invalid key: test-key"}}).encode())
        raise HTTPError(request.full_url, 403, "Forbidden", {}, body)

    monkeypatch.setattr("urllib.request.urlopen", fail)
    with pytest.raises(OSError, match="HTTP 403") as caught:
        probe.GeminiLLM("gemini-test", "test-key").chat("System", "Question")
    assert "test-key" not in str(caught.value)


def test_key_can_be_loaded_from_ignored_env_file_without_execution(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "ROOT", tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    (tmp_path / ".env").write_text('export GEMINI_API_KEY="file-test-key"\n')
    assert probe.read_api_key() == "file-test-key"
    monkeypatch.setenv("GEMINI_API_KEY", "environment-test-key")
    assert probe.read_api_key() == "environment-test-key"


def test_probe_routes_retrieved_passages_and_saves_results_without_reference_leakage(tmp_path, monkeypatch):
    benchmark = tmp_path / "benchmark.json"
    benchmark.write_text(json.dumps([{
        "id": "D06", "title": "Dirac equation", "topic_section": "3.3",
        "steps": ["Define the Dirac operator.", "Square the Dirac operator."],
        "is_correct": False, "wrong_step": 2, "error_type": "sign",
        "explanation": "REFERENCE EXPLANATION", "gold_blocks": ["REFERENCE ANCHOR"],
    }]))
    out = tmp_path / "result.json"
    chunk = Chunk(
        chunk_id="c1", strategy="recursive", text="Dirac equation and operator gamma.",
        header_path="Dirac", section_id="3.3", block_ids=["b1"],
        line_start=1, line_end=2, n_tokens=10,
    )
    monkeypatch.setattr(probe, "Retriever", lambda strategy: Retriever(strategy, chunks=[chunk]))
    monkeypatch.setattr(probe, "DenseIndex", lambda *args: None)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    bodies = []

    def respond(request, timeout):
        body = json.loads(request.data)
        bodies.append(body)
        prompt = body["contents"][0]["parts"][0]["text"]
        assert "[1] (section: Dirac)" in prompt and chunk.text in prompt
        assert "REFERENCE" not in json.dumps(body)
        assert "is_correct" not in prompt and "wrong_step" not in prompt
        verdict = "correct" if len(bodies) == 1 else "incorrect"
        text = json.dumps({"verdict": verdict, "explanation": "Check the sign [1]."})
        return BytesIO(json.dumps(response(text)).encode())

    monkeypatch.setattr("urllib.request.urlopen", respond)
    monkeypatch.setattr(sys, "argv", [
        "probe", "--model", "gemini-test", "--benchmark", str(benchmark), "--out", str(out),
    ])
    probe.main()
    saved = json.loads(out.read_text())
    assert saved["predictions"][0]["predicted_wrong_step"] == 2
    assert saved["summary"]["wrong_step_accuracy"] == 1.0
    assert len(saved["api_calls"]) == len(bodies) == 2
    assert "test-key" not in out.read_text()
