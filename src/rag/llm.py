"""Minimal LLM clients. Ollama over HTTP (stdlib only) and a scripted fake for tests."""
from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field

OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "granite4.2:8b"


class IncompleteResponseError(ValueError):
    def __init__(self, message: str, raw_response: str):
        super().__init__(message)
        self.raw_response = raw_response


class LLM:
    def chat(self, system: str, user: str) -> str:  # pragma: no cover - interface
        raise NotImplementedError

    def chat_json(self, system: str, user: str, schema: dict) -> str:
        return self.chat(system, user)


@dataclass
class OllamaLLM(LLM):
    model: str = DEFAULT_MODEL
    url: str = OLLAMA_URL
    temperature: float = 0.0
    num_ctx: int = 8192
    timeout: int = 600
    max_output_tokens: int | None = None
    think: bool | None = None
    allow_truncated: bool = False
    last_done_reason: str | None = field(default=None, init=False)

    def chat(self, system: str, user: str) -> str:
        return self._chat(system, user)

    def chat_json(self, system: str, user: str, schema: dict) -> str:
        return self._chat(system, user, schema)

    def _chat(self, system: str, user: str, schema: dict | None = None) -> str:
        body = {"model": self.model, "stream": False,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": self.temperature, "num_ctx": self.num_ctx}}
        if self.max_output_tokens is not None:
            if self.max_output_tokens <= 0:
                raise ValueError("The output-token limit must be positive.")
            body["options"]["num_predict"] = self.max_output_tokens
        if self.think is not None:
            body["think"] = self.think
        if schema is not None:
            body["format"] = schema
        req = urllib.request.Request(f"{self.url}/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            result = json.loads(resp.read())
        text = result["message"]["content"].strip()
        self.last_done_reason = result.get("done_reason")
        if result.get("done") is False or (
            self.last_done_reason == "length" and (schema is not None or not self.allow_truncated)
        ):
            raise IncompleteResponseError(
                "The model reached an output limit or returned an incomplete response; verdict withheld.",
                text,
            )
        return text


@dataclass
class FakeLLM(LLM):
    """Returns canned replies in order (last one repeats); records prompts."""
    replies: list[str]
    calls: list[tuple[str, str]] = None

    def chat(self, system: str, user: str) -> str:
        self.calls = (self.calls or []) + [(system, user)]
        return self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]
