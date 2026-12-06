"""Talking to a local language model through Ollama (standard library only)."""
from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field

OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen3.5:9b"   # the answering model; chosen over granite4.2:8b and gpt-oss:20b


class LLM:
    """What the rest of the code needs from a language model: one question in, one reply out."""

    def chat(self, system: str, user: str) -> str:
        """Send a system instruction and a user message; return the model's reply."""
        raise NotImplementedError


@dataclass
class OllamaLLM(LLM):
    """A model served by a local Ollama server. Temperature 0 makes replies repeatable."""

    model: str = DEFAULT_MODEL
    url: str = OLLAMA_URL
    temperature: float = 0.0
    num_ctx: int = 8192                # how much text the model can read at once, in tokens
    timeout: int = 600                 # seconds to wait for a reply
    num_predict: int | None = None     # longest reply, in tokens (None: the model decides)
    think: bool | str | None = None    # let the model reason first (True/False, or a level like "low")
    last_done_reason: str | None = field(default=None, init=False)  # "stop", or "length" if cut off

    def chat(self, system: str, user: str) -> str:
        """Send the messages to the server and return the reply text."""
        options = {"temperature": self.temperature, "num_ctx": self.num_ctx}
        if self.num_predict is not None:
            options["num_predict"] = self.num_predict
        body = {"model": self.model, "stream": False,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": options}
        if self.think is not None:
            body["think"] = self.think
        request = urllib.request.Request(f"{self.url}/api/chat", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            result = json.loads(response.read())
        self.last_done_reason = result.get("done_reason")
        return result["message"]["content"].strip()
