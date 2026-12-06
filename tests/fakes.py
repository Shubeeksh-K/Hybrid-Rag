"""Stand-ins for the language model and the embedding model, so tests need no downloads."""
import zlib
from dataclasses import dataclass

import numpy as np

from src.chunking.base import Chunk
from src.retrieval.bm25 import lexical_tokens


@dataclass
class FakeLLM:
    """Returns the canned replies in order (the last one repeats) and records every call."""

    replies: list[str]
    calls: list[tuple[str, str]] = None

    def chat(self, system: str, user: str) -> str:
        self.calls = (self.calls or []) + [(system, user)]
        return self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]


class FakeEmbedder:
    """Embeds a text as a bag of hashed words: texts sharing words get similar vectors."""

    key = "fake"

    def embed(self, texts, kind):
        out = np.zeros((len(texts), 256), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in lexical_tokens(text):
                out[row, zlib.crc32(word.encode()) % 256] += 1.0
        return out


def make_chunk(i, text, tokens=10, blocks=None, header="1 Section"):
    """A small chunk for tests."""
    return Chunk(f"t:{i}", "t", text, header, "1", blocks or [f"1:b{i}"], i, i, tokens)
