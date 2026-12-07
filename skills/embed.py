"""Text embeddings through Ollama's /api/embed (default model: bge-m3)."""

from __future__ import annotations

import json
import math
import urllib.request

from llm.types import LLMError


class OllamaEmbedder:
    def __init__(self, model: str = "bge-m3", base_url: str = "http://127.0.0.1:11434",
                 timeout_s: float = 120, cpu_only: bool | None = None):
        """cpu_only (or env RLM_EMBED_CPU=1) keeps the embedding model off the GPU."""
        import os

        self.cpu_only = cpu_only if cpu_only is not None else os.environ.get("RLM_EMBED_CPU") == "1"
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        req = urllib.request.Request(
            f"{self.base_url}/api/embed",
            data=json.dumps({"model": self.model, "input": texts, "keep_alive": "30m",
                             **({"options": {"num_gpu": 0}} if self.cpu_only else {})}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            raise LLMError(f"embedding failed: {e}") from e
        return data["embeddings"]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0
