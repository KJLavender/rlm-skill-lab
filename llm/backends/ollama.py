"""Backend for a local Ollama server, via its native /api/chat endpoint (stdlib HTTP only)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from llm.types import Completion, LLMError, Message, ModelSpec

# Option keys from ModelSpec.options that go into Ollama's "options" object.
_OLLAMA_OPTION_KEYS = {"num_ctx", "temperature", "top_p", "top_k", "seed", "num_predict"}


class OllamaBackend:
    name = "ollama"

    def __init__(self, base_url: str = "http://127.0.0.1:11434", timeout_s: float = 600):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def build_payload(
        self, messages: list[Message], spec: ModelSpec, json_schema: dict | None
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": spec.model,
            "messages": messages,
            "stream": False,
            "options": {k: v for k, v in spec.options.items() if k in _OLLAMA_OPTION_KEYS},
        }
        for key in ("think", "keep_alive"):
            if key in spec.options:
                payload[key] = spec.options[key]
        if json_schema is not None:
            payload["format"] = json_schema
        return payload

    def complete(
        self,
        messages: list[Message],
        spec: ModelSpec,
        json_schema: dict[str, Any] | None = None,
    ) -> Completion:
        payload = self.build_payload(messages, spec, json_schema)
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:500]
            raise LLMError(f"Ollama HTTP {e.code}: {detail}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            raise LLMError(f"Ollama request failed: {e}") from e
        latency = time.perf_counter() - start
        return parse_response(body, spec.model, latency, want_json=json_schema is not None)


def parse_response(body: str, model: str, latency_s: float, want_json: bool = False) -> Completion:
    try:
        data = json.loads(body)
    except json.JSONDecodeError as e:
        raise LLMError(f"Ollama returned non-JSON body: {body[:300]!r}") from e
    if "error" in data:
        raise LLMError(f"Ollama error: {data['error']}")

    text = (data.get("message") or {}).get("content", "")
    structured = None
    if want_json:
        try:
            structured = json.loads(text)
        except json.JSONDecodeError as e:
            raise LLMError(f"Ollama structured output is not valid JSON: {text[:300]!r}") from e
    return Completion(
        text=text,
        backend=OllamaBackend.name,
        model=model,
        input_tokens=int(data.get("prompt_eval_count") or 0),
        output_tokens=int(data.get("eval_count") or 0),
        cost_usd=0.0,  # local inference: no per-call charge
        latency_s=latency_s,
        structured=structured,
        raw=data,
    )
