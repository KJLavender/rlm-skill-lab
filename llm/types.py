"""Shared data types for every LLM backend."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Messages use the OpenAI-style shape: {"role": "system"|"user"|"assistant", "content": str}
Message = dict[str, str]


class LLMError(RuntimeError):
    """A backend call failed (process error, HTTP error, or the model reported an error)."""


@dataclass
class ModelSpec:
    """Which backend and model serve a given alias, plus backend-specific options."""

    alias: str
    backend: str
    model: str
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class Completion:
    text: str
    backend: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    structured: Any | None = None
    call_id: str | None = None
    raw: dict[str, Any] | None = field(default=None, repr=False)
