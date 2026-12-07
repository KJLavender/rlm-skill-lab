"""Unified LLM access for the lab.

    import llm
    out = llm.complete([{"role": "user", "content": "hi"}], model="sub")
    print(out.text, out.cost_usd)

`llm.complete` uses a process-wide default client built from configs/default.yaml
(or $RLM_CONFIG). Build an `LLMClient` yourself to control the config or trace file.
"""

from __future__ import annotations

from typing import Any

from llm.client import BudgetExceeded, LLMClient
from llm.config import Config, load_config
from llm.trace import TraceLogger, read_trace
from llm.types import Completion, LLMError, Message, ModelSpec

_default_client: LLMClient | None = None


def get_client() -> LLMClient:
    global _default_client
    if _default_client is None:
        _default_client = LLMClient()
    return _default_client


def complete(messages: list[Message] | str, model: str = "root", **kwargs: Any) -> Completion:
    return get_client().complete(messages, model=model, **kwargs)


__all__ = [
    "BudgetExceeded",
    "Completion",
    "Config",
    "LLMClient",
    "LLMError",
    "Message",
    "ModelSpec",
    "TraceLogger",
    "complete",
    "get_client",
    "load_config",
    "read_trace",
]
