"""Executor interface. Local subprocess now; Docker in Phase 5. The RLM loop only sees this."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

# Called when model code runs llm_query / llm_query_batched. Gets the prompts,
# returns one reply string per prompt (errors are returned as strings too).
LLMQueryHandler = Callable[[list[str]], list[str]]


@dataclass
class ExecResult:
    stdout: str
    error: str | None = None
    final: str | None = None
    timed_out: bool = False
    restarted: bool = False  # REPL state was lost (timeout or crash) and rebuilt


class ExecutorError(RuntimeError):
    pass


class Executor(Protocol):
    def start(self, context: str) -> None: ...

    def run(self, code: str, on_llm_query: LLMQueryHandler) -> ExecResult: ...

    def close(self) -> None: ...
