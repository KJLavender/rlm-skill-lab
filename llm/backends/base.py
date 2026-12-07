from __future__ import annotations

from typing import Any, Protocol

from llm.types import Completion, Message, ModelSpec


class Backend(Protocol):
    name: str

    def complete(
        self,
        messages: list[Message],
        spec: ModelSpec,
        json_schema: dict[str, Any] | None = None,
    ) -> Completion: ...


def split_system(messages: list[Message]) -> tuple[str | None, list[Message]]:
    """Pull system messages out (joined) and return the rest in order."""
    system_parts = [m["content"] for m in messages if m["role"] == "system"]
    rest = [m for m in messages if m["role"] != "system"]
    return ("\n\n".join(system_parts) if system_parts else None), rest
