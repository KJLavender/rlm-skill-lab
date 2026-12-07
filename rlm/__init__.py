"""Recursive Language Model loop.

    import rlm
    result = rlm.completion(long_text, "How many orders were refunded?")
    print(result.answer, result.cost_usd, result.subcalls)
"""

from __future__ import annotations

from typing import Any

from rlm.core import RLM, RLMResult, RLMSettings, fit_messages, root_char_limit, subcall_char_limit


def completion(context: str, query: str, *, root: str = "root", sub: str = "sub", **settings: Any) -> RLMResult:
    """Run one RLM query with the default client (configs/default.yaml or $RLM_CONFIG)."""
    import llm

    client = llm.get_client()
    s = RLMSettings.from_config(client.config, **settings)
    return RLM(client, root=root, sub=sub, settings=s).completion(context, query)


__all__ = [
    "RLM", "RLMResult", "RLMSettings", "completion",
    "fit_messages", "root_char_limit", "subcall_char_limit",
]
