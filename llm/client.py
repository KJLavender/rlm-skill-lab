"""Unified LLM client: routes a model alias to a backend, traces every call, enforces the
experiment-level cost cap."""

from __future__ import annotations

import threading
from typing import Any

from llm.backends import Backend, ClaudeCliBackend, OllamaBackend
from llm.backends.hf import HFBackend
from llm.config import Config, load_config
from llm.trace import TraceLogger, new_id
from llm.types import Completion, Message, ModelSpec


class BudgetExceeded(RuntimeError):
    """The experiment's cost cap was reached; no further calls are made."""


def build_backends(config: Config) -> dict[str, Backend]:
    cli_cfg = config.backends.get("claude_cli", {})
    ollama_cfg = config.backends.get("ollama", {})
    return {
        "claude_cli": ClaudeCliBackend(timeout_s=cli_cfg.get("timeout_s", 300)),
        "ollama": OllamaBackend(
            base_url=ollama_cfg.get("base_url", "http://127.0.0.1:11434"),
            timeout_s=ollama_cfg.get("timeout_s", 600),
        ),
        "hf": HFBackend(),  # torch is only imported on first use
    }


class LLMClient:
    def __init__(
        self,
        config: Config | None = None,
        tracer: TraceLogger | None = None,
        backends: dict[str, Backend] | None = None,
    ):
        self.config = config or load_config()
        self.tracer = tracer or TraceLogger(self.config.trace_dir)
        self.backends = backends if backends is not None else build_backends(self.config)
        self.total_cost_usd = 0.0
        self._lock = threading.Lock()

    @property
    def run_id(self) -> str:
        return self.tracer.run_id

    def resolve(self, model: str) -> ModelSpec:
        """`model` is a config alias ("root", "sub") or "<backend>:<model>", e.g. "ollama:qwen3.5:4b"."""
        if model in self.config.models:
            return self.config.models[model]
        backend, sep, name = model.partition(":")
        if sep and backend in self.backends:
            base = next(
                (s for s in self.config.models.values() if s.backend == backend), None
            )
            options = dict(base.options) if base else {}
            return ModelSpec(alias=model, backend=backend, model=name, options=options)
        raise KeyError(f"unknown model {model!r}; aliases: {sorted(self.config.models)}")

    def complete(
        self,
        messages: list[Message] | str,
        model: str = "root",
        *,
        json_schema: dict[str, Any] | None = None,
        parent_id: str | None = None,
        depth: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> Completion:
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        spec = self.resolve(model)
        backend = self.backends[spec.backend]

        cap = self.config.budget.max_cost_usd_per_experiment
        with self._lock:
            if self.total_cost_usd >= cap:
                raise BudgetExceeded(
                    f"experiment cost ${self.total_cost_usd:.4f} reached cap ${cap:.2f}"
                )

        call_id = new_id("call")
        record: dict[str, Any] = {
            "type": "llm_call",
            "call_id": call_id,
            "parent_id": parent_id,
            "depth": depth,
            "alias": spec.alias,
            "backend": spec.backend,
            "model": spec.model,
            "messages": messages,
            "json_schema": json_schema,
            "metadata": metadata or {},
        }
        try:
            result = backend.complete(messages, spec, json_schema=json_schema)
        except Exception as e:
            self.tracer.log({**record, "error": f"{type(e).__name__}: {e}"})
            raise

        result.call_id = call_id
        with self._lock:
            self.total_cost_usd += result.cost_usd
            cumulative = self.total_cost_usd
        self.tracer.log(
            {
                **record,
                "response": result.text,
                "structured": result.structured,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "cost_usd": result.cost_usd,
                "cumulative_cost_usd": cumulative,
                "latency_s": round(result.latency_s, 3),
                "error": None,
            }
        )
        return result
