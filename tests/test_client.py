from __future__ import annotations

import pytest

from llm import BudgetExceeded, LLMClient, LLMError, TraceLogger, read_trace
from llm.config import BudgetConfig, Config
from llm.types import Completion, ModelSpec


class FakeBackend:
    name = "fake"

    def __init__(self, cost: float = 0.01, fail: bool = False):
        self.cost = cost
        self.fail = fail
        self.calls: list[tuple] = []

    def complete(self, messages, spec, json_schema=None):
        self.calls.append((messages, spec, json_schema))
        if self.fail:
            raise LLMError("boom")
        return Completion(
            text=f"echo:{messages[-1]['content']}",
            backend="fake",
            model=spec.model,
            input_tokens=10,
            output_tokens=3,
            cost_usd=self.cost,
            latency_s=0.01,
        )


def make_client(tmp_path, backend=None, cap=5.0):
    config = Config(
        models={
            "root": ModelSpec("root", "fake", "big", {"effort": "medium"}),
            "sub": ModelSpec("sub", "fake", "small"),
        },
        budget=BudgetConfig(max_cost_usd_per_experiment=cap),
        trace_dir=tmp_path,
    )
    backend = backend or FakeBackend()
    client = LLMClient(config, TraceLogger(tmp_path, run_id="t"), {"fake": backend})
    return client, backend


def test_alias_routes_to_model_and_traces(tmp_path):
    client, backend = make_client(tmp_path)
    out = client.complete("hello", model="sub", parent_id="call_parent", depth=1)

    assert out.text == "echo:hello"
    assert out.model == "small"
    assert out.call_id.startswith("call_")
    assert backend.calls[0][0] == [{"role": "user", "content": "hello"}]

    [rec] = list(read_trace(client.tracer.path))
    assert rec["run_id"] == "t"
    assert rec["call_id"] == out.call_id
    assert rec["parent_id"] == "call_parent"
    assert rec["depth"] == 1
    assert rec["response"] == "echo:hello"
    assert rec["input_tokens"] == 10 and rec["output_tokens"] == 3
    assert rec["cost_usd"] == pytest.approx(0.01)
    assert rec["error"] is None


def test_backend_colon_model_inherits_backend_options(tmp_path):
    client, backend = make_client(tmp_path)
    client.complete("x", model="fake:other-model")
    spec = backend.calls[0][1]
    assert spec.model == "other-model"
    assert spec.options == {"effort": "medium"}


def test_unknown_model_raises(tmp_path):
    client, _ = make_client(tmp_path)
    with pytest.raises(KeyError):
        client.complete("x", model="nope")


def test_failed_call_is_traced_and_reraised(tmp_path):
    client, _ = make_client(tmp_path, backend=FakeBackend(fail=True))
    with pytest.raises(LLMError):
        client.complete("x")
    [rec] = list(read_trace(client.tracer.path))
    assert "boom" in rec["error"]
    assert client.total_cost_usd == 0


def test_budget_cap_stops_further_calls(tmp_path):
    client, backend = make_client(tmp_path, backend=FakeBackend(cost=0.3), cap=0.5)
    client.complete("1")
    client.complete("2")  # cumulative 0.6, over the cap after this call
    with pytest.raises(BudgetExceeded):
        client.complete("3")
    assert len(backend.calls) == 2
    assert client.total_cost_usd == pytest.approx(0.6)
