from __future__ import annotations

from llm import LLMClient, LLMError, TraceLogger, read_trace
from llm.config import BudgetConfig, Config
from llm.types import Completion, ModelSpec
from rlm import RLM, RLMSettings
from rlm.parser import extract_code_blocks, extract_text_final


class ScriptedBackend:
    """Root model replies come from a script; sub-model replies echo the prompt length."""

    name = "fake"

    def __init__(self, root_replies, root_cost=0.01, sub_cost=0.001, fail_root=False):
        self.root_replies = list(root_replies)
        self.root_cost = root_cost
        self.sub_cost = sub_cost
        self.fail_root = fail_root
        self.root_prompts = []

    def complete(self, messages, spec, json_schema=None):
        if spec.model == "root-m":
            self.root_prompts.append(list(messages))
            if self.fail_root:
                raise LLMError("cli down")
            text = self.root_replies.pop(0) if self.root_replies else "no code here"
            cost = self.root_cost
        else:
            text = f"len={len(messages[-1]['content'])}"
            cost = self.sub_cost
        return Completion(text, "fake", spec.model, 1, 1, cost, 0.0)


def make(tmp_path, replies, **settings):
    cfg = Config(
        models={
            "root": ModelSpec("root", "fake", "root-m"),
            "sub": ModelSpec("sub", "fake", "sub-m", {"max_prompt_chars": 100}),
        },
        budget=BudgetConfig(),
        trace_dir=tmp_path,
    )
    backend = ScriptedBackend(replies, **{k: settings.pop(k) for k in list(settings) if k in ("root_cost", "sub_cost", "fail_root")})
    client = LLMClient(cfg, TraceLogger(tmp_path, run_id="t"), {"fake": backend})
    s = RLMSettings(exec_timeout_s=10, **settings)
    return RLM(client, settings=s), backend, client


def block(code):
    return f"Let me look.\n```repl\n{code}\n```"


# ---- parser ----

def test_extract_blocks():
    text = "a\n```repl\nx = 1\n```\nb\n```python\nprint(x)\n```\n```\nnot code\n```"
    assert extract_code_blocks(text) == ["x = 1", "print(x)"]


def test_text_final_ignores_code_blocks():
    assert extract_text_final('```repl\nFINAL("no")\n```') is None
    assert extract_text_final('done\nFINAL("42")') == ("answer", "42")
    assert extract_text_final("FINAL_VAR(result)") == ("var", "result")


# ---- loop ----

def test_happy_path_with_subcalls(tmp_path):
    replies = [
        block("print(len(context))"),
        block("parts = llm_query_batched([context[:10], context[10:]])\nprint(parts)"),
        block("FINAL(parts[0])"),
    ]
    rlm, backend, client = make(tmp_path, replies)
    res = rlm.completion("x" * 30, "how long?")

    assert res.stopped_reason == "final"
    assert res.answer == "len=10"
    assert res.steps == 3 and res.subcalls == 2
    assert abs(res.cost_usd - (3 * 0.01 + 2 * 0.001)) < 1e-9

    # Root model never sees the full context, only the preview and REPL output.
    second_prompt = backend.root_prompts[1]
    assert "[block 1 output]\n30" in second_prompt[-1]["content"]

    records = list(read_trace(client.tracer.path))
    kinds = [r["type"] for r in records]
    assert kinds[0] == "rlm_start" and kinds[-1] == "rlm_end"
    subs = [r for r in records if r["type"] == "llm_call" and r["depth"] == 1]
    root_calls = [r for r in records if r["type"] == "llm_call" and r["depth"] == 0]
    assert len(subs) == 2
    assert {s["parent_id"] for s in subs} == {root_calls[1]["call_id"]}


def test_subcall_too_long_is_refused_with_message(tmp_path):
    replies = [block("r = llm_query(context)\nprint(r)"), block("FINAL('x')")]
    rlm, _, _ = make(tmp_path, replies)
    res = rlm.completion("y" * 500, "q")
    assert res.subcalls == 0
    step = [r for r in read_trace(rlm.client.tracer.path) if r["type"] == "rlm_step"][0]
    assert "over the 100 limit" in step["blocks"][0]["stdout"]


def test_subcall_limit(tmp_path):
    replies = [block("print(llm_query_batched(['a'] * 5))"), block("FINAL('x')")]
    rlm, _, _ = make(tmp_path, replies, max_subcalls=3)
    res = rlm.completion("ctx", "q")
    assert res.subcalls == 3


def test_cost_limit_stops_run(tmp_path):
    replies = [block("print(1)")] * 10
    rlm, _, _ = make(tmp_path, replies, max_cost_usd=0.025, root_cost=0.01)
    res = rlm.completion("ctx", "q")
    assert res.stopped_reason == "budget"
    assert res.steps == 3


def test_max_steps_and_last_step_reminder(tmp_path):
    replies = [block("print(1)")] * 5
    rlm, backend, _ = make(tmp_path, replies, max_steps=3)
    res = rlm.completion("ctx", "q")
    assert res.stopped_reason == "max_steps" and res.answer is None
    assert "last step" in backend.root_prompts[2][-1]["content"]


def test_no_code_reply_gets_nudged_then_text_final_accepted(tmp_path):
    replies = ["I think the answer is clear.", 'Final answer:\nFINAL("blue")']
    rlm, backend, _ = make(tmp_path, replies)
    res = rlm.completion("ctx", "q")
    assert res.answer == "blue" and res.stopped_reason == "final"
    assert "no ```repl block" in backend.root_prompts[1][-1]["content"]


def test_root_failure_is_reported(tmp_path):
    rlm, backend, _ = make(tmp_path, [], fail_root=True)
    res = rlm.completion("ctx", "q")
    assert res.stopped_reason == "error"
    assert "cli down" in res.error
    assert len(backend.root_prompts) == 2  # one retry


# ---- history fitting (local root model) ----

def test_fit_messages_keeps_task_and_recent_steps():
    from rlm import fit_messages

    msgs = [{"role": "system", "content": "S" * 100}, {"role": "user", "content": "TASK"}]
    for i in range(10):
        msgs += [{"role": "assistant", "content": f"code{i}" + "x" * 300},
                 {"role": "user", "content": f"out{i}" + "y" * 300}]
    assert fit_messages(msgs, None) is msgs
    fitted = fit_messages(msgs, 2000)
    assert fitted[0] == msgs[0]
    assert fitted[1]["content"].startswith("TASK") and "left out" in fitted[1]["content"]
    assert fitted[-1]["content"].startswith("out9")
    assert [m["role"] for m in fitted[2:]] == ["assistant", "user"] * ((len(fitted) - 2) // 2)
    assert sum(len(m["content"]) for m in fitted) <= 2000
    assert msgs[1]["content"] == "TASK"  # original untouched


def test_fit_messages_cuts_a_single_huge_step():
    from rlm import fit_messages

    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "T"},
            {"role": "assistant", "content": "code"}, {"role": "user", "content": "z" * 50_000}]
    fitted = fit_messages(msgs, 5000)
    assert fitted[-1]["content"].startswith("[earlier output cut]")
    assert len(fitted[-1]["content"]) < 6000


def test_root_char_limit_only_for_ollama():
    from rlm import root_char_limit

    assert root_char_limit(ModelSpec("r", "claude_cli", "sonnet")) is None
    assert root_char_limit(ModelSpec("r", "ollama", "q", {"num_ctx": 16384})) == (16384 - 2048) * 2


# ---- depth 2 ----

class TwoLevelBackend:
    """root-m follows a script; sub-m acts as the nested RLM's root and answers with
    the length of its own context via code."""

    name = "fake"

    def __init__(self, root_replies):
        self.root_replies = list(root_replies)
        self.sub_calls = 0

    def complete(self, messages, spec, json_schema=None):
        if spec.model == "root-m":
            text = self.root_replies.pop(0)
        else:
            self.sub_calls += 1
            text = block("FINAL(f'nested saw {len(context)} chars')")
        return Completion(text, "fake", spec.model, 1, 1, 0.01, 0.0)


def test_depth_two_runs_nested_rlm(tmp_path):
    cfg = Config(
        models={"root": ModelSpec("root", "fake", "root-m"), "sub": ModelSpec("sub", "fake", "sub-m")},
        budget=BudgetConfig(),
        trace_dir=tmp_path,
    )
    backend = TwoLevelBackend([block("r = llm_query('do it: ' + context)\nprint(r)\nFINAL(r)")])
    client = LLMClient(cfg, TraceLogger(tmp_path, run_id="t"), {"fake": backend})
    rlm = RLM(client, settings=RLMSettings(max_depth=2, exec_timeout_s=10))
    res = rlm.completion("a" * 500, "q")

    assert res.answer == "nested saw 507 chars"  # len("do it: ") == 7, plus 500
    assert res.subcalls == 1 and backend.sub_calls == 1
    assert abs(res.cost_usd - 0.02) < 1e-9  # parent root call + nested root call

    records = list(read_trace(client.tracer.path))
    starts = [r for r in records if r["type"] == "rlm_start"]
    assert [s["depth"] for s in starts] == [0, 1]
    assert starts[0]["nested_subcalls"] is True and starts[1]["nested_subcalls"] is False
    nested_root_call = [r for r in records if r["type"] == "llm_call" and r["depth"] == 1][0]
    parent_root_call = [r for r in records if r["type"] == "llm_call" and r["depth"] == 0][0]
    assert nested_root_call["parent_id"] == parent_root_call["call_id"]
