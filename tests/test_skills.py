from __future__ import annotations

import json

from llm import LLMClient, TraceLogger
from llm.config import BudgetConfig, Config
from llm.types import Completion, ModelSpec
from skills import (Skill, SkillBank, distill, load_trajectories, render_guidance, strip_guidance)


class BagOfWordsEmbedder:
    """Deterministic stand-in for bge-m3: word-count vectors over a fixed vocabulary."""

    VOCAB = "chunk batch count review delivery needle regex sum category verify sample".split()

    def embed(self, texts):
        return [[t.lower().count(w) + 0.01 for w in self.VOCAB] for t in texts]


def skill(title, when, kind="task", **kw):
    return Skill(id="", type=kind, task_tags=["reviews"], title=title, when_to_use=when,
                 procedure="p", pitfalls=kw.get("pitfalls", ""), source_runs=kw.get("runs", ["r1"]))


def test_add_merges_near_duplicates_and_keeps_distinct(tmp_path):
    bank = SkillBank(BagOfWordsEmbedder(), tmp_path / "b.json")
    a, merged = bank.add(skill("Chunk reviews and batch count", "count review chunk batch"))
    assert not merged and a.id.startswith("chunk-reviews")
    b, merged = bank.add(skill("Chunk reviews, batch count", "count review chunk batch",
                               pitfalls="do not count in sub-calls", runs=["r2"]))
    assert merged and b is a and a.source_runs == ["r1", "r2"] and "do not count" in a.pitfalls
    _, merged = bank.add(skill("Find the needle by regex", "needle regex"))
    assert not merged and len(bank.skills) == 2

    bank.save()
    again = SkillBank(BagOfWordsEmbedder(), tmp_path / "b.json")
    assert [s.id for s in again.skills] == [s.id for s in bank.skills]


def test_retrieve_ranks_by_similarity_and_success(tmp_path):
    bank = SkillBank(BagOfWordsEmbedder())
    good, _ = bank.add(skill("Review counting", "count review chunk batch verify sample"))
    other, _ = bank.add(skill("Needle", "needle regex"))
    gen, _ = bank.add(skill("Always verify", "verify sample", kind="general"))
    picked = bank.retrieve("count the delivery review", k_general=1, k_task=1)
    assert picked == [gen, good]

    bank.record_outcome([good.id], False)
    bank.record_outcome([good.id], False)
    bank.record_outcome([good.id], False)
    bank.record_outcome([good.id], False)
    assert good.success_rate == 1 / 6
    dropped = bank.prune(min_used=4, min_rate=0.3)
    assert dropped == [good] and good not in bank.skills and other in bank.skills


def test_guidance_round_trip():
    g = render_guidance([skill("T", "w")])
    system = "You are the root.\n\n" + g
    assert "### T" in g
    assert strip_guidance(system) == "You are the root."
    assert render_guidance([]) == ""


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_load_trajectories_joins_results(tmp_path):
    trace = tmp_path / "t.jsonl"
    _write(trace, [
        {"type": "rlm_start", "rlm_id": "a", "depth": 0, "query": "Q", "context_chars": 10,
         "root": "sonnet", "sub": "haiku", "guidance": None},
        {"type": "llm_call", "call_id": "c1", "depth": 0, "messages": [], "response": "x",
         "metadata": {"rlm_id": "a", "kind": "root"}},
        {"type": "rlm_step", "rlm_id": "a", "step": 1,
         "blocks": [{"code": "print(1)", "stdout": "1\n", "error": None}], "final": None},
        {"type": "rlm_end", "rlm_id": "a", "answer": "1", "stopped_reason": "final", "subcalls": 0},
        {"type": "rlm_start", "rlm_id": "nested", "depth": 1, "query": "q2", "context_chars": 1,
         "root": "s", "sub": "s"},
        {"type": "rlm_end", "rlm_id": "nested", "answer": "z", "stopped_reason": "final", "subcalls": 0},
    ])
    res = tmp_path / "r.jsonl"
    _write(res, [{"rlm_id": "a", "task": "needle", "variant": "train", "score": 1.0, "gold": "1"}])
    [t] = load_trajectories([trace], [res])
    assert t.success and t.task == "needle" and len(t.root_calls) == 1
    text = t.render()
    assert "print(1)" in text and "Correct answer: 1" in text


def test_distill_parses_structured_output(tmp_path):
    class FakeBackend:
        name = "fake"

        def complete(self, messages, spec, json_schema=None):
            assert json_schema["properties"]["skills"]["maxItems"] == 4
            out = {"skills": [{"type": "task", "title": " Batch it ", "when_to_use": "w",
                               "procedure": "p", "pitfalls": ""},
                              {"type": "general", "title": "Check", "when_to_use": "w2",
                               "procedure": "p2", "pitfalls": "x"}]}
            return Completion("", "fake", "m", 1, 1, 0.0, 0.0, structured=out)

    cfg = Config(models={"root": ModelSpec("root", "fake", "m")}, budget=BudgetConfig(), trace_dir=tmp_path)
    client = LLMClient(cfg, TraceLogger(tmp_path, run_id="t"), {"fake": FakeBackend()})
    from skills.trajectories import Trajectory
    t = Trajectory("a", "Q", 10, "r", "s", [], {"answer": "1"}, score=1.0)
    skills = distill(client, "reviews_llm", [t], [])
    assert [s.title for s in skills] == ["Batch it", "Check"]
    assert skills[0].task_tags == ["reviews_llm"] and skills[1].task_tags == []
    assert skills[0].source_runs == ["a"]


def test_sft_sample_strips_guidance_and_masks_only_assistant():
    from skills.trajectories import Trajectory
    from training.build_sft_data import trajectory_to_sample
    from training.sft import tokenize_conversation

    system = "ROOT SYSTEM\n\n" + render_guidance([skill("T", "w")])
    t = Trajectory("a", "Q", 10, "r", "s", [{"step": 1}, {"step": 2}], {"answer": "1"}, score=1.0)
    t.root_calls = [
        {"metadata": {"step": 1}, "messages": [{"role": "system", "content": system},
                                               {"role": "user", "content": "task"}], "response": "r1"},
        {"metadata": {"step": 2}, "messages": [{"role": "system", "content": system},
                                               {"role": "user", "content": "task"},
                                               {"role": "assistant", "content": "r1"},
                                               {"role": "user", "content": "out" * 2000}],
         "response": "FINAL"},
    ]
    s = trajectory_to_sample(t)
    roles = [m["role"] for m in s["messages"]]
    assert roles == ["system", "user", "assistant", "user", "assistant"]
    assert s["messages"][0]["content"] == "ROOT SYSTEM" and "<skills>" not in s["messages"][0]["content"]
    assert s["messages"][3]["content"].endswith("[truncated]")

    class CharTok:  # one token per character, ChatML template like Qwen3
        def apply_chat_template(self, msgs, tokenize=False, enable_thinking=False):
            out = ""
            for m in msgs:
                think = "<think>\n\n</think>\n\n" if m["role"] == "assistant" else ""
                out += f"<|im_start|>{m['role']}\n{think}{m['content']}<|im_end|>\n"
            return out

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(c) for c in text]}

    enc = tokenize_conversation(CharTok(), [{"role": "user", "content": "hi"},
                                            {"role": "assistant", "content": "ok"}], 1000)
    learned = "".join(chr(i) for i, lab in zip(enc["input_ids"], enc["labels"]) if lab != -100)
    assert learned == "ok<|im_end|>\n"
    assert len(enc["input_ids"]) == len(CharTok().apply_chat_template([{"role": "user", "content": "hi"},
                                                                       {"role": "assistant", "content": "ok"}]))
    assert tokenize_conversation(CharTok(), [{"role": "user", "content": "x" * 200}], 50) is None


def test_track_record_does_not_override_relevance():
    bank = SkillBank(BagOfWordsEmbedder())
    lucky, _ = bank.add(skill("Needle", "needle regex sum"))
    relevant, _ = bank.add(skill("Reviews", "review delivery count"))
    for _ in range(5):
        bank.record_outcome([lucky.id], True)  # lucky has a perfect record, relevant is unused
    assert bank.retrieve("count delivery review", k_general=0, k_task=1) == [relevant]
    assert bank.retrieve("needle regex", k_general=0, k_task=1) == [lucky]
