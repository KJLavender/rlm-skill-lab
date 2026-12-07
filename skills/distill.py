"""Distill RLM trajectories into skills (SkillRL-style: successes -> procedures,
failures -> pitfalls)."""

from __future__ import annotations

from llm import LLMClient
from skills.bank import Skill
from skills.trajectories import Trajectory

DISTILL_SYSTEM = """\
You study how a model solved long-context questions with a Python REPL (variable \
`context`, sub-model calls via llm_query / llm_query_batched, FINAL to answer). \
You turn its runs into short, reusable strategy notes for future runs on different \
but similar questions. Be concrete about decomposition: how to inspect the data, how \
to split it, what to send to sub-calls and in what format, how to combine and check \
results. Never include answers, numbers or names specific to one run."""

DISTILL_SCHEMA = {
    "type": "object",
    "properties": {"skills": {"type": "array", "maxItems": 4, "items": {
        "type": "object",
        "properties": {
            "type": {"type": "string", "enum": ["general", "task"]},
            "title": {"type": "string"},
            "when_to_use": {"type": "string"},
            "procedure": {"type": "string"},
            "pitfalls": {"type": "string"},
        },
        "required": ["type", "title", "when_to_use", "procedure", "pitfalls"]}}},
    "required": ["skills"],
}


def build_prompt(task_tag: str, successes: list[Trajectory], failures: list[Trajectory],
                 max_chars_each: int = 5000) -> str:
    parts = [f"Task family: {task_tag}\n"]
    if successes:
        parts.append("## Successful runs (extract what to DO)\n")
        parts += [f"### Run {i + 1}\n{t.render(max_chars_each)}\n" for i, t in enumerate(successes)]
    if failures:
        parts.append("## Failed or partly wrong runs (extract what to AVOID)\n")
        parts += [f"### Run {i + 1}\n{t.render(max_chars_each)}\n" for i, t in enumerate(failures)]
    parts.append(
        "Write 1-4 skills. Use type 'task' for advice specific to this task family and "
        "'general' for advice that would help on any long-context question. Put the steps "
        "that worked in `procedure` and the mistakes seen in failed runs in `pitfalls` "
        "(empty string if none). Keep each field under 70 words."
    )
    return "\n".join(parts)


def distill(client: LLMClient, task_tag: str, successes: list[Trajectory], failures: list[Trajectory],
            model: str = "root") -> list[Skill]:
    if not successes and not failures:
        return []
    out = client.complete(
        [{"role": "system", "content": DISTILL_SYSTEM},
         {"role": "user", "content": build_prompt(task_tag, successes, failures)}],
        model=model,
        json_schema=DISTILL_SCHEMA,
        metadata={"kind": "distill", "task_tag": task_tag},
    )
    sources = [t.rlm_id for t in successes + failures]
    skills = []
    for s in (out.structured or {}).get("skills", []):
        skills.append(Skill(
            id="", type=s["type"], task_tags=[task_tag] if s["type"] == "task" else [],
            title=s["title"].strip(), when_to_use=s["when_to_use"].strip(),
            procedure=s["procedure"].strip(), pitfalls=s["pitfalls"].strip(),
            source_runs=sources,
        ))
    return skills
