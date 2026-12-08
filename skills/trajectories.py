"""Turn trace files + eval results into labeled RLM trajectories."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from llm.config import PROJECT_ROOT


@dataclass
class Trajectory:
    rlm_id: str
    query: str
    context_chars: int
    root: str
    sub: str
    steps: list[dict]          # rlm_step records
    end: dict                  # rlm_end record
    root_calls: list[dict] = field(default_factory=list)  # llm_call records of the root model
    task: str | None = None
    variant: str | None = None
    score: float | None = None
    gold: str | None = None
    guidance: str | None = None

    @property
    def success(self) -> bool:
        return (self.score or 0.0) >= 0.99

    @property
    def quality(self) -> float:
        """How close the run got: count accuracy 1 - |answer - gold| / gold for numeric
        answers, else the task score. Lets near-misses be told apart from far misses."""
        try:
            gold = float(str(self.gold).replace(",", ""))
        except (TypeError, ValueError):
            return self.score or 0.0
        m = re.search(r"-?\d[\d,]*(?:\.\d+)?", str(self.end.get("answer") or ""))
        if not m or gold == 0:
            return self.score or 0.0
        return max(0.0, 1 - abs(float(m.group(0).replace(",", "")) - gold) / abs(gold))

    def render(self, max_chars: int = 6000, output_chars: int = 600) -> str:
        """Compact text form for distillation or few-shot memory."""
        parts = [f"Question: {self.query}", f"Context size: {self.context_chars:,} characters"]
        for st in self.steps:
            for b in st.get("blocks", []):
                out = (b.get("stdout") or "")[:output_chars]
                if b.get("error"):
                    out += f"\n[error] {b['error'][:300]}"
                parts.append(f"--- step {st['step']} code:\n{b['code']}\n--- output:\n{out}")
        parts.append(f"Final answer: {self.end.get('answer')}   (stopped: {self.end.get('stopped_reason')}, "
                     f"sub-calls: {self.end.get('subcalls')})")
        if self.gold is not None:
            parts.append(f"Correct answer: {self.gold}   score: {self.score}")
        text = "\n".join(parts)
        if len(text) > max_chars:
            head = max_chars // 2
            text = text[:head] + "\n...[middle of trajectory omitted]...\n" + text[-(max_chars - head):]
        return text


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_trajectories(trace_paths: list[Path], result_paths: list[Path] | None = None,
                      min_depth: int = 0, max_depth: int = 0) -> list[Trajectory]:
    """Collect RLM runs (default: top-level only) and attach eval outcomes by rlm_id."""
    results: dict[str, dict] = {}
    for p in result_paths or []:
        for r in _read_jsonl(p):
            if r.get("rlm_id"):
                results[r["rlm_id"]] = r

    trajs: dict[str, Trajectory] = {}
    calls: list[dict] = []
    for p in trace_paths:
        for rec in _read_jsonl(p):
            kind = rec.get("type")
            if kind == "rlm_start" and min_depth <= rec.get("depth", 0) <= max_depth:
                trajs[rec["rlm_id"]] = Trajectory(
                    rlm_id=rec["rlm_id"], query=rec["query"], context_chars=rec["context_chars"],
                    root=rec["root"], sub=rec["sub"], steps=[], end={},
                    guidance=rec.get("guidance"),
                )
            elif kind == "rlm_step" and rec["rlm_id"] in trajs:
                trajs[rec["rlm_id"]].steps.append(rec)
            elif kind == "rlm_end" and rec["rlm_id"] in trajs:
                trajs[rec["rlm_id"]].end = rec
            elif kind == "llm_call" and (rec.get("metadata") or {}).get("kind") == "root":
                calls.append(rec)
    for c in calls:
        t = trajs.get(c["metadata"].get("rlm_id"))
        if t is not None:
            t.root_calls.append(c)

    out = []
    for t in trajs.values():
        if not t.end:
            continue
        r = results.get(t.rlm_id)
        if r:
            t.task, t.variant, t.score, t.gold = r["task"], r["variant"], r["score"], r["gold"]
        out.append(t)
    return out


def default_paths(run_ids: list[str]) -> tuple[list[Path], list[Path]]:
    traces = [PROJECT_ROOT / "traces" / f"{rid}.jsonl" for rid in run_ids]
    results = [PROJECT_ROOT / "evals" / "results" / f"{rid}.jsonl" for rid in run_ids]
    return [p for p in traces if p.exists()], [p for p in results if p.exists()]
