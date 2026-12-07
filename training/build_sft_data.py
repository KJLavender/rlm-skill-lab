"""Phase 4 data: successful root-model conversations with the skill text removed.

    uv run python -m training.build_sft_data --runs run_X run_Y --out training/data/sft.jsonl

For each successful top-level RLM run, the last root call's `messages` already hold
the whole conversation (system, task, every earlier reply and REPL output); adding its
response gives the full multi-turn sample. The <skills> block is stripped from the
system prompt, so the student has to learn the decomposition without being told.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from llm.config import PROJECT_ROOT
from skills import default_paths, load_trajectories, strip_guidance

OUT_DEFAULT = PROJECT_ROOT / "training" / "data" / "sft.jsonl"


def trajectory_to_sample(t, max_output_chars: int = 2500) -> dict | None:
    if not t.root_calls:
        return None
    last = max(t.root_calls, key=lambda c: (c.get("metadata") or {}).get("step", 0))
    if last.get("error") or not last.get("response"):
        return None
    msgs = [dict(m) for m in last["messages"]] + [{"role": "assistant", "content": last["response"]}]
    if msgs[0]["role"] == "system":
        msgs[0]["content"] = strip_guidance(msgs[0]["content"])
    # Long REPL outputs make samples too long for a small model's training window;
    # keep their start, which is what the next reply mostly reacts to.
    for m in msgs[2:]:
        if m["role"] == "user" and len(m["content"]) > max_output_chars:
            m["content"] = m["content"][:max_output_chars] + "\n... [truncated]"
    return {"rlm_id": t.rlm_id, "task": t.task, "steps": len(t.steps), "messages": msgs}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", default=str(OUT_DEFAULT))
    p.add_argument("--require-guidance", action="store_true",
                   help="only use runs that had SkillBank guidance in their prompt")
    p.add_argument("--max-chars", type=int, default=24_000, help="drop samples longer than this")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    traces, results = default_paths(args.runs)
    trajs = [t for t in load_trajectories(traces, results) if t.success and t.variant == "train"]
    if args.require_guidance:
        trajs = [t for t in trajs if t.guidance]
    samples, too_long = [], 0
    for t in trajs:
        s = trajectory_to_sample(t)
        if s is None:
            continue
        if sum(len(m["content"]) for m in s["messages"]) > args.max_chars:
            too_long += 1
            continue
        samples.append(s)
    random.Random(args.seed).shuffle(samples)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in samples), encoding="utf-8")
    by_task: dict[str, int] = {}
    for s in samples:
        by_task[s["task"]] = by_task.get(s["task"], 0) + 1
    print(f"{len(samples)} samples {by_task} (dropped {too_long} too long) -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
