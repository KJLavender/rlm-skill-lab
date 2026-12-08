"""Build or grow a SkillBank from eval runs.

    uv run python -m skills.build_bank --runs run_A run_B --bank skills/data/bank.json

Only `train`-variant trajectories are used. For each task family, up to
--per-group successes and failures go to the distiller (root model via CLI); the
resulting skills are merged into the bank by embedding similarity.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict

from llm import LLMClient
from llm.config import PROJECT_ROOT
from skills import OllamaEmbedder, SkillBank, default_paths, distill, load_trajectories

DEFAULT_BANK = PROJECT_ROOT / "skills" / "data" / "bank.json"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="eval run ids (trace + results)")
    p.add_argument("--bank", default=str(DEFAULT_BANK))
    p.add_argument("--per-group", type=int, default=3)
    p.add_argument("--model", default="root", help="distiller model")
    p.add_argument("--prune", action="store_true", help="drop skills that keep failing")
    p.add_argument("--relative", action="store_true",
                   help="success = best third of each task family by closeness, not exact answers")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    client = LLMClient()
    base = client.config.backends.get("ollama", {}).get("base_url", "http://127.0.0.1:11434")
    bank = SkillBank(OllamaEmbedder(base_url=base), args.bank)
    traces, results = default_paths(args.runs)
    trajs = [t for t in load_trajectories(traces, results) if t.variant == "train" and t.task]
    groups: dict[str, list] = defaultdict(list)
    for t in trajs:
        groups[t.task].append(t)

    print(f"{len(trajs)} train trajectories in {len(groups)} task families; bank has {len(bank.skills)} skills")
    for task, ts in sorted(groups.items()):
        if args.relative:
            # Relative success: best third vs worst third of this family by how close
            # each run got. Needed when no run is exactly right (reviews_llm), which
            # otherwise leaves the distiller with failures only.
            ranked = sorted(ts, key=lambda t: t.quality, reverse=True)
            third = max(1, len(ranked) // 3)
            good, bad = ranked[:third], ranked[-third:] if len(ranked) > third else []
            good, bad = good[: args.per_group], bad[-args.per_group:] if bad else []
            print(f"  [{task}] relative: good quality {[round(t.quality, 3) for t in good]}, "
                  f"bad {[round(t.quality, 3) for t in bad]}")
        else:
            # Prefer runs that used sub-calls and few steps; failures sorted by how wrong they were.
            good = sorted([t for t in ts if t.success], key=lambda t: (len(t.steps), -t.end.get("subcalls", 0)))
            bad = sorted([t for t in ts if not t.success], key=lambda t: t.score or 0)
            good, bad = good[: args.per_group], bad[: args.per_group]
        new = distill(client, task, good, bad, model=args.model)
        for s in new:
            kept, merged = bank.add(s)
            print(f"  [{task}] {'merged into' if merged else 'added'} {kept.id}: {kept.title}")
    if args.prune:
        for s in bank.prune():
            print(f"  pruned {s.id} ({s.stats})")
    bank.save()
    print(f"bank: {len(bank.skills)} skills -> {args.bank}   distill cost ${client.total_cost_usd:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
