"""Summarize eval result files grouped by any columns.

    uv run python -m evals.summarize --runs run_a run_b --by memory target_chars
    uv run python -m evals.summarize --runs run_a --by label --markdown
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict

from llm.config import PROJECT_ROOT


def load(run_ids: list[str]) -> list[dict]:
    rows = []
    for rid in run_ids:
        with open(PROJECT_ROOT / "evals" / "results" / f"{rid}.jsonl", encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def summarize(rows: list[dict], by: list[str]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[tuple(r.get(k) for k in by)].append(r)
    out = []
    for key, rs in sorted(groups.items(), key=lambda kv: [str(x) for x in kv[0]]):
        scores = [r["score"] for r in rs]
        out.append({
            **dict(zip(by, key)),
            "n": len(rs),
            "score": statistics.mean(scores),
            "score_sd": statistics.stdev(scores) if len(scores) > 1 else 0.0,
            "exact": sum(s >= 0.99 for s in scores) / len(rs),
            "cost": statistics.mean(r["cost_usd"] for r in rs),
            "latency": statistics.median(r["latency_s"] for r in rs),
            "subcalls": statistics.mean(r.get("subcalls") or 0 for r in rs),
            "root_in": statistics.mean(r.get("root_input_tokens") or 0 for r in rs),
            "guidance": statistics.mean(r.get("guidance_chars") or 0 for r in rs),
            "not_final": sum(r["status"] not in ("final", "ok") for r in rs),
        })
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--by", nargs="+", default=["label"])
    p.add_argument("--markdown", action="store_true")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    stats = summarize(load(args.runs), args.by)
    cols = args.by + ["n", "score", "exact", "cost", "latency", "subcalls", "root_in", "guidance", "not_final"]
    fmt = {"score": "{:.2f}", "exact": "{:.2f}", "cost": "${:.3f}", "latency": "{:.0f}s",
           "subcalls": "{:.1f}", "root_in": "{:,.0f}", "guidance": "{:,.0f}"}
    if args.markdown:
        print("| " + " | ".join(cols) + " |")
        print("|" + " --- |" * len(cols))
    for s in stats:
        cells = [fmt.get(c, "{}").format(s[c]) if c in fmt else str(s[c]) for c in cols]
        if args.markdown:
            print("| " + " | ".join(cells) + " |")
        else:
            print("  ".join(f"{c}={v}" for c, v in zip(cols, cells)) + f"  (sd {s['score_sd']:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
