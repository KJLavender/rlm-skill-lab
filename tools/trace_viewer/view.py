"""Print an RLM trace as a tree: each step's root call, code, output and sub-calls.

    uv run python tools/trace_viewer/view.py                 # latest trace file
    uv run python tools/trace_viewer/view.py traces/run_x.jsonl --rlm rlm_abc --full
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _clip_lines(text: str, max_lines: int, max_width: int = 160) -> list[str]:
    lines = (text or "").splitlines() or [""]
    out = [ln if len(ln) <= max_width else ln[:max_width] + " …" for ln in lines[:max_lines]]
    if len(lines) > max_lines:
        out.append(f"… ({len(lines) - max_lines} more lines)")
    return out


def _one_line(text: str, width: int = 90) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= width else t[:width] + "…"


def _call_summary(c: dict) -> str:
    if c.get("error"):
        return f"{c['model']}  ERROR {c['error']}"
    return (f"{c['model']}  in={c.get('input_tokens', 0):,} out={c.get('output_tokens', 0):,} "
            f"${c.get('cost_usd', 0):.4f} {c.get('latency_s', 0):.1f}s")


def render(records: list[dict], only_rlm: str | None, full: bool) -> str:
    code_lines = 10_000 if full else 15
    out_lines = 10_000 if full else 8
    calls_by_parent: dict[str | None, list[dict]] = defaultdict(list)
    calls_by_id: dict[str, dict] = {}
    for r in records:
        if r.get("type", "llm_call") == "llm_call":
            calls_by_id[r["call_id"]] = r
            calls_by_parent[r.get("parent_id")].append(r)

    lines: list[str] = []
    shown_calls: set[str] = set()
    for r in records:
        kind = r.get("type", "llm_call")
        if only_rlm and r.get("rlm_id") != only_rlm:
            continue
        if kind == "rlm_start":
            lines.append("")
            lines.append(f"RLM {r['rlm_id']}  root={r['root']} sub={r['sub']}  "
                         f"context={r['context_chars']:,} chars")
            lines.append(f"│ query: {_one_line(r['query'], 140)}")
        elif kind == "rlm_step":
            root = calls_by_id.get(r.get("root_call_id") or "", {})
            shown_calls.add(root.get("call_id", ""))
            lines.append("│")
            lines.append(f"├─ step {r['step']}  {_call_summary(root) if root else ''}")
            for i, b in enumerate(r["blocks"], 1):
                lines.append(f"│  ├─ code [{i}]")
                lines += [f"│  │   {ln}" for ln in _clip_lines(b["code"], code_lines)]
                status = " TIMEOUT" if b.get("timed_out") else (" RESTARTED" if b.get("restarted") else "")
                lines.append(f"│  ├─ output [{i}] ({b.get('stdout_chars', len(b['stdout'])):,} chars){status}")
                body = b["stdout"] + (f"\n[error] {b['error']}" if b.get("error") else "")
                lines += [f"│  │   {ln}" for ln in _clip_lines(body, out_lines)]
            if not r["blocks"]:
                lines.append("│  ├─ (no code block)")
                if root.get("response"):
                    lines += [f"│  │   {ln}" for ln in _clip_lines(root["response"], out_lines)]
            subs = calls_by_parent.get(r.get("root_call_id"), [])
            if subs:
                cost = sum(s.get("cost_usd", 0) for s in subs)
                errs = sum(1 for s in subs if s.get("error"))
                lines.append(f"│  └─ {len(subs)} sub-calls  ${cost:.4f}" + (f"  {errs} errors" if errs else ""))
                show = subs if full else subs[:3]
                for s in show:
                    shown_calls.add(s["call_id"])
                    prompt = s["messages"][-1]["content"] if s.get("messages") else ""
                    lines.append(f"│      · {_call_summary(s)}")
                    lines.append(f"│        prompt ({len(prompt):,} chars): {_one_line(prompt)}")
                    lines.append(f"│        reply: {_one_line(s.get('response') or '')}")
                if len(subs) > len(show):
                    lines.append(f"│      · … {len(subs) - len(show)} more (use --full)")
                    shown_calls.update(s["call_id"] for s in subs)
            if r.get("final") is not None:
                lines.append(f"│  ★ FINAL: {_one_line(str(r['final']), 140)}")
        elif kind == "rlm_end":
            lines.append("│")
            lines.append(f"└─ END {r['stopped_reason']}  steps={r['steps']} subcalls={r['subcalls']} "
                         f"${r['cost_usd']:.4f} {r['latency_s']:.1f}s")
            lines.append(f"   answer: {_one_line(str(r['answer']), 140)}")
            if r.get("error"):
                lines.append(f"   error: {r['error']}")

    if not only_rlm:
        others = [c for c in calls_by_id.values()
                  if c["call_id"] not in shown_calls and (c.get("metadata") or {}).get("kind") != "root"]
        if others:
            lines.append("")
            lines.append(f"Other calls ({len(others)})")
            for c in others:
                meta = c.get("metadata") or {}
                tag = " ".join(f"{k}={v}" for k, v in meta.items())
                lines.append(f"  · {_call_summary(c)}  {tag}")
    return "\n".join(lines).lstrip("\n")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("trace", nargs="?", help="trace file (default: newest in traces/)")
    p.add_argument("--rlm", help="only show this rlm_id")
    p.add_argument("--full", action="store_true", help="do not truncate code, output or sub-calls")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    path = Path(args.trace) if args.trace else max(
        (ROOT / "traces").glob("*.jsonl"), key=lambda f: f.stat().st_mtime, default=None
    )
    if path is None:
        print("no trace files found")
        return 1
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    print(f"{path}\n")
    print(render(records, args.rlm, args.full))
    return 0


if __name__ == "__main__":
    sys.exit(main())
