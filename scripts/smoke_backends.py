"""Phase 0 check: send the same prompt through every backend, then verify the trace.

    uv run python scripts/smoke_backends.py
    uv run python scripts/smoke_backends.py --models root sub claude_cli:haiku

Exit code 0 means every call succeeded and every trace line has the required fields.
"""

from __future__ import annotations

import argparse
import sys

from llm import LLMClient, LLMError, read_trace

REQUIRED_FIELDS = [
    "run_id", "call_id", "parent_id", "depth", "backend", "model",
    "messages", "response", "input_tokens", "output_tokens", "cost_usd", "latency_s",
]

SYSTEM = "You are a precise assistant. Answer in one short sentence."
PROMPT = "What is 17 * 23? Give the number and nothing else."
EXPECTED = "391"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["root", "claude_cli:haiku", "sub"])
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    client = LLMClient()
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPT}]
    ok = True

    print(f"run_id: {client.run_id}\n")
    print(f"{'model':<24} {'backend':<11} {'in':>6} {'out':>5} {'cost $':>9} {'sec':>6}  answer")
    for name in args.models:
        try:
            out = client.complete(messages, model=name, metadata={"purpose": "phase0-smoke"})
        except LLMError as e:
            ok = False
            print(f"{name:<24} FAILED: {e}")
            continue
        answer = out.text.strip().replace("\n", " ")[:40]
        mark = "" if EXPECTED in out.text else "  (unexpected answer)"
        print(
            f"{out.model:<24} {out.backend:<11} {out.input_tokens:>6} {out.output_tokens:>5} "
            f"{out.cost_usd:>9.5f} {out.latency_s:>6.2f}  {answer}{mark}"
        )

    records = list(read_trace(client.tracer.path))
    print(f"\ntrace: {client.tracer.path} ({len(records)} lines)")
    for r in records:
        missing = [f for f in REQUIRED_FIELDS if f not in r]
        if r.get("error"):
            ok = False
            print(f"  {r['call_id']}: error recorded: {r['error']}")
        elif missing:
            ok = False
            print(f"  {r['call_id']}: missing fields {missing}")
        elif r["backend"] == "claude_cli" and r["cost_usd"] <= 0:
            ok = False
            print(f"  {r['call_id']}: claude_cli call has zero cost")
    print(f"total cost (estimated): ${client.total_cost_usd:.5f}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
