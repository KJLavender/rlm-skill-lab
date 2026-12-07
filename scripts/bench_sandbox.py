"""Phase 5 experiment: one sandbox per code execution vs one shared sandbox per RLM run.

    uv run python scripts/bench_sandbox.py --n 10

"per-exec" starts a fresh sandbox (with a 100K-char context) for every code block and
closes it afterwards, which isolates steps from each other. "shared" starts one sandbox
and runs every block in it, which is what the RLM loop does.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time

from executors import make_executor
from llm.config import load_config

CONTEXT = "x" * 100_000
CODE = "import re\nn = len(re.findall('x', context))\nprint(n)"


def noop(prompts):
    return ["" for _ in prompts]


def bench(kind: str, n: int, options: dict) -> dict:
    per_exec = []
    for _ in range(n):
        t = time.perf_counter()
        ex = make_executor(kind, 30, **options)
        ex.start(CONTEXT)
        ex.run(CODE, noop)
        ex.close()
        per_exec.append(time.perf_counter() - t)

    t = time.perf_counter()
    ex = make_executor(kind, 30, **options)
    ex.start(CONTEXT)
    startup = time.perf_counter() - t
    shared = []
    for _ in range(n):
        t = time.perf_counter()
        ex.run(CODE, noop)
        shared.append(time.perf_counter() - t)
    t = time.perf_counter()
    ex.close()
    teardown = time.perf_counter() - t
    return {
        "per_exec_median_s": statistics.median(per_exec),
        "shared_startup_s": startup,
        "shared_exec_median_s": statistics.median(shared),
        "shared_teardown_s": teardown,
        "per_exec_total_s": sum(per_exec),
        "shared_total_s": startup + sum(shared) + teardown,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--kinds", nargs="+", default=["local", "docker"])
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    exec_cfg = load_config().extras.get("executor") or {}

    print(f"{args.n} code blocks, 100K-char context\n")
    print(f"{'kind':<8} {'per-exec (each)':>16} {'shared start':>13} {'shared exec':>12} "
          f"{'per-exec total':>15} {'shared total':>13}")
    for kind in args.kinds:
        r = bench(kind, args.n, dict(exec_cfg.get(kind) or {}))
        print(f"{kind:<8} {r['per_exec_median_s']:>15.3f}s {r['shared_startup_s']:>12.3f}s "
              f"{r['shared_exec_median_s']:>11.4f}s {r['per_exec_total_s']:>14.2f}s {r['shared_total_s']:>12.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
