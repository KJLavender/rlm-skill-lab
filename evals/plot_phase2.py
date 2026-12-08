"""Phase 2 chart: accuracy against cost and against latency, one point per setting.

    uv run python -m evals.plot_phase2 --runs run_A run_B run_C run_D --out docs/phase2.svg

Two separate panels (cost, latency) instead of one chart with two y-scales. Each point
is labeled with its setting, so there is no legend. The SVG follows the viewer's
light/dark preference.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from evals.tasks import _first_number
from llm.config import PROJECT_ROOT, load_config

W, H = 360, 260          # one panel
M = dict(l=56, r=20, t=34, b=46)


def load(run_ids: list[str]) -> dict[str, dict]:
    rows = []
    for rid in run_ids:
        p = PROJECT_ROOT / "evals" / "results" / f"{rid}.jsonl"
        rows += [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["method"] == "rlm":
            groups[r.get("label") or "?"].append(r)
    models = load_config().models
    out = {}
    for label, rs in sorted(groups.items()):
        out[label] = {
            "n": len(rs),
            "score": sum(r["score"] for r in rs) / len(rs),
            "acc": sum(count_accuracy(r) for r in rs) / len(rs),
            "cost": sum(r["cost_usd"] for r in rs) / len(rs),
            "latency": sum(r["latency_s"] for r in rs) / len(rs),
            "subcalls": sum(r.get("subcalls") or 0 for r in rs) / len(rs),
            "root": _model_name(rs[0].get("root"), models),
            "sub": _model_name(rs[0].get("sub"), models),
            "depth": rs[0].get("max_depth"),
            "errors": sum(r["status"] not in ("final",) for r in rs),
        }
    return out


def count_accuracy(r: dict) -> float:
    """1 - |answer - gold| / gold, floored at 0; no numeric answer counts as 0.

    The task score (0.75 ** |error|) is ~0 for any miss above ~10, which hides the
    difference between missing 10% and missing 90% of the reviews.
    """
    n = _first_number(r.get("answer"))
    gold = float(r["gold"])
    if n is None or gold == 0:
        return 0.0
    return max(0.0, 1 - abs(n - gold) / gold)


def _model_name(alias: str | None, models) -> str:
    if alias in models:
        return models[alias].model
    return (alias or "?").split(":", 1)[1] if alias and ":" in alias else (alias or "?")


def _nice_max(v: float) -> float:
    for step in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000):
        if v <= step * 5:
            return step * 5 if v > step * 4 else step * (int(v / step) + 1)
    return v * 1.1


def panel(x0: float, points: list[tuple[str, float, float]], xlabel: str, fmt) -> str:
    xmax = _nice_max(max(p[1] for p in points) or 1)
    pw, ph = W - M["l"] - M["r"], H - M["t"] - M["b"]

    def sx(v):
        return x0 + M["l"] + v / xmax * pw

    def sy(v):
        return M["t"] + (1 - v) * ph

    parts = []
    for i in range(6):  # y grid 0..1
        y = sy(i / 5)
        parts.append(f'<line class="grid" x1="{x0 + M["l"]}" x2="{x0 + M["l"] + pw}" y1="{y:.1f}" y2="{y:.1f}"/>')
        parts.append(f'<text class="tick" x="{x0 + M["l"] - 8}" y="{y + 4:.1f}" text-anchor="end">{i / 5:.1f}</text>')
    for i in range(5):  # x ticks
        v = xmax * i / 4
        x = sx(v)
        parts.append(f'<text class="tick" x="{x:.1f}" y="{M["t"] + ph + 18}" text-anchor="middle">{fmt(v)}</text>')
    parts.append(f'<line class="axis" x1="{x0 + M["l"]}" x2="{x0 + M["l"] + pw}" y1="{sy(0)}" y2="{sy(0)}"/>')
    parts.append(f'<text class="label" x="{x0 + M["l"] + pw / 2}" y="{H - 8}" text-anchor="middle">{xlabel}</text>')
    parts.append(f'<text class="label" x="{x0 + 14}" y="{M["t"] + ph / 2}" text-anchor="middle" '
                 f'transform="rotate(-90 {x0 + 14} {M["t"] + ph / 2})">count accuracy</text>')
    for name, xv, yv in points:
        cx, cy = sx(xv), sy(yv)
        parts.append(f'<circle class="dot" cx="{cx:.1f}" cy="{cy:.1f}" r="5"><title>{name}: '
                     f'count accuracy {yv:.2f}, {xlabel} {fmt(xv)}</title></circle>')
        parts.append(f'<text class="name" x="{cx + 9:.1f}" y="{cy - 7:.1f}">{name}</text>')
    return "\n".join(parts)


def render_svg(stats: dict[str, dict], title: str) -> str:
    cost = [(k, v["cost"], v["acc"]) for k, v in stats.items()]
    lat = [(k, v["latency"], v["acc"]) for k, v in stats.items()]
    body = panel(0, cost, "estimated cost per query (USD)", lambda v: f"${v:.2f}")
    body += panel(W, lat, "latency per query (s)", lambda v: f"{v:.0f}")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {2 * W} {H + 24}" width="{2 * W}" height="{H + 24}" font-family="system-ui, -apple-system, Segoe UI, sans-serif">
<style>
  .bg {{ fill: #ffffff; }} .grid {{ stroke: #e6e6e6; stroke-width: 1; }} .axis {{ stroke: #999999; stroke-width: 1; }}
  .tick {{ fill: #666666; font-size: 11px; }} .label {{ fill: #666666; font-size: 12px; }}
  .title {{ fill: #191919; font-size: 14px; font-weight: 600; }} .name {{ fill: #191919; font-size: 12px; font-weight: 600; }}
  .dot {{ fill: #257de0; stroke: #ffffff; stroke-width: 2; }}
  @media (prefers-color-scheme: dark) {{
    .bg {{ fill: #191919; }} .grid {{ stroke: #333333; }} .axis {{ stroke: #777777; }}
    .tick, .label {{ fill: #9c9c9c; }} .title, .name {{ fill: #efefef; }} .dot {{ fill: #338ced; stroke: #191919; }}
  }}
</style>
<rect class="bg" width="100%" height="100%"/>
<text class="title" x="{M['l']}" y="20">{title}</text>
<g transform="translate(0,12)">
{body}
</g>
</svg>
"""


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", default=str(PROJECT_ROOT / "docs" / "phase2.svg"))
    p.add_argument("--title", default="Phase 2 on reviews_llm (100K chars): count accuracy vs cost and latency")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    stats = load(args.runs)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_svg(stats, args.title), encoding="utf-8")
    print("| Setting | Root | Sub | Depth | n | Score | Count accuracy | Cost/query | Latency/query | Sub-calls | Not finished |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for k, v in stats.items():
        print(f"| {k} | {v['root']} | {v['sub']} | {v['depth']} | {v['n']} | {v['score']:.2f} | {v['acc']:.2f} | "
              f"${v['cost']:.3f} | {v['latency']:.0f}s | {v['subcalls']:.1f} | {v['errors']} |")
    print(f"\nchart -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
