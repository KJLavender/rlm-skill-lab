"""Build a pool of LLM-written product reviews with verified labels.

Template-generated text can be reverse-engineered by a strong root model (it found the
92 sentence patterns of the `reviews` task and never called a sub-model). These reviews
are written by a local model from per-review specs, so there is no small set of
templates, and labels are double-checked by a second model:

  1. generate: qwen3.5:4b writes reviews from specs (product, opinion, delivery, style)
  2. label:    qwen3.5:9b labels each review blind, at temperature 0
  3. keep only reviews where the blind label matches the spec

    uv run python -m evals.build_review_pool --target 2400

Both stages append to files and skip finished work, so the script can be resumed.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from llm import LLMClient, LLMError
from llm.config import PROJECT_ROOT

DATA_DIR = PROJECT_ROOT / "evals" / "data"
CANDIDATES = DATA_DIR / "review_candidates.jsonl"
POOL = DATA_DIR / "review_pool.jsonl"

TRAIN_PRODUCTS = [
    "electric kettle", "desk lamp", "hiking backpack", "air fryer", "phone case", "office chair",
    "blender", "rain boots", "e-reader", "robot vacuum", "coffee grinder", "monitor arm",
    "winter jacket", "board game", "toaster", "yoga mat", "noise-cancelling headphones",
    "insulated water bottle", "standing desk", "space heater", "carry-on suitcase",
    "cordless drill", "rice cooker", "mechanical keyboard", "wireless mouse", "smart speaker",
    "electric toothbrush", "cast iron pan", "bike lock", "camping stove", "baby monitor",
    "hair dryer", "garden hose", "laptop stand", "dog bed", "ceiling fan",
]
HELDOUT_PRODUCTS = [
    "espresso machine", "sewing machine", "pressure cooker", "dash cam", "ring light",
    "air purifier", "wall clock", "tent", "electric scooter", "slow cooker", "webcam",
    "bread maker", "foam roller", "humidifier", "tablet stand", "label printer",
    "shower head", "paddle board", "projector", "weighted blanket", "fishing reel",
    "kids' scooter", "massage gun", "label maker",
]

DELIVERY_PROBLEMS = [
    "arrived {n} days late", "box arrived crushed and the item was scratched",
    "part of the order was missing", "was delivered to the wrong address first",
    "tracking showed delivered but it came {n} days later", "package was left in the rain and soaked",
]
DELIVERY_OK = ["arrived on time", "shipping was fast", "came well packed", "arrived a day early"]
STYLES_ANY = [
    "plain and direct", "understated, no strong words", "story-like, mentions a family member or friend",
    "very short, under 15 words", "detailed, three sentences", "casual with a bit of humor",
    "compares it to a previous product the reviewer owned", "written by someone who uses it for work",
]
STYLES_POS = ["mentions one small downside but is clearly positive overall",
              "uses a double negative like 'not bad at all' or 'can't complain'"]
STYLES_NEG = ["mentions one good point but is clearly negative overall",
              "polite and calm, but clearly disappointed"]

GEN_SYSTEM = (
    "You write realistic, varied customer reviews for an online shop. Follow each spec "
    "exactly. Do not mention the spec, star ratings, or the words 'positive' or 'negative'. "
    "Do not start every review the same way."
)
GEN_SCHEMA = {
    "type": "object",
    "properties": {"reviews": {"type": "array", "items": {
        "type": "object",
        "properties": {"n": {"type": "integer"}, "text": {"type": "string"}},
        "required": ["n", "text"]}}},
    "required": ["reviews"],
}
LABEL_SYSTEM = "You label customer reviews carefully and consistently."
LABEL_SCHEMA = {
    "type": "object",
    "properties": {"labels": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "n": {"type": "integer"},
            "product_opinion": {"type": "string", "enum": ["positive", "negative"]},
            "delivery_problem": {"type": "boolean"},
        },
        "required": ["n", "product_opinion", "delivery_problem"]}}},
    "required": ["labels"],
}


def make_spec(rng: random.Random, split: str) -> dict:
    products = TRAIN_PRODUCTS if split == "train" else HELDOUT_PRODUCTS
    opinion = "negative" if rng.random() < 0.4 else "positive"
    r = rng.random()
    delivery = "problem" if r < 0.25 else ("ok" if r < 0.55 else "none")
    styles = STYLES_ANY + (STYLES_POS if opinion == "positive" else STYLES_NEG)
    spec = {"split": split, "product": rng.choice(products), "opinion": opinion,
            "delivery": delivery, "style": rng.choice(styles)}
    if delivery == "problem":
        spec["delivery_detail"] = rng.choice(DELIVERY_PROBLEMS).format(n=rng.randint(2, 9))
    elif delivery == "ok":
        spec["delivery_detail"] = rng.choice(DELIVERY_OK)
    return spec


def spec_line(i: int, s: dict) -> str:
    delivery = {"none": "do not mention delivery or shipping at all",
                "ok": f"mention that it {s.get('delivery_detail')}",
                "problem": f"mention that it {s.get('delivery_detail')}"}[s["delivery"]]
    return (f"{i}. product: {s['product']} | reviewer's overall opinion of the product: "
            f"{s['opinion']} | delivery: {delivery} | style: {s['style']}")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _append(path: Path, rows: list[dict]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def generate(client: LLMClient, model: str, n_total: int, batch: int, seed: int) -> None:
    done = _read_jsonl(CANDIDATES)
    rng = random.Random(f"pool-{seed}-{len(done)}")
    t0 = time.time()
    while len(done) < n_total:
        # 60% train, 40% heldout so the smaller heldout product set still has enough reviews
        split = "train" if rng.random() < 0.6 else "heldout"
        specs = [make_spec(rng, split) for _ in range(batch)]
        prompt = ("Write one review per spec. Each review is 1-3 sentences of plain text, "
                  "no title, no emoji.\n\n" + "\n".join(spec_line(i + 1, s) for i, s in enumerate(specs)))
        try:
            out = client.complete([{"role": "system", "content": GEN_SYSTEM},
                                   {"role": "user", "content": prompt}],
                                  model=model, json_schema=GEN_SCHEMA, metadata={"stage": "generate"})
        except LLMError as e:
            print(f"  generate failed, retrying: {e}")
            continue
        rows = []
        for item in out.structured.get("reviews", []):
            n = item.get("n")
            text = " ".join(str(item.get("text", "")).split())
            if isinstance(n, int) and 1 <= n <= batch and 20 <= len(text) <= 600:
                rows.append({"cid": len(done) + len(rows), **specs[n - 1], "text": text})
        _append(CANDIDATES, rows)
        done += rows
        rate = len(done) / max(1e-9, time.time() - t0)
        print(f"  generated {len(done)}/{n_total}  ({rate:.1f}/s)", flush=True)


def label(client: LLMClient, model: str, batch: int, labels_path: Path, workers: int = 1) -> None:
    cands = _read_jsonl(CANDIDATES)
    labeled_ids = {r["cid"] for r in _read_jsonl(labels_path)}
    todo = [c for c in cands if c["cid"] not in labeled_ids]
    chunks = [todo[s:s + batch] for s in range(0, len(todo), batch)]
    print(f"  labeling {len(todo)} candidates in {len(chunks)} batches -> {labels_path.name}")
    lock = threading.Lock()
    done = [0]

    def work(chunk: list[dict]) -> None:
        rows = _label_chunk(client, model, chunk)
        with lock:
            _append(labels_path, rows)
            done[0] += len(chunk)
            print(f"  labeled {done[0]}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(work, chunks))


def _label_chunk(client: LLMClient, model: str, chunk: list[dict]) -> list[dict]:
    prompt = (
        "For each review answer two questions.\n"
        "product_opinion: is the reviewer's overall opinion of the product itself positive "
        "or negative? Judge the product only, ignore delivery and shipping.\n"
        "delivery_problem: does the review report a delivery problem (late, damaged in "
        "transit, missing items, wrong address, left outside or lost)?\n\nReviews:\n"
        + "\n".join(f"{i + 1}. {c['text']}" for i, c in enumerate(chunk))
    )
    try:
        out = client.complete([{"role": "system", "content": LABEL_SYSTEM},
                               {"role": "user", "content": prompt}],
                              model=model, json_schema=LABEL_SCHEMA, metadata={"stage": "label"})
    except LLMError as e:
        print(f"  label failed, will retry on next run: {e}")
        return []
    by_n = {lab.get("n"): lab for lab in (out.structured or {}).get("labels", [])}
    rows = []
    for i, c in enumerate(chunk):
        lab = by_n.get(i + 1)
        if lab:
            rows.append({"cid": c["cid"], "opinion": lab["product_opinion"],
                         "delivery_problem": bool(lab["delivery_problem"])})
    return rows


def assemble(labels_paths: list[Path]) -> None:
    """Keep a candidate only if every labels file labeled it and agrees with its spec."""
    cands = {c["cid"]: c for c in _read_jsonl(CANDIDATES)}
    label_sets = [{r["cid"]: r for r in _read_jsonl(p)} for p in labels_paths]
    seen: set[str] = set()
    pool, rejected = [], {"opinion": 0, "delivery": 0, "duplicate": 0, "unlabeled": 0}
    for cid, c in sorted(cands.items()):
        labs = [ls.get(cid) for ls in label_sets]
        if not all(labs):
            rejected["unlabeled"] += 1
            continue
        if any(lab["opinion"] != c["opinion"] for lab in labs):
            rejected["opinion"] += 1
            continue
        if any(lab["delivery_problem"] != (c["delivery"] == "problem") for lab in labs):
            rejected["delivery"] += 1
            continue
        key = re.sub(r"\W+", " ", c["text"].lower()).strip()
        if key in seen:
            rejected["duplicate"] += 1
            continue
        seen.add(key)
        pool.append({"id": len(pool), "split": c["split"], "product": c["product"],
                     "opinion": c["opinion"], "delivery_problem": c["delivery"] == "problem",
                     "style": c["style"], "text": c["text"]})
    POOL.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pool), encoding="utf-8")
    by_split = {s: sum(r["split"] == s for r in pool) for s in ("train", "heldout")}
    print(f"pool: {len(pool)} reviews {by_split}; rejected {rejected}; from {len(cands)} candidates")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--candidates", type=int, default=3200, help="reviews to generate before filtering")
    p.add_argument("--gen-model", default="ollama:qwen3.5:4b")
    p.add_argument("--label-model", default="ollama:qwen3.5:9b")
    p.add_argument("--gen-batch", type=int, default=10)
    p.add_argument("--label-batch", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stage", choices=["all", "generate", "label", "assemble"], default="all")
    p.add_argument("--labels-file", default="review_labels.jsonl",
                   help="labels written by this run (one file per labeling model)")
    p.add_argument("--assemble-from", nargs="+", default=None,
                   help="labels files that must all agree (default: --labels-file)")
    p.add_argument("--workers", type=int, default=1, help="parallel labeling calls (CLI models)")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    client = LLMClient()
    # Generation wants variety (temperature 1); labeling wants consistency (temperature 0).
    for alias, name, temp in (("_gen", args.gen_model, 1.0), ("_label", args.label_model, 0.0)):
        spec = client.resolve(name)
        spec.options = {**spec.options, "temperature": temp}
        client.config.models[alias] = spec
    if args.stage in ("all", "generate"):
        print("stage 1: generate")
        generate(client, "_gen", args.candidates, args.gen_batch, args.seed)
    if args.stage in ("all", "label"):
        print("stage 2: label")
        label(client, "_label", args.label_batch, DATA_DIR / args.labels_file, args.workers)
    if args.stage in ("all", "label", "assemble"):
        print("stage 3: assemble")
        assemble([DATA_DIR / f for f in (args.assemble_from or [args.labels_file])])
    return 0


if __name__ == "__main__":
    sys.exit(main())
