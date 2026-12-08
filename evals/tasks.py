"""Synthetic long-context tasks. Deterministic for a given (task, variant, length, seed).

- needle:      find one value hidden in long filler text (like S-NIAH).
- aggregation: count/sum purchase records by category, where the category is not
               written down and has to be inferred from the item (like OOLONG).
- pairs:       count pairs of records that meet a condition; grows with the square
               of the length (like OOLONG-Pairs).
- reviews / reviews_llm: count reviews by meaning (template vs LLM-written text).
- codeqa:      questions about real source code (PyYAML) joined into one long text.

Each task has a "train" and a "heldout" variant that differ in wording and question
type. Later phases (SkillBank) may only learn from "train".
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

# ---------------------------------------------------------------- shared pieces

_WORDS = (
    "river market window evening garden letter station quiet orange paper winter "
    "harbor signal valley engine morning silver bridge forest candle number summer "
    "village lantern copper meadow thunder pocket island ladder marble shadow "
    "kitchen planet ribbon saddle velvet anchor basket cotton desert feather "
    "glacier hammer jacket kettle lemon mirror needle pepper rocket timber"
).split()
_VERBS = "carried noticed followed painted opened measured borrowed watched folded crossed".split()


def _filler_sentence(rng: random.Random) -> str:
    w = rng.sample(_WORDS, 6)
    return (
        f"The {w[0]} {rng.choice(_VERBS)} the {w[1]} near the {w[2]}, "
        f"while a {w[3]} {rng.choice(_VERBS)} the {w[4]} {w[5]}."
    )


def _filler(rng: random.Random, n_chars: int) -> list[str]:
    out, size = [], 0
    while size < n_chars:
        s = _filler_sentence(rng)
        out.append(s)
        size += len(s) + 1
    return out


@dataclass
class Task:
    task: str
    variant: str
    target_chars: int
    seed: int
    context: str
    query: str
    gold: str
    score: Callable[[str | None], float]

    @property
    def id(self) -> str:
        return f"{self.task}-{self.variant}-{self.target_chars}-s{self.seed}"


def _first_number(text: str | None) -> float | None:
    if not text:
        return None
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", text)
    return float(m.group(0).replace(",", "")) if m else None


def _exact_number(gold: float, tol: float = 1e-6) -> Callable[[str | None], float]:
    def score(answer: str | None) -> float:
        n = _first_number(answer)
        return float(n is not None and abs(n - gold) <= tol)
    return score


def _contains(gold: str) -> Callable[[str | None], float]:
    def score(answer: str | None) -> float:
        return float(bool(answer) and gold.lower() in answer.lower())
    return score


# ---------------------------------------------------------------- needle

_NAMES = "falcon juniper orion maple cobalt aspen nimbus quartz sable tundra willow zephyr".split()


def make_needle(target_chars: int, seed: int, variant: str = "train") -> Task:
    rng = random.Random(f"needle-{variant}-{target_chars}-{seed}")
    sentences = _filler(rng, target_chars)
    name = rng.choice(_NAMES)
    code = f"{rng.randint(100, 999)}-{rng.choice(_WORDS)}-{rng.randint(10, 99)}"
    if variant == "train":
        needle = f"The access code for project {name} is {code}."
        query = f"What is the access code for project {name}? Answer with the code only."
    else:
        needle = f"Note: team {name} was assigned the vault PIN {code} last spring."
        query = f"Which vault PIN was assigned to team {name}? Answer with the PIN only."
    sentences.insert(rng.randint(0, len(sentences)), needle)
    return Task("needle", variant, target_chars, seed, " ".join(sentences), query, code, _contains(code))


# ---------------------------------------------------------------- aggregation

# Category is never written in the records; it has to be inferred from the item.
_CATALOG = {
    "electronics": ["a pair of wireless earbuds", "a 27-inch monitor", "a USB-C charging cable",
                    "a mechanical keyboard", "a portable SSD", "a smart watch", "a webcam",
                    "a Bluetooth speaker", "a graphics tablet", "a router"],
    "groceries": ["a bag of basmati rice", "two cartons of oat milk", "a dozen eggs",
                  "a jar of peanut butter", "fresh salmon fillets", "a loaf of sourdough",
                  "a box of green tea", "a pack of pasta", "a bunch of bananas", "olive oil"],
    "clothing": ["a wool sweater", "a pair of jeans", "a rain jacket", "running socks",
                 "a linen shirt", "a winter scarf", "a leather belt", "a denim jacket",
                 "a pair of sneakers", "a cotton hoodie"],
    "sports": ["a yoga mat", "a pair of dumbbells", "a tennis racket", "a basketball",
               "a cycling helmet", "a jump rope", "swimming goggles", "a camping tent",
               "a climbing harness", "a set of golf balls"],
    "books": ["a mystery novel", "a cookbook", "a history of Rome", "a poetry collection",
              "a programming textbook", "a children's picture book", "a travel guide to Japan",
              "a biography of Marie Curie", "a graphic novel", "a dictionary"],
}
_CATEGORIES = list(_CATALOG)


def make_aggregation(target_chars: int, seed: int, variant: str = "train") -> Task:
    rng = random.Random(f"agg-{variant}-{target_chars}-{seed}")
    weights = [rng.uniform(0.5, 1.5) for _ in _CATEGORIES]
    target = rng.choice(_CATEGORIES)
    lines, count, total, size, i = [], 0, 0.0, 0, -1
    while size < target_chars:
        i += 1
        cat = rng.choices(_CATEGORIES, weights)[0]
        item = rng.choice(_CATALOG[cat])
        amount = round(rng.uniform(3, 400), 2)
        user = f"user_{rng.randint(1000, 9999)}"
        day = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        if variant == "train":
            lines.append(f"[{day}] Order #{100000 + i}: {user} bought {item} for ${amount:.2f}.")
        else:
            lines.append(f"Order {100000 + i} | {day} | customer {user} | item: {item} | paid {amount:.2f} USD")
        size += len(lines[-1]) + 1
        if cat == target:
            count += 1
            total += amount
    context = "\n".join(lines)
    if variant == "train":
        query = (f"How many orders were for items in the '{target}' category? "
                 f"Categories: {', '.join(_CATEGORIES)}. Answer with a single integer.")
        gold, score = str(count), _exact_number(count)
    else:
        total = round(total, 2)
        query = (f"What is the total amount paid, in USD, for items in the '{target}' category? "
                 f"Categories: {', '.join(_CATEGORIES)}. Answer with a single number rounded to 2 decimals.")
        gold, score = f"{total:.2f}", _exact_number(total, tol=0.011)
    return Task("aggregation", variant, target_chars, seed, context, query, gold, score)


GENERATORS = {"needle": make_needle, "aggregation": make_aggregation}


# ---------------------------------------------------------------- reviews (semantic)
#
# Each record is a free-text product review. The label (overall negative? delivery
# problem?) is only expressed in meaning, with keyword traps ("isn't bad at all" is
# positive, "can't recommend" is negative), so counting needs reading, not grep.
# This is the task meant to exercise sub-calls.

_PRODUCTS = ["blender", "desk lamp", "backpack", "air fryer", "phone case", "office chair",
             "kettle", "hiking boots", "e-reader", "vacuum", "coffee grinder", "monitor stand",
             "rain jacket", "board game", "toaster", "yoga mat", "headphones", "water bottle",
             "standing desk", "space heater", "suitcase", "drill", "rice cooker", "keyboard"]
_PEOPLE = ["sister", "roommate", "dad", "neighbor", "coworker", "partner", "son", "grandmother"]

_POSITIVE = [
    "the {p} exceeded what I expected and I'd happily buy it again",
    "my {who} borrowed the {p} and now wants one of their own",
    "I was skeptical at first, but the {p} won me over within {n} days",
    "not cheap, but the {p} is worth every cent",
    "can't complain at all, the {p} does exactly what it promises",
    "after {n} weeks of daily use the {p} still works like new",
    "I've already recommended the {p} to {n} friends",
    "I wasn't expecting much, yet the {p} turned out to be my favorite purchase this year",
    "the {p} isn't bad at all; honestly it's great",
    "five stars for the {p}, no hesitation",
    "I'd been burned by cheap ones before, so the sturdy build of this {p} was a relief",
    "the {p} replaced two older gadgets and I don't miss either",
    "no regrets whatsoever about the {p}",
    "the {p} is the first one I've owned that I never have to fight with",
    "hard to find anything wrong with the {p}",
    "my {who} was doubtful, but even they admit the {p} is excellent",
    "the {p} made mornings noticeably easier for our whole household",
    "I keep finding new reasons to like the {p}",
]
_NEGATIVE = [
    "I wanted to love the {p}, but it stopped working after {n} days",
    "the {p} looked nice in the photos; in person it feels flimsy",
    "returned the {p} because it was nothing like the description",
    "my {who} tried the {p} once and refused to touch it again",
    "can't recommend the {p}, it cracked the first time it fell",
    "for this price the {p} should not be this disappointing",
    "the {p} lasted {n} weeks and then died completely",
    "I regret buying the {p} and would not buy it again",
    "everyone praises the {p}, but mine has been nothing but trouble",
    "the {p} is not good, not even close to worth it",
    "I've had better luck with a {p} from a dollar store",
    "the {p} rattles, overheats, and the support team never replied",
    "save your money and skip the {p}",
    "within {n} days the {p} was gathering dust in a closet",
    "the {p} promised a lot and delivered almost none of it",
    "my old {p} was ten years old and still better than this one",
    "I can't think of a single thing the {p} does well",
    "the {p} broke in a way that makes me doubt it was ever tested",
]
_DELIVERY_BAD = [
    "the courier showed up {n} days later than promised",
    "it arrived in a crushed box with a dented corner",
    "the parcel went to the wrong address and I had to chase it down",
    "tracking said delivered, but it only reached me {n} days later",
    "half of the order was missing from the package",
    "the box was soaked through when the driver left it",
]
_DELIVERY_OK = [
    "delivery took just {n} days",
    "it arrived well packed and on time",
    "the courier was early and polite",
    "shipping was faster than the estimate",
    "the package came intact, nothing to report there",
    "it was on my doorstep the next morning",
]
_ASIDES = [
    "bought it as a gift for my {who}",
    "ordered it during the spring sale",
    "I mostly use it on weekends",
    "this is my second order from this shop",
    "I compared {n} models before choosing",
    "my {who} picked the color",
]
_JOINERS = [". ", "; ", " — ", ", and ", ". Also, ", ". "]


def _soft_count(gold: int) -> Callable[[str | None], float]:
    """OOLONG-style partial credit: 0.75 ** |error|."""
    def score(answer: str | None) -> float:
        n = _first_number(answer)
        return 0.0 if n is None else 0.75 ** abs(n - gold)
    return score


def make_reviews(target_chars: int, seed: int, variant: str = "train") -> Task:
    rng = random.Random(f"reviews-{variant}-{target_chars}-{seed}")
    p_negative = rng.uniform(0.25, 0.45)
    lines, size, i = [], 0, 0
    n_negative = n_delivery_bad = 0
    while size < target_chars:
        fill = dict(p=rng.choice(_PRODUCTS), who=rng.choice(_PEOPLE), n=rng.randint(2, 9))
        negative = rng.random() < p_negative
        parts = [rng.choice(_NEGATIVE if negative else _POSITIVE)]
        delivery_bad = False
        if rng.random() < 0.6:
            delivery_bad = rng.random() < 0.3
            parts.append(rng.choice(_DELIVERY_BAD if delivery_bad else _DELIVERY_OK))
        if rng.random() < 0.5:
            parts.append(rng.choice(_ASIDES))
        rng.shuffle(parts)
        text = parts[0]
        for part in parts[1:]:
            joiner = rng.choice(_JOINERS)
            text += joiner + (part[0].upper() + part[1:] if joiner.endswith(". ") else part)
        text = text.format(**fill)
        text = text[0].upper() + text[1:] + "."
        stars = "" if rng.random() < 0.5 else f" [verified buyer #{rng.randint(1000, 9999)}]"
        day = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        lines.append(f"Review {i + 1} ({day}){stars}: {text}")
        size += len(lines[-1]) + 1
        n_negative += negative
        n_delivery_bad += delivery_bad
        i += 1
    if variant == "train":
        query = ("How many reviews are overall negative about the product itself "
                 "(ignore comments about delivery)? Answer with a single integer.")
        gold = n_negative
    else:
        query = ("How many reviews report a delivery problem (late, damaged, missing items, "
                 "or sent to the wrong place)? Answer with a single integer.")
        gold = n_delivery_bad
    return Task("reviews", variant, target_chars, seed, "\n".join(lines), query, str(gold), _soft_count(gold))


GENERATORS["reviews"] = make_reviews


# ---------------------------------------------------------------- reviews_llm (semantic, no templates)
#
# Same questions as `reviews`, but the text comes from evals/data/review_pool.jsonl:
# LLM-written reviews whose labels were confirmed by a second model (see
# evals/build_review_pool.py). Train and heldout use disjoint product sets.

REVIEW_POOL = Path(__file__).resolve().parent / "data" / "review_pool.jsonl"
_pool_cache: list[dict] | None = None


def load_review_pool() -> list[dict]:
    global _pool_cache
    if _pool_cache is None:
        if not REVIEW_POOL.exists():
            raise FileNotFoundError(f"{REVIEW_POOL} missing; run: python -m evals.build_review_pool")
        with open(REVIEW_POOL, encoding="utf-8") as f:
            _pool_cache = [json.loads(line) for line in f if line.strip()]
    return _pool_cache


def make_reviews_llm(target_chars: int, seed: int, variant: str = "train") -> Task:
    rng = random.Random(f"reviews_llm-{variant}-{target_chars}-{seed}")
    pool = [r for r in load_review_pool() if r["split"] == variant]
    order: list[dict] = []
    lines, size, n_negative, n_delivery = [], 0, 0, 0
    while size < target_chars:
        if not order:  # draw without replacement; reshuffle when the pool runs out
            order = pool[:]
            rng.shuffle(order)
        r = order.pop()
        day = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        lines.append(f"Review {len(lines) + 1} ({day}): {r['text']}")
        size += len(lines[-1]) + 1
        n_negative += r["opinion"] == "negative"
        n_delivery += bool(r["delivery_problem"])
    if variant == "train":
        query = ("How many reviews are overall negative about the product itself "
                 "(ignore comments about delivery)? Answer with a single integer.")
        gold = n_negative
    else:
        query = ("How many reviews report a delivery problem (late, damaged, missing items, "
                 "wrong address, or left outside)? Answer with a single integer.")
        gold = n_delivery
    return Task("reviews_llm", variant, target_chars, seed, "\n".join(lines), query, str(gold),
                _soft_count(gold))


GENERATORS["reviews_llm"] = make_reviews_llm


# ---------------------------------------------------------------- pairs (OOLONG-Pairs-like)

def make_pairs(target_chars: int, seed: int, variant: str = "train") -> Task:
    """Pairs of orders where both items are in one category (inferred, not written)
    and both share a customer (train) or a date (heldout). The answer is a sum of
    n*(n-1)/2 over groups, so missing a few records changes it a lot."""
    rng = random.Random(f"pairs-{variant}-{target_chars}-{seed}")
    target = rng.choice(_CATEGORIES)
    n_users = max(20, target_chars // 900)   # small pools so that pairs exist
    n_days = max(15, target_chars // 1500)
    lines, size, i = [], 0, 0
    groups: dict[str, int] = {}
    while size < target_chars:
        cat = rng.choice(_CATEGORIES)
        item = rng.choice(_CATALOG[cat])
        user = f"user_{rng.randint(1, n_users):04d}"
        day = f"2026-{1 + rng.randrange(n_days) // 28:02d}-{1 + rng.randrange(n_days) % 28:02d}"
        amount = rng.uniform(3, 400)
        lines.append(f"[{day}] Order #{100000 + i}: {user} bought {item} for ${amount:.2f}.")
        size += len(lines[-1]) + 1
        if cat == target:
            key = user if variant == "train" else day
            groups[key] = groups.get(key, 0) + 1
        i += 1
    gold = sum(n * (n - 1) // 2 for n in groups.values())
    if variant == "train":
        query = (f"How many pairs of orders were placed by the same customer where both items "
                 f"are in the '{target}' category? Categories: {', '.join(_CATEGORIES)}. "
                 "Count each unordered pair once. Answer with a single integer.")
    else:
        query = (f"How many pairs of orders share the same date and are both for items in the "
                 f"'{target}' category? Categories: {', '.join(_CATEGORIES)}. "
                 "Count each unordered pair once. Answer with a single integer.")
    return Task("pairs", variant, target_chars, seed, "\n".join(lines), query, str(gold),
                _soft_count(gold))


GENERATORS["pairs"] = make_pairs


# ---------------------------------------------------------------- codeqa (real source code)

def _package_sources(package: str = "yaml") -> list[tuple[str, str]]:
    import importlib.util

    spec = importlib.util.find_spec(package)
    root = Path(spec.origin).parent
    files = sorted(root.rglob("*.py"))
    return [(f"{package}/{f.relative_to(root).as_posix()}", f.read_text(encoding="utf-8")) for f in files]


def make_codeqa(target_chars: int, seed: int, variant: str = "train") -> Task:
    """Questions about the PyYAML source joined into one text (files in random order).

    train:   in which file is function X defined?
    heldout: how many files call function X? (needs a search across all files)
    Answers come from the AST and a regex over the same files the model sees.
    """
    import ast

    rng = random.Random(f"codeqa-{variant}-{target_chars}-{seed}")
    sources = _package_sources()
    rng.shuffle(sources)
    picked, size = [], 0
    for path, text in sources:
        if size >= target_chars:
            break
        picked.append((path, text))
        size += len(text) + len(path) + 20
    context = "\n".join(f"### FILE: {path}\n{text}" for path, text in picked)

    defs: dict[str, list[str]] = {}
    for path, text in picked:
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("__"):
                defs.setdefault(node.name, []).append(path)

    def callers(name: str) -> int:
        pat = re.compile(rf"(?<![\w.])(?:self\.)?{re.escape(name)}\(|\.{re.escape(name)}\(")
        return sum(
            1 for path, text in picked
            if any(pat.search(line) and not line.lstrip().startswith("def ")
                   for line in text.splitlines())
        )

    unique = sorted(n for n, paths in defs.items() if len(paths) == 1 and len(n) > 4)
    if variant == "train":
        name = rng.choice(unique)
        query = (f"In which file is the function `{name}` defined? "
                 "Answer with the file path exactly as it appears after '### FILE:'.")
        gold = defs[name][0]
        return Task("codeqa", variant, target_chars, seed, context, query, gold, _contains(gold))
    called = [n for n in unique if callers(n) >= 2]
    name = rng.choice(called or unique)
    gold_n = callers(name)
    query = (f"How many different files contain at least one call to a function or method "
             f"named `{name}` (for example `{name}(` or `.{name}(`, not counting its "
             "definition)? Answer with a single integer.")
    return Task("codeqa", variant, target_chars, seed, context, query, str(gold_n), _exact_number(gold_n))


GENERATORS["codeqa"] = make_codeqa


def make_task(task: str, target_chars: int, seed: int, variant: str = "train") -> Task:
    return GENERATORS[task](target_chars, seed, variant)
