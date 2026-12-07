"""Synthetic long-context tasks. Deterministic for a given (task, variant, length, seed).

- needle:      find one value hidden in long filler text (like S-NIAH).
- aggregation: count/sum purchase records by category, where the category is not
               written down and has to be inferred from the item (like OOLONG).

Each task has a "train" and a "heldout" variant that differ in wording and question
type. Later phases (SkillBank) may only learn from "train".
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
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


def make_task(task: str, target_chars: int, seed: int, variant: str = "train") -> Task:
    return GENERATORS[task](target_chars, seed, variant)
