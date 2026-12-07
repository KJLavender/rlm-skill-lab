"""SkillBank: structured, retrievable decomposition strategies for the RLM root model.

A skill says when to use it, what to do, and what to avoid. Skills are merged when
their embeddings are near-duplicates, ranked by similarity times a smoothed success
rate, and pruned when they keep failing.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

from skills.embed import cosine

GUIDANCE_START = "<skills>"
GUIDANCE_END = "</skills>"


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass
class Skill:
    id: str
    type: str                      # general | task
    task_tags: list[str]
    title: str
    when_to_use: str
    procedure: str
    pitfalls: str
    source_runs: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=lambda: {"used": 0, "success": 0})
    embedding: list[float] | None = field(default=None, repr=False)

    def key_text(self) -> str:
        return f"{self.title}. {self.when_to_use}"

    @property
    def success_rate(self) -> float:
        """Laplace-smoothed, so new skills start at 0.5."""
        return (self.stats["success"] + 1) / (self.stats["used"] + 2)

    def render(self) -> str:
        lines = [f"### {self.title}", f"When: {self.when_to_use}", f"How: {self.procedure}"]
        if self.pitfalls:
            lines.append(f"Avoid: {self.pitfalls}")
        return "\n".join(lines)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:30] or "skill"


class SkillBank:
    def __init__(self, embedder: Embedder, path: str | Path | None = None, merge_threshold: float = 0.9):
        self.embedder = embedder
        self.path = Path(path) if path else None
        self.merge_threshold = merge_threshold
        self.skills: list[Skill] = []
        if self.path and self.path.exists():
            self.load()

    # ---- persistence ----

    def load(self) -> None:
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.skills = [Skill(**s) for s in data["skills"]]

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"skills": [asdict(s) for s in self.skills]},
                                        ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- building ----

    def _ensure_embeddings(self, skills: list[Skill]) -> None:
        missing = [s for s in skills if s.embedding is None]
        for s, e in zip(missing, self.embedder.embed([s.key_text() for s in missing])):
            s.embedding = e

    def add(self, skill: Skill) -> tuple[Skill, bool]:
        """Add a skill, or merge it into a near-duplicate. Returns (skill kept, merged?)."""
        self._ensure_embeddings(self.skills + [skill])
        best, best_sim = None, -1.0
        for s in self.skills:
            if s.type != skill.type:
                continue
            sim = cosine(s.embedding, skill.embedding)
            if sim > best_sim:
                best, best_sim = s, sim
        if best is not None and best_sim >= self.merge_threshold:
            best.source_runs = sorted(set(best.source_runs) | set(skill.source_runs))
            best.task_tags = sorted(set(best.task_tags) | set(skill.task_tags))
            if skill.pitfalls and skill.pitfalls not in best.pitfalls:
                best.pitfalls = (best.pitfalls + " " + skill.pitfalls).strip()
            return best, True
        if not skill.id or any(s.id == skill.id for s in self.skills):
            skill.id = f"{_slug(skill.title)}-{uuid.uuid4().hex[:4]}"
        self.skills.append(skill)
        return skill, False

    # ---- using ----

    RATE_WEIGHT = 0.1   # how much a skill's track record can move it, in cosine units
    MIN_USES = 3        # below this, the track record is ignored

    def score(self, q: list[float], s: Skill) -> float:
        """Relevance first; a proven track record only nudges the order.

        A multiplicative sim x success_rate locked in whichever skills happened to be
        picked first: their rate rose to 0.8 while unused skills stayed at 0.5, which
        outweighed real similarity gaps, so every query got the same four skills.
        """
        sim = cosine(q, s.embedding)
        if s.stats["used"] < self.MIN_USES:
            return sim
        return sim + self.RATE_WEIGHT * (s.success_rate - 0.5)

    def retrieve(self, query: str, k_general: int = 2, k_task: int = 2) -> list[Skill]:
        if not self.skills:
            return []
        self._ensure_embeddings(self.skills)
        q = self.embedder.embed([query])[0]

        def ranked(kind: str, k: int) -> list[Skill]:
            pool = [s for s in self.skills if s.type == kind]
            pool.sort(key=lambda s: self.score(q, s), reverse=True)
            return pool[:k]

        return ranked("general", k_general) + ranked("task", k_task)

    def record_outcome(self, skill_ids: list[str], success: bool) -> None:
        for s in self.skills:
            if s.id in skill_ids:
                s.stats["used"] += 1
                s.stats["success"] += int(success)

    def prune(self, min_used: int = 4, min_rate: float = 0.3) -> list[Skill]:
        """Drop skills that were used enough times and still mostly failed."""
        dropped = [s for s in self.skills if s.stats["used"] >= min_used
                   and s.stats["success"] / s.stats["used"] < min_rate]
        self.skills = [s for s in self.skills if s not in dropped]
        return dropped


def render_guidance(skills: list[Skill]) -> str:
    """Block appended to the root system prompt. The markers let Phase 4 strip it."""
    if not skills:
        return ""
    body = "\n\n".join(s.render() for s in skills)
    return (f"{GUIDANCE_START}\nStrategies that worked (or failed) on earlier, similar tasks. "
            f"Use them when they fit; they are advice, not rules.\n\n{body}\n{GUIDANCE_END}")


def strip_guidance(text: str) -> str:
    return re.sub(rf"\n*{re.escape(GUIDANCE_START)}.*?{re.escape(GUIDANCE_END)}\n*", "\n", text,
                  flags=re.DOTALL).rstrip() + ("\n" if text.endswith("\n") else "")
