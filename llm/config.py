"""Load the YAML experiment config (models, budget, trace dir)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from llm.types import ModelSpec

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

# Env var -> model alias whose model name it overrides.
MODEL_ENV_OVERRIDES = {"RLM_ROOT_MODEL": "root", "RLM_SUB_MODEL": "sub"}


@dataclass
class BudgetConfig:
    max_steps: int = 20
    max_depth: int = 1
    max_subcalls: int = 50
    max_cost_usd_per_query: float = 0.5
    max_cost_usd_per_experiment: float = 5.0


@dataclass
class Config:
    models: dict[str, ModelSpec]
    backends: dict[str, dict[str, Any]] = field(default_factory=dict)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    trace_dir: Path = PROJECT_ROOT / "traces"
    # Other top-level sections (rlm, executor, eval, ...) as plain dicts.
    extras: dict[str, Any] = field(default_factory=dict)


_CORE_SECTIONS = {"models", "backends", "budget", "trace"}


def load_config(path: str | os.PathLike | None = None, env: dict[str, str] | None = None) -> Config:
    """Read a config file. Path falls back to $RLM_CONFIG, then configs/default.yaml."""
    env = os.environ if env is None else env
    path = Path(path or env.get("RLM_CONFIG") or DEFAULT_CONFIG_PATH)
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    models: dict[str, ModelSpec] = {}
    for alias, m in (raw.get("models") or {}).items():
        m = dict(m)
        backend = m.pop("backend")
        model = m.pop("model")
        models[alias] = ModelSpec(alias=alias, backend=backend, model=model, options=m)

    for var, alias in MODEL_ENV_OVERRIDES.items():
        if env.get(var) and alias in models:
            models[alias].model = env[var]

    trace_dir = Path((raw.get("trace") or {}).get("dir", "traces"))
    if not trace_dir.is_absolute():
        trace_dir = PROJECT_ROOT / trace_dir

    return Config(
        models=models,
        backends=raw.get("backends") or {},
        budget=BudgetConfig(**(raw.get("budget") or {})),
        trace_dir=trace_dir,
        extras={k: v for k, v in raw.items() if k not in _CORE_SECTIONS},
    )
