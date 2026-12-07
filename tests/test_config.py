from __future__ import annotations

from llm.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config


def test_default_config_loads():
    cfg = load_config(DEFAULT_CONFIG_PATH, env={})
    assert cfg.models["root"].backend == "claude_cli"
    assert cfg.models["root"].model == "sonnet"
    assert cfg.models["root"].options["effort"] == "medium"
    assert cfg.models["sub"].backend == "ollama"
    assert cfg.budget.max_depth == 1
    assert cfg.budget.max_cost_usd_per_experiment == 5.0
    assert cfg.trace_dir == PROJECT_ROOT / "traces"


def test_env_overrides_model_names():
    cfg = load_config(
        DEFAULT_CONFIG_PATH, env={"RLM_ROOT_MODEL": "opus", "RLM_SUB_MODEL": "qwen3.5:4b"}
    )
    assert cfg.models["root"].model == "opus"
    assert cfg.models["sub"].model == "qwen3.5:4b"


def test_rlm_config_env_selects_file(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(
        "models:\n  root: {backend: ollama, model: m}\nbudget: {max_steps: 3}\ntrace: {dir: %s}\n"
        % tmp_path.as_posix(),
        encoding="utf-8",
    )
    cfg = load_config(env={"RLM_CONFIG": str(p)})
    assert cfg.models["root"].model == "m"
    assert cfg.budget.max_steps == 3
    assert cfg.budget.max_subcalls == 50  # untouched default
    assert cfg.trace_dir == tmp_path
