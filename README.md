# rlm-skill-lab

**English** | [繁體中文](README.zh-TW.md)

A self-study project that rebuilds two ideas on one consumer GPU (RTX 3060 Ti, 8 GB):

- **Recursive Language Models (RLM)**: instead of pasting a very long text into the prompt, the text sits in a Python variable. The model writes code to look through it and can call smaller models on pieces of it.
- **SkillRL**: successful and failed runs are summarized into short, reusable "skills" that are added to the prompt next time.

The later goal is to train those skills back into a small model and check whether it still does well without them in the prompt.

## Status

Only Phase 0 is done: a shared LLM client, a per-call trace log, and a YAML config. The RLM loop, the skill bank, and training come later.

## Requirements

- Python 3.11+ and [uv](https://docs.astral.sh/uv/)
- [Claude Code](https://claude.com/claude-code) CLI, logged in. The "root" model calls `claude -p`, which runs on your Claude subscription, so no API key is needed.
- [Ollama](https://ollama.com/) running locally with the "sub" model pulled (default `qwen3.5:9b`)

## Setup

```bash
uv sync
uv run pytest            # unit tests, no real model calls
```

## Usage

```python
import llm

out = llm.complete("What is 17 * 23?", model="sub")   # local Ollama model
print(out.text, out.input_tokens, out.output_tokens, out.cost_usd, out.latency_s)

out = llm.complete(
    [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}],
    model="root",                                    # Claude via the CLI
)
```

`model` is either an alias from the config (`root`, `sub`) or `backend:model`, for example `ollama:qwen3.5:4b` or `claude_cli:haiku`.

To check that every backend works and is logged:

```bash
uv run python scripts/smoke_backends.py
```

It sends the same prompt to Claude Sonnet, Claude Haiku, and the local model, then checks the trace file. It prints `PASS` or `FAIL`.

## Config

`configs/default.yaml` sets which backend and model each alias uses, the budget limits, and where traces go. You can override with environment variables:

| Variable | Effect |
| --- | --- |
| `RLM_CONFIG` | use another config file |
| `RLM_ROOT_MODEL` | model name for `root` (default `sonnet`) |
| `RLM_SUB_MODEL` | model name for `sub` (default `qwen3.5:9b`) |

When the total cost of a run reaches `budget.max_cost_usd_per_experiment`, further calls raise `BudgetExceeded`. For Claude CLI calls the cost is the CLI's own estimate at list price, not a real charge; on a subscription the limit mainly keeps one experiment from using up your usage quota.

## Traces

Each client writes `traces/<run_id>.jsonl`, one line per call, including failed calls. Fields: `run_id`, `call_id`, `parent_id`, `depth`, `alias`, `backend`, `model`, `messages`, `response`, `input_tokens`, `output_tokens`, `cost_usd`, `cumulative_cost_usd`, `latency_s`, `error`. `parent_id` and `depth` are there so recursive calls in later phases can be shown as a tree.

## Layout

```
configs/   YAML config
llm/       client, backends (claude_cli, ollama), trace logger, config loader
scripts/   smoke test across backends
tests/     unit tests
traces/    JSONL logs (not committed)
```

## References

- [Recursive Language Models (arXiv 2512.24601)](https://arxiv.org/abs/2512.24601), [code](https://github.com/alexzhang13/rlm)
- [SkillRL (arXiv 2602.08234)](https://arxiv.org/abs/2602.08234), [code](https://github.com/aiming-lab/SkillRL)
