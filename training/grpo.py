"""Phase 4 (optional): small GRPO run on the simplest RLM-style task.

    uv run --group train python -m training.grpo --out training/runs/grpo-qwen3-0.6b

The policy sees only the question and the size of `context` (not the text) and must
write one ```repl block that finds the answer. Each completion is executed in the
same REPL sandbox the RLM uses. Reward = correct (1/0) - cost penalty (longer
completions cost more), -0.2 if there is no code block. This is the "policy and
skills evolve together" loop of SkillRL in its smallest form: here the policy alone.

Success rate on held-out questions (different wording, greedy decoding) is measured
before and after training.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from evals.tasks import make_needle
from executors import LocalExecutor
from rlm.parser import extract_code_blocks

PROMPT = (
    "A Python REPL has a variable `context`: a str of {n:,} characters of text that you "
    "cannot see. Question: {query}\n"
    "Write exactly one ```repl code block that searches `context` and prints only the "
    "answer. No explanation."
)
COST_PER_CHAR = 0.0005   # 200 chars of completion cost 0.1 reward
MAX_COST = 0.3


def build_rows(n: int, variant: str, seed0: int, chars: int = 3000) -> list[dict]:
    rows = []
    for i in range(n):
        t = make_needle(chars, seed0 + i, variant)
        rows.append({
            "prompt": [{"role": "user", "content": PROMPT.format(n=len(t.context), query=t.query)}],
            "context": t.context,
            "gold": t.gold,
        })
    return rows


def run_code(code: str, context: str, timeout_s: float = 5) -> str:
    ex = LocalExecutor(timeout_s=timeout_s)
    try:
        ex.start(context)
        res = ex.run(code, lambda ps: ["" for _ in ps])
        return res.stdout
    finally:
        ex.close()


COST_PER_OUTPUT_CHAR = 0.0001  # printing 3,000 chars costs 0.3
ANSWER_SLACK = 40              # printed text may be at most this much longer than the answer


def score_completion(text: str, context: str, gold: str) -> tuple[float, bool]:
    """Correct only if the code prints (roughly) just the answer.

    The first version counted any output that contained the answer, and GRPO found
    `print(context)` within 10 steps: 100% "correct", 9 tokens long. In a real RLM
    that output would be fed back to the root model, so printed text now costs too.
    """
    blocks = extract_code_blocks(text)
    if not blocks:
        return -0.2, False
    stdout = run_code(blocks[0], context).strip()
    correct = gold in stdout and len(stdout) <= len(gold) + ANSWER_SLACK
    cost = min(MAX_COST, COST_PER_CHAR * len(text) + COST_PER_OUTPUT_CHAR * len(stdout))
    return (1.0 if correct else 0.0) - cost, correct


def reward_fn(completions, context, gold, **_) -> list[float]:
    out = []
    for comp, ctx, g in zip(completions, context, gold):
        text = comp[0]["content"] if isinstance(comp, list) else comp
        out.append(score_completion(text, ctx, g)[0])
    return out


def evaluate(model, tok, rows: list[dict], max_new_tokens: int = 256) -> dict:
    import torch

    correct, lengths = 0, []
    model.eval()
    for r in rows:
        prompt = tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
        ids = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        text = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        lengths.append(len(text))
        correct += score_completion(text, r["context"], r["gold"])[1]
    return {"accuracy": correct / len(rows), "mean_chars": sum(lengths) / len(lengths), "n": len(rows)}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--out", required=True)
    p.add_argument("--train-n", type=int, default=240)
    p.add_argument("--eval-n", type=int, default=30)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--generations", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-5)
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    tok = AutoTokenizer.from_pretrained(args.model)
    train_rows = build_rows(args.train_n, "train", 1000)
    eval_rows = build_rows(args.eval_n, "heldout", 5000)

    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda",
                                                use_kernels=False)
    t0 = time.time()
    before = evaluate(base, tok, eval_rows)
    print(f"before: {before}  ({time.time() - t0:.0f}s)", flush=True)

    cfg = GRPOConfig(
        output_dir=args.out,
        max_steps=args.steps,
        learning_rate=args.lr,
        per_device_train_batch_size=args.generations,
        gradient_accumulation_steps=1,
        num_generations=args.generations,
        max_completion_length=256,
        temperature=1.0,
        beta=0.0,
        chat_template_kwargs={"enable_thinking": False},
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
    )
    trainer = GRPOTrainer(
        model=base,
        reward_funcs=reward_fn,
        args=cfg,
        train_dataset=Dataset.from_list(train_rows),
        processing_class=tok,
        peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                               target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                               "gate_proj", "up_proj", "down_proj"]),
    )
    t0 = time.time()
    trainer.train()
    train_s = time.time() - t0
    trainer.save_model(args.out)

    after = evaluate(trainer.model, tok, eval_rows)
    print(f"after: {after}", flush=True)
    log = [h for h in trainer.state.log_history if "reward" in h]
    summary = {"model": args.model, "steps": args.steps, "generations": args.generations,
               "train_seconds": round(train_s), "before": before, "after": after,
               "reward_log": [{"step": h.get("step"), "reward": h.get("reward")} for h in log],
               "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "grpo_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "reward_log"}, indent=1))
    print("reward by step:", [(h["step"], round(h["reward"], 3)) for h in summary["reward_log"]])
    return 0


if __name__ == "__main__":
    sys.exit(main())
