"""Phase 4: QLoRA SFT of a small student on root-model conversations.

    uv run --group train python -m training.sft --data training/data/sft.jsonl \
        --model Qwen/Qwen3-1.7B --out training/runs/qwen3-1.7b-rlm

Loss is computed on assistant turns only. Plain transformers + peft (instead of
Unsloth, which is unreliable on Windows); 4-bit NF4 base, LoRA rank 16, gradient
checkpointing, batch 1 with gradient accumulation.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path


IM_START = "<|im_start|>"
EMPTY_THINK = "<think>\n\n</think>\n\n"


def tokenize_conversation(tok, messages: list[dict], max_len: int) -> dict | None:
    """input_ids + labels where only assistant replies are learned (-100 elsewhere).

    The conversation is rendered once with the chat template (ChatML), then split at
    <|im_start|>. Rendering prefixes one turn at a time does not work for Qwen3: its
    template formats earlier assistant turns differently once later turns exist.
    The empty <think></think> block the template adds is masked too; at inference it
    is already part of the prompt (enable_thinking=False).
    """
    text = tok.apply_chat_template(messages, tokenize=False, enable_thinking=False)
    ids: list[int] = []
    labels: list[int] = []
    parts = text.split(IM_START)
    if parts[0]:
        pre = tok(parts[0], add_special_tokens=False)["input_ids"]
        ids += pre
        labels += [-100] * len(pre)
    for part in parts[1:]:
        if part.startswith("assistant\n"):
            head = IM_START + "assistant\n"
            body = part[len("assistant\n"):]
            if body.startswith(EMPTY_THINK):
                head += EMPTY_THINK
                body = body[len(EMPTY_THINK):]
            head_ids = tok(head, add_special_tokens=False)["input_ids"]
            body_ids = tok(body, add_special_tokens=False)["input_ids"]
            ids += head_ids + body_ids
            labels += [-100] * len(head_ids) + body_ids
        else:
            seg = tok(IM_START + part, add_special_tokens=False)["input_ids"]
            ids += seg
            labels += [-100] * len(seg)
    if len(ids) > max_len:
        return None
    return {"input_ids": ids, "labels": labels}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--out", required=True)
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    rows = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
    data = [x for x in (tokenize_conversation(tok, r["messages"], args.max_len) for r in rows) if x]
    print(f"{len(data)}/{len(rows)} samples fit in {args.max_len} tokens; "
          f"avg {sum(len(d['input_ids']) for d in data) / max(1, len(data)):.0f} tokens, "
          f"{sum(sum(l != -100 for l in d['labels']) for d in data)} trainable tokens")
    if not data:
        return 1

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", use_kernels=False,  # no triton on Windows
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr, weight_decay=0.0)
    total_steps = math.ceil(len(data) * args.epochs / args.grad_accum)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, total_steps // 10)) * max(0.0, 1 - s / max(1, total_steps)))

    rng = random.Random(args.seed)
    order: list[int] = []
    model.train()
    step, micro, running, t0 = 0, 0, 0.0, time.time()
    log = []
    n_micro = math.ceil(len(data) * args.epochs)
    while micro < n_micro:
        if not order:
            order = list(range(len(data)))
            rng.shuffle(order)
        d = data[order.pop()]
        ids = torch.tensor([d["input_ids"]], device="cuda")
        labels = torch.tensor([d["labels"]], device="cuda")
        loss = model(input_ids=ids, labels=labels).loss / args.grad_accum
        loss.backward()
        running += loss.item()
        micro += 1
        if micro % args.grad_accum == 0 or micro == n_micro:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            mem = torch.cuda.max_memory_allocated() / 2**30
            print(f"step {step}/{total_steps}  loss {running:.4f}  lr {sched.get_last_lr()[0]:.2e}  "
                  f"peak {mem:.2f} GiB  {time.time() - t0:.0f}s", flush=True)
            log.append({"step": step, "loss": running, "peak_gib": mem})
            running = 0.0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "train_log.json").write_text(json.dumps({"args": vars(args), "log": log}, indent=1), encoding="utf-8")
    print(f"saved adapter -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
