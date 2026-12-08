"""Backend for a local HuggingFace model (optionally with a LoRA adapter), used to run
the Phase 4 student as an RLM root model.

torch/transformers are imported lazily, so the rest of the project works without the
`train` dependency group. Models are cached per (model, adapter, 4bit) in-process.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from llm.types import Completion, LLMError, Message, ModelSpec

_cache: dict[tuple, tuple[Any, Any]] = {}
_lock = threading.Lock()


def load_model(model_id: str, adapter: str | None = None, load_4bit: bool = True):
    key = (model_id, adapter, load_4bit)
    with _lock:
        if key in _cache:
            return _cache[key]
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        tok = AutoTokenizer.from_pretrained(model_id)
        # use_kernels=False: transformers 5 otherwise pulls hub kernels (liger) that need
        # triton, which is not available on Windows.
        kwargs: dict[str, Any] = {"dtype": torch.bfloat16, "device_map": "cuda", "use_kernels": False}
        if load_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
            )
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter)
        model.eval()
        _cache[key] = (tok, model)
        return tok, model


def unload_all() -> None:
    with _lock:
        _cache.clear()
    try:
        import gc

        import torch
        gc.collect()
        torch.cuda.empty_cache()
    except ImportError:
        pass


class HFBackend:
    name = "hf"

    def __init__(self, **_):
        self._gen_lock = threading.Lock()  # one generation at a time on the GPU

    def complete(self, messages: list[Message], spec: ModelSpec, json_schema: dict | None = None) -> Completion:
        if json_schema is not None:
            raise LLMError("hf backend does not support json_schema")
        import torch

        opts = spec.options
        tok, model = load_model(spec.model, opts.get("adapter"), opts.get("load_4bit", True))
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
        ids = tok(prompt, return_tensors="pt").to(model.device)
        max_ctx = int(opts.get("max_context_tokens", 8192))
        if ids["input_ids"].shape[1] > max_ctx:
            raise LLMError(f"prompt has {ids['input_ids'].shape[1]} tokens, over max_context_tokens={max_ctx}")
        start = time.perf_counter()
        with self._gen_lock, torch.no_grad():
            out = model.generate(
                **ids,
                max_new_tokens=int(opts.get("max_new_tokens", 1024)),
                do_sample=bool(opts.get("temperature", 0) > 0),
                temperature=float(opts.get("temperature", 0)) or None,
                top_p=None, top_k=None,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        latency = time.perf_counter() - start
        new = out[0, ids["input_ids"].shape[1]:]
        text = tok.decode(new, skip_special_tokens=True)
        return Completion(text=text.strip(), backend=self.name, model=spec.model,
                          input_tokens=int(ids["input_ids"].shape[1]), output_tokens=int(new.shape[0]),
                          cost_usd=0.0, latency_s=latency)
