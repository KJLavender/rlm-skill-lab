"""The RLM loop: the root model writes code against a REPL that holds the long context,
and can send pieces of it to a sub-model through llm_query.

Every root call, sub-call and REPL step goes into the client's trace file.
"""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from typing import Callable

from executors import Executor, make_executor
from llm import BudgetExceeded, LLMClient, LLMError
from llm.config import Config
from llm.types import ModelSpec
from rlm import prompts
from rlm.parser import extract_code_blocks, extract_text_final

SUBCALL_ERROR = "[llm_query error]"


@dataclass
class RLMSettings:
    max_steps: int = 20
    max_depth: int = 1
    max_subcalls: int = 50
    max_cost_usd: float = 0.5
    preview_chars: int = 1000
    output_chars: int = 10_000
    max_parallel_subcalls: int = 4
    exec_timeout_s: float = 120
    root_retries: int = 1
    nested_max_steps: int = 8  # step limit for an RLM started by a depth>1 sub-call
    executor_kind: str = "local"  # local | docker | k8s
    executor_options: dict = field(default_factory=dict)  # e.g. docker_cmd, image, memory

    @classmethod
    def from_config(cls, cfg: Config, **overrides) -> "RLMSettings":
        b = cfg.budget
        rlm_cfg = cfg.extras.get("rlm") or {}
        exec_cfg = cfg.extras.get("executor") or {}
        values = dict(
            max_steps=b.max_steps,
            max_depth=b.max_depth,
            max_subcalls=b.max_subcalls,
            max_cost_usd=b.max_cost_usd_per_query,
            exec_timeout_s=exec_cfg.get("timeout_s", cls.exec_timeout_s),
            executor_kind=exec_cfg.get("kind", "local"),
            **{k: v for k, v in rlm_cfg.items() if k in cls.__dataclass_fields__},
        )
        values.update(overrides)
        if "executor_options" not in overrides:
            values["executor_options"] = dict(exec_cfg.get(values["executor_kind"]) or {})
        return cls(**values)


@dataclass
class RLMResult:
    answer: str | None
    stopped_reason: str  # final | max_steps | budget | error
    steps: int
    subcalls: int
    cost_usd: float
    latency_s: float
    rlm_id: str
    error: str | None = None
    root_input_tokens: int = 0
    root_output_tokens: int = 0


def root_char_limit(spec: ModelSpec) -> int | None:
    """How many characters of conversation the root model can take, or None for no limit.

    Only Ollama needs this: past num_ctx it silently drops the start of the prompt,
    which would remove the system prompt. Same ~2 chars/token estimate as below,
    keeping 2048 tokens for the reply.
    """
    if "max_prompt_chars" in spec.options:
        return int(spec.options["max_prompt_chars"])
    if spec.backend == "ollama":
        return max(4000, (int(spec.options.get("num_ctx", 2048)) - 2048) * 2)
    if spec.backend == "hf":
        ctx = int(spec.options.get("max_context_tokens", 8192))
        return max(4000, (ctx - int(spec.options.get("max_new_tokens", 1024))) * 2)
    return None


def fit_messages(messages: list[dict], limit: int | None) -> list[dict]:
    """Drop the oldest steps so the conversation fits in `limit` characters.

    Keeps the system prompt, the first user message (the task) and as many of the most
    recent assistant/user step pairs as fit. A note tells the model steps were left out;
    their REPL variables still exist.
    """
    def size(ms):
        return sum(len(m["content"]) for m in ms)

    if limit is None or size(messages) <= limit:
        return messages
    head, steps = messages[:2], messages[2:]
    pairs = [steps[i:i + 2] for i in range(0, len(steps), 2)]
    kept: list[list[dict]] = []
    budget = limit - size(head) - 200
    for pair in reversed(pairs):
        if size(pair) > budget:
            break
        kept.insert(0, pair)
        budget -= size(pair)
    if not kept and pairs:
        # Even the last step is too big: keep it, cut its REPL output from the front.
        last = [dict(m) for m in pairs[-1]]
        overflow = size(last) - max(budget, 1000)
        if overflow > 0 and last[-1]["role"] == "user":
            last[-1]["content"] = "[earlier output cut]\n" + last[-1]["content"][overflow:]
        kept = [last]
    omitted = len(pairs) - len(kept)
    note = dict(head[1])
    note["content"] += (
        f"\n\n[Note: {omitted} earlier step(s) were left out to fit the context window. "
        "Variables they created still exist in the REPL.]"
    )
    return [head[0], note] + [m for pair in kept for m in pair]


def subcall_char_limit(spec: ModelSpec) -> int:
    """Largest prompt (in characters) we let model code send to the sub-model.

    Ollama silently drops the start of prompts longer than num_ctx, so its limit is
    derived from num_ctx at a conservative ~2 characters per token, minus room for
    the reply. Claude models have very large windows; cap them at a sane size.
    """
    if "max_prompt_chars" in spec.options:
        return int(spec.options["max_prompt_chars"])
    if spec.backend == "ollama":
        num_ctx = int(spec.options.get("num_ctx", 2048))
        return max(1000, (num_ctx - 1024) * 2)
    return 400_000


@dataclass
class _RunState:
    rlm_id: str
    max_subcalls: int
    max_cost_usd: float
    cost_usd: float = 0.0
    subcalls: int = 0
    stop_reason: str | None = None
    error: str | None = None
    current_root_call: str | None = None
    root_input_tokens: int = 0
    root_output_tokens: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add_cost(self, usd: float) -> None:
        with self.lock:
            self.cost_usd += usd

    def admit_subcall(self, prompt: str, char_limit: int) -> str | None:
        """Reserve one sub-call slot, or return the reason it is refused."""
        with self.lock:
            if self.stop_reason:
                return f"run is stopping ({self.stop_reason}); no more sub-calls"
            if self.cost_usd >= self.max_cost_usd:
                self.stop_reason = "budget"
                return f"cost limit ${self.max_cost_usd:.2f} reached"
            if self.subcalls >= self.max_subcalls:
                return f"sub-call limit ({self.max_subcalls}) reached; finish with what you have"
            if len(prompt) > char_limit:
                return (
                    f"prompt is {len(prompt):,} characters, over the {char_limit:,} limit; "
                    "split it into smaller chunks"
                )
            self.subcalls += 1
            return None


class RLM:
    def __init__(
        self,
        client: LLMClient,
        root: str = "root",
        sub: str = "sub",
        settings: RLMSettings | None = None,
        executor_factory: Callable[[RLMSettings], Executor] | None = None,
        depth: int = 0,
        parent_id: str | None = None,
    ):
        self.client = client
        self.root = root
        self.sub = sub
        self.settings = settings or RLMSettings.from_config(client.config)
        self.executor_factory = executor_factory or (
            lambda s: make_executor(s.executor_kind, s.exec_timeout_s, **s.executor_options)
        )
        self.depth = depth
        self.parent_id = parent_id
        if self.settings.max_depth < 1:
            raise ValueError("max_depth must be at least 1")

    @property
    def nested_subcalls(self) -> bool:
        """True when this RLM's sub-calls are themselves RLMs (depth 2 and up)."""
        return self.depth + 1 < self.settings.max_depth

    # ---- public ----

    def completion(self, context: str, query: str, guidance: str | None = None) -> RLMResult:
        """Answer `query` about `context`. `guidance` (e.g. retrieved skills) is appended
        to the root system prompt."""
        s = self.settings
        run = _RunState(
            rlm_id=f"rlm_{uuid.uuid4().hex[:12]}",
            max_subcalls=s.max_subcalls,
            max_cost_usd=s.max_cost_usd,
        )
        sub_spec = self.client.resolve(self.sub)
        # A nested RLM keeps its prompt in a REPL, so it is not bound by the window.
        char_limit = 2_000_000 if self.nested_subcalls else subcall_char_limit(sub_spec)
        root_limit = root_char_limit(self.client.resolve(self.root))
        started = time.perf_counter()
        self._log(
            "rlm_start",
            run,
            query=query,
            context_chars=len(context),
            root=self.client.resolve(self.root).model,
            sub=sub_spec.model,
            subcall_char_limit=char_limit,
            nested_subcalls=self.nested_subcalls,
            guidance=guidance,
            settings=asdict(s),
        )

        messages = [
            {
                "role": "system",
                "content": prompts.ROOT_SYSTEM.format(
                    context_chars=len(context),
                    subcall_chars=char_limit,
                    output_chars=s.output_chars,
                    max_subcalls=s.max_subcalls,
                    max_steps=s.max_steps,
                ) + (f"\n\n{guidance}" if guidance else ""),
            },
            {
                "role": "user",
                "content": prompts.ROOT_FIRST_USER.format(
                    query=query,
                    context_chars=len(context),
                    preview=context[: s.preview_chars],
                ),
            },
        ]

        answer: str | None = None
        error: str | None = None
        steps = 0
        executor = self.executor_factory(s)
        try:
            executor.start(context)
            handler = lambda ps: self._handle_subcalls(ps, run, char_limit)  # noqa: E731
            for step in range(1, s.max_steps + 1):
                if run.stop_reason:
                    break
                if run.cost_usd >= s.max_cost_usd:
                    run.stop_reason = "budget"
                    break
                reply = self._root_call(fit_messages(messages, root_limit), run, step)
                if reply is None:
                    break
                steps = step
                answer, outputs, blocks = self._execute(reply, executor, handler, run, step)
                if answer is not None:
                    run.stop_reason = "final"
                    break
                if step == s.max_steps:
                    break
                reminder = (
                    prompts.LAST_STEP_REMINDER if step == s.max_steps - 1
                    else "Continue with the next ```repl block."
                )
                feedback = (
                    prompts.STEP_FEEDBACK.format(
                        outputs="\n\n".join(outputs), step=step, max_steps=s.max_steps,
                        reminder=reminder,
                    )
                    if blocks else prompts.NO_CODE_NUDGE
                )
                messages.append({"role": "assistant", "content": reply})
                messages.append({"role": "user", "content": feedback})
        except Exception as e:  # executor failure etc.: record and stop this run only
            run.stop_reason = "error"
            error = f"{type(e).__name__}: {e}"
        finally:
            executor.close()

        if run.stop_reason is None:
            run.stop_reason = "max_steps"
        error = error or run.error
        result = RLMResult(
            answer=answer,
            stopped_reason=run.stop_reason,
            steps=steps,
            subcalls=run.subcalls,
            cost_usd=run.cost_usd,
            latency_s=time.perf_counter() - started,
            rlm_id=run.rlm_id,
            error=error,
            root_input_tokens=run.root_input_tokens,
            root_output_tokens=run.root_output_tokens,
        )
        self._log("rlm_end", run, **{k: v for k, v in asdict(result).items() if k != "rlm_id"})
        return result

    # ---- internals ----

    def _root_call(self, messages, run: _RunState, step: int) -> str | None:
        for attempt in range(self.settings.root_retries + 1):
            try:
                out = self.client.complete(
                    messages,
                    model=self.root,
                    parent_id=self.parent_id,
                    depth=self.depth,
                    metadata={"rlm_id": run.rlm_id, "step": step, "kind": "root"},
                )
            except BudgetExceeded:
                run.stop_reason = "budget"
                return None
            except LLMError as e:
                if attempt < self.settings.root_retries:
                    continue
                run.stop_reason = "error"
                run.error = f"root model call failed: {e}"
                return None
            run.add_cost(out.cost_usd)
            run.current_root_call = out.call_id
            run.root_input_tokens += out.input_tokens
            run.root_output_tokens += out.output_tokens
            return out.text
        return None

    def _execute(self, reply: str, executor: Executor, handler, run: _RunState, step: int):
        blocks = extract_code_blocks(reply)
        outputs: list[str] = []
        records: list[dict] = []
        answer: str | None = None
        for i, code in enumerate(blocks, 1):
            res = executor.run(code, handler)
            outputs.append(
                prompts.format_block_output(i, res.stdout, res.error, self.settings.output_chars)
            )
            records.append(
                {
                    "code": code,
                    "stdout": res.stdout[: self.settings.output_chars],
                    "stdout_chars": len(res.stdout),
                    "error": res.error,
                    "timed_out": res.timed_out,
                    "restarted": res.restarted,
                    "final": res.final,
                }
            )
            if res.final is not None:
                answer = res.final
                break
            if run.stop_reason:
                break

        if answer is None and not blocks:
            text_final = extract_text_final(reply)
            if text_final and text_final[0] == "answer":
                answer = text_final[1]
            elif text_final:
                res = executor.run(f"FINAL_VAR({text_final[1]!r})", handler)
                answer = res.final

        self._log(
            "rlm_step",
            run,
            step=step,
            root_call_id=run.current_root_call,
            blocks=records,
            final=answer,
            subcalls_so_far=run.subcalls,
            cost_so_far=run.cost_usd,
        )
        return answer, outputs, blocks

    def _handle_subcalls(self, prompts_in: list[str], run: _RunState, char_limit: int) -> list[str]:
        results: list[str] = [""] * len(prompts_in)
        admitted: list[int] = []
        for i, p in enumerate(prompts_in):
            refusal = run.admit_subcall(p, char_limit)
            if refusal:
                results[i] = f"{SUBCALL_ERROR} {refusal}"
            else:
                admitted.append(i)
        if not admitted:
            return results

        parent = run.current_root_call
        call = self._nested_rlm_call if self.nested_subcalls else self._plain_subcall
        workers = max(1, min(self.settings.max_parallel_subcalls, len(admitted)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(call, prompts_in[i], run, parent): i for i in admitted}
            for fut in as_completed(futures):
                i = futures[fut]
                try:
                    text, cost = fut.result()
                except BudgetExceeded as e:
                    with run.lock:
                        run.stop_reason = "budget"
                    results[i] = f"{SUBCALL_ERROR} {e}"
                except LLMError as e:
                    results[i] = f"{SUBCALL_ERROR} {e}"
                else:
                    run.add_cost(cost)
                    results[i] = text
        return results

    def _plain_subcall(self, prompt: str, run: _RunState, parent: str | None) -> tuple[str, float]:
        out = self.client.complete(
            prompt,
            model=self.sub,
            parent_id=parent,
            depth=self.depth + 1,
            metadata={"rlm_id": run.rlm_id, "kind": "sub"},
        )
        return out.text, out.cost_usd

    def _nested_rlm_call(self, prompt: str, run: _RunState, parent: str | None) -> tuple[str, float]:
        """Depth>1: the sub-call is an RLM whose context is the prompt it was given."""
        with run.lock:
            remaining = max(0.0, run.max_cost_usd - run.cost_usd)
        settings = replace(self.settings, max_cost_usd=remaining,
                           max_steps=min(self.settings.max_steps, self.settings.nested_max_steps))
        child = RLM(self.client, root=self.sub, sub=self.sub, settings=settings,
                    executor_factory=self.executor_factory, depth=self.depth + 1, parent_id=parent)
        res = child.completion(prompt, prompts.NESTED_QUERY)
        if res.answer is None:
            return f"{SUBCALL_ERROR} nested RLM stopped ({res.stopped_reason}) without an answer", res.cost_usd
        return res.answer, res.cost_usd

    def _log(self, kind: str, run: _RunState, **fields) -> None:
        self.client.tracer.log(
            {"type": kind, "rlm_id": run.rlm_id, "depth": self.depth, "parent_id": self.parent_id, **fields}
        )
