"""Backend that shells out to the local Claude Code CLI (uses the Claude subscription, no API key).

The CLI takes one prompt per call, so multi-turn conversations are rendered into a
single transcript prompt. Each call is stateless (--no-session-persistence).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from typing import Any

from llm.backends.base import split_system
from llm.types import Completion, LLMError, Message, ModelSpec

DEFAULT_SYSTEM = "You are a helpful assistant."


def render_prompt(messages: list[Message]) -> str:
    """Single user turn -> its content. Longer conversations -> tagged transcript."""
    if len(messages) == 1 and messages[0]["role"] == "user":
        return messages[0]["content"]
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("conversation must end with a user message")
    turns = "\n".join(
        f'<turn role="{m["role"]}">\n{m["content"]}\n</turn>' for m in messages
    )
    return (
        "Below is a conversation so far. Write the assistant's next reply to the last "
        "user turn. Output only the reply itself, without tags.\n\n"
        f"<conversation>\n{turns}\n</conversation>"
    )


class ClaudeCliBackend:
    name = "claude_cli"

    def __init__(self, timeout_s: float = 300, executable: str | None = None):
        self.timeout_s = timeout_s
        self.executable = executable or shutil.which("claude") or "claude"

    def build_command(self, spec: ModelSpec, system: str, json_schema: dict | None) -> list[str]:
        cmd = [
            self.executable,
            "-p",
            "--output-format", "json",
            "--model", spec.model,
            "--effort", str(spec.options.get("effort", "medium")),
            "--system-prompt", system,
            "--tools", "",
            "--setting-sources", "",
            "--no-session-persistence",
        ]
        if json_schema is not None:
            cmd += ["--json-schema", json.dumps(json_schema, ensure_ascii=False)]
        return cmd

    def complete(
        self,
        messages: list[Message],
        spec: ModelSpec,
        json_schema: dict[str, Any] | None = None,
    ) -> Completion:
        system, rest = split_system(messages)
        prompt = render_prompt(rest)
        cmd = self.build_command(spec, system or DEFAULT_SYSTEM, json_schema)

        start = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                input=prompt,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=self.timeout_s,
                # Neutral cwd so no project CLAUDE.md / settings leak into the call.
                cwd=tempfile.gettempdir(),
            )
        except subprocess.TimeoutExpired as e:
            raise LLMError(f"claude CLI timed out after {self.timeout_s}s") from e
        latency = time.perf_counter() - start

        if proc.returncode != 0 and not proc.stdout.strip():
            raise LLMError(f"claude CLI exited {proc.returncode}: {proc.stderr.strip()[:500]}")
        return parse_output(proc.stdout, spec.model, latency)


def parse_output(stdout: str, model: str, latency_s: float) -> Completion:
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError as e:
        raise LLMError(f"claude CLI returned non-JSON output: {stdout[:300]!r}") from e
    if data.get("is_error"):
        raise LLMError(f"claude CLI reported error: {data.get('result') or data.get('subtype')}")

    usage = data.get("usage") or {}
    input_tokens = (
        usage.get("input_tokens", 0)
        + usage.get("cache_creation_input_tokens", 0)
        + usage.get("cache_read_input_tokens", 0)
    )
    return Completion(
        text=data.get("result") or "",
        backend=ClaudeCliBackend.name,
        model=model,
        input_tokens=input_tokens,
        output_tokens=usage.get("output_tokens", 0),
        # total_cost_usd is the CLI's estimate (list price); it also covers small
        # background calls the CLI makes on its own.
        cost_usd=float(data.get("total_cost_usd") or 0.0),
        latency_s=latency_s,
        structured=data.get("structured_output"),
        raw=data,
    )
