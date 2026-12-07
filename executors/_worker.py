"""REPL worker process. Runs model-written code; never talks to an LLM directly.

Protocol: one JSON object per line.
  host -> worker  {"type": "init", "context": str}
                  {"type": "exec", "code": str}
                  {"type": "llm_result", "results": [str, ...]}
  worker -> host  {"type": "ready"}
                  {"type": "llm_query", "prompts": [str, ...]}
                  {"type": "exec_done", "stdout": str, "error": str|None, "final": str|None}

The protocol uses duplicated copies of the original stdin/stdout file descriptors, so
model code that prints or reads stdin cannot corrupt it. This file is run with
`python -I`, so it must only import the standard library.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import traceback

MAX_CAPTURE_CHARS = 1_000_000  # hard cap on captured stdout per exec

_proto_in = os.fdopen(os.dup(0), "r", encoding="utf-8", newline="\n")
_proto_out = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
# Point the original fds at devnull: stray writes (e.g. prints from threads the model
# started) can then never land in the protocol stream.
_devnull = os.open(os.devnull, os.O_RDWR)
os.dup2(_devnull, 0)
os.dup2(_devnull, 1)
sys.stdin = io.StringIO()


def _send(msg: dict) -> None:
    _proto_out.write(json.dumps(msg, ensure_ascii=False) + "\n")
    _proto_out.flush()


def _recv() -> dict:
    line = _proto_in.readline()
    if not line:
        sys.exit(0)
    return json.loads(line)


class _CappedIO(io.StringIO):
    def write(self, s: str) -> int:
        room = MAX_CAPTURE_CHARS - self.tell()
        if room > 0:
            super().write(s[:room])
        return len(s)


_state: dict = {"final": None}
namespace: dict = {"__name__": "__repl__"}


def llm_query_batched(prompts: list[str]) -> list[str]:
    """Send several prompts to the sub-model at once (run in parallel by the host)."""
    prompts = [str(p) for p in prompts]
    if not prompts:
        return []
    _send({"type": "llm_query", "prompts": prompts})
    msg = _recv()
    if msg.get("type") != "llm_result":
        raise RuntimeError(f"protocol error: expected llm_result, got {msg.get('type')}")
    return msg["results"]


def llm_query(prompt: str) -> str:
    """Send one prompt to the sub-model and return its reply as a string."""
    return llm_query_batched([prompt])[0]


def FINAL(answer) -> None:
    """Finish the task with this answer."""
    _state["final"] = str(answer)


def FINAL_VAR(name: str) -> None:
    """Finish the task with the value of the REPL variable called `name`."""
    if name not in namespace:
        raise NameError(f"FINAL_VAR: no variable named {name!r}")
    _state["final"] = str(namespace[name])


namespace.update(
    llm_query=llm_query,
    llm_query_batched=llm_query_batched,
    FINAL=FINAL,
    FINAL_VAR=FINAL_VAR,
)


def _exec(code: str) -> dict:
    buf = _CappedIO()
    error = None
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            compiled = compile(code, "<repl>", "exec")
            exec(compiled, namespace)
        except SystemExit:
            error = "SystemExit is not allowed in the REPL"
        except BaseException:  # noqa: BLE001 - report everything back to the model
            etype, evalue, tb = sys.exc_info()
            # Drop the worker's own frame so the traceback starts at the model's code.
            error = "".join(traceback.format_exception(etype, evalue, tb.tb_next if tb else None))
    return {"type": "exec_done", "stdout": buf.getvalue(), "error": error, "final": _state["final"]}


def main() -> None:
    while True:
        msg = _recv()
        kind = msg.get("type")
        if kind == "init":
            namespace["context"] = msg["context"]
            _send({"type": "ready"})
        elif kind == "exec":
            _send(_exec(msg["code"]))
        else:
            _send({"type": "exec_done", "stdout": "", "error": f"unknown message {kind!r}", "final": None})


if __name__ == "__main__":
    main()
