"""LocalExecutor: a long-lived Python subprocess holding the REPL state.

Low isolation (same machine, same user), but a crash or infinite loop in model code
cannot take down the main program. The worker gets a minimal environment, so no
credentials are inherited from the parent.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

from executors.base import ExecResult, ExecutorError, LLMQueryHandler

WORKER = Path(__file__).with_name("_worker.py")

# Windows needs a few of these for Python to start at all.
_ENV_KEEP = ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATH", "PATHEXT", "COMSPEC")


def _minimal_env() -> dict[str, str]:
    env = {k: os.environ[k] for k in _ENV_KEEP if k in os.environ}
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


class LocalExecutor:
    def __init__(self, timeout_s: float = 120, python: str | None = None):
        """timeout_s limits time spent running code, not time waiting on llm_query replies."""
        self.timeout_s = timeout_s
        self.python = python or sys.executable
        self._proc: subprocess.Popen | None = None
        self._lines: queue.Queue[bytes | None] = queue.Queue()
        self._stderr_tail: deque[str] = deque(maxlen=50)
        self._context: str | None = None
        self._workdir = tempfile.mkdtemp(prefix="rlm_repl_")

    # ---- lifecycle ----

    def start(self, context: str) -> None:
        self._context = context
        self._spawn()

    def close(self) -> None:
        if self._proc and self._proc.poll() is None:
            if sys.platform == "win32":
                # Model code may start its own processes; kill the whole tree, or a
                # leftover child can keep the run waiting (seen once during GRPO).
                subprocess.run(["taskkill", "/PID", str(self._proc.pid), "/T", "/F"],
                               capture_output=True, timeout=30)
            self._proc.kill()
            self._proc.wait(timeout=10)
        self._proc = None
        self._after_close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # Subclasses (DockerExecutor) override these two to run the worker elsewhere.
    def _worker_command(self) -> tuple[list[str], dict]:
        return [self.python, "-I", "-u", str(WORKER)], {"cwd": self._workdir, "env": _minimal_env()}

    def _after_close(self) -> None:
        pass

    def _spawn(self) -> None:
        self.close()
        self._lines = queue.Queue()
        cmd, extra = self._worker_command()
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **extra,
        )
        # Each pump writes to the queue of its own process, so a dying old worker
        # cannot push its end-of-stream marker into the new worker's queue.
        threading.Thread(
            target=self._pump_stdout, args=(self._proc, self._lines), daemon=True
        ).start()
        threading.Thread(target=self._pump_stderr, args=(self._proc,), daemon=True).start()
        self._send({"type": "init", "context": self._context})
        msg = self._recv(deadline=time.monotonic() + 60)
        if msg is None or msg["type"] != "ready":
            raise ExecutorError(f"worker failed to start: {self.stderr_tail()}")

    @staticmethod
    def _pump_stdout(proc: subprocess.Popen, lines: queue.Queue) -> None:
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)

    def _pump_stderr(self, proc: subprocess.Popen) -> None:
        for line in proc.stderr:
            self._stderr_tail.append(line.decode("utf-8", errors="replace"))

    def stderr_tail(self) -> str:
        return "".join(self._stderr_tail)[-2000:]

    # ---- protocol ----

    def _send(self, msg: dict) -> None:
        assert self._proc and self._proc.stdin
        self._proc.stdin.write((json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8"))
        self._proc.stdin.flush()

    def _recv(self, deadline: float) -> dict | None:
        """Next message; None on timeout; {"type": "_eof"} if the worker exited."""
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        try:
            line = self._lines.get(timeout=remaining)
        except queue.Empty:
            return None
        if line is None:
            return {"type": "_eof"}
        return json.loads(line)

    # ---- running code ----

    def run(self, code: str, on_llm_query: LLMQueryHandler) -> ExecResult:
        if self._proc is None or self._proc.poll() is not None:
            raise ExecutorError("executor not started")
        self._send({"type": "exec", "code": code})
        budget = self.timeout_s
        while True:
            started = time.monotonic()
            msg = self._recv(deadline=started + budget)
            budget -= time.monotonic() - started
            if msg is None:
                return self._recover(timed_out=True)
            if msg["type"] == "_eof":
                return self._recover(timed_out=False)
            if msg["type"] == "llm_query":
                # Time spent waiting for sub-model replies does not count against the code timeout.
                results = on_llm_query(msg["prompts"])
                self._send({"type": "llm_result", "results": results})
            elif msg["type"] == "exec_done":
                return ExecResult(stdout=msg["stdout"], error=msg["error"], final=msg["final"])
            else:
                raise ExecutorError(f"unexpected worker message: {msg}")

    def _recover(self, timed_out: bool) -> ExecResult:
        if timed_out:
            error = f"Execution timed out after {self.timeout_s:.0f}s and was killed."
        else:
            if self._proc:
                self._proc.wait(timeout=10)
            code = self._proc.returncode if self._proc else None
            error = f"REPL process exited unexpectedly (exit code {code}).\n{self.stderr_tail()}"
        self._spawn()
        return ExecResult(
            stdout="",
            error=error + " The REPL was restarted: all variables except `context` are lost.",
            timed_out=timed_out,
            restarted=True,
        )
