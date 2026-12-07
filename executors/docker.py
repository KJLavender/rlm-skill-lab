"""DockerExecutor: the same REPL worker, inside a locked-down container (one per session).

The container has no network, a read-only root filesystem (plus a small tmpfs),
memory/CPU/process limits, no Linux capabilities and a non-root user. It needs no
credentials: llm_query is still brokered by the host over stdin/stdout, so an API key
or CLI login never enters the container.

The worker source is passed (base64) with `python -c`, so nothing has to be mounted
and no Windows/WSL path translation is needed.
"""

from __future__ import annotations

import base64
import shlex
import subprocess
import uuid

from executors.local import WORKER, LocalExecutor


class DockerExecutor(LocalExecutor):
    def __init__(
        self,
        timeout_s: float = 120,
        docker_cmd: list[str] | str = "docker",
        image: str = "python:3.12-slim",
        memory: str = "512m",
        cpus: float = 1.0,
        pids_limit: int = 128,
        tmpfs_size: str = "64m",
    ):
        super().__init__(timeout_s=timeout_s)
        self.docker_cmd = shlex.split(docker_cmd) if isinstance(docker_cmd, str) else list(docker_cmd)
        self.image = image
        self.memory = memory
        self.cpus = cpus
        self.pids_limit = pids_limit
        self.tmpfs_size = tmpfs_size
        self._container: str | None = None

    def run_args(self, name: str) -> list[str]:
        """`docker run` arguments, separate so tests can check the hardening flags."""
        return [
            "run", "--rm", "-i",
            "--name", name,
            "--network", "none",
            "--read-only",
            "--tmpfs", f"/tmp:rw,size={self.tmpfs_size},mode=1777",
            "--workdir", "/tmp",
            "--memory", self.memory,
            "--memory-swap", self.memory,  # no swap on top of the memory limit
            "--cpus", str(self.cpus),
            "--pids-limit", str(self.pids_limit),
            "--user", "65534:65534",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--env", "PYTHONIOENCODING=utf-8",
            "--env", "PYTHONUTF8=1",
            self.image,
            "python", "-I", "-u", "-c", self._bootstrap(),
        ]

    @staticmethod
    def _bootstrap() -> str:
        # base64 keeps the argument free of quotes and newlines, which do not survive
        # every hop (e.g. Windows -> wsl.exe -> docker) intact.
        src = base64.b64encode(WORKER.read_bytes()).decode("ascii")
        return f"import base64;exec(compile(base64.b64decode('{src}'),'_worker.py','exec'))"

    def _worker_command(self) -> tuple[list[str], dict]:
        self._container = f"rlm-repl-{uuid.uuid4().hex[:12]}"
        return self.docker_cmd + self.run_args(self._container), {}

    def _after_close(self) -> None:
        # Killing the docker client does not stop the container; remove it explicitly.
        if self._container:
            subprocess.run(
                self.docker_cmd + ["rm", "-f", self._container],
                capture_output=True, timeout=60,
            )
            self._container = None
