from __future__ import annotations

from executors.base import Executor, ExecResult, ExecutorError, LLMQueryHandler
from executors.docker import DockerExecutor
from executors.k8s import K8sExecutor
from executors.local import LocalExecutor


def make_executor(kind: str, timeout_s: float, **options) -> Executor:
    """Build an executor from config: kind is local | docker | k8s."""
    if kind == "local":
        return LocalExecutor(timeout_s=timeout_s)
    if kind == "docker":
        return DockerExecutor(timeout_s=timeout_s, **options)
    if kind == "k8s":
        return K8sExecutor(timeout_s=timeout_s, **options)
    raise ValueError(f"unknown executor kind {kind!r}")


__all__ = [
    "DockerExecutor", "Executor", "ExecResult", "ExecutorError", "K8sExecutor",
    "LLMQueryHandler", "LocalExecutor", "make_executor",
]
