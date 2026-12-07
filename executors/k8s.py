"""K8sExecutor: interface only (decided 2026-12-08: Docker is enough for this project).

The intended design, so it can be built later without touching the RLM loop:

- one Pod per RLM session in a dedicated namespace, created from `pod_manifest()`
- the worker talks to the host over the Pod's attached stdin/stdout
  (`kubectl attach -i` or the API's attach endpoint), same protocol as LocalExecutor
- no ServiceAccount token mounted, NetworkPolicy denying all egress,
  ResourceQuota/LimitRange on the namespace, optional gVisor RuntimeClass
"""

from __future__ import annotations

from executors.base import ExecResult, LLMQueryHandler

NAMESPACE = "rlm-sandbox"


def pod_manifest(name: str, image: str = "python:3.12-slim", runtime_class: str | None = None) -> dict:
    spec: dict = {
        "automountServiceAccountToken": False,
        "restartPolicy": "Never",
        "securityContext": {"runAsNonRoot": True, "runAsUser": 65534, "runAsGroup": 65534,
                            "seccompProfile": {"type": "RuntimeDefault"}},
        "containers": [{
            "name": "repl",
            "image": image,
            "command": ["python", "-I", "-u", "/rlm/_worker.py"],
            "stdin": True,
            "stdinOnce": True,
            "resources": {"limits": {"memory": "512Mi", "cpu": "1"},
                          "requests": {"memory": "128Mi", "cpu": "100m"}},
            "securityContext": {"allowPrivilegeEscalation": False, "readOnlyRootFilesystem": True,
                                "capabilities": {"drop": ["ALL"]}},
            "volumeMounts": [{"name": "tmp", "mountPath": "/tmp"},
                             {"name": "worker", "mountPath": "/rlm", "readOnly": True}],
        }],
        "volumes": [{"name": "tmp", "emptyDir": {"sizeLimit": "64Mi"}},
                    {"name": "worker", "configMap": {"name": "rlm-worker"}}],
    }
    if runtime_class:
        spec["runtimeClassName"] = runtime_class
    return {"apiVersion": "v1", "kind": "Pod",
            "metadata": {"name": name, "namespace": NAMESPACE, "labels": {"app": "rlm-repl"}},
            "spec": spec}


def deny_egress_policy() -> dict:
    return {"apiVersion": "networking.k8s.io/v1", "kind": "NetworkPolicy",
            "metadata": {"name": "rlm-deny-egress", "namespace": NAMESPACE},
            "spec": {"podSelector": {"matchLabels": {"app": "rlm-repl"}},
                     "policyTypes": ["Ingress", "Egress"], "ingress": [], "egress": []}}


class K8sExecutor:
    def __init__(self, timeout_s: float = 120, **_):
        self.timeout_s = timeout_s

    def start(self, context: str) -> None:
        raise NotImplementedError("K8sExecutor is interface-only; use LocalExecutor or DockerExecutor")

    def run(self, code: str, on_llm_query: LLMQueryHandler) -> ExecResult:
        raise NotImplementedError

    def close(self) -> None:
        pass
