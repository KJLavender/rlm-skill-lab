from __future__ import annotations

import shutil
import subprocess

import pytest

from executors import DockerExecutor, K8sExecutor, make_executor
from executors.k8s import deny_egress_policy, pod_manifest
from rlm import RLMSettings
from llm.config import DEFAULT_CONFIG_PATH, load_config


def test_docker_run_args_are_locked_down():
    ex = DockerExecutor(docker_cmd="wsl.exe -e docker")
    args = ex.run_args("rlm-x")
    joined = " ".join(args[:-1])
    for flag in ["--network none", "--read-only", "--cap-drop ALL", "--user 65534:65534",
                 "--security-opt no-new-privileges", "--memory 512m", "--pids-limit 128"]:
        assert flag in joined
    assert "--env" in args and not any("KEY" in a or "TOKEN" in a for a in args)
    assert ex.docker_cmd == ["wsl.exe", "-e", "docker"]
    code = args[-1]
    assert "\n" not in code and '"' not in code  # survives wsl.exe argument passing


def test_config_selects_executor():
    cfg = load_config(DEFAULT_CONFIG_PATH, env={})
    s = RLMSettings.from_config(cfg, executor_kind="docker")
    assert s.executor_options["image"] == "python:3.12-slim"
    assert isinstance(make_executor("k8s", 10), K8sExecutor)
    with pytest.raises(ValueError):
        make_executor("vm", 10)


def test_k8s_manifest_is_hardened():
    pod = pod_manifest("p1", runtime_class="gvisor")
    spec = pod["spec"]
    assert spec["automountServiceAccountToken"] is False
    assert spec["runtimeClassName"] == "gvisor"
    c = spec["containers"][0]["securityContext"]
    assert c["readOnlyRootFilesystem"] and c["capabilities"]["drop"] == ["ALL"]
    assert deny_egress_policy()["spec"]["egress"] == []


def _docker_available() -> list[str] | None:
    for cmd in (["docker"], ["wsl.exe", "-e", "docker"]):
        if shutil.which(cmd[0]) is None:
            continue
        try:
            r = subprocess.run(cmd + ["image", "inspect", "python:3.12-slim"], capture_output=True, timeout=60)
        except Exception:
            continue
        if r.returncode == 0:
            return cmd
    return None


@pytest.mark.live
def test_docker_executor_round_trip():
    cmd = _docker_available()
    if not cmd:
        pytest.skip("docker with python:3.12-slim not available")
    ex = DockerExecutor(timeout_s=5, docker_cmd=cmd)
    ex.start("container context 中文")
    try:
        r = ex.run("import os, socket\nprint(len(context), os.getuid())\nprint(llm_query('q'))", lambda ps: ["sub-ok"])
        assert r.stdout == "20 65534\nsub-ok\n", r
        r = ex.run("import urllib.request\nurllib.request.urlopen('http://example.com', timeout=3)", lambda ps: ps)
        assert r.error  # no network
        r = ex.run("open('/etc/x', 'w')", lambda ps: ps)
        assert "Read-only" in r.error or "Permission" in r.error
        r = ex.run("while True: pass", lambda ps: ps)
        assert r.timed_out and r.restarted
        assert ex.run("print(context[:9])", lambda ps: ps).stdout == "container\n"
    finally:
        ex.close()
    names = subprocess.run(cmd + ["ps", "-a", "--filter", "name=rlm-repl-", "--format", "{{.Names}}"],
                           capture_output=True, text=True).stdout
    assert ex._container is None and "rlm-repl" not in names
