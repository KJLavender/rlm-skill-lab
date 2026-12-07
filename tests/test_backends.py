from __future__ import annotations

import io
import json
import subprocess

import pytest

from llm.backends import claude_cli, ollama
from llm.backends.claude_cli import ClaudeCliBackend, render_prompt
from llm.backends.ollama import OllamaBackend
from llm.types import LLMError, ModelSpec

CLI_OK = {
    "type": "result",
    "is_error": False,
    "result": "391",
    "total_cost_usd": 0.0038,
    "usage": {
        "input_tokens": 2,
        "cache_creation_input_tokens": 900,
        "cache_read_input_tokens": 100,
        "output_tokens": 4,
    },
}


# ---- claude CLI ----

def test_render_prompt_single_turn_is_plain():
    assert render_prompt([{"role": "user", "content": "hi"}]) == "hi"


def test_render_prompt_multi_turn_keeps_order():
    p = render_prompt([
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
    ])
    assert p.index('role="user">\na') < p.index('role="assistant">\nb') < p.index('role="user">\nc')


def test_render_prompt_must_end_with_user():
    with pytest.raises(ValueError):
        render_prompt([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}])


def test_cli_command_and_parsing(monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["kw"] = cmd, kw
        return subprocess.CompletedProcess(cmd, 0, json.dumps(CLI_OK), "")

    monkeypatch.setattr(claude_cli.subprocess, "run", fake_run)
    backend = ClaudeCliBackend(executable="claude")
    spec = ModelSpec("root", "claude_cli", "sonnet", {"effort": "medium"})
    out = backend.complete(
        [{"role": "system", "content": "SYS"}, {"role": "user", "content": "中文 prompt"}],
        spec,
        json_schema={"type": "object"},
    )

    cmd = seen["cmd"]
    assert cmd[cmd.index("--model") + 1] == "sonnet"
    assert cmd[cmd.index("--system-prompt") + 1] == "SYS"
    assert cmd[cmd.index("--tools") + 1] == ""
    assert "--no-session-persistence" in cmd and "--bare" not in cmd
    assert json.loads(cmd[cmd.index("--json-schema") + 1]) == {"type": "object"}
    assert seen["kw"]["input"] == "中文 prompt"
    assert seen["kw"]["encoding"] == "utf-8"

    assert out.text == "391"
    assert out.input_tokens == 1002
    assert out.output_tokens == 4
    assert out.cost_usd == pytest.approx(0.0038)


def test_cli_is_error_raises():
    with pytest.raises(LLMError):
        claude_cli.parse_output(json.dumps({**CLI_OK, "is_error": True}), "sonnet", 0.1)


def test_cli_nonzero_exit_without_output_raises(monkeypatch):
    monkeypatch.setattr(
        claude_cli.subprocess, "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "not logged in"),
    )
    with pytest.raises(LLMError, match="not logged in"):
        ClaudeCliBackend(executable="claude").complete(
            [{"role": "user", "content": "x"}], ModelSpec("r", "claude_cli", "sonnet")
        )


# ---- Ollama ----

class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def test_ollama_payload_and_parsing(monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout):
        seen["url"] = req.full_url
        seen["body"] = json.loads(req.data)
        body = {
            "message": {"role": "assistant", "content": '{"n": 391}'},
            "prompt_eval_count": 17,
            "eval_count": 5,
        }
        return FakeResponse(json.dumps(body).encode())

    monkeypatch.setattr(ollama.urllib.request, "urlopen", fake_urlopen)
    spec = ModelSpec(
        "sub", "ollama", "qwen3.5:9b",
        {"num_ctx": 16384, "think": False, "keep_alive": "30m", "effort": "x"},
    )
    out = OllamaBackend("http://h:1/").complete(
        [{"role": "user", "content": "q"}], spec, json_schema={"type": "object"}
    )

    assert seen["url"] == "http://h:1/api/chat"
    assert seen["body"]["options"] == {"num_ctx": 16384}
    assert seen["body"]["think"] is False
    assert seen["body"]["keep_alive"] == "30m"
    assert seen["body"]["format"] == {"type": "object"}
    assert seen["body"]["stream"] is False
    assert out.structured == {"n": 391}
    assert (out.input_tokens, out.output_tokens, out.cost_usd) == (17, 5, 0.0)


def test_ollama_error_body_raises():
    with pytest.raises(LLMError, match="model not found"):
        ollama.parse_response(json.dumps({"error": "model not found"}), "m", 0.1)
