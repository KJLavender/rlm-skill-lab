from __future__ import annotations

import time

import pytest

from executors import LocalExecutor


def echo(prompts):
    return [f"sub:{p}" for p in prompts]


@pytest.fixture
def ex():
    e = LocalExecutor(timeout_s=3)
    e.start("hello 中文 context")
    yield e
    e.close()


def test_state_persists_and_stdout_is_captured(ex):
    assert ex.run("x = len(context)", echo).stdout == ""
    r = ex.run("print(x, context[:5])", echo)
    assert r.stdout == "16 hello\n" and r.error is None


def test_llm_query_round_trip(ex):
    r = ex.run('print(llm_query("q")); print(llm_query_batched(["a", "b"]))', echo)
    assert r.stdout == "sub:q\n['sub:a', 'sub:b']\n"


def test_errors_are_returned_not_raised(ex):
    r = ex.run("1/0", echo)
    assert "ZeroDivisionError" in r.error
    assert ex.run("print('still ok')", echo).stdout == "still ok\n"


def test_final_and_final_var(ex):
    assert ex.run("FINAL(7)", echo).final == "7"
    ex2 = LocalExecutor(timeout_s=3)
    ex2.start("c")
    try:
        assert ex2.run("ans = [1, 2]\nFINAL_VAR('ans')", echo).final == "[1, 2]"
    finally:
        ex2.close()


def test_worker_env_has_no_secrets(ex, monkeypatch):
    r = ex.run("import os; print(sorted(os.environ))", echo)
    assert "ANTHROPIC_API_KEY" not in r.stdout
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in r.stdout


def test_timeout_kills_and_restarts(ex):
    ex.run("x = 1", echo)
    t = time.monotonic()
    r = ex.run("while True: pass", echo)
    assert r.timed_out and r.restarted
    assert time.monotonic() - t < 10
    assert "NameError" in ex.run("print(x)", echo).error  # state lost
    assert ex.run("print(context[:5])", echo).stdout == "hello\n"  # context kept


def test_subcall_wait_does_not_count_toward_timeout():
    e = LocalExecutor(timeout_s=1)
    e.start("c")
    try:
        slow = lambda ps: (time.sleep(1.5), ["done"])[1]  # noqa: E731
        r = e.run("print(llm_query('x'))", slow)
        assert r.stdout == "done\n" and not r.timed_out
    finally:
        e.close()


def test_crash_is_reported_as_crash(ex):
    r = ex.run("import os; os._exit(3)", echo)
    assert r.restarted and not r.timed_out
    assert "exit code 3" in r.error
    assert ex.run("print('back')", echo).stdout == "back\n"


def test_prints_cannot_corrupt_protocol(ex):
    r = ex.run(
        "import sys, os\n"
        "sys.__stdout__.write('garbage\\n'); sys.__stdout__.flush()\n"
        "os.write(1, b'more garbage\\n')\n"
        "print('fine')",
        echo,
    )
    assert r.error is None and r.stdout == "fine\n"


def test_timeout_also_kills_processes_started_by_model_code(tmp_path):
    import subprocess as sp
    import sys

    pid_file = (tmp_path / "child.pid").as_posix()
    e = LocalExecutor(timeout_s=3)
    e.start("c")
    try:
        r = e.run(
            "import subprocess, sys\n"
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
            f"open({pid_file!r}, 'w').write(str(p.pid))\n"
            "p.wait()",
            echo,
        )
        assert r.timed_out
    finally:
        e.close()
    pid = int(open(pid_file).read())
    if sys.platform == "win32":
        listing = sp.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                         capture_output=True, text=True).stdout
        assert f'"{pid}"' not in listing, f"child {pid} still running"
