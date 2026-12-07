"""Extract REPL code blocks and textual FINAL answers from a root-model reply."""

from __future__ import annotations

import re

# ```repl ... ``` (also tolerates ```python, since models sometimes slip)
_BLOCK_RE = re.compile(r"```(?:repl|python|py)[ \t]*\r?\n(.*?)```", re.DOTALL)
_FINAL_RE = re.compile(r"^\s*FINAL\((.*)\)\s*$", re.MULTILINE | re.DOTALL)
_FINAL_VAR_RE = re.compile(r"^\s*FINAL_VAR\(\s*['\"]?(\w+)['\"]?\s*\)\s*$", re.MULTILINE)


def extract_code_blocks(text: str) -> list[str]:
    return [m.group(1).strip("\n") for m in _BLOCK_RE.finditer(text)]


def _strip_blocks(text: str) -> str:
    return re.sub(r"```.*?```", "", text, flags=re.DOTALL)


def extract_text_final(text: str) -> tuple[str, str] | None:
    """A FINAL(...) / FINAL_VAR(...) written as plain text, outside code blocks.

    Returns ("answer", value) or ("var", name), or None.
    """
    outside = _strip_blocks(text)
    m = _FINAL_VAR_RE.search(outside)
    if m:
        return ("var", m.group(1))
    m = _FINAL_RE.search(outside)
    if m:
        value = m.group(1).strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        return ("answer", value)
    return None
