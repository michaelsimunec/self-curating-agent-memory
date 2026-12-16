"""The one place a model is called.

Every stage takes an `Llm`: a function `(system, prompt) -> str`. The real one
shells out to the Claude Code CLI with every tool turned off. Tests and the demo
pass a stand-in, so nothing here needs a network or a key.
"""

from __future__ import annotations

import json
import subprocess
from typing import Any, Callable

Llm = Callable[[str, str], str]


class ModelError(RuntimeError):
    """The model could not be reached or answered with an error."""


def claude_llm(system: str, prompt: str, timeout: int = 180) -> str:
    """Call `claude -p` with no tools and return its text."""
    try:
        out = subprocess.run(
            ["claude", "-p", prompt, "--system-prompt", system, "--tools", "", "--no-session-persistence"],
            capture_output=True, text=True, timeout=timeout, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ModelError(f"claude -p could not run: {exc}") from exc
    if out.returncode != 0:
        raise ModelError(f"claude -p failed: {(out.stderr or out.stdout).strip()[:300]}")
    return out.stdout


class CallCounter:
    """Wraps an Llm and counts calls, so a nightly job can respect a call cap."""

    def __init__(self, llm: Llm) -> None:
        self.llm = llm
        self.calls = 0

    def __call__(self, system: str, prompt: str) -> str:
        self.calls += 1
        return self.llm(system, prompt)


def first_block(text: str, opener: str, closer: str) -> str | None:
    """Return the first balanced `opener ... closer` block, ignoring text inside strings."""
    start = text.find(opener)
    while start != -1:
        depth, in_str, escape = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
        start = text.find(opener, start + 1)
    return None


def parse_object(text: str) -> dict[str, Any] | None:
    """Parse the first brace block of a reply as a JSON object, or None."""
    block = first_block(text or "", "{", "}")
    if block is None:
        return None
    try:
        value = json.loads(block)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def parse_list(text: str) -> list[Any] | None:
    """Parse the first bracket block of a reply as a JSON list, or None."""
    block = first_block(text or "", "[", "]")
    if block is None:
        return None
    try:
        value = json.loads(block)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, list) else None
