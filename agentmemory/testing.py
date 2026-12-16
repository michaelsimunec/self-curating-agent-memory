"""A scripted stand-in model for tests and the demo. It never touches the network."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .stub import stub_llm

Reply = str | Callable[[str], str]


@dataclass
class Rule:
    needle: str
    data: dict[str, Any] | str
    bad_first: int = 0  # answer with unusable text this many times before the real reply


@dataclass
class ScriptedLlm:
    """Extraction replies are looked up by a phrase in each message; other tasks use settable replies."""

    rules: list[Rule] = field(default_factory=list)
    day_summary: Reply | None = None
    entity_summary: Reply | None = None
    rerank: Reply | None = None
    key_terms: Reply | None = None
    fail_tasks: set[str] = field(default_factory=set)
    calls: list[tuple[str, str]] = field(default_factory=list)

    def on(self, needle: str, bad_first: int = 0, **extraction: Any) -> "ScriptedLlm":
        """When a message holds `needle`, reply with this extraction (trivial, mentions, facts, tags)."""
        self.rules.append(Rule(needle.strip().lower(), extraction, bad_first))
        return self

    def count(self, task: str) -> int:
        return sum(1 for t, _ in self.calls if t == task)

    def __call__(self, system: str, prompt: str) -> str:
        task = system.split("\n", 1)[0].removeprefix("Task:").strip()
        self.calls.append((task, prompt))
        if task in self.fail_tasks:
            raise RuntimeError(f"scripted failure for {task}")
        scripted = {"day-summary": self.day_summary, "entity-summary": self.entity_summary,
                    "rerank": self.rerank, "key-terms": self.key_terms}.get(task)
        if scripted is not None:
            return scripted(prompt) if callable(scripted) else scripted
        if task == "extract":
            return self._extract(prompt)
        return stub_llm(system, prompt)

    def _extract(self, prompt: str) -> str:
        merged: dict[str, Any] = {"trivial": True, "mentions": [], "facts": [], "tags": []}
        for number, text in re.findall(r"^(\d+)\. (.*)$", prompt.split("Messages:\n", 1)[-1], re.M):
            for rule in self.rules:
                if rule.needle not in text.lower():
                    continue
                if rule.bad_first > 0:
                    rule.bad_first -= 1
                    return "I could not read these messages {"
                if isinstance(rule.data, str):
                    return rule.data
                merged["trivial"] = bool(rule.data.get("trivial", False)) and merged["trivial"]
                merged["mentions"] += rule.data.get("mentions", [])
                merged["facts"] += [{"item": int(number), **f} for f in rule.data.get("facts", [])]
                merged["tags"] += rule.data.get("tags", [])
                break
        return json.dumps(merged)
