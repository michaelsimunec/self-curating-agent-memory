"""A rule-based stand-in for the model, used by `--stub` so the command line runs with no model.

It understands a handful of plain sentences ("I moved to X", "I love Y") and nothing else.
It is a way to try the commands, not a way to extract facts from real messages.
"""

from __future__ import annotations

import json
import re

PLACE = re.compile(r"\b(?:I live in|I am in|I'm in|moved to|now in)\s+([A-Z][\w-]+)")
LIKES = re.compile(r"\bI (?:love|like|enjoy)\s+([^.!,;]+)")
JOB = re.compile(r"\bI work as an?\s+([^.!,;]+)")
PERSON = re.compile(r"\b(?:with|my friend|my sister|my brother|met|from)\s+([A-Z][a-z]+(?: [A-Z][a-z]+)?)")


def _extract(prompt: str) -> str:
    facts, mentions = [], []
    for n, line in enumerate((ln for ln in prompt.split("Messages:\n", 1)[-1].split("\n") if re.match(r"\d+\. ", ln)), 1):
        text = line.split(". ", 1)[1]
        if m := PLACE.search(text):
            facts.append({"subject": "user", "predicate": "lives_in", "object": m[1], "confidence": 0.8,
                          "explicit_change": "moved" in text, "item": n})
        if m := LIKES.search(text):
            facts.append({"subject": "user", "predicate": "likes", "object": m[1].strip(), "confidence": 0.7,
                          "explicit_change": False, "item": n})
        if m := JOB.search(text):
            facts.append({"subject": "user", "predicate": "occupation", "object": m[1].strip(), "confidence": 0.8,
                          "explicit_change": False, "item": n})
        mentions += [{"name": m[1], "kind": "person"} for m in PERSON.finditer(text)]
    tags = [{"tag": "hobby", "confidence": 0.6}] if any(f["predicate"] == "likes" for f in facts) else []
    return json.dumps({"trivial": not (facts or mentions), "mentions": mentions, "facts": facts, "tags": tags})


def stub_llm(system: str, prompt: str) -> str:
    task = system.split("\n", 1)[0].removeprefix("Task:").strip()
    if task == "extract":
        return _extract(prompt)
    if task == "day-summary":
        count = len(re.findall(r"^\d+\. ", prompt, re.M))
        return json.dumps({"summary": f"{count} message(s) were noted.", "citations": list(range(1, count + 1)),
                           "people": [], "insights": []})
    if task == "entity-summary":
        return " ".join(re.findall(r"^\d+\. (.+)$", prompt, re.M)[:3])
    if task == "rerank":
        return json.dumps(re.findall(r"^(\S+) \| ", prompt, re.M))
    if task == "key-terms":
        return "[]"
    raise ValueError(f"the stub does not know the task '{task}'")
