"""Shared test setup: a temp folder, a fake clock and a scripted model."""

from __future__ import annotations

import shutil
import tempfile
import unittest

from agentmemory import batch, open_memory
from agentmemory.config import Config, FakeClock
from agentmemory.memory import Memory
from agentmemory.testing import ScriptedLlm

USER = "Tessa Marlow"


def fact(predicate: str, obj: str, subject: str = "user", confidence: float = 0.8, **extra) -> dict:
    return {"subject": subject, "predicate": predicate, "object": obj, "confidence": confidence, **extra}


class MemoryCase(unittest.TestCase):
    """Each test gets a fresh memory in a temp folder, a clock it can move, and a scripted model."""

    cfg_changes: dict = {}
    use_fts = True

    def setUp(self) -> None:
        self.dir = tempfile.mkdtemp(prefix="agentmemory-test-")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.clock = FakeClock()
        self.llm = ScriptedLlm()
        self.mem: Memory = open_memory(self.dir, Config(user_name=USER, **self.cfg_changes), llm=self.llm,
                                       clock=self.clock, use_fts=self.use_fts)
        self.addCleanup(self.mem.close)

    def say(self, text: str, minutes: float = 10, surface: str = "chat") -> str | None:
        """Advance the clock, then send a message and flush everything that is due."""
        self.clock.advance(minutes=minutes)
        return batch.ingest(self.mem, text, surface=surface)

    def settle(self) -> batch.FlushResult:
        return batch.flush(self.mem)

    def send(self, text: str, **extraction) -> str | None:
        """Script a reply for a message, send it, and flush."""
        self.llm.on(text, **extraction)
        item = self.say(text)
        self.settle()
        return item

    def days(self, n: float) -> None:
        self.clock.advance(days=n)

    def live(self, predicate: str, subject: str = "user"):
        return [f for f in self.mem.store.facts(subject) if f.predicate == predicate]

    def page(self, rel: str) -> str:
        return self.mem.pages.read(rel)

    def open_kinds(self) -> list[str]:
        from agentmemory import questions
        return [q["kind"] for q in questions.open_questions(self.mem)]
