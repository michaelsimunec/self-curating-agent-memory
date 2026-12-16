"""The Memory object: one folder of pages, one index, one clock and an optional model."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from . import files
from .config import Clock, Config, local_day, stamp
from .model import CallCounter, Llm
from .store import Entity, Store

TagFallback = Callable[[str, tuple[str, ...]], list[tuple[str, float]]]


@dataclass
class Memory:
    home: Path
    cfg: Config
    store: Store
    pages: files.Pages
    clock: Clock
    llm: Llm | None = None
    tag_fallback: TagFallback | None = None
    counter: CallCounter | None = field(default=None, repr=False)

    def now(self) -> datetime:
        return self.clock.now()

    def now_stamp(self) -> str:
        return stamp(self.clock.now())

    def day(self, moment: datetime | None = None) -> str:
        return local_day(moment or self.now(), self.cfg)

    def model(self) -> CallCounter | None:
        """The model wrapped in a fresh call counter, or None when no model is set."""
        if self.llm is None:
            return None
        self.counter = CallCounter(self.llm)
        return self.counter

    def ensure_user(self) -> Entity:
        user = self.store.entity("user")
        if user:
            return user
        user = Entity(id="user", kind="person", name=self.cfg.user_name, status="active", confidence=1.0,
                      evidence=1, last_confirmed=self.day(), page=files.IDENTITY)
        self.store.add_entity(user)
        self.pages.write_entity(user)
        return user

    def close(self) -> None:
        self.store.close()


def open_memory(home: str | Path, cfg: Config | None = None, llm: Llm | None = None,
                clock: Clock | None = None, use_fts: bool = True,
                tag_fallback: TagFallback | None = None) -> Memory:
    """Open (and create if needed) a memory folder: pages plus `memory.db`."""
    home = Path(home)
    home.mkdir(parents=True, exist_ok=True)
    mem = Memory(home=home, cfg=cfg or Config(), store=Store(home / "memory.db", use_fts=use_fts),
                 pages=files.Pages(home), clock=clock or Clock(), llm=llm, tag_fallback=tag_fallback)
    mem.ensure_user()
    return mem
