"""Fact primitives: insert, update, supersede and restore, keeping page and index in step."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from . import files
from .memory import Memory
from .store import Fact
from .sync import reindex_page, write_entity_page


def page_for(mem: Memory, f: Fact) -> str:
    entity = mem.store.entity(f.subject)
    if entity is None:
        raise KeyError(f"fact {f.id} has no entity {f.subject}")
    return files.fact_page(entity, f.predicate, mem.cfg.preference_predicates)


def insert_fact(mem: Memory, subject: str, predicate: str, obj: str, confidence: float, source: str | None) -> Fact:
    now = mem.now_stamp()
    fact = Fact(id=0, subject=subject, predicate=predicate, object=files.one_line(obj, 200), confidence=round(confidence, 4),
                evidence=1, source=source, valid_from=now, valid_to=None, superseded_by=None, last_confirmed=now)
    fact.id = mem.store.add_fact(fact)
    entity = mem.store.entity(subject)
    if entity is not None and not mem.pages.exists(entity.page):
        write_entity_page(mem, entity)
    rel = page_for(mem, fact)
    mem.pages.add_fact_line(rel, fact)
    reindex_page(mem, rel)
    return fact


def update_fact(mem: Memory, fact: Fact) -> None:
    """Save a changed fact and rewrite its page line (a replaced fact gets its "was" marker)."""
    mem.store.save_fact(fact)
    rel = page_for(mem, fact)
    if not mem.pages.update_fact_line(rel, fact):
        mem.pages.add_fact_line(rel, fact)
    reindex_page(mem, rel)


def snapshot(f: Fact) -> dict[str, Any]:
    return asdict(f)


def restore(mem: Memory, snap: dict[str, Any]) -> None:
    update_fact(mem, Fact(**snap))


def supersede(mem: Memory, losers: list[Fact], winner_id: int, actor: str, kind: str = "supersede",
              also: list[Fact] | None = None, created: list[int] | None = None) -> int:
    """Mark each loser as replaced by `winner_id` and log it. `also` are facts changed beside them."""
    before = [snapshot(f) for f in [*losers, *(also or [])]]
    for loser in losers:
        loser.valid_to = mem.now_stamp()
        loser.superseded_by = winner_id
        update_fact(mem, loser)
    return mem.store.log_change(mem.now_stamp(), kind, {"facts": before}, {"created": created or [],
                                "winner": winner_id}, actor)


def retire(mem: Memory, fact: Fact, actor: str) -> int:
    """End a fact without a replacement (a stale fact the human says is no longer true)."""
    before = [snapshot(fact)]
    fact.valid_to = mem.now_stamp()
    update_fact(mem, fact)
    return mem.store.log_change(mem.now_stamp(), "retire", {"facts": before}, {"created": []}, actor)

