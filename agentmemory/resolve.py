"""Step two: decide which entity a mentioned name points at, and ask when it is unclear."""

from __future__ import annotations

from difflib import SequenceMatcher

from . import files, questions
from .extract import Mention
from .memory import Memory
from .store import Entity, norm
from .sync import write_entity_page

CREATE_AT_ONCE = ("person", "project")
SELF_NAMES = ("user", "me", "i", "myself")


def _names(e: Entity) -> list[str]:
    return [norm(e.name), *(norm(a) for a in e.aliases)]


def score(name: str, e: Entity) -> float:
    """How well a mention matches an entity: 1.0 exact, 0.85 for a first name alone, else text similarity."""
    mention, best = norm(name), 0.0
    for known in _names(e):
        if mention == known:
            return 1.0
        m_tokens, k_tokens = mention.split(), known.split()
        if e.kind == "person" and len(m_tokens) > 1 and len(k_tokens) > 1 and m_tokens[-1] != k_tokens[-1]:
            continue
        if e.kind == "person" and len(m_tokens) == 1 and len(k_tokens) > 1 and m_tokens[0] == k_tokens[0]:
            best = max(best, 0.85)
            continue
        best = max(best, SequenceMatcher(None, mention, known).ratio())
    return best


def _compatible(kind: str, e: Entity) -> bool:
    return kind == e.kind or "topic" in (kind, e.kind)


def lookup(mem: Memory, name: str, kind: str | None = None) -> Entity | None:
    """Find the entity a name points at without raising questions or creating anything."""
    if norm(name) in SELF_NAMES or norm(name) == norm(mem.cfg.user_name):
        return mem.store.entity("user")
    pool = [e for e in mem.store.entities() if kind is None or _compatible(kind, e)]
    exact = [e for e in pool if norm(name) in _names(e)]
    if exact:
        return exact[0] if len(exact) == 1 else None
    hits = sorted(((score(name, e), e) for e in pool), key=lambda p: -p[0])
    hits = [h for h in hits if h[0] >= mem.cfg.link_min_score]
    return hits[0][1] if len(hits) == 1 else None


def _link(mem: Memory, e: Entity, item_id: str, confidence: float) -> Entity:
    mem.store.add_edge(item_id, e.id, confidence)
    e.evidence += 1
    e.last_confirmed = mem.day()
    mem.store.save_entity(e)
    write_entity_page(mem, e)
    return e


def create_entity(mem: Memory, name: str, kind: str, item_id: str | None) -> Entity:
    name = files.one_line(name, 80).replace("|", "/")
    base = files.entity_id(kind, name)
    eid, n = base, 2
    while mem.store.entity(eid):
        eid, n = f"{base}-{n}", n + 1
    entity = Entity(id=eid, kind=kind, name=name, status="proposed", confidence=0.6, evidence=1,
                    last_confirmed=mem.day(), page=files.entity_page(eid))
    mem.store.add_entity(entity)
    write_entity_page(mem, entity)
    if item_id:
        mem.store.add_edge(item_id, eid, 1.0)
    questions.ask(mem, "entity_create", f"entity_create:{eid}", {"entity_id": eid})
    return entity


def resolve_mention(mem: Memory, mention: Mention, item_id: str) -> Entity | None:
    """Link a mention to an entity, create a proposed one, or raise a question and return None."""
    name, kind = mention.name, mention.kind
    if norm(name) in SELF_NAMES or norm(name) == norm(mem.cfg.user_name):
        return mem.store.entity("user")
    pool = [e for e in mem.store.entities() if _compatible(kind, e)]
    exact = [e for e in pool if norm(name) in _names(e)]
    if len(exact) == 1:
        return _link(mem, exact[0], item_id, 1.0)
    if len(exact) > 1:
        _ask_link(mem, name, kind, [e.id for e in exact], item_id)
        return None
    hits = sorted(((score(name, e), e) for e in pool), key=lambda p: -p[0])
    hits = [h for h in hits if h[0] >= mem.cfg.link_min_score]
    if len(hits) == 1:
        return _link(mem, hits[0][1], item_id, 1.0)
    if len(hits) > 1:
        if hits[0][0] - hits[1][0] < mem.cfg.close_gap:
            _ask_link(mem, name, kind, [h[1].id for h in hits[:4]], item_id)
            return None
        return _link(mem, hits[0][1], item_id, mem.cfg.reduced_link_factor)
    if kind in CREATE_AT_ONCE:
        return create_entity(mem, name, kind, item_id)
    row = mem.store.one("SELECT n FROM mention_counts WHERE name=? AND kind=?", (norm(name), kind))
    count = (row["n"] if row else 0) + 1
    mem.store.run("INSERT INTO mention_counts(name,kind,n) VALUES(?,?,?) ON CONFLICT(name,kind) DO UPDATE SET n=?",
                  (norm(name), kind, count, count))
    if count >= mem.cfg.repeat_mentions:
        return create_entity(mem, name, kind, item_id)
    return None


def _ask_link(mem: Memory, name: str, kind: str, candidates: list[str], item_id: str) -> None:
    questions.ask(mem, "entity_link", f"entity_link:{norm(name)}",
                  {"mention": name, "kind": kind, "candidates": candidates, "item_id": item_id})
