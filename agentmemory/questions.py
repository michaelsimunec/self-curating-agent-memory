"""Questions for the human, and what each answer does."""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Any

from . import facts as fx
from .config import stamp
from .memory import Memory
from .store import Entity
from .sync import regenerate_index, reindex_page, write_entity_page


def ask(mem: Memory, kind: str, key: str, payload: dict[str, Any]) -> int | None:
    """Raise a question unless the same key is open or was dismissed recently."""
    open_row = mem.store.one("SELECT id FROM questions WHERE key=? AND status='open'", (key,))
    if open_row:
        return None
    cutoff = stamp(mem.now() - timedelta(days=mem.cfg.dismissed_days))
    dismissed = mem.store.one("SELECT id FROM questions WHERE key=? AND status='dismissed' AND answered>=?", (key, cutoff))
    if dismissed:
        return None
    return mem.store.add_question(kind, key, payload, mem.now_stamp())


def open_questions(mem: Memory) -> list[dict[str, Any]]:
    rows = [{**dict(r), "payload": json.loads(r["payload"])}
            for r in mem.store.all("SELECT * FROM questions WHERE status='open' ORDER BY id")]
    return sorted(rows, key=lambda q: (q["payload"].get("reason") != "no source", q["id"]))


def describe(mem: Memory, q: dict[str, Any]) -> str:
    p = q["payload"]
    if q["kind"] == "entity_link":
        names = ", ".join(f"{c} ({(mem.store.entity(c) or Entity('', '', c)).name})" for c in p["candidates"])
        return f"Who is \"{p['mention']}\"? Candidates: {names}. Answer an id or none."
    if q["kind"] == "entity_create":
        e = mem.store.entity(p["entity_id"])
        return f"Add {e.kind if e else 'entity'} \"{e.name if e else p['entity_id']}\" to memory? Answer yes or no."
    if q["kind"] == "category":
        return f"Which tag fits \"{p['text'][:80]}\"? Answer one of: {', '.join(mem.cfg.tag_vocab)}, or none."
    if q["kind"] == "contradiction":
        olds = [mem.store.fact(i) for i in p["old"]]
        old = ", ".join(f"\"{f.object}\"" for f in olds if f)
        new = p["new_fact"]["object"] if p.get("new_fact") else (mem.store.fact(p["new_id"]).object)
        return f"{p['predicate']} for {p['subject']}: memory has {old}, a newer value is \"{new}\". Answer old or new."
    if q["kind"] == "duplicate":
        return f"Are {p['a']} and {p['b']} the same? Answer merge or no."
    if q["kind"] == "orphan":
        return f"{p['entity_id']} has no facts and no messages. Answer archive or keep."
    if q["kind"] == "tag_merge":
        return f"The tag \"{p['tag']}\" was used once. Answer a tag to merge it into, or keep."
    f = mem.store.fact(p["fact_id"])
    return f"Is this still true: {f.predicate} = {f.object}? ({p.get('reason', 'not confirmed')}) Answer yes or no."


def answer(mem: Memory, question_id: int, reply: str) -> str:
    """Apply the human's choice, log it, and close the question. Returns a short note."""
    row = mem.store.one("SELECT * FROM questions WHERE id=?", (question_id,))
    if row is None or row["status"] != "open":
        raise ValueError(f"question {question_id} is not open")
    payload, reply = json.loads(row["payload"]), reply.strip()
    handler = _HANDLERS[row["kind"]]
    note, dismissed = handler(mem, payload, reply)
    status = "dismissed" if dismissed else "answered"
    mem.store.run("UPDATE questions SET status=?, answer=?, answered=? WHERE id=?",
                  (status, reply, mem.now_stamp(), question_id))
    regenerate_index(mem)
    return note


def _entity_link(mem: Memory, p: dict[str, Any], reply: str) -> tuple[str, bool]:
    if reply.lower() == "none":
        return "linked nothing", False
    entity = mem.store.entity(reply)
    if entity is None:
        raise ValueError(f"no entity {reply}")
    before = {"aliases": list(entity.aliases)}
    mem.store.add_edge(p["item_id"], entity.id, 1.0)
    if p["mention"].lower() not in {entity.name.lower(), *(a.lower() for a in entity.aliases)}:
        entity.aliases.append(p["mention"])
        mem.store.save_entity(entity)
        write_entity_page(mem, entity)
    mem.store.log_change(mem.now_stamp(), "link", {"entity": entity.id, **before},
                         {"item": p["item_id"]}, "human")
    return f"linked to {entity.id}", False


def _set_status(mem: Memory, entity: Entity, status: str, actor: str) -> None:
    before = {"entity": entity.id, "status": entity.status}
    entity.status = status
    mem.store.save_entity(entity)
    write_entity_page(mem, entity)
    mem.store.log_change(mem.now_stamp(), "entity_status", before, {"status": status}, actor)


def _entity_create(mem: Memory, p: dict[str, Any], reply: str) -> tuple[str, bool]:
    entity = mem.store.entity(p["entity_id"])
    if entity is None or reply.lower() not in ("yes", "no"):
        raise ValueError("answer yes or no")
    if reply.lower() == "yes":
        entity.evidence += 1
        entity.confidence = min(mem.cfg.confidence_cap, max(entity.confidence, 0.9))
        entity.last_confirmed = mem.day()
        _set_status(mem, entity, "active", "human")
        return f"{entity.id} is now active", False
    _set_status(mem, entity, "archived", "human")
    return f"{entity.id} archived", False


def _category(mem: Memory, p: dict[str, Any], reply: str) -> tuple[str, bool]:
    tag = reply.lower()
    if tag != "none" and tag not in mem.cfg.tag_vocab:
        raise ValueError(f"'{reply}' is not in the tag vocabulary")
    if tag != "none":
        mem.store.set_item_tags(p["item_id"], [tag])
        if tag not in p.get("suggestions", []):
            wrong = ", ".join(p.get("suggestions", []))
            mem.store.run("INSERT INTO corrections(input,wrong,right) VALUES(?,?,?)", (p["text"], wrong, tag))
    return f"tag set to {tag}", False


def _contradiction(mem: Memory, p: dict[str, Any], reply: str) -> tuple[str, bool]:
    if reply.lower() not in ("old", "new"):
        raise ValueError("answer old or new")
    olds = [f for f in (mem.store.fact(i) for i in p["old"]) if f and f.live]
    new_fact = p.get("new_fact")
    if reply.lower() == "old":
        losers = olds[1:]  # with three or more live values, every one but the kept (oldest) value goes
        if new_fact is None and p.get("new_id"):
            newest = mem.store.fact(p["new_id"])
            losers += [newest] if newest and newest.live else []
        if olds and losers:
            fx.supersede(mem, losers, olds[0].id, "human")
        return "kept the old value", False
    if new_fact is not None:
        created = fx.insert_fact(mem, p["subject"], p["predicate"], new_fact["object"], new_fact["confidence"],
                                 new_fact["source"])
        fx.supersede(mem, olds, created.id, "human", created=[created.id])
        return f"{p['predicate']} is now {created.object}", False
    winner = mem.store.fact(p["new_id"])
    if winner:
        fx.supersede(mem, olds, winner.id, "human")
    return "took the newer value", False


def merge_entities(mem: Memory, keep: Entity, drop: Entity, actor: str) -> int:
    """Fold `drop` into `keep`: facts move over, the name becomes an alias, `drop` is archived."""
    moved = [f for f in mem.store.facts(drop.id, live_only=False)]
    snaps = [fx.snapshot(f) for f in moved]
    before = {"keep": _entity_snap(keep), "drop": _entity_snap(drop), "facts": snaps}
    for f in moved:
        old_rel = fx.page_for(mem, f)
        mem.pages.remove_fact_line(old_rel, f.id)
        reindex_page(mem, old_rel)
        f.subject = keep.id
        fx.update_fact(mem, f)
    existing = set(mem.store.entity_items(keep.id))
    added = [i for i in mem.store.entity_items(drop.id) if i not in existing]
    for item_id in added:
        mem.store.add_edge(item_id, keep.id, 1.0)
    for alias in [drop.name, *drop.aliases]:
        if alias.lower() not in {keep.name.lower(), *(a.lower() for a in keep.aliases)}:
            keep.aliases.append(alias)
    keep.evidence += drop.evidence
    drop.status = "archived"
    for e in (keep, drop):
        mem.store.save_entity(e)
        write_entity_page(mem, e)
    return mem.store.log_change(mem.now_stamp(), "merge", before, {"edges": added}, actor)


def _entity_snap(e: Entity) -> dict[str, Any]:
    return {"id": e.id, "aliases": list(e.aliases), "status": e.status, "evidence": e.evidence}


def _duplicate(mem: Memory, p: dict[str, Any], reply: str) -> tuple[str, bool]:
    if reply.lower() == "no":
        return "kept separate", True
    if reply.lower() != "merge":
        raise ValueError("answer merge or no")
    keep, drop = mem.store.entity(p["a"]), mem.store.entity(p["b"])
    if keep is None or drop is None:
        raise ValueError("an entity no longer exists")
    merge_entities(mem, keep, drop, "human")
    return f"merged {drop.id} into {keep.id}", False


def _orphan(mem: Memory, p: dict[str, Any], reply: str) -> tuple[str, bool]:
    if reply.lower() == "keep":
        return "kept", True
    entity = mem.store.entity(p["entity_id"])
    if reply.lower() != "archive" or entity is None:
        raise ValueError("answer archive or keep")
    _set_status(mem, entity, "archived", "human")
    return f"{entity.id} archived", False


def retag(mem: Memory, old: str, new: str, actor: str) -> int:
    changed = {}
    for r in mem.store.all("SELECT id, tags FROM items"):
        tags = json.loads(r["tags"])
        if old in tags:
            changed[r["id"]] = tags
            mem.store.set_item_tags(r["id"], [new if t == old else t for t in tags])
    return mem.store.log_change(mem.now_stamp(), "retag", {"tags": changed}, {"to": new}, actor)


def _tag_merge(mem: Memory, p: dict[str, Any], reply: str) -> tuple[str, bool]:
    if reply.lower() == "keep":
        return "kept", True
    retag(mem, p["tag"], reply.lower(), "human")
    return f"merged into {reply.lower()}", False


def _confirm(mem: Memory, p: dict[str, Any], reply: str) -> tuple[str, bool]:
    fact = mem.store.fact(p["fact_id"])
    if fact is None or reply.lower() not in ("yes", "no"):
        raise ValueError("answer yes or no")
    if reply.lower() == "no":
        fx.retire(mem, fact, "human")
        return "fact retired", False
    before = [fx.snapshot(fact)]
    fact.evidence += 1
    fact.confidence = max(fact.confidence, mem.cfg.default_confidence)
    fact.last_confirmed = mem.now_stamp()
    fx.update_fact(mem, fact)
    mem.store.log_change(mem.now_stamp(), "confirm", {"facts": before}, {"created": []}, "human")
    return "fact confirmed", False


_HANDLERS = {"entity_link": _entity_link, "entity_create": _entity_create, "category": _category,
             "contradiction": _contradiction, "duplicate": _duplicate, "orphan": _orphan,
             "tag_merge": _tag_merge, "confirm": _confirm}


def undo(mem: Memory, change_id: int) -> str:
    """Reverse one logged change: restore facts, entities, tags, or split a merge."""
    row = mem.store.one("SELECT * FROM changelog WHERE id=?", (change_id,))
    if row is None or row["undone"]:
        raise ValueError(f"change {change_id} cannot be undone")
    before, after, kind = json.loads(row["before"]), json.loads(row["after"]), row["kind"]
    if kind in ("supersede", "fold", "retire", "confirm"):
        for fid in after.get("created", []):
            created = mem.store.fact(fid)
            if created and created.live:
                created.valid_to = mem.now_stamp()
                fx.update_fact(mem, created)
        for snap in before["facts"]:
            fx.restore(mem, snap)
    elif kind == "entity_status":
        entity = mem.store.entity(before["entity"])
        if entity:
            entity.status = before["status"]
            mem.store.save_entity(entity)
            write_entity_page(mem, entity)
    elif kind == "merge":
        _undo_merge(mem, before, after)
    elif kind == "retag":
        for item_id, tags in before["tags"].items():
            mem.store.set_item_tags(item_id, tags)
    elif kind == "link":
        entity = mem.store.entity(before["entity"])
        mem.store.run("DELETE FROM edges WHERE item_id=? AND entity_id=?", (after["item"], before["entity"]))
        if entity:
            entity.aliases = before["aliases"]
            mem.store.save_entity(entity)
            write_entity_page(mem, entity)
    mem.store.run("UPDATE changelog SET undone=1 WHERE id=?", (change_id,))
    regenerate_index(mem)
    return f"undid change {change_id} ({kind})"


def _undo_merge(mem: Memory, before: dict[str, Any], after: dict[str, Any]) -> None:
    for snap in before["facts"]:
        f = mem.store.fact(snap["id"])
        if f:
            rel = fx.page_for(mem, f)
            mem.pages.remove_fact_line(rel, f.id)
            reindex_page(mem, rel)
        fx.restore(mem, snap)
    for key in ("keep", "drop"):
        snap = before[key]
        entity = mem.store.entity(snap["id"])
        if entity:
            entity.aliases, entity.status, entity.evidence = snap["aliases"], snap["status"], snap["evidence"]
            mem.store.save_entity(entity)
            write_entity_page(mem, entity)
    for item_id in after["edges"]:
        mem.store.run("DELETE FROM edges WHERE item_id=? AND entity_id=?", (item_id, before["keep"]["id"]))

