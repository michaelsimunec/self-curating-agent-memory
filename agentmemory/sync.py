"""Keeps the index in step with the pages, and rebuilds it from them."""

from __future__ import annotations

import re

from . import files
from .memory import Memory
from .store import Entity, Fact

JOURNAL_ITEM_RE = re.compile(r"^- (\d\d:\d\d) \[([^\]]+)\] (.*)$")


def reindex_page(mem: Memory, rel: str) -> None:
    mem.store.index_doc("page", rel, mem.pages.read(rel))


def reindex_item(mem: Memory, item_id: str, text: str) -> None:
    mem.store.index_doc("item", item_id, text)


def write_entity_page(mem: Memory, entity: Entity) -> None:
    mem.pages.write_entity(entity)
    reindex_page(mem, entity.page)


def regenerate_index(mem: Memory) -> None:
    """Rewrite index.md: one short line per entity, grouped by kind."""
    by_kind: dict[str, list[str]] = {}
    for e in mem.store.entities():
        if e.id == "user":
            continue
        n = len(mem.store.facts(e.id))
        label = "" if e.status == "active" else f", {e.status}"
        by_kind.setdefault(e.kind, []).append(f"- [{e.name}]({e.page}) ({n} fact{'s' if n != 1 else ''}{label})")
    lines = ["# Index", ""]
    for kind in sorted(by_kind):
        lines += [f"## {kind.capitalize()}", *by_kind[kind], ""]
    mem.pages.write(files.INDEX, "\n".join(lines).rstrip() + "\n")
    reindex_page(mem, files.INDEX)


def regenerate_insights(mem: Memory) -> None:
    rows = mem.store.all("SELECT * FROM insights ORDER BY id")
    lines = ["# Insights", ""] + [f"- [{r['status']}] {r['text']} ({r['day']})" for r in rows]
    mem.pages.write(files.INSIGHTS, "\n".join(lines) + "\n")
    reindex_page(mem, files.INSIGHTS)


def rebuild(mem: Memory) -> dict[str, int]:
    """Drop and refill the tables that the pages can restore: entities, facts, items, search.

    Questions, the change log, corrections, insights and edges are working state that no page
    holds, so they are kept as they are.
    """
    st = mem.store
    for table in ("entities", "facts", "docs"):
        st.db.execute(f"DELETE FROM {table}")
    st.db.commit()
    counts = {"entities": 0, "facts": 0, "items": 0, "pages": 0}
    for rel in mem.pages.all_pages():
        entity = mem.pages.read_entity(rel)
        if entity:
            st.add_entity(entity)
            counts["entities"] += 1
            _load_facts(mem, rel, entity.id, counts)
        elif rel == files.PREFERENCES:
            _load_facts(mem, rel, "user", counts)
        elif rel.startswith("journal/"):
            for line in mem.pages.read(rel).split("\n"):
                m = JOURNAL_ITEM_RE.match(line)
                if m and not st.item(m[2]):
                    st.add_item(m[2], m[3], f"{rel[8:18]}T{m[1]}:00", "chat", [], "done")
                    counts["items"] += 1
        reindex_page(mem, rel)
        counts["pages"] += 1
    for row in st.all("SELECT id, text FROM items"):
        reindex_item(mem, row["id"], row["text"])
    mem.ensure_user()
    return counts


def _load_facts(mem: Memory, rel: str, subject: str, counts: dict[str, int]) -> None:
    for p in mem.pages.parsed_fact_lines(rel):
        until = f"{p['until']}T00:00:00" if p["until"] else None
        f = Fact(id=int(p["id"]), subject=subject, predicate=str(p["predicate"]), object=str(p["object"]),
                 confidence=float(p["confidence"]), evidence=int(p["evidence"]), source=p["source"],
                 valid_from=f"{p['since']}T00:00:00", valid_to=until, superseded_by=p["by"],
                 last_confirmed=f"{p['confirmed']}T00:00:00", decay_steps=int(p["decayed"]))
        mem.store.db.execute(
            "INSERT OR REPLACE INTO facts(id,subject,predicate,object,confidence,evidence,source,valid_from,valid_to,"
            "superseded_by,last_confirmed,decay_steps) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (f.id, f.subject, f.predicate, f.object, f.confidence, f.evidence, f.source, f.valid_from, f.valid_to,
             f.superseded_by, f.last_confirmed, f.decay_steps))
        counts["facts"] += 1
    mem.store.db.commit()
