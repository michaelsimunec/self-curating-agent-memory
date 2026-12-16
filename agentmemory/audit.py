"""The weekly audit: deterministic checks that turn problems into questions with stable keys."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from itertools import combinations

from . import questions
from .config import parse_stamp
from .memory import Memory
from .store import Entity, norm


@dataclass
class AuditReport:
    found: Counter = field(default_factory=Counter)
    raised: Counter = field(default_factory=Counter)

    def note(self) -> str:
        parts = [f"{k} {self.raised[k]}/{self.found[k]}" for k in sorted(self.found)]
        return "audit (raised/found): " + (", ".join(parts) if parts else "nothing to ask")


def _names(e: Entity) -> set[str]:
    return {norm(e.name), *(norm(a) for a in e.aliases)}


def likely_duplicate(a: Entity, b: Entity) -> bool:
    if a.kind != b.kind or a.id == "user" or b.id == "user":
        return False
    if _names(a) & _names(b):
        return True
    if a.kind == "person":
        for x, y in ((a, b), (b, a)):
            xt, yt = norm(x.name).split(), norm(y.name).split()
            if len(xt) == 1 and len(yt) > 1 and xt[0] == yt[0]:
                return True
    return False


def audit(mem: Memory) -> AuditReport:
    """Run every check, raise questions for new problems, and write a one-line note to today's journal."""
    cfg, report = mem.cfg, AuditReport()

    def raise_q(kind: str, key: str, payload: dict) -> None:
        report.found[kind] += 1
        if report.raised[kind] < cfg.audit_max_per_kind and questions.ask(mem, kind, key, payload):
            report.raised[kind] += 1

    live = mem.store.facts()
    in_contradiction: set[int] = set()
    by_slot: dict[tuple[str, str], list] = defaultdict(list)
    for f in live:
        if f.predicate in cfg.single_valued:
            by_slot[(f.subject, f.predicate)].append(f)
    for (subject, predicate), group in sorted(by_slot.items()):
        if len({norm(f.object) for f in group}) < 2:
            continue
        group.sort(key=lambda f: f.id)
        newest = group[-1]
        in_contradiction.update(f.id for f in group)
        key = f"contradiction:{subject}:{predicate}:{'|'.join(sorted({norm(f.object) for f in group}))}"
        raise_q("contradiction", key, {"subject": subject, "predicate": predicate,
                                       "old": [f.id for f in group[:-1]], "new_id": newest.id, "proposed": "new"})

    entities = [e for e in mem.store.entities() if e.id != "user"]
    for a, b in combinations(entities, 2):
        if likely_duplicate(a, b):
            first, second = sorted((a, b), key=lambda e: e.id)
            raise_q("duplicate", f"duplicate:{first.id}:{second.id}", {"a": first.id, "b": second.id})
    for e in entities:
        if not mem.store.facts(e.id) and not mem.store.entity_items(e.id):
            raise_q("orphan", f"orphan:{e.id}", {"entity_id": e.id})

    tag_uses: Counter = Counter()
    tagged = 0
    for r in mem.store.all("SELECT tags FROM items WHERE status='done'"):
        tags = json.loads(r["tags"])
        tagged += bool(tags)
        tag_uses.update(tags)
    if tagged >= cfg.tag_once_min_items:
        for tag, n in sorted(tag_uses.items()):
            if n == 1:
                similar = sorted((t for t in tag_uses if t != tag), key=lambda t: -SequenceMatcher(None, tag, t).ratio())[:3]
                raise_q("tag_merge", f"tag_merge:{tag}", {"tag": tag, "similar": similar})

    for f in sorted(live, key=lambda f: f.valid_from):  # oldest first, so a capped run asks about those
        age = (mem.now() - parse_stamp(f.valid_from)).days
        if f.evidence == 1 and age >= cfg.stale_days and f.id not in in_contradiction:
            raise_q("confirm", f"confirm:{f.id}", {"fact_id": f.id, "reason": f"seen once, {age} days old"})

    mem.pages.journal_append(mem.day(), f"- {report.note()}")
    mem.store.set_kv("last_audit", mem.now_stamp())
    return report
