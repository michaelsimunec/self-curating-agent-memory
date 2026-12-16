"""Step three: write an extraction into pages and the index, one rule at a time."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from . import facts as fx
from . import questions, safety
from .config import local_time, parse_stamp
from .extract import Extraction, FactIn
from .memory import Memory
from .resolve import lookup, resolve_mention
from .store import Entity, Fact, norm
from .sync import regenerate_index, reindex_item, reindex_page

JOURNAL_CHARS = 140


@dataclass
class WriteReport:
    """What one batch changed, counted by outcome."""

    outcomes: Counter = field(default_factory=Counter)

    def add(self, name: str) -> None:
        self.outcomes[name] += 1


def journal_line(mem: Memory, item_id: str, time: str, text: str) -> str:
    short = text.replace("\n", " ")
    if len(short) > JOURNAL_CHARS:
        short = short[:JOURNAL_CHARS].rstrip() + "..."
    return f"- {local_time(parse_stamp(time), mem.cfg)} [{item_id}] {short}"


def write_journal(mem: Memory, item_id: str, time: str, text: str) -> None:
    mem.pages.journal_append(mem.day(parse_stamp(time)), journal_line(mem, item_id, time, text))
    reindex_page(mem, mem.pages.journal_path(mem.day(parse_stamp(time))))


def write_fact(mem: Memory, entity: Entity, fi: FactIn, source: str | None, repeated: bool) -> str:
    """Apply the fact-write rules and return the outcome name."""
    cfg = mem.cfg
    confidence = fi.confidence if source else min(fi.confidence, cfg.manual_confidence)
    live = [f for f in mem.store.facts(entity.id) if f.predicate == fi.predicate]
    same = next((f for f in live if norm(f.object) == norm(fi.object)), None)
    if same:  # a: the same live fact is seen again
        same.evidence += 1
        same.confidence = max(same.confidence, confidence)
        same.last_confirmed = mem.now_stamp()
        fx.update_fact(mem, same)
        return "confirmed"
    multi = fi.predicate in cfg.multi_valued
    if live and fi.explicit_change and not multi:  # d: replace, keep the old value as history
        created = _insert(mem, entity, fi, confidence, source)
        fx.supersede(mem, live, created.id, "system", created=[created.id])
        return "superseded"
    if not live or multi or (repeated and fi.predicate not in cfg.single_valued):  # b: alongside
        _insert(mem, entity, fi, confidence, source)
        return "added"
    objects = sorted({norm(f.object) for f in live} | {norm(fi.object)})  # c: ask, change nothing
    questions.ask(mem, "contradiction", f"contradiction:{entity.id}:{fi.predicate}:{'|'.join(objects)}", {
        "subject": entity.id, "predicate": fi.predicate, "old": [f.id for f in live],
        "new_fact": {"object": fi.object, "confidence": confidence, "source": source}})
    return "contradiction"


def _insert(mem: Memory, entity: Entity, fi: FactIn, confidence: float, source: str | None) -> Fact:
    fact = fx.insert_fact(mem, entity.id, fi.predicate, fi.object, confidence, source)
    if source is None:
        questions.ask(mem, "confirm", f"confirm:{fact.id}", {"fact_id": fact.id, "reason": "no source"})
    return fact


def write_manual_fact(mem: Memory, subject: str, predicate: str, obj: str, explicit_change: bool = False) -> str:
    """Store a fact that came from the person directly, with no source message."""
    entity = lookup(mem, subject)
    if entity is None:
        raise ValueError(f"no entity matches '{subject}'")
    reason = safety.secret_reason(f"{predicate} {obj}")
    if reason:
        raise ValueError(f"refused: {reason}")
    fi = FactIn(entity.name, predicate, obj, mem.cfg.default_confidence, explicit_change)
    outcome = write_fact(mem, entity, fi, None, False)
    regenerate_index(mem)
    return outcome


def _source_index(fi: FactIn, items: list[tuple[str, str, str]]) -> int:
    if fi.item is not None and 0 <= fi.item < len(items):
        return fi.item
    for i, (_, _, text) in enumerate(items):
        if norm(fi.object) in norm(text):
            return i
    return 0


def apply_tags(mem: Memory, items: list[tuple[str, str, str]], tags: list[tuple[str, float]]) -> None:
    cfg = mem.cfg
    known = [(t, c) for t, c in tags if t in cfg.tag_vocab]
    for item_id, _, text in items:
        good = [t for t, c in known if c >= cfg.tag_min_confidence]
        if not good and mem.tag_fallback:
            guess = [(t, c) for t, c in mem.tag_fallback(text, cfg.tag_vocab) if t in cfg.tag_vocab]
            good = [t for t, c in guess if c >= cfg.tag_min_confidence]
        if good:
            mem.store.set_item_tags(item_id, good)
        else:
            questions.ask(mem, "category", f"category:{item_id}", {
                "item_id": item_id, "text": text, "suggestions": [t for t, _ in known]})


def write_extraction(mem: Memory, items: list[tuple[str, str, str]], ex: Extraction) -> WriteReport:
    """Write one batch. `items` are (id, time, text). A trivial, empty extraction writes nothing."""
    report = WriteReport()
    if ex.trivial and ex.empty:
        for item_id, _, _ in items:
            mem.store.set_item_status(item_id, "trivial")
        report.add("trivial")
        return report
    items = redact_refused(mem, items, ex)
    for item_id, time, text in items:
        write_journal(mem, item_id, time, text)
    for mention in ex.mentions:
        host = next((i for i, _, t in items if norm(mention.name) in norm(t)), items[0][0])
        resolve_mention(mem, mention, host)
    repeats = Counter((norm(f.subject), f.predicate) for f in ex.facts)
    for fi in ex.facts:
        _write_one(mem, fi, items, repeats[(norm(fi.subject), fi.predicate)] > 1, report)
    apply_tags(mem, items, ex.tags)
    for item_id, _, _ in items:
        mem.store.set_item_status(item_id, "done")
    regenerate_index(mem)
    return report


def fact_refusal(fi: FactIn, text: str) -> str | None:
    blob = f"{fi.predicate} {fi.object}"
    return safety.secret_reason(blob) or safety.sensitive_reason(blob, text)


def redact_refused(mem: Memory, items: list[tuple[str, str, str]], ex: Extraction) -> list[tuple[str, str, str]]:
    """Replace the text of any message that yielded a refused fact, in the database, the index and the journal."""
    out = list(items)
    for fi in ex.facts:
        at = _source_index(fi, items)
        reason = fact_refusal(fi, items[at][2])
        if reason and not out[at][2].startswith("[redacted"):
            placeholder = f"[redacted: the message held {reason}]"
            out[at] = (out[at][0], out[at][1], placeholder)
            mem.store.set_item_text(out[at][0], placeholder)
            reindex_item(mem, out[at][0], placeholder)
    return out


def _write_one(mem: Memory, fi: FactIn, items: list[tuple[str, str, str]], repeated: bool, report: WriteReport) -> None:
    item_id, time, text = items[_source_index(fi, items)]
    reason = fact_refusal(fi, text)
    if reason or text.startswith("[redacted"):
        reason = reason or "sensitive-category data"
        report.add("refused")
        mem.pages.journal_append(mem.day(parse_stamp(time)), f"- refused a fact from [{item_id}]: {reason}")
        return
    entity = lookup(mem, fi.subject)
    if entity is None:
        report.add("journal_only")
        mem.pages.journal_append(mem.day(parse_stamp(time)),
                                 f"- [{item_id}] unlinked fact: {fi.subject} {fi.predicate} {fi.object}")
        return
    report.add(write_fact(mem, entity, fi, item_id, repeated))
