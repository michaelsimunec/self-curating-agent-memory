"""Intake and batching: queue messages, then extract each session's burst together."""

from __future__ import annotations

from dataclasses import dataclass, field

from . import safety
from .config import parse_stamp
from .extract import extract
from .memory import Memory
from .sync import reindex_item
from .write import WriteReport, journal_line, write_extraction


@dataclass
class BatchResult:
    item_ids: list[str]
    error: str | None = None
    report: WriteReport | None = None


@dataclass
class FlushResult:
    batches: list[BatchResult] = field(default_factory=list)

    @property
    def errors(self) -> list[str]:
        return [b.error for b in self.batches if b.error]


def ingest(mem: Memory, text: str, surface: str = "chat", tags: list[str] | None = None,
           item_id: str | None = None, time: str | None = None, auto_flush: bool = True) -> str | None:
    """Record one message. Empty text is skipped; a secret-looking message is kept only as a refusal."""
    text = text.strip()
    if not text:
        return None
    text = text[: mem.cfg.max_item_chars]
    item_id = item_id or mem.store.next_item_id()
    if mem.store.item(item_id):  # sending the same id again changes nothing
        return item_id
    time = time or mem.now_stamp()
    reason = safety.secret_reason(text)
    if reason:
        mem.store.add_item(item_id, f"[refused: the message held {reason}]", time, surface, [], "refused")
        mem.pages.journal_append(mem.day(parse_stamp(time)),
                                 journal_line(mem, item_id, time, f"[refused: the message held {reason}]"))
    else:
        mem.store.add_item(item_id, text, time, surface, tags or [], "queued")
        reindex_item(mem, item_id, text)
    if auto_flush:
        flush(mem, force=False)
    return item_id


def queued_batches(mem: Memory) -> list[list[tuple[str, str, str]]]:
    """Queued items grouped per surface into bursts: gaps within the window, at most `batch_max` each."""
    rows = mem.store.all("SELECT id, time, text, surface FROM items WHERE status='queued' ORDER BY time, id")
    batches: list[list[tuple[str, str, str]]] = []
    for surface in sorted({r["surface"] for r in rows}):
        current: list[tuple[str, str, str]] = []
        for r in (r for r in rows if r["surface"] == surface):
            gap_ok = current and (parse_stamp(r["time"]) - parse_stamp(current[-1][1])).total_seconds() <= mem.cfg.batch_window_s
            if current and not (gap_ok and len(current) < mem.cfg.batch_max):
                batches.append(current)
                current = []
            current.append((r["id"], r["time"], r["text"]))
        if current:
            batches.append(current)
    return batches


def is_due(mem: Memory, batch: list[tuple[str, str, str]]) -> bool:
    if len(batch) >= mem.cfg.batch_max:
        return True
    return (mem.now() - parse_stamp(batch[-1][1])).total_seconds() >= mem.cfg.batch_window_s


def flush(mem: Memory, force: bool = True) -> FlushResult:
    """Extract and write queued batches one after another. A failed batch is reported and stays queued."""
    result = FlushResult()
    for batch in queued_batches(mem):
        if not force and not is_due(mem, batch):
            continue
        ids = [b[0] for b in batch]
        if mem.llm is None:
            result.batches.append(BatchResult(ids, "no model is configured"))
            continue
        try:
            corrections = [(r["input"], r["wrong"], r["right"]) for r in mem.store.all("SELECT * FROM corrections ORDER BY id")]
            known = [e.name for e in mem.store.entities() if e.id != "user"]
            ex = extract(mem.llm, [(i, t) for i, _, t in batch], mem.cfg.tag_vocab, corrections, known,
                         mem.cfg.default_confidence)
            result.batches.append(BatchResult(ids, report=write_extraction(mem, batch, ex)))
        except Exception as exc:  # one bad batch must not stop the others
            result.batches.append(BatchResult(ids, f"{type(exc).__name__}: {exc}"))
    return result


def queued_count(mem: Memory) -> int:
    return len(mem.store.all("SELECT id FROM items WHERE status='queued'"))
