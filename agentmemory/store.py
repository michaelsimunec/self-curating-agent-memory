"""The SQLite index. The Markdown pages are the truth; this file can be rebuilt."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

SCHEMA = """
CREATE TABLE IF NOT EXISTS items(
  id TEXT PRIMARY KEY, text TEXT NOT NULL, time TEXT NOT NULL, surface TEXT NOT NULL DEFAULT 'chat',
  tags TEXT NOT NULL DEFAULT '[]', status TEXT NOT NULL DEFAULT 'queued');
CREATE TABLE IF NOT EXISTS entities(
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL, aliases TEXT NOT NULL DEFAULT '[]',
  status TEXT NOT NULL DEFAULT 'proposed', confidence REAL NOT NULL DEFAULT 0.6,
  evidence INTEGER NOT NULL DEFAULT 1, last_confirmed TEXT NOT NULL, page TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS facts(
  id INTEGER PRIMARY KEY, subject TEXT NOT NULL, predicate TEXT NOT NULL, object TEXT NOT NULL,
  confidence REAL NOT NULL, evidence INTEGER NOT NULL DEFAULT 1, source TEXT, valid_from TEXT NOT NULL,
  valid_to TEXT, superseded_by INTEGER, last_confirmed TEXT NOT NULL, decay_steps INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS facts_subject ON facts(subject, predicate);
CREATE TABLE IF NOT EXISTS edges(
  item_id TEXT NOT NULL, entity_id TEXT NOT NULL, confidence REAL NOT NULL DEFAULT 1.0,
  PRIMARY KEY(item_id, entity_id));
CREATE TABLE IF NOT EXISTS questions(
  id INTEGER PRIMARY KEY, kind TEXT NOT NULL, key TEXT NOT NULL, payload TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'open', answer TEXT, created TEXT NOT NULL, answered TEXT);
CREATE TABLE IF NOT EXISTS changelog(
  id INTEGER PRIMARY KEY, time TEXT NOT NULL, kind TEXT NOT NULL, before TEXT NOT NULL,
  after TEXT NOT NULL, actor TEXT NOT NULL, undone INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS insights(
  id INTEGER PRIMARY KEY, text TEXT NOT NULL, day TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'open');
CREATE TABLE IF NOT EXISTS corrections(
  id INTEGER PRIMARY KEY, input TEXT NOT NULL, wrong TEXT NOT NULL, right TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS mention_counts(name TEXT NOT NULL, kind TEXT NOT NULL, n INTEGER NOT NULL,
  PRIMARY KEY(name, kind));
CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

STOPWORDS = frozenset(
    "the a an and or of to in on at for with is are was were be been it its this that these those what who "
    "where when why how do does did i me my we our you your about tell can could should would from by as".split()
)


def norm(text: str) -> str:
    """Case and space insensitive form used to compare names and objects."""
    return re.sub(r"\s+", " ", text.lower()).strip(" \t.,;:!?\"'")


def tokens(text: str) -> list[str]:
    seen: list[str] = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if len(word) > 2 and word not in STOPWORDS and word not in seen:
            seen.append(word)
    return seen


@dataclass
class Entity:
    id: str
    kind: str
    name: str
    aliases: list[str] = field(default_factory=list)
    status: str = "proposed"
    confidence: float = 0.6
    evidence: int = 1
    last_confirmed: str = ""
    page: str = ""

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Entity":
        data = dict(row)
        data["aliases"] = json.loads(data["aliases"])
        return cls(**data)


@dataclass
class Fact:
    id: int
    subject: str
    predicate: str
    object: str
    confidence: float
    evidence: int
    source: str | None
    valid_from: str
    valid_to: str | None
    superseded_by: int | None
    last_confirmed: str
    decay_steps: int = 0

    @property
    def live(self) -> bool:
        return self.valid_to is None and self.superseded_by is None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Fact":
        return cls(**dict(row))


class Store:
    """Thin wrapper over one SQLite file. `use_fts=False` forces the LIKE fallback."""

    def __init__(self, path: str | Path, use_fts: bool = True) -> None:
        self.path = str(path)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.fts = use_fts and self._make_docs_table()
        if not self.fts:
            self.db.execute("CREATE TABLE IF NOT EXISTS docs(kind TEXT, key TEXT, body TEXT)")
        self.db.commit()

    def _make_docs_table(self) -> bool:
        try:
            self.db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS docs USING fts5(kind UNINDEXED, key UNINDEXED, body)")
            return True
        except sqlite3.OperationalError:
            return False

    def close(self) -> None:
        try:
            self.db.commit()
            self.db.close()
        except sqlite3.ProgrammingError:  # already closed
            pass

    # generic helpers
    def one(self, sql: str, args: Iterable[Any] = ()) -> sqlite3.Row | None:
        return self.db.execute(sql, tuple(args)).fetchone()

    def all(self, sql: str, args: Iterable[Any] = ()) -> list[sqlite3.Row]:
        return self.db.execute(sql, tuple(args)).fetchall()

    def run(self, sql: str, args: Iterable[Any] = ()) -> int:
        cur = self.db.execute(sql, tuple(args))
        self.db.commit()
        return cur.lastrowid or 0

    def get_kv(self, key: str, default: str = "") -> str:
        row = self.one("SELECT value FROM kv WHERE key=?", (key,))
        return row["value"] if row else default

    def set_kv(self, key: str, value: str) -> None:
        self.run("INSERT INTO kv(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))

    def bump(self, key: str, by: int = 1) -> None:
        self.set_kv(key, str(int(self.get_kv(key, "0") or 0) + by))

    # items
    def add_item(self, item_id: str, text: str, time: str, surface: str, tags: list[str], status: str) -> None:
        self.run("INSERT OR IGNORE INTO items(id,text,time,surface,tags,status) VALUES(?,?,?,?,?,?)",
                 (item_id, text, time, surface, json.dumps(tags), status))

    def item(self, item_id: str) -> sqlite3.Row | None:
        return self.one("SELECT * FROM items WHERE id=?", (item_id,))

    def set_item_status(self, item_id: str, status: str) -> None:
        self.run("UPDATE items SET status=? WHERE id=?", (status, item_id))

    def set_item_text(self, item_id: str, text: str) -> None:
        self.run("UPDATE items SET text=? WHERE id=?", (text, item_id))

    def set_item_tags(self, item_id: str, tags: list[str]) -> None:
        self.run("UPDATE items SET tags=? WHERE id=?", (json.dumps(tags), item_id))

    def next_item_id(self) -> str:
        """The next m-NNNN id, one past the highest in use (a count would collide after a rebuild)."""
        highest = max((int(r["id"][2:]) for r in self.all("SELECT id FROM items WHERE id GLOB 'm-[0-9]*'")
                       if r["id"][2:].isdigit()), default=0)
        return f"m-{highest + 1:04d}"

    # entities
    def add_entity(self, e: Entity) -> None:
        self.run("INSERT INTO entities(id,kind,name,aliases,status,confidence,evidence,last_confirmed,page) "
                 "VALUES(?,?,?,?,?,?,?,?,?)",
                 (e.id, e.kind, e.name, json.dumps(e.aliases), e.status, e.confidence, e.evidence,
                  e.last_confirmed, e.page))

    def save_entity(self, e: Entity) -> None:
        self.run("UPDATE entities SET kind=?,name=?,aliases=?,status=?,confidence=?,evidence=?,last_confirmed=?,"
                 "page=? WHERE id=?",
                 (e.kind, e.name, json.dumps(e.aliases), e.status, e.confidence, e.evidence, e.last_confirmed,
                  e.page, e.id))

    def entity(self, entity_id: str) -> Entity | None:
        row = self.one("SELECT * FROM entities WHERE id=?", (entity_id,))
        return Entity.from_row(row) if row else None

    def entities(self, include_archived: bool = False) -> list[Entity]:
        sql = "SELECT * FROM entities" + ("" if include_archived else " WHERE status!='archived'") + " ORDER BY id"
        return [Entity.from_row(r) for r in self.all(sql)]

    # facts
    def add_fact(self, f: Fact) -> int:
        return self.run(
            "INSERT INTO facts(subject,predicate,object,confidence,evidence,source,valid_from,valid_to,"
            "superseded_by,last_confirmed,decay_steps) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (f.subject, f.predicate, f.object, f.confidence, f.evidence, f.source, f.valid_from, f.valid_to,
             f.superseded_by, f.last_confirmed, f.decay_steps))

    def save_fact(self, f: Fact) -> None:
        self.run("UPDATE facts SET subject=?,predicate=?,object=?,confidence=?,evidence=?,source=?,valid_from=?,"
                 "valid_to=?,superseded_by=?,last_confirmed=?,decay_steps=? WHERE id=?",
                 (f.subject, f.predicate, f.object, f.confidence, f.evidence, f.source, f.valid_from, f.valid_to,
                  f.superseded_by, f.last_confirmed, f.decay_steps, f.id))

    def fact(self, fact_id: int) -> Fact | None:
        row = self.one("SELECT * FROM facts WHERE id=?", (fact_id,))
        return Fact.from_row(row) if row else None

    def facts(self, subject: str | None = None, live_only: bool = True) -> list[Fact]:
        sql, args = "SELECT * FROM facts WHERE 1=1", []
        if subject is not None:
            sql += " AND subject=?"
            args.append(subject)
        if live_only:
            sql += " AND valid_to IS NULL AND superseded_by IS NULL"
        return [Fact.from_row(r) for r in self.all(sql + " ORDER BY id", args)]

    # edges
    def add_edge(self, item_id: str, entity_id: str, confidence: float = 1.0) -> None:
        self.run("INSERT OR REPLACE INTO edges(item_id,entity_id,confidence) VALUES(?,?,?)",
                 (item_id, entity_id, confidence))

    def entity_items(self, entity_id: str) -> list[str]:
        return [r["item_id"] for r in self.all("SELECT item_id FROM edges WHERE entity_id=?", (entity_id,))]

    # questions, changes
    def add_question(self, kind: str, key: str, payload: dict[str, Any], created: str) -> int:
        return self.run("INSERT INTO questions(kind,key,payload,created) VALUES(?,?,?,?)",
                        (kind, key, json.dumps(payload), created))

    def log_change(self, time: str, kind: str, before: dict[str, Any], after: dict[str, Any], actor: str) -> int:
        return self.run("INSERT INTO changelog(time,kind,before,after,actor) VALUES(?,?,?,?,?)",
                        (time, kind, json.dumps(before), json.dumps(after), actor))

    # text search over pages and items
    def index_doc(self, kind: str, key: str, body: str) -> None:
        self.db.execute("DELETE FROM docs WHERE kind=? AND key=?", (kind, key))
        self.db.execute("INSERT INTO docs(kind,key,body) VALUES(?,?,?)", (kind, key, body))
        self.db.commit()

    def search(self, kind: str, query: str, limit: int = 10) -> list[tuple[str, float]]:
        words = tokens(query)
        if not words:
            return []
        if self.fts:
            match = " OR ".join(f'"{w}"' for w in words)
            rows = self.all("SELECT key, bm25(docs) AS r FROM docs WHERE docs MATCH ? AND kind=? "
                            "ORDER BY r LIMIT ?", (match, kind, limit))
            return [(r["key"], -float(r["r"])) for r in rows]
        scored = []
        for r in self.all("SELECT key, body FROM docs WHERE kind=?", (kind,)):
            body = r["body"].lower()
            hits = sum(1 for w in words if w in body)
            if hits:
                scored.append((r["key"], float(hits)))
        scored.sort(key=lambda p: -p[1])
        return scored[:limit]
