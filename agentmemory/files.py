"""The Markdown pages: the source of truth for what the assistant knows."""

from __future__ import annotations

import re
from pathlib import Path

from .store import Entity, Fact

IDENTITY = "identity.md"
PREFERENCES = "preferences.md"
INDEX = "index.md"
INSIGHTS = "insights.md"
ALWAYS_LOADED = (IDENTITY, PREFERENCES, INDEX)

FACT_RE = re.compile(
    r"^- (?P<was>was )?(?P<pred>[a-z0-9_]+): (?P<obj>.*) \(src (?P<src>[^;]+); conf (?P<conf>[\d.]+); "
    r"seen (?P<seen>\d+); confirmed (?P<confirmed>[\d-]+); since (?P<since>[\d-]+)(?:; by (?P<by>\d+))?(?:; decayed (?P<decayed>\d+))?\) "
    r"\{f(?P<id>\d+)\}$"
)
UNTIL_RE = re.compile(r"^(?P<obj>.*) until (?P<until>\d{4}-\d{2}-\d{2})$")


def one_line(text: str, cap: int) -> str:
    """Model text on a single line, without control characters, cut to `cap` characters.

    A newline in a fact or a name could otherwise forge a page line, which a rebuild would load as truth.
    """
    flat = " ".join("".join(c if c.isprintable() else " " for c in text).split())
    return flat[:cap].rstrip()


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "untitled"


def entity_id(kind: str, name: str) -> str:
    return f"{kind}/{slugify(name)}"


def entity_page(eid: str) -> str:
    return IDENTITY if eid == "user" else f"entities/{eid}.md"


def fact_page(entity: Entity, predicate: str, preference_predicates: frozenset[str]) -> str:
    if entity.id == "user" and predicate in preference_predicates:
        return PREFERENCES
    return entity.page


def day_of(stamp_text: str) -> str:
    return stamp_text[:10]


def fact_line(f: Fact) -> str:
    src = f.source or "manual"
    tail = f"(src {src}; conf {f.confidence:.2f}; seen {f.evidence}; confirmed {day_of(f.last_confirmed)}; " \
           f"since {day_of(f.valid_from)}" + (f"; by {f.superseded_by}" if f.superseded_by else "") + \
           (f"; decayed {f.decay_steps}" if f.decay_steps else "") + f") {{f{f.id}}}"
    if f.live:
        return f"- {f.predicate}: {f.object} {tail}"
    until = day_of(f.valid_to or f.valid_from)
    return f"- was {f.predicate}: {f.object} until {until} {tail}"


def parse_fact_line(line: str) -> dict[str, object] | None:
    m = FACT_RE.match(line.strip())
    if not m:
        return None
    obj, until = m["obj"], None
    if m["was"]:
        u = UNTIL_RE.match(obj)
        if u:
            obj, until = u["obj"], u["until"]
    return {"id": int(m["id"]), "predicate": m["pred"], "object": obj, "source": None if m["src"] == "manual" else m["src"],
            "confidence": float(m["conf"]), "evidence": int(m["seen"]), "confirmed": m["confirmed"],
            "since": m["since"], "until": until, "was": bool(m["was"]),
            "by": int(m["by"]) if m["by"] else None, "decayed": int(m["decayed"] or 0)}


class Pages:
    """Reads and writes the Markdown folder. Paths are relative to the root."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, rel: str) -> Path:
        return self.root / rel

    def exists(self, rel: str) -> bool:
        return self.path(rel).exists()

    def read(self, rel: str) -> str:
        p = self.path(rel)
        return p.read_text(encoding="utf-8") if p.exists() else ""

    def write(self, rel: str, text: str) -> None:
        p = self.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def all_pages(self) -> list[str]:
        return sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*.md"))

    # entity pages
    def write_entity(self, e: Entity) -> None:
        head = ["---", f"id: {e.id}", f"kind: {e.kind}", f"name: {e.name}", f"aliases: {' | '.join(e.aliases)}",
                f"status: {e.status}", f"confidence: {e.confidence:.2f}", f"evidence: {e.evidence}",
                f"last_confirmed: {e.last_confirmed}", "---"]
        old = self.read(e.page)
        body = old.split("\n---\n", 1)[1] if old.startswith("---\n") and "\n---\n" in old else f"\n# {e.name}\n\n## Facts\n"
        self.write(e.page, "\n".join(head) + "\n" + body)

    def read_entity(self, rel: str) -> Entity | None:
        text = self.read(rel)
        if not text.startswith("---\n"):
            return None
        meta = dict(line.split(": ", 1) for line in text.split("\n---\n", 1)[0].splitlines()[1:] if ": " in line)
        try:
            aliases = [a.strip() for a in meta.get("aliases", "").split("|") if a.strip()]
            return Entity(id=meta["id"], kind=meta["kind"], name=meta["name"], aliases=aliases,
                          status=meta["status"], confidence=float(meta["confidence"]),
                          evidence=int(meta["evidence"]), last_confirmed=meta["last_confirmed"], page=rel)
        except (KeyError, ValueError):
            return None

    # fact lines
    def add_fact_line(self, rel: str, f: Fact) -> None:
        text = self.read(rel) or "# Preferences\n\n## Facts\n"
        self.write(rel, text.rstrip("\n") + "\n" + fact_line(f) + "\n")

    def update_fact_line(self, rel: str, f: Fact) -> bool:
        lines = self.read(rel).split("\n")
        marker = f"{{f{f.id}}}"
        for i, line in enumerate(lines):
            if line.startswith("- ") and line.endswith(marker):
                lines[i] = fact_line(f)
                self.write(rel, "\n".join(lines))
                return True
        return False

    def remove_fact_line(self, rel: str, fact_id: int) -> None:
        marker = f"{{f{fact_id}}}"
        lines = [ln for ln in self.read(rel).split("\n") if not (ln.startswith("- ") and ln.endswith(marker))]
        self.write(rel, "\n".join(lines))

    def line_is_live(self, rel: str, fact_id: int) -> bool | None:
        marker = f"{{f{fact_id}}}"
        for line in self.read(rel).split("\n"):
            if line.endswith(marker) and line.startswith("- "):
                return not line.startswith("- was ")
        return None

    def parsed_fact_lines(self, rel: str) -> list[dict[str, object]]:
        out = []
        for line in self.read(rel).split("\n"):
            parsed = parse_fact_line(line)
            if parsed:
                out.append(parsed)
        return out

    # journal
    def journal_path(self, day: str) -> str:
        return f"journal/{day}.md"

    def journal_append(self, day: str, line: str) -> None:
        rel = self.journal_path(day)
        text = self.read(rel) or f"# Journal {day}\n\n"
        self.write(rel, text + line.rstrip("\n") + "\n")

    def journal_lines(self, day: str) -> list[str]:
        return [ln for ln in self.read(self.journal_path(day)).split("\n") if ln.startswith("- ")]

    def journal_days(self) -> list[str]:
        return sorted(p.stem for p in (self.root / "journal").glob("*.md")) if (self.root / "journal").exists() else []

    # saved answers and summaries
    def save_answer(self, title: str, text: str, sources: list[str], day: str) -> str:
        rel = f"answers/{slugify(title)}.md"
        section = f"## {day}\n\n{text.strip()}\n\nSources: {', '.join(sources) if sources else 'none'}\n"
        old = self.read(rel)
        older = old.split("\n", 2)[2].strip("\n") if old.startswith("# ") and old.count("\n") >= 2 else ""
        self.write(rel, f"# {title}\n\n{section}" + (f"\n{older}\n" if older else ""))
        return rel

    def summary_path(self, eid: str) -> str:
        return f"summaries/{slugify(eid)}.md"

    def write_summary(self, eid: str, day: str, n_facts: int, newest: int, text: str) -> None:
        self.write(self.summary_path(eid), f"<!-- summary date={day} facts={n_facts} newest={newest} -->\n{text.strip()}\n")

    def read_summary(self, eid: str) -> tuple[dict[str, str], str] | None:
        text = self.read(self.summary_path(eid))
        m = re.match(r"<!-- summary (.*?) -->\n(.*)", text, re.S)
        if not m:
            return None
        return dict(p.split("=", 1) for p in m[1].split()), m[2].strip()
