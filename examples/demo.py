"""A two-week demo with an invented freelance illustrator.

Everything here is invented: the person, the messages, the places and the numbers. The model is a
scripted stand-in and the clock is fake, so this needs no network and no key, and the counts it
prints describe this invented data only.

    python3 examples/demo.py [--out DIR] [--transcript FILE]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentmemory import audit, batch, curate, evaluate, open_memory, questions, sync  # noqa: E402
from agentmemory.config import Config, FakeClock  # noqa: E402
from agentmemory.recall import RecallOptions, recall  # noqa: E402
from agentmemory.testing import ScriptedLlm  # noqa: E402
from agentmemory.write import write_manual_fact  # noqa: E402

START = datetime(2026, 11, 2, 0, 0, 0)
FAKE_KEY = "sk-" + "x" * 24


def f(subject: str, predicate: str, obj: str, confidence: float = 0.8, **extra):
    return {"subject": subject, "predicate": predicate, "object": obj, "confidence": confidence, **extra}


def tag(name: str, confidence: float = 0.85):
    return {"tag": name, "confidence": confidence}


def person(name: str):
    return {"name": name, "kind": "person"}


BOOK = "Birchwood Picture Book"
# (day offset, time, message, scripted extraction, extra keyword arguments for the stand-in)
MESSAGES = [
    (0, "09:05", "Morning! I'm Tessa, a freelance illustrator based in Harbourview.",
     dict(facts=[f("user", "occupation", "freelance illustrator"), f("user", "lives_in", "Harbourview")], tags=[tag("work")])),
    (0, "09:07", "I mostly work in gouache and ink.",
     dict(facts=[f("user", "likes", "gouache"), f("user", "likes", "ink")], tags=[tag("hobby", 0.7)])),
    (0, "11:30", "Started the Birchwood picture book today, the sketches are due on November 27.",
     dict(mentions=[{"name": BOOK, "kind": "project"}], facts=[f(BOOK, "due_date", "November 27")], tags=[tag("work")])),
    (1, "10:15", "Coffee with Maya Chen from the print co-op, she will print my zines.",
     dict(mentions=[person("Maya Chen")], facts=[f("Maya Chen", "works_at", "the print co-op")], tags=[tag("work", 0.7)])),
    (1, "15:00", "I charge 60 an hour for editorial work.",
     dict(facts=[f("user", "hourly_rate", "60")], tags=[tag("money", 0.9)])),
    (1, "20:30", "Thinking about learning linocut printing one day.",
     dict(facts=[f("user", "wants_to_learn", "linocut", 0.5)], tags=[tag("hobby", 0.7)])),
    (2, "09:40", "Birchwood is 32 pages, landscape, with a woodland theme.",
     dict(facts=[f(BOOK, "page_count", "32"), f(BOOK, "format", "landscape"), f(BOOK, "theme", "woodland")], tags=[tag("work")])),
    (2, "14:00", "A new client, Maya Okafor, wants a cover for a poetry book.",
     dict(mentions=[person("Maya Okafor")], facts=[f("Maya Okafor", "role", "client"), f("user", "works_on", "poetry book cover")],
          tags=[tag("work")])),
    (3, "09:30", "Sketched three cover options for the poetry book.",
     dict(bad_first=1, facts=[f("user", "works_on", "poetry book cover")], tags=[tag("work")])),
    (4, "08:45", "Maya said she can print the zines on Friday.",
     dict(mentions=[person("Maya")], tags=[tag("work", 0.8)])),
    (4, "20:10", "Spent the whole evening painting with gouache again.",
     dict(facts=[f("user", "likes", "gouache", 0.9)], tags=[tag("hobby", 0.9)])),
    (5, "12:00", f"My invoicing tool gave me this key: {FAKE_KEY}, please remember it.", None),
    (7, "09:20", "We moved last weekend, I'm now in Millbrook.",
     dict(facts=[f("user", "lives_in", "Millbrook", 0.9, explicit_change=True)], tags=[tag("home", 0.9)])),
    (7, "09:22", "The Birchwood sketches are done.",
     dict(facts=[f(BOOK, "status", "sketches done")], tags=[tag("work")])),
    (9, "10:00", "I raised my rate, I charge 75 an hour now.",
     dict(facts=[f("user", "hourly_rate", "75")], tags=[tag("money", 0.9)])),
    (10, "11:00", "Thanks, that is all for now.", dict(trivial=True)),
    (11, "15:00", "Booked the thing for next week.", dict(tags=[tag("work", 0.2)])),
    (12, "13:30", "Still using Procreate for my roughs.",
     dict(facts=[f("user", "uses", "Procreate")], tags=[tag("work")])),
    (13, "18:00", "Maya Chen says the zines are ready.",
     dict(mentions=[person("Maya Chen")], tags=[tag("work", 0.8)])),
]


def day_summary(prompt: str) -> str:
    """A stand-in for the day-summary model call. It cites one real and one impossible message."""
    lines = re.findall(r"^\d+\. (.*)$", prompt, re.M)
    people = [{"name": "Maya Chen", "line": "Came up in the day's messages.", "citations": [1]}] if "Maya Chen" in prompt else []
    insights = ["Two rates are on file; confirm which one applies."] if "75 an hour" in prompt else []
    return json.dumps({"summary": f"{len(lines)} message(s), starting with: {' '.join(lines[0].split()[:7])}",
                       "citations": [1, 99], "people": people, "insights": insights})


def entity_summary(prompt: str) -> str:
    facts = re.findall(r"^\d+\. (.+?) \(since", prompt, re.M)
    name = re.search(r"Subject: (.+?) \(", prompt)[1]
    return f"{name} has {len(facts)} current facts [2]: " + "; ".join(facts[:4]).replace("_", " ") + "."


def build_model() -> ScriptedLlm:
    llm = ScriptedLlm(day_summary=day_summary, entity_summary=entity_summary)
    for _, _, text, script in (m for m in MESSAGES if m[3] is not None):
        llm.on(text[:30], **script)
    return llm


class Transcript:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def __call__(self, text: str = "") -> None:
        self.lines.append(text)
        print(text)

    def section(self, title: str) -> None:
        self("")
        self(f"== {title} ==")


def human_answer(mem, q: dict) -> str:
    """What the invented person would answer to each kind of question."""
    kind, payload = q["kind"], q["payload"]
    if kind == "entity_link":
        return "person/maya-chen"
    if kind in ("entity_create", "confirm"):
        fact = mem.store.fact(payload["fact_id"]) if kind == "confirm" else None
        return "no" if fact and fact.predicate == "wants_to_learn" else "yes"
    return {"category": "work", "contradiction": "new", "tag_merge": "keep", "duplicate": "no", "orphan": "keep"}[kind]


def show_questions(out: Transcript, mem) -> None:
    for q in questions.open_questions(mem):
        out(f"  #{q['id']:<2} [{q['kind']}] {questions.describe(mem, q)}")


def show_recall(out: Transcript, mem, query: str) -> None:
    out(f"message: {query}")
    for line in recall(mem, query).text.split("\n"):
        out("  " + line if line else "")


def run_eval(out: Transcript, mem, label: str) -> dict:
    run = evaluate.run_recall_test(mem, evaluate.load_key(ROOT / "examples" / "answer_key.json"), label=label)
    out(evaluate.format_run(run))
    return run


def describe_batch(b) -> str:
    if b.error:
        return f"FAILED ({b.error}); the items stay queued"
    counts = ", ".join(f"{k} {v}" for k, v in sorted(b.report.outcomes.items()))
    return counts or "no facts written"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "examples" / "demo-output"), help="folder for the demo pages and index")
    ap.add_argument("--transcript", default=str(ROOT / "examples" / "demo-output.txt"))
    args = ap.parse_args(argv)
    home = Path(args.out)
    if home.exists() and any(home.iterdir()) and not (home / "identity.md").exists():
        print(f"refusing to clear {home}: it does not look like demo output", file=sys.stderr)
        return 1
    shutil.rmtree(home, ignore_errors=True)

    out, clock, llm = Transcript(), FakeClock(START), build_model()
    mem = open_memory(home, Config(user_name="Tessa Marlow"), llm=llm, clock=clock)
    out("self-curating-agent-memory demo. Every name, message and number below is invented. The model is a scripted")
    out("stand-in and the clock is fake, so the counts describe this invented data and say nothing about")
    out("how the library performs on real conversations.")

    last_night = START.date()

    def nights_until(day, weekly: bool = True) -> None:
        """Run the nightly pass at 02:00 on each day up to `day`, and the weekly audit on Mondays."""
        nonlocal last_night
        while last_night < day:
            last_night += timedelta(days=1)
            clock.set(datetime.combine(last_night, datetime.min.time()) + timedelta(hours=2))
            r = curate.nightly(mem)
            for b in r.flushed.batches:
                out(f"    batch {','.join(b.item_ids)}: {describe_batch(b)}")
            notes = [f"{n} {what}" for n, what in ((r.curate.lines_added, "journal lines"), (r.curate.summaries, "day summaries"),
                                                   (r.folded, "folded"), (r.decayed, "decayed"), (r.summaries.written, "entity summaries"))
                     if n]
            if r.curate.failed_days:
                notes.append(f"summary failed for {', '.join(r.curate.failed_days)}")
            if notes and last_night <= START.date() + timedelta(days=15):
                out(f"{clock.now():%b %d %H:%M} nightly: " + ", ".join(notes))
            if weekly and last_night.weekday() == 0 and last_night > START.date():
                out(f"{clock.now():%b %d %H:%M} weekly {audit.audit(mem).note()}")

    out.section("Two weeks of messages")
    for day, hhmm, text, script in MESSAGES:
        hour, minute = map(int, hhmm.split(":"))
        nights_until((START + timedelta(days=day)).date())
        clock.set(START + timedelta(days=day, hours=hour, minutes=minute))
        for b in batch.flush(mem, force=False).batches:
            out(f"    batch {','.join(b.item_ids)}: {describe_batch(b)}")
        item = batch.ingest(mem, text, auto_flush=False)
        out(f"{clock.now():%b %d %H:%M} [{item}] {mem.store.item(item)['text']}")
    nights_until((START + timedelta(days=15)).date())
    clock.set(START + timedelta(days=15, hours=9))
    for b in batch.flush(mem).batches:
        out(f"    batch {','.join(b.item_ids)}: {describe_batch(b)}")
    out(f"{clock.now():%b %d %H:%M} the person adds one fact by hand, with no source message")
    out(f"    manual fact: {write_manual_fact(mem, 'user', 'has_studio_day', 'Thursday')}")

    out.section("Questions raised so far (the human settles these)")
    show_questions(out, mem)

    out.section("Recall before the questions are answered")
    show_recall(out, mem, "What does Tessa charge per hour, and who is Maya?")
    out("")
    before = run_eval(out, mem, "before")

    out.section("The human answers")
    for q in questions.open_questions(mem):
        reply = human_answer(mem, q)
        out(f"  #{q['id']:<2} [{q['kind']}] answered '{reply}': {questions.answer(mem, q['id'], reply)}")

    out.section("Recall after")
    show_recall(out, mem, "What does Tessa charge per hour, and who is Maya?")
    out("")
    after = run_eval(out, mem, "after")
    out("")
    out("Raw messages already carried the new rate, so the answer key was met before the answer. What the")
    out("human answer changed is the pages: the old rate now reads 'was' and the new one is current.")

    out.section("A second strategy on the same key: a tight budget, no neighbours")
    tight = evaluate.run_recall_test(mem, evaluate.load_key(ROOT / "examples" / "answer_key.json"),
                                     RecallOptions(budget=260, neighbours=False), label="tight")
    out(evaluate.format_run(tight))
    out("Change from the normal budget:")
    for qid, was, now in evaluate.compare_runs(after, tight):
        if was != now:
            out(f"  {qid}: {was} -> {now}")

    out.section("Another approach on the same key: a plain search over the raw messages")
    raw = evaluate.run_recall_test(mem, evaluate.load_key(ROOT / "examples" / "answer_key.json"), label="raw-messages",
                                   retrieve=evaluate.raw_messages_baseline(mem))
    out(evaluate.format_run(raw))
    out("Change from the memory's recall:")
    for qid, was, now in evaluate.compare_runs(after, raw):
        if was != now:
            out(f"  {qid}: {was} -> {now}")

    out.section("The pages the nightly pass wrote")
    out("insights.md:")
    out("  " + mem.pages.read("insights.md").strip().replace("\n", "\n  "))
    out("journal/2026-11-11.md:")
    out("  " + mem.pages.read("journal/2026-11-11.md").strip().replace("\n", "\n  "))
    summary = mem.pages.read_summary("project/birchwood-picture-book")
    out(f"summaries/project-birchwood-picture-book.md (header {summary[0]}):")
    out("  " + summary[1])

    out.section("Write checks and maintenance counts (invented data, stand-in model)")
    out(evaluate.format_checks(evaluate.write_checks(mem), evaluate.maintenance_counts(mem)))

    out.section("Two months later: decay and stale facts")
    nights_until((START + timedelta(days=60)).date(), weekly=False)
    out("Once-seen facts that were never confirmed have lost confidence, one step per period:")
    for fact in mem.store.facts("user"):
        if fact.decay_steps:
            out(f"  {fact.predicate} = {fact.object}: confidence {fact.confidence:.2f} after {fact.decay_steps} step(s)")
    out(audit.audit(mem).note() + " (a cap keeps one audit from flooding the person with questions)")
    for q in questions.open_questions(mem):
        if q["kind"] == "confirm":
            reply = human_answer(mem, q)
            out(f"  #{q['id']:<2} {questions.describe(mem, q)}")
            out(f"      answered '{reply}': {questions.answer(mem, q['id'], reply)}")
    out("Identity page after the move and the retired wish:")
    out("  " + mem.pages.read("identity.md").split("\n---\n", 1)[1].strip().replace("\n", "\n  "))

    out.section("The index is rebuildable")
    counts = sync.rebuild(mem)
    out("rebuilt from the Markdown pages: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    mem.close()
    Path(args.transcript).write_text("\n".join(out.lines) + "\n", encoding="utf-8")
    print(f"\nwrote {args.transcript} and the pages in {home}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
