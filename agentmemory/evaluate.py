"""Evaluation: an answer-key recall test, checks on what was written, and maintenance counts.

The numbers these functions produce describe whatever memory they are pointed at. Nothing in this
repository claims a result on real data.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

from . import files
from .memory import Memory
from .model import parse_list
from .recall import RecallOptions, estimate_tokens, recall
from .store import norm

TERMS_SYSTEM = """Task: key-terms
From the approved answer, list the short terms (names, numbers, places, dates) that a good recall must
contain. Copy each term exactly as written in the answer. Reply with a JSON list of strings and nothing else."""
CAPITAL = re.compile(r"\b[A-Z][a-z]{2,}\b")
NUMBER = re.compile(r"\b\d[\d.,:/-]*\d\b|\b\d\b")
OPENERS = frozenset({"The", "This", "That", "They", "She", "There", "Her", "His", "Its", "Our", "And", "But", "For"})


def fallback_terms(answer: str) -> list[str]:
    """Numbers and capitalised words, used when the model cannot name the terms."""
    found = [t for t in NUMBER.findall(answer)]
    found += [w for w in CAPITAL.findall(answer) if w not in OPENERS]
    return list(dict.fromkeys(found))


def terms_from_answer(llm, answer: str) -> list[str]:
    """Ask for key terms copied from an approved answer; keep only those really present."""
    try:
        listed = parse_list(llm(TERMS_SYSTEM, answer)) if llm else None
    except Exception:
        listed = None
    if listed:
        terms = [t.strip() for t in listed if isinstance(t, str) and t.strip() and t.strip().lower() in answer.lower()]
        if terms:
            return list(dict.fromkeys(terms))
    return fallback_terms(answer)


def load_key(path: str | Path) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return list(data["questions"] if isinstance(data, dict) else data)


def holds(text: str, term: str) -> bool:
    """Whether `term` appears as a whole term: not inside a longer word or number such as 0.75."""
    return re.search(rf"(?<!\w)(?<!\d\.){re.escape(term)}(?!\w)", text, re.I) is not None


def judge(text: str, terms: list[str]) -> tuple[str, list[str]]:
    """had when every term appears, partly when some do, missed when none do, unjudged with no terms."""
    if not terms:
        return "unjudged", []
    missing = [t for t in terms if not holds(text, t)]
    if not missing:
        return "had", []
    return ("missed" if len(missing) == len(terms) else "partly"), missing


def raw_messages_baseline(mem: Memory, budget: int | None = None) -> Callable[[str], str]:
    """A plain full-text search over the raw messages, to compare against. No entities, facts or pages."""
    limit = budget or mem.cfg.recall_budget

    def retrieve(question: str) -> str:
        lines, used = [], 0
        for item_id, _ in mem.store.search("item", question, 20):
            row = mem.store.item(item_id)
            if row and row["status"] not in ("refused", "archived", "cancelled"):
                line = f"- {row['text']} (source: message {item_id})"
                if used + estimate_tokens(line) <= limit:
                    lines.append(line)
                    used += estimate_tokens(line)
        return "\n".join(lines)

    return retrieve


def run_recall_test(mem: Memory, key: list[dict[str, Any]], options: RecallOptions | None = None,
                    label: str = "default", save: bool = True,
                    retrieve: Callable[[str], str] | None = None) -> dict[str, Any]:
    """Run every key question through recall under the normal budget and save the run.

    `retrieve` swaps in another memory approach: any function from a question to the text it would
    hand the assistant. The same key then judges both.
    """
    results = []
    for q in key:
        terms = [str(t) for t in q.get("terms") or []]
        if retrieve:
            text, always_text = retrieve(q["question"]), ""
        else:
            res = recall(mem, q["question"], options)
            text, always_text = res.text, res.always_text
        verdict, missing = judge(text, terms)
        always_verdict, _ = judge(always_text, terms)
        results.append({"id": q["id"], "question": q["question"], "verdict": verdict, "missing": missing,
                        "always_only": verdict == "had" and always_verdict == "had", "tokens": estimate_tokens(text)})
    counts = {v: sum(r["verdict"] == v for r in results) for v in ("had", "partly", "missed", "unjudged")}
    run = {"id": "", "label": label, "time": mem.now_stamp(), "budget": recall_budget(mem, options),
           "counts": counts, "results": results}
    if save:
        folder = mem.home / "evals"
        folder.mkdir(exist_ok=True)
        n = 1
        while (folder / f"{mem.day()}-{label}-{n}.json").exists():
            n += 1
        run["id"] = f"{mem.day()}-{label}-{n}"
        (folder / f"{run['id']}.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    return run


def recall_budget(mem: Memory, options: RecallOptions | None) -> int:
    return (options.budget if options and options.budget else mem.cfg.recall_budget)


def load_run(mem: Memory, run_id: str) -> dict[str, Any]:
    return json.loads((mem.home / "evals" / f"{run_id}.json").read_text(encoding="utf-8"))


def compare_runs(a: dict[str, Any], b: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Per question verdicts of two runs. A question one run never judged stays unjudged, not a miss."""
    before = {r["id"]: r["verdict"] for r in a["results"]}
    return [(r["id"], before.get(r["id"], "unjudged"), r["verdict"]) for r in b["results"]]


def format_run(run: dict[str, Any]) -> str:
    c = run["counts"]
    lines = [f"recall test '{run['label']}' at budget {run['budget']}: had {c['had']}, partly {c['partly']}, "
             f"missed {c['missed']}, unjudged {c['unjudged']}"]
    for r in run["results"]:
        extra = f" (missing: {', '.join(r['missing'])})" if r["missing"] else (" (always-loaded pages were enough)" if r["always_only"] else "")
        lines.append(f"  {r['id']:<4} {r['verdict']:<8} {r['question']}{extra}")
    return "\n".join(lines)


def _override(q: dict[str, Any]) -> bool | None:
    """Whether a human answer went against what the system proposed, or None when it proposed nothing."""
    kind, answer, payload = q["kind"], (q["answer"] or "").lower(), json.loads(q["payload"])
    if kind == "contradiction":
        proposed = payload.get("proposed", "old")
        return answer != proposed
    if kind == "entity_create":
        return answer == "no"
    if kind == "duplicate":
        return answer == "no"
    if kind == "orphan":
        return answer == "keep"
    if kind == "category":
        return answer not in payload.get("suggestions", [])
    return None


def write_checks(mem: Memory) -> dict[str, float | int | None]:
    """Checks on what has been written: duplicates, supersede correctness, questions, sources, overrides."""
    st, cfg = mem.store, mem.cfg
    live, all_facts = st.facts(), st.facts(live_only=False)
    distinct = {(f.subject, f.predicate, norm(f.object)) for f in live}
    superseded = [f for f in all_facts if f.superseded_by is not None]
    correct = 0
    for f in superseded:
        winner = st.fact(f.superseded_by or 0)
        entity = st.entity(f.subject)
        if winner and entity and winner.subject == f.subject and winner.predicate == f.predicate:
            rel = files.fact_page(entity, f.predicate, cfg.preference_predicates)
            correct += mem.pages.line_is_live(rel, f.id) is False
    two_current = 0
    for (subject, predicate) in {(f.subject, f.predicate) for f in live if f.predicate in cfg.single_valued}:
        entity = st.entity(subject)
        if entity:
            rel = files.fact_page(entity, predicate, cfg.preference_predicates)
            lines = [p for p in mem.pages.parsed_fact_lines(rel) if p["predicate"] == predicate and not p["was"]]
            two_current += len({norm(str(p["object"])) for p in lines}) > 1
    messages = st.one("SELECT COUNT(*) AS n FROM items WHERE status!='refused'")["n"]
    total_q = st.one("SELECT COUNT(*) AS n FROM questions")["n"]
    answered = [q for q in st.all("SELECT * FROM questions WHERE status IN ('answered','dismissed')")]
    judged = [o for o in (_override(q) for q in answered) if o is not None]
    return {
        "live_facts": len(live),
        "duplicate_rate": (len(live) - len(distinct)) / len(live) if live else None,
        "supersede_correctness": correct / len(superseded) if superseded else None,
        "single_valued_with_two_current_values": two_current,
        "questions_per_100_messages": total_q * 100 / messages if messages else None,
        "facts_with_source": sum(f.source is not None for f in all_facts) / len(all_facts) if all_facts else None,
        "human_override_share": sum(judged) / len(judged) if judged else None,
    }


def maintenance_counts(mem: Memory) -> dict[str, int]:
    get = lambda k: int(mem.store.get_kv(f"count:{k}", "0") or 0)
    return {"folded": get("folded"), "decayed": get("decayed"),
            "summaries_written": get("summaries_written"), "summaries_due": get("summaries_due")}


def format_checks(checks: dict[str, Any], counts: dict[str, int]) -> str:
    def show(v: Any) -> str:
        return "n/a" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))
    lines = ["write checks:"] + [f"  {k}: {show(v)}" for k, v in checks.items()]
    return "\n".join(lines + ["maintenance counts:"] + [f"  {k}: {v}" for k, v in counts.items()])
