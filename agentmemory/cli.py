"""The command line: `python3 -m agentmemory --home DIR <command>`."""

from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path

from . import audit as audit_mod
from . import batch, curate, evaluate, questions, sync
from .config import Config, FakeClock, parse_stamp
from .memory import Memory, open_memory
from .model import claude_llm
from .repair import repair
from .recall import RecallOptions, recall
from .stub import stub_llm
from .write import write_manual_fact


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="agentmemory", description="A local memory for an AI assistant.")
    p.add_argument("--home", default="memory", help="folder holding the pages and memory.db (default ./memory)")
    p.add_argument("--stub", action="store_true", help="use the built-in rule-based stand-in instead of claude -p")
    p.add_argument("--now", help="pretend it is this time (YYYY-MM-DDTHH:MM:SS, UTC)")
    p.add_argument("--timezone", default="UTC", help="time zone name for days (default UTC)")
    p.add_argument("--user-name", default="the user", help="name of the person the memory is about")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help="create the folder, pages and index")
    s = sub.add_parser("ingest", help="queue a message (and extract any batch that is due)")
    s.add_argument("text")
    s.add_argument("--surface", default="chat")
    s.add_argument("--id")
    s.add_argument("--no-flush", action="store_true")
    sub.add_parser("flush", help="extract every queued batch now")
    s = sub.add_parser("recall", help="print the memory block for a message")
    s.add_argument("query")
    s.add_argument("--budget", type=int)
    s.add_argument("--rerank", action="store_true")
    s.add_argument("--no-neighbours", action="store_true")
    s = sub.add_parser("questions", help="list open questions")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("answer", help="answer a question")
    s.add_argument("id", type=int)
    s.add_argument("reply")
    sub.add_parser("curate", help="the nightly pass: journal, summaries, dedupe, decay")
    sub.add_parser("audit", help="the weekly audit")
    s = sub.add_parser("eval", help="recall test against an answer key, plus write checks")
    s.add_argument("--key", help="answer key JSON")
    s.add_argument("--budget", type=int)
    s.add_argument("--label", default="default")
    s.add_argument("--no-neighbours", action="store_true")
    s.add_argument("--compare", help="id of an earlier saved run to compare with")
    s.add_argument("--baseline", action="store_true", help="judge a plain search over the raw messages instead")
    s = sub.add_parser("undo", help="undo a logged change")
    s.add_argument("id", type=int)
    s = sub.add_parser("repair", help="mark replaced facts whose page line still reads as current (dry run by default)")
    s.add_argument("--apply", action="store_true")
    sub.add_parser("rebuild", help="rebuild the index from the Markdown pages")
    s = sub.add_parser("remember", help="store a fact with no source message (kept at low confidence, asked about)")
    s.add_argument("subject")
    s.add_argument("predicate")
    s.add_argument("object")
    sub.add_parser("demo", help="run examples/demo.py from a checkout (options after it go to the demo)")
    return p


def _open(args: argparse.Namespace) -> Memory:
    clock = FakeClock(parse_stamp(args.now)) if args.now else None
    llm = stub_llm if args.stub else claude_llm
    return open_memory(args.home, Config(timezone=args.timezone, user_name=args.user_name), llm=llm, clock=clock)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    rest: list[str] = []
    if "demo" in argv:  # everything after the word goes to the demo script
        at = argv.index("demo")
        argv, rest = argv[: at + 1], argv[at + 1:]
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        script = Path(__file__).resolve().parent.parent / "examples" / "demo.py"
        if not script.exists():
            print("demo: examples/demo.py was not found; run this from a checkout", file=sys.stderr)
            return 1
        return int(runpy.run_path(str(script))["main"](rest))
    mem = _open(args)
    try:
        return _dispatch(mem, args)
    except (ValueError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        mem.close()


def _dispatch(mem: Memory, args: argparse.Namespace) -> int:
    cmd = args.command
    if cmd == "init":
        sync.regenerate_index(mem)
        print(f"memory ready in {mem.home}")
    elif cmd == "ingest":
        item_id = batch.ingest(mem, args.text, surface=args.surface, item_id=args.id, auto_flush=not args.no_flush)
        print(f"queued {item_id}" if item_id else "empty message skipped")
    elif cmd == "flush":
        result = batch.flush(mem)
        print(f"{len(result.batches)} batch(es), {len(result.errors)} failed")
        for err in result.errors:
            print(f"  failed: {err}")
    elif cmd == "recall":
        opts = RecallOptions(budget=args.budget, rerank=args.rerank, neighbours=not args.no_neighbours)
        print(recall(mem, args.query, opts).text)
    elif cmd == "questions":
        qs = questions.open_questions(mem)
        if args.json:
            print(json.dumps(qs, indent=2))
        for q in qs if not args.json else []:
            print(f"{q['id']:>3} [{q['kind']}] {questions.describe(mem, q)}")
        if not qs and not args.json:
            print("no open questions")
    elif cmd == "answer":
        print(questions.answer(mem, args.id, args.reply))
    elif cmd == "curate":
        r = curate.nightly(mem)
        print(f"journal lines added {r.curate.lines_added}, day summaries {r.curate.summaries}, "
              f"folded {r.folded}, decayed {r.decayed}, entity summaries {r.summaries.written}/{r.summaries.due}")
    elif cmd == "audit":
        print(audit_mod.audit(mem).note())
    elif cmd == "eval":
        return _eval(mem, args)
    elif cmd == "undo":
        print(questions.undo(mem, args.id))
    elif cmd == "rebuild":
        print("rebuilt " + ", ".join(f"{v} {k}" for k, v in sync.rebuild(mem).items()))
    elif cmd == "repair":
        ids = repair(mem, apply=args.apply)
        print(f"{len(ids)} replaced fact(s) shown as current: {ids}" + ("" if args.apply or not ids else " (dry run, use --apply)"))
    elif cmd == "remember":
        print(write_manual_fact(mem, args.subject, args.predicate, args.object))
    return 0


def _eval(mem: Memory, args: argparse.Namespace) -> int:
    if args.key:
        retrieve = evaluate.raw_messages_baseline(mem, args.budget) if args.baseline else None
        run = evaluate.run_recall_test(mem, evaluate.load_key(args.key),
                                       RecallOptions(budget=args.budget, neighbours=not args.no_neighbours), args.label,
                                       retrieve=retrieve)
        print(evaluate.format_run(run) + f"\nsaved as {run['id']}")
        if args.compare:
            for qid, was, now in evaluate.compare_runs(evaluate.load_run(mem, args.compare), run):
                print(f"  {qid}: {was} -> {now}")
    print(evaluate.format_checks(evaluate.write_checks(mem), evaluate.maintenance_counts(mem)))
    return 0

