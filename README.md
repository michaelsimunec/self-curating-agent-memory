# self-curating-agent-memory

[![tests](https://github.com/michaelsimunec/self-curating-agent-memory/actions/workflows/tests.yml/badge.svg)](https://github.com/michaelsimunec/self-curating-agent-memory/actions/workflows/tests.yml) ![python](https://img.shields.io/badge/python-3.11%2B-blue) ![licence](https://img.shields.io/badge/licence-MIT-green) ![dependencies](https://img.shields.io/badge/dependencies-none-lightgrey) ![no API key](https://img.shields.io/badge/API%20key-not%20needed-lightgrey)

A small Python library and command line that gives an AI assistant a long-term memory about one person. It turns conversations into short facts that each name their source, keeps those facts tidy without ever deleting one, asks the person when it is unsure, and hands the assistant a size-limited slice of memory for each new message. The memory is a folder of Markdown pages that a person can read and edit, with a SQLite file beside it that indexes the pages and can be rebuilt from them at any time.

The repository ships no real data and no results. Everything runs on an invented freelance illustrator and two weeks of invented messages, with a scripted stand-in for the model, so the demo needs no network and no key. The numbers in `examples/demo-output.txt` come from that invented data and that stand-in, and they say nothing about how the library performs on real conversations.

A few lines from the demo (invented messages, stand-in model, fake clock):

```
Nov 09 09:20 [m-0013] We moved last weekend, I'm now in Millbrook.
Nov 09 09:22 [m-0014] The Birchwood sketches are done.
    batch m-0013,m-0014: added 1, superseded 1
Nov 11 10:00 [m-0015] I raised my rate, I charge 75 an hour now.
    batch m-0015: contradiction 1

#4  [entity_link] Who is "Maya"? Candidates: person/maya-chen (Maya Chen), person/maya-okafor (Maya Okafor). Answer an id or none.
#6  [contradiction] hourly_rate for user: memory has "60", a newer value is "75". Answer old or new.

identity.md after the move:
- was lives_in: Harbourview until 2026-11-10 (src m-0001; conf 0.80; seen 1; ...; by 14) {f2}
- lives_in: Millbrook (src m-0013; conf 0.90; seen 1; ...) {f14}
```

## Why it exists

An assistant that only sees the current chat forgets the person between sessions. The usual fix is to store what the person said and search it later, which works until the facts change. A person moves house, changes a price, or mentions a second "Maya", and a store that only adds text will then offer the assistant two answers with no way to tell which one is current, where it came from, or who decided.

This was built to keep memory that stays correct as it grows. Nothing is ever deleted: a replaced value is marked as replaced and stays on the page as history. Every fact names the message it came from, and a fact with no source is stored as "manual" at low confidence and asked about first. When two values disagree and the person did not say that something changed, the memory does not guess. It keeps the old value live, raises a question, and waits for the person to settle it. Because of this, the human is the authority on contested facts, and every change the human makes is logged and can be undone.

## How it works

```mermaid
---
config:
  flowchart:
    wrappingWidth: 300
---
flowchart TB
    MSG(["New message"]) ==> EX["Extract facts, resolve names"]
    EX ==> RULES{{"Fact rules: confirm, add, supersede or ask"}}
    RULES ==> PAGES[("Markdown pages + SQLite index")]
    RULES -->|values disagree| Q{{"Question for the person"}}
    Q --> ANS["Person answers: applied, logged, undoable"]
    ANS --> PAGES
    PAGES -.->|nightly and weekly| NIGHT["Curate, dedupe, decay, audit"]
    NIGHT -.->|problems become questions| Q
    PAGES ==> REC{{"Budgeted recall"}}
    REC ==> OUT(["Agent prompt, every line sourced"])

    classDef key stroke:#0969da,stroke-width:3px
    classDef out fill:#1a7f37,stroke:#1a7f37,color:#ffffff
    class RULES,REC key
    class OUT out
```

Each message goes through these stages. The model proposes and the code decides: every size, limit and threshold is plain code, set in one `Config` object.

1. Extract. Messages from one session that arrive within a short window (and up to a maximum count) are extracted together, with one model call per batch. The call is given the tag vocabulary, recent human corrections and the names already known, and it returns one JSON object: a trivial flag, mentions, facts (each with an explicit-change flag) and tags. The first brace block is taken, validated, and missing optional fields get defaults. A malformed reply raises a clear error, writes nothing, and leaves the items queued for the next flush. One failed batch is reported and does not stop the others.
2. Resolve. A mentioned name links to an entity by exact name or alias, or by a single close match. Several close matches raise an `entity_link` question, and clearly separated matches link to the best one at reduced confidence. With no match, a person or a project becomes a proposed entity on the first mention (with an `entity_create` question), and other kinds wait for a repeat mention.
3. Write. A fact goes through fixed rules. The same live fact again only raises evidence and refreshes the confirmed date. A multi-valued predicate (likes, uses) is added alongside, and so is a predicate outside the single-valued list that repeats in one batch (two pets). A single-valued predicate that repeats in one batch with different values writes the first and raises a question for the second. A different value on a single-valued predicate, without an explicit change, is not written: it becomes a `contradiction` question and the old fact stays live. An explicit change inserts the new fact, supersedes the old one, and rewrites the old page line with a "was" marker and an "until" date, so a page never shows two current values. A fact about someone the memory cannot place goes to that day's journal only.
4. Curate. Each night, for every owed day within a bounded look-back, one journal line is appended per message not already referenced, so running it twice adds nothing. With a model and under a call cap, it also asks for a short day summary with message citations. Citations are mapped to real message ids and out-of-range ones are dropped, person lines for unknown names are dropped, and duplicate insights are not added again. A malformed reply leaves the day to be retried the next night.
5. Dedupe. Live facts that are equal on subject, predicate and normalised object fold into the oldest. It gains their evidence and a small capped confidence bump, and the others are superseded by it.
6. Decay. A fact seen only once and never confirmed loses a small confidence step per long period, down to a floor, and is never deleted. The steps already applied are recorded on the fact, so a night never counts twice, and a fact seen more than once does not decay.
7. Audit. Each week, deterministic checks turn problems into questions with stable keys: contradictions on a fixed list of single-valued predicates (the newest value proposed as the winner), likely duplicate entities, orphans, tags used once, and old once-seen facts. A key that is already open or was dismissed recently is skipped, a fact in a contradiction is not also asked about as stale, and one audit raises at most a configurable number of questions per kind.
8. Questions. Each question kind has a defined answer: link an id or none, accept or archive a proposed entity, pick a tag, choose the old or the new value, merge or keep apart, archive or keep, retag, confirm or retire. Answering "old" to a contradiction keeps the oldest live value and supersedes every newer conflicting one. Every answer is applied, logged with before, after and actor, and can be undone, including a supersede, an archive and a merge.
9. Recall. For a message, the always-loaded pages (identity, preferences, index) come first, then ranked candidates: page hits, message hits, the newest facts of matched entities (fewer when a summary exists), one hop of neighbours at a lower score, and recent journal lines weighted by recency and word match. They are filled greedily into an estimated token budget, and retrieval keeps a minimum share even when the always-loaded pages are large. Over budget, an optional model reranker orders the candidates, and an unparseable reply keeps the original order. Every line shows its source, and unconfirmed entities are labelled.

Entities with more live facts than recall shows also get a short "current picture" summary from their newest facts. It is derived text, never a source of facts, and recall treats it that way.

## Evaluating it

Adding memory to an assistant is easy to do and hard to judge, because an answer that reads well to the person who built it proves very little. Two kinds of check are built in, and neither claims a result of its own.

The recall test uses an answer key: questions, each with terms copied from an answer a person approved. A run puts every question through recall under the normal token budget and records whether the recalled text holds all of the terms (had), some of them (partly) or none (missed), and notes when the always-loaded pages alone were enough. Runs are saved under `evals/` and can be repeated and compared. A question with no approved terms, such as one added for a new strategy that nobody has judged yet, shows as unjudged and not as a miss. When the model cannot name the terms, numbers and capitalised words are used instead. Because the check is on terms, it cannot tell a stale value from a current one, which is why the write checks exist.

To compare against another memory approach, give the same key to any function from a question to the text it would hand the assistant. The built-in `--baseline` is a plain full-text search over the raw messages, and the demo runs both on the same key.

| Write check | What it measures |
|---|---|
| duplicate rate | live facts that repeat another live fact, as a share of live facts |
| supersede correctness | replaced facts whose page line reads "was" and whose replacement matches the same subject and predicate |
| single-valued with two current values | single-valued predicates whose page shows more than one current value |
| questions per 100 messages | how often the memory had to ask |
| facts with a source | share of facts that name a message |
| human override share | answers that went against what the memory proposed |

Maintenance counts (facts folded, facts decayed, summaries written against summaries due) are kept alongside.

## Safety rules

- Credentials (including short passwords after "password is", "=" or ":"), keys, tokens, payment card numbers and government numbers (including nine digits with no separators) are never stored, even when asked. A message that contains one is kept only as a refusal note, and a fact that contains one is dropped and noted in the journal.
- Sensitive-category data (health, religion, orientation, politics and similar) is stored only when the person explicitly asks (a message with "remember", "keep in mind", "please note" or "make a note"). Otherwise the fact is dropped, and the message that held it is redacted: its text is replaced by a placeholder in the database, the search index and the journal, and the journal notes only that a fact was refused and why. The same redaction applies to a fact that holds a secret. The raw text is not kept anywhere in the pages or the index.
- A fact with no source message is stored as "manual" at low confidence and is asked about first.
- New entities and contested changes need a human answer. Only an explicit change may supersede a value without asking.
- Nothing is deleted. A retired value stays on the page as a "was" line, and every structural change is logged and can be undone.
- Messages and model replies are untrusted. Prompts say that message text is data, replies are parsed and checked before use, and item text is capped.

## Layout

```
agentmemory/
  config.py      every number in one Config, plus the real and the fake clock
  model.py       llm(system, prompt) -> str through claude -p with tools off, JSON parsing
  store.py       the SQLite index: FTS5 search with a LIKE fallback
  files.py       the Markdown pages and the fact line format
  sync.py        index upkeep, index.md, and the rebuild from the pages
  extract.py     stage 1: batch of messages to mentions, facts and tags
  batch.py       intake, batching, flush, failure isolation
  resolve.py     stage 2: names to entities
  write.py       stage 3: the fact rules, tags, journal lines
  facts.py       insert, supersede, retire and restore primitives
  curate.py      stages 4 to 6: curator, dedupe, decay, the nightly pass
  audit.py       stage 7: the weekly audit
  questions.py   stage 8: asking, answering, the change log and undo
  summaries.py   entity summaries
  recall.py      stage 9: budgeted recall and reranking
  repair.py      finds replaced facts whose page line still reads as current
  safety.py      what is refused
  evaluate.py    the answer-key test, the write checks, the raw-message baseline
  stub.py        a rule-based stand-in for --stub
  testing.py     a scripted stand-in model for tests and the demo
  cli.py         the command line
examples/        the demo, its answer key, its pages and its transcript
tests/           unit tests, no network and no model
```

## Setup

You need Python 3.11 or newer. There is nothing to install with pip: the library uses only the standard library, and SQLite's FTS5 where it is built in (a LIKE search takes over where it is not).

For real use you also need [Claude Code](https://docs.claude.com/en/docs/claude-code), signed in. Every model call goes through one function, `llm(system, prompt) -> str`, which runs `claude -p` with every tool turned off. A library user can pass any function with that shape instead.

## Use

The demo runs two weeks of invented messages through the memory, asks the invented person the questions it raises, runs the nightly and weekly passes, and shows recall and an evaluation run before and after:

```
python3 examples/demo.py
```

It rewrites `examples/demo-output/` (the Markdown pages, plus a local `memory.db` and saved `evals/` that git ignores) and `examples/demo-output.txt` (the transcript) each time it runs. Run it once before the `eval` command below, which reads the database it writes. `python3 -m agentmemory demo` does the same, and options after `demo` go to the script.

The command line works on a memory folder, `./memory` by default. `--stub` swaps in a small rule-based stand-in so the commands can be tried without a model; without it, they call `claude -p`.

```
python3 -m agentmemory --home memory --stub init
python3 -m agentmemory --home memory --stub ingest "I moved to Millbrook last week"
python3 -m agentmemory --home memory --stub flush                  extract every queued batch now
python3 -m agentmemory --home memory --stub recall "where do I live"
python3 -m agentmemory --home memory questions                     open questions
python3 -m agentmemory --home memory answer 3 new                  settle one
python3 -m agentmemory --home memory undo 2                        undo a logged change
python3 -m agentmemory --home memory remember user has_studio_day Thursday   a fact with no source
python3 -m agentmemory --home memory curate                        the nightly pass
python3 -m agentmemory --home memory audit                         the weekly audit
python3 -m agentmemory --home memory repair [--apply]              dry run unless --apply
python3 -m agentmemory --home memory rebuild                       rebuild the index from the pages
python3 -m agentmemory --home examples/demo-output eval --key examples/answer_key.json [--baseline]
```

`eval` runs the recall test and then the write checks. Run against `examples/demo-output` after the demo, it reports on the invented demo data. On a fresh clone, `rebuild` restores the index from the committed pages, but not the questions and the change log, so the write checks need the demo run first. `--now` pretends it is another time and `--timezone` sets the zone days are counted in.

From Python:

```python
from agentmemory import open_memory, batch, questions
from agentmemory.model import claude_llm
from agentmemory.recall import recall

mem = open_memory("memory", llm=claude_llm)
batch.ingest(mem, "I moved to Millbrook last week")
batch.flush(mem)
print(recall(mem, "where do I live").text)
```

## Tests

```
python3 -m unittest -v
```

The tests use a scripted stand-in model and a fake clock, and cover each stage: extraction parsing and malformed replies, batching and failure isolation, entity resolution, every fact rule (confirm, multi-valued, contradiction, explicit change with its "was" line, source-less facts), tags and corrections, the curator's idempotence and retry, dedupe sums, decay once and at the floor, audit key skipping, answering and undo round trips, summaries, recall budgets and skip rules, reranking, safety refusals, the index rebuild, the command line, and the demo itself. Nothing in them touches the network.

## Notes

- The Markdown pages are the truth and the database is an index. `rebuild` restores entities, facts, messages (as the truncated journal lines) and search from the pages. Questions, the change log, corrections, insights and the message-to-entity links live only in the database, so deleting the file loses those.
- A batch that fails part way through writing is retried whole, so a fact it had already written is counted as seen again.
- The batch window, decay step and floor, caps, budget shares and thresholds are choices made for this repository, not tuned values. All of them are fields of `Config`.
- Entity matching uses plain string similarity, and first names are matched to full names only for people. It is meant to ask when unsure and not to resolve everything.
- The recall budget is an estimate (characters divided by four), not a tokenizer count.
- It is built for one person's memory. There is no multi-user separation and no network code.
- The demo's messages, names, rates and dates are invented, and the model in it is a scripted stand-in.

## Licence

MIT
