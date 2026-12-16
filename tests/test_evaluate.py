import json
import unittest
from pathlib import Path

from agentmemory import curate, evaluate, questions
from agentmemory import facts as fx
from agentmemory.recall import RecallOptions
from tests.helpers import MemoryCase, fact


class JudgeTests(unittest.TestCase):
    def test_had_partly_missed_and_unjudged(self):
        text = "Tessa lives in Millbrook and likes Gouache."
        self.assertEqual(evaluate.judge(text, ["millbrook", "gouache"]), ("had", []))
        self.assertEqual(evaluate.judge(text, ["Millbrook", "Lisbon"]), ("partly", ["Lisbon"]))
        self.assertEqual(evaluate.judge(text, ["Lisbon"]), ("missed", ["Lisbon"]))
        self.assertEqual(evaluate.judge(text, []), ("unjudged", []))

    def test_fallback_terms_are_numbers_and_capitalised_words(self):
        terms = evaluate.fallback_terms("The rate is 75 an hour. Tessa lives in Millbrook since 2026-11-09.")
        self.assertEqual(terms, ["75", "2026-11-09", "Tessa", "Millbrook"])

    def test_terms_come_from_the_model_when_they_are_in_the_answer(self):
        llm = lambda system, prompt: '["Millbrook", "invented term"]'
        self.assertEqual(evaluate.terms_from_answer(llm, "She lives in Millbrook."), ["Millbrook"])

    def test_a_failing_or_useless_model_falls_back(self):
        def broken(system, prompt):
            raise RuntimeError("down")
        self.assertEqual(evaluate.terms_from_answer(broken, "Lives in Millbrook."), ["Lives", "Millbrook"])
        self.assertEqual(evaluate.terms_from_answer(lambda s, p: "no list", "Lives in 42."), ["42", "Lives"])
        self.assertEqual(evaluate.terms_from_answer(None, "Went to Lisbon."), ["Went", "Lisbon"])


class RecallTestTests(MemoryCase):
    def setUp(self):
        super().setUp()
        self.send("I live in Millbrook", facts=[fact("lives_in", "Millbrook")])
        self.send("Coffee with Maya Chen", mentions=[{"name": "Maya Chen", "kind": "person"}],
                  facts=[fact("works_at", "the print co-op", subject="Maya Chen")])
        self.key = [
            {"id": "q1", "question": "Where does the user live?", "terms": ["Millbrook"]},
            {"id": "q2", "question": "Who is Maya Chen?", "terms": ["Maya Chen", "print co-op"]},
            {"id": "q3", "question": "What is Maya Chen's dog called?", "terms": ["Maya Chen", "Biscuit"]},
            {"id": "q4", "question": "What does the user charge?", "terms": ["900"]},
            {"id": "q5", "question": "How is the new strategy answering?", "terms": []},
        ]

    def test_verdicts_cover_had_partly_missed_and_unjudged(self):
        run = evaluate.run_recall_test(self.mem, self.key)
        verdicts = {r["id"]: r["verdict"] for r in run["results"]}
        self.assertEqual(verdicts, {"q1": "had", "q2": "had", "q3": "partly", "q4": "missed", "q5": "unjudged"})
        self.assertEqual(run["counts"], {"had": 2, "partly": 1, "missed": 1, "unjudged": 1})

    def test_always_loaded_pages_alone_are_noted(self):
        run = evaluate.run_recall_test(self.mem, self.key)
        flags = {r["id"]: r["always_only"] for r in run["results"]}
        self.assertTrue(flags["q1"])
        self.assertFalse(flags["q4"])

    def test_runs_are_saved_and_repeatable(self):
        first = evaluate.run_recall_test(self.mem, self.key)
        second = evaluate.run_recall_test(self.mem, self.key)
        self.assertNotEqual(first["id"], second["id"])
        self.assertTrue((Path(self.dir) / "evals" / f"{first['id']}.json").exists())
        self.assertEqual(first["results"], second["results"])
        self.assertEqual(evaluate.load_run(self.mem, first["id"])["counts"], first["counts"])

    def test_a_new_strategy_never_judged_shows_unjudged_not_missed(self):
        base = evaluate.run_recall_test(self.mem, self.key[:2], label="base")
        new = evaluate.run_recall_test(self.mem, self.key, RecallOptions(budget=200), label="tight")
        pairs = {qid: (a, b) for qid, a, b in evaluate.compare_runs(base, new)}
        self.assertEqual(pairs["q5"], ("unjudged", "unjudged"))
        self.assertEqual(pairs["q3"][0], "unjudged")
        self.assertEqual(pairs["q1"][0], "had")

    def test_another_approach_is_judged_by_the_same_key(self):
        raw = evaluate.run_recall_test(self.mem, self.key, label="raw", retrieve=evaluate.raw_messages_baseline(self.mem))
        verdicts = {r["id"]: r["verdict"] for r in raw["results"]}
        self.assertEqual(verdicts["q1"], "had")
        self.assertEqual(verdicts["q5"], "unjudged")
        self.assertFalse(any(r["always_only"] for r in raw["results"]))
        canned = evaluate.run_recall_test(self.mem, self.key, save=False, retrieve=lambda q: "Millbrook, Maya Chen")
        self.assertEqual({r["id"]: r["verdict"] for r in canned["results"]}["q2"], "partly")

    def test_the_run_formats_as_text(self):
        text = evaluate.format_run(evaluate.run_recall_test(self.mem, self.key, save=False))
        self.assertIn("had 2, partly 1, missed 1, unjudged 1", text)
        self.assertIn("(missing: Biscuit)", text)

    def test_load_key_reads_both_shapes(self):
        p = Path(self.dir) / "key.json"
        p.write_text(json.dumps({"questions": self.key}))
        self.assertEqual(len(evaluate.load_key(p)), 5)
        p.write_text(json.dumps(self.key))
        self.assertEqual(len(evaluate.load_key(p)), 5)


class WriteCheckTests(MemoryCase):
    def test_an_empty_memory_reports_nothing_rather_than_zeros(self):
        c = evaluate.write_checks(self.mem)
        self.assertIsNone(c["duplicate_rate"])
        self.assertIsNone(c["supersede_correctness"])
        self.assertIsNone(c["human_override_share"])

    def test_checks_after_a_realistic_run(self):
        self.send("home", facts=[fact("lives_in", "Harbourview")])
        self.send("moved", facts=[fact("lives_in", "Millbrook", explicit_change=True)])
        self.send("rate one", facts=[fact("hourly_rate", "60")])
        self.send("rate two", facts=[fact("hourly_rate", "75")])
        self.mem.ensure_user()
        fx.insert_fact(self.mem, "user", "uses", "Krita", 0.5, None)
        fx.insert_fact(self.mem, "user", "uses", "krita", 0.5, "m-0001")
        c = evaluate.write_checks(self.mem)
        self.assertEqual(c["supersede_correctness"], 1.0)
        self.assertAlmostEqual(c["duplicate_rate"], 1 / 4)
        self.assertEqual(c["single_valued_with_two_current_values"], 0)
        self.assertAlmostEqual(c["facts_with_source"], 4 / 5)
        self.assertGreater(c["questions_per_100_messages"], 0)
        (q,) = [q for q in questions.open_questions(self.mem) if q["kind"] == "contradiction"]
        questions.answer(self.mem, q["id"], "new")
        self.assertEqual(evaluate.write_checks(self.mem)["human_override_share"], 1.0)

    def test_a_replaced_fact_whose_line_still_reads_current_lowers_correctness(self):
        self.send("home", facts=[fact("lives_in", "Harbourview")])
        self.send("moved", facts=[fact("lives_in", "Millbrook", explicit_change=True)])
        old = self.mem.store.fact(1)
        page = self.page("identity.md").replace("- was lives_in: Harbourview until", "- lives_in: Harbourview until")
        self.mem.pages.write("identity.md", page.replace("until " + old.valid_to[:10], "since " + old.valid_to[:10]))
        self.assertEqual(evaluate.write_checks(self.mem)["supersede_correctness"], 0.0)

    def test_maintenance_counts(self):
        self.mem.ensure_user()
        for _ in range(2):
            fx.insert_fact(self.mem, "user", "uses", "Krita", 0.5, "m-0001")
        curate.dedupe(self.mem)
        fx.insert_fact(self.mem, "user", "uses", "Procreate", 0.5, "m-0001")
        self.days(20)
        curate.decay(self.mem)
        counts = evaluate.maintenance_counts(self.mem)
        self.assertEqual((counts["folded"], counts["decayed"]), (1, 1))
        self.assertIn("folded: 1", evaluate.format_checks(evaluate.write_checks(self.mem), counts))


if __name__ == "__main__":
    unittest.main()
