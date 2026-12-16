import json
import unittest

from agentmemory import curate
from agentmemory import facts as fx
from tests.helpers import MemoryCase, fact


def summary_reply(**over):
    data = {"summary": "A quiet day of drawing.", "citations": [1, 9],
            "people": [{"name": "Maya Chen", "line": "Printed the zines.", "citations": [1]},
                       {"name": "Ghost Person", "line": "Never met.", "citations": [1]}],
            "insights": ["Back up the files", "back up the files", "Send the invoice"]}
    data.update(over)
    return json.dumps(data)


class CuratorTests(MemoryCase):
    def setUp(self):
        super().setUp()
        self.send("I sketched all day", mentions=[{"name": "Maya Chen", "kind": "person"}],
                  facts=[fact("likes", "sketching")])
        self.day = self.mem.day()
        self.days(1)

    def lose_journal(self):
        self.mem.pages.path(f"journal/{self.day}.md").unlink()

    def test_missing_journal_lines_are_added_once(self):
        self.mem.llm = None
        self.lose_journal()
        self.assertEqual(curate.curate(self.mem).lines_added, 1)
        self.assertEqual(curate.curate(self.mem).lines_added, 0)
        lines = self.mem.pages.journal_lines(self.day)
        self.assertEqual(len([ln for ln in lines if "[m-0001]" in ln]), 1)

    def test_an_already_referenced_item_gets_no_second_line(self):
        self.mem.llm = None
        self.assertEqual(curate.curate(self.mem).lines_added, 0)

    def test_without_a_model_only_the_deterministic_pass_runs(self):
        self.mem.llm = None
        r = curate.curate(self.mem)
        self.assertEqual((r.summaries, r.failed_days), (0, []))
        self.assertEqual(self.mem.store.get_kv("curated_through"), "2026-11-02")

    def test_summary_citations_map_to_real_ids_and_bad_ones_are_dropped(self):
        self.llm.day_summary = summary_reply()
        r = curate.curate(self.mem)
        text = self.page(f"journal/{self.day}.md")
        self.assertIn("- summary: A quiet day of drawing. [m-0001]", text)
        self.assertNotIn("m-0009", text)
        self.assertEqual(r.summaries, 1)

    def test_person_lines_for_unknown_names_are_dropped(self):
        self.llm.day_summary = summary_reply()
        curate.curate(self.mem)
        text = self.page(f"journal/{self.day}.md")
        self.assertIn("about Maya Chen: Printed the zines.", text)
        self.assertNotIn("Ghost Person", text)

    def test_duplicate_insights_are_not_added_again(self):
        self.llm.day_summary = summary_reply()
        curate.curate(self.mem)
        texts = [r["text"] for r in self.mem.store.all("SELECT text FROM insights")]
        self.assertEqual(texts, ["Back up the files", "Send the invoice"])
        self.assertIn("[open] Send the invoice", self.page("insights.md"))

    def test_insights_are_capped(self):
        self.llm.day_summary = summary_reply(insights=["a one", "b two", "c three", "d four", "e five"])
        curate.curate(self.mem)
        self.assertEqual(self.mem.store.one("SELECT COUNT(*) AS n FROM insights")["n"], self.mem.cfg.max_insights)

    def test_a_summarised_day_is_skipped_on_the_next_night(self):
        self.llm.day_summary = summary_reply()
        curate.curate(self.mem)
        self.days(1)
        curate.curate(self.mem)
        self.assertEqual(self.llm.count("day-summary"), 1)

    def test_a_malformed_summary_leaves_the_day_to_retry_next_night(self):
        self.llm.day_summary = "I cannot do that"
        r = curate.curate(self.mem)
        self.assertEqual(r.failed_days, [self.day])
        self.assertNotIn("- summary:", self.page(f"journal/{self.day}.md"))
        self.assertEqual(self.mem.store.get_kv("curated_through"), "2026-11-01")  # stops before the failed day
        self.days(1)
        self.llm.day_summary = summary_reply()
        self.assertEqual(curate.curate(self.mem).summaries, 1)
        self.assertIn("- summary:", self.page(f"journal/{self.day}.md"))

    def test_the_call_cap_leaves_the_rest_for_later(self):
        self.mem.cfg = self.mem.cfg.with_(curator_call_cap=1)
        self.llm.on("second day note", facts=[fact("likes", "ink")])
        self.say("second day note")
        self.settle()
        self.days(1)
        self.llm.day_summary = summary_reply(people=[], insights=[])
        r = curate.curate(self.mem)
        self.assertEqual(r.summaries, 1)
        self.assertEqual(self.llm.count("day-summary"), 1)
        curate.curate(self.mem)
        self.assertEqual(self.llm.count("day-summary"), 2)

    def test_look_back_is_bounded(self):
        self.days(30)
        self.assertLessEqual(len(curate.owed_days(self.mem)), self.mem.cfg.curator_lookback_days)


class DedupeTests(MemoryCase):
    def add(self, obj, evidence, conf):
        self.mem.ensure_user()
        f = fx.insert_fact(self.mem, "user", "uses", obj, conf, "m-0001")
        f.evidence = evidence
        fx.update_fact(self.mem, f)
        return f

    def test_duplicates_fold_into_the_oldest_with_summed_evidence_and_a_capped_bump(self):
        a, b, c = self.add("Procreate", 2, 0.6), self.add("procreate ", 3, 0.9), self.add("Procreate", 1, 0.5)
        self.assertEqual(curate.dedupe(self.mem), 2)
        keep = self.mem.store.fact(a.id)
        self.assertEqual((keep.evidence, keep.confidence), (6, 0.93))
        for other in (b, c):
            self.assertEqual(self.mem.store.fact(other.id).superseded_by, a.id)
        page = self.page("identity.md")
        self.assertEqual(page.count("- uses: Procreate"), 1)
        self.assertEqual(page.count("- was uses:"), 2)

    def test_bump_is_small_when_confidence_is_low(self):
        a, _ = self.add("Krita", 1, 0.4), self.add("Krita", 1, 0.4)
        curate.dedupe(self.mem)
        self.assertAlmostEqual(self.mem.store.fact(a.id).confidence, 0.4 + self.mem.cfg.dedupe_bump)

    def test_distinct_facts_are_left_alone_and_the_count_is_recorded(self):
        self.add("Krita", 1, 0.5)
        self.add("Procreate", 1, 0.5)
        self.assertEqual(curate.dedupe(self.mem), 0)
        self.assertEqual(len(self.mem.store.facts()), 2)
        self.add("Krita", 1, 0.5)
        curate.dedupe(self.mem)
        self.assertEqual(self.mem.store.get_kv("count:folded"), "1")


class DecayTests(MemoryCase):
    def setUp(self):
        super().setUp()
        self.send("I use Krita", facts=[fact("uses", "Krita", confidence=0.8)])
        self.f = lambda: self.mem.store.fact(1)

    def test_a_once_seen_fact_loses_one_step_per_period(self):
        self.days(self.mem.cfg.decay_period_days)
        self.assertEqual(curate.decay(self.mem), 1)
        self.assertAlmostEqual(self.f().confidence, 0.8 - self.mem.cfg.decay_step)
        self.days(self.mem.cfg.decay_period_days)
        curate.decay(self.mem)
        self.assertAlmostEqual(self.f().confidence, 0.8 - 2 * self.mem.cfg.decay_step)

    def test_a_night_never_counts_twice(self):
        self.days(self.mem.cfg.decay_period_days)
        curate.decay(self.mem)
        value = self.f().confidence
        self.assertEqual(curate.decay(self.mem), 0)
        curate.decay(self.mem)
        self.assertEqual(self.f().confidence, value)
        self.assertEqual(self.f().decay_steps, 1)

    def test_no_decay_before_the_first_period(self):
        self.days(self.mem.cfg.decay_period_days - 1)
        self.assertEqual(curate.decay(self.mem), 0)

    def test_decay_stops_at_the_floor_and_never_deletes(self):
        self.days(2000)
        curate.decay(self.mem)
        f = self.f()
        self.assertEqual(f.confidence, self.mem.cfg.decay_floor)
        self.assertTrue(f.live)
        self.assertIn("uses: Krita", self.page("identity.md"))

    def test_a_fact_seen_more_than_once_does_not_decay(self):
        self.send("I use Krita still", facts=[fact("uses", "Krita")])
        self.days(200)
        self.assertEqual(curate.decay(self.mem), 0)

    def test_the_decayed_count_is_recorded(self):
        self.days(self.mem.cfg.decay_period_days)
        curate.decay(self.mem)
        self.assertEqual(self.mem.store.get_kv("count:decayed"), "1")


if __name__ == "__main__":
    unittest.main()
