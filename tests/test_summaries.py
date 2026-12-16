import unittest

from agentmemory import facts as fx
from agentmemory import summaries
from agentmemory.resolve import create_entity
from tests.helpers import MemoryCase


class SummaryTests(MemoryCase):
    def setUp(self):
        super().setUp()
        self.e = create_entity(self.mem, "Birchwood Picture Book", "project", None)
        self.add(6)
        self.llm.entity_summary = "A picture book in progress [2]. It is due soon (lines 1-3)."

    def add(self, n, start=0):
        for i in range(start, start + n):
            fx.insert_fact(self.mem, self.e.id, "note", f"detail {i}", 0.7, "m-0001")

    def test_a_missing_summary_is_written_with_a_fingerprint_header(self):
        r = summaries.summarise(self.mem)
        self.assertEqual((r.due, r.written, r.failed), (1, 1, 0))
        head, text = self.mem.pages.read_summary(self.e.id)
        self.assertEqual((head["facts"], head["newest"], head["date"]), ("6", "6", self.mem.day()))
        self.assertEqual(text, "A picture book in progress. It is due soon.")

    def test_stray_line_numbers_are_stripped(self):
        self.assertEqual(summaries.clean("Good [3] work (line 4) here, see lines 2-5."), "Good work here, see.")

    def test_the_user_and_small_entities_get_no_summary(self):
        small = create_entity(self.mem, "Small", "project", None)
        fx.insert_fact(self.mem, small.id, "note", "one", 0.7, "m-0001")
        self.mem.ensure_user()
        for i in range(8):
            fx.insert_fact(self.mem, "user", "note", f"u{i}", 0.7, "m-0001")
        summaries.summarise(self.mem)
        self.assertIsNone(self.mem.pages.read_summary(small.id))
        self.assertIsNone(self.mem.pages.read_summary("user"))

    def test_a_current_summary_is_left_alone(self):
        summaries.summarise(self.mem)
        self.assertEqual(summaries.summarise(self.mem).due, 0)
        self.assertEqual(self.llm.count("entity-summary"), 1)

    def test_enough_new_facts_trigger_a_refresh(self):
        summaries.summarise(self.mem)
        self.add(self.mem.cfg.summary_new_facts, start=6)
        self.assertEqual(summaries.summarise(self.mem).written, 1)
        self.assertEqual(self.mem.pages.read_summary(self.e.id)[0]["facts"], "9")

    def test_enough_days_trigger_a_refresh(self):
        summaries.summarise(self.mem)
        self.days(self.mem.cfg.summary_refresh_days)
        self.assertEqual(summaries.summarise(self.mem).written, 1)

    def test_the_nightly_cap_limits_how_many_are_written(self):
        for name in ("Alpha", "Beta", "Gamma"):
            other = create_entity(self.mem, name + " Project", "project", None)
            for i in range(6):
                fx.insert_fact(self.mem, other.id, "note", f"x{i}", 0.7, "m-0001")
        r = summaries.summarise(self.mem)
        self.assertEqual((r.due, r.written), (4, self.mem.cfg.summary_cap))
        self.assertEqual(self.mem.store.get_kv("count:summaries_due"), "4")
        self.assertEqual(self.mem.store.get_kv("count:summaries_written"), str(self.mem.cfg.summary_cap))

    def test_a_model_failure_is_counted_and_nothing_is_written(self):
        self.llm.fail_tasks.add("entity-summary")
        r = summaries.summarise(self.mem)
        self.assertEqual((r.failed, r.written), (1, 0))
        self.assertIsNone(self.mem.pages.read_summary(self.e.id))

    def test_an_empty_reply_counts_as_a_failure(self):
        self.llm.entity_summary = "  [1]  "
        self.assertEqual(summaries.summarise(self.mem).failed, 1)


if __name__ == "__main__":
    unittest.main()
