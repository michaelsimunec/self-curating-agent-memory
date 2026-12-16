import unittest

from agentmemory import batch
from tests.helpers import MemoryCase, fact


class BatchTests(MemoryCase):
    def test_messages_inside_the_window_share_one_call(self):
        self.llm.on("sketch", facts=[fact("likes", "sketching")]).on("ink", facts=[fact("likes", "ink")])
        self.say("I sketch daily", minutes=0)
        self.say("and I use ink", minutes=2)
        self.assertEqual(self.llm.count("extract"), 0)  # not due yet
        self.clock.advance(minutes=10)
        self.settle()
        self.assertEqual(self.llm.count("extract"), 1)
        self.assertEqual({f.object for f in self.live("likes")}, {"sketching", "ink"})

    def test_a_gap_longer_than_the_window_starts_a_new_batch(self):
        self.mem.llm = None
        self.say("one", minutes=0)
        self.say("two", minutes=30)
        self.assertEqual([len(b) for b in batch.queued_batches(self.mem)], [1, 1])

    def test_a_full_batch_is_due_at_once(self):
        for n in range(self.mem.cfg.batch_max):
            self.say(f"message {n}", minutes=0.1)
        self.assertEqual(self.llm.count("extract"), 1)
        self.assertEqual(batch.queued_count(self.mem), 0)

    def test_sessions_are_batched_apart(self):
        self.say("from the phone", minutes=0, surface="phone")
        self.say("from the desk", minutes=0.1, surface="desk")
        self.assertEqual(len(batch.queued_batches(self.mem)), 2)

    def test_flush_on_demand_runs_batches_serially(self):
        self.mem.llm = None
        self.say("a", minutes=0, surface="s1")
        self.say("b", minutes=0.1, surface="s2")
        self.mem.llm = self.llm
        result = self.settle()
        self.assertEqual(len(result.batches), 2)
        self.assertEqual(self.llm.count("extract"), 2)

    def test_one_failed_batch_is_reported_and_the_next_still_runs(self):
        self.llm.on("broken", bad_first=1).on("fine", facts=[fact("likes", "ink")])
        self.say("broken one", minutes=0, surface="s1")
        self.say("fine one", minutes=0.1, surface="s2")
        result = self.settle()
        self.assertEqual(len(result.errors), 1)
        self.assertEqual([f.object for f in self.live("likes")], ["ink"])
        self.assertEqual(self.mem.store.item("m-0001")["status"], "queued")
        self.assertEqual(len(self.mem.pages.journal_lines(self.mem.day())), 1)

    def test_a_failed_batch_writes_nothing_and_succeeds_on_retry(self):
        self.llm.on("move", bad_first=1, facts=[fact("lives_in", "Millbrook")])
        self.say("I will move soon", minutes=0)
        self.assertEqual(len(self.settle().errors), 1)
        self.assertEqual(self.mem.store.facts(), [])
        self.assertEqual(self.mem.pages.journal_days(), [])
        self.assertEqual(len(self.settle().errors), 0)
        self.assertEqual(self.live("lives_in")[0].object, "Millbrook")

    def test_without_a_model_items_stay_queued(self):
        self.mem.llm = None
        self.say("hello", minutes=0)
        self.assertEqual(self.settle().errors, ["no model is configured"])
        self.assertEqual(batch.queued_count(self.mem), 1)


if __name__ == "__main__":
    unittest.main()
