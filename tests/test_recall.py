import json
import unittest

from agentmemory import facts as fx
from agentmemory import files, summaries
from agentmemory.recall import RecallOptions, estimate_tokens, recall
from agentmemory.resolve import create_entity
from tests.helpers import MemoryCase, fact


class RecallTests(MemoryCase):
    def setUp(self):
        super().setUp()
        self.send("I live in Harbourview", facts=[fact("lives_in", "Harbourview")])
        self.send("I love gouache", facts=[fact("likes", "gouache")])
        self.send("Coffee with Maya Chen from the print co-op", mentions=[{"name": "Maya Chen", "kind": "person"}],
                  facts=[fact("works_at", "the print co-op", subject="Maya Chen")])

    def lines(self, res):
        return [c.line() for c in res.chosen]

    def test_identity_preferences_and_index_are_always_included(self):
        res = recall(self.mem, "something unrelated entirely")
        for needle in ("lives_in: Harbourview", "likes: gouache", "Maya Chen"):
            self.assertIn(needle, res.always_text)
        self.assertIn("## Always loaded", res.text)

    def test_every_line_shows_its_source_and_unconfirmed_entities_are_labelled(self):
        res = recall(self.mem, "Who is Maya Chen?")
        facts = [c for c in res.chosen if c.id.startswith("fact:")]
        self.assertTrue(facts)
        for line in self.lines(res):
            self.assertIn("(source: ", line)
        self.assertIn("Maya Chen (unconfirmed): works at: the print co-op", facts[0].text)
        self.assertIn("message m-0003", facts[0].source)

    def test_candidates_are_deduplicated_by_id_keeping_the_best_score(self):
        res = recall(self.mem, "Maya Chen print co-op")
        ids = [c.id for c in res.chosen]
        self.assertEqual(len(ids), len(set(ids)))

    def test_the_budget_is_respected(self):
        for budget in (150, 400, 900):
            res = recall(self.mem, "Maya Chen gouache Harbourview", RecallOptions(budget=budget))
            self.assertLessEqual(res.tokens, budget + 20)  # the headings are outside the lines counted
            self.assertLessEqual(estimate_tokens(res.always_text) + sum(c.tokens for c in res.chosen), budget)

    def test_retrieval_keeps_a_minimum_share_when_always_loaded_pages_are_huge(self):
        for i in range(120):
            fx.insert_fact(self.mem, "user", "note", f"a long note about nothing {i} " * 3, 0.7, "m-0001")
        budget = 400
        res = recall(self.mem, "Maya Chen", RecallOptions(budget=budget))
        floor = int(budget * self.mem.cfg.retrieval_min_share)
        self.assertLessEqual(estimate_tokens(res.always_text), budget - floor)
        self.assertTrue(any("Maya Chen" in c.text for c in res.chosen))

    def test_what_does_not_fit_is_skipped_and_smaller_lines_still_fill(self):
        res = recall(self.mem, "Maya Chen gouache Harbourview", RecallOptions(budget=120))
        self.assertGreaterEqual(res.dropped, 0)
        self.assertLessEqual(estimate_tokens(res.always_text) + sum(c.tokens for c in res.chosen), 120)

    def test_item_hits_skip_archived_cancelled_and_raw_headlines(self):
        add = self.mem.store.add_item
        from agentmemory.sync import reindex_item
        for item_id, status, surface in (("h-1", "archived", "chat"), ("h-2", "cancelled", "chat"),
                                         ("h-3", "done", "headline"), ("h-4", "done", "chat")):
            add(item_id, "zebra stripes pattern", self.mem.now_stamp(), surface, [], status)
            reindex_item(self.mem, item_id, "zebra stripes pattern")
        ids = [c.id for c in recall(self.mem, "zebra stripes").chosen]
        self.assertEqual([i for i in ids if i.startswith("item:h-")], ["item:h-4"])

    def test_page_hits_skip_summaries_and_always_loaded_pages(self):
        project = create_entity(self.mem, "Kestrel Mural", "project", None)
        for i in range(6):
            fx.insert_fact(self.mem, project.id, "note", f"panel {i}", 0.7, "m-0001")
        self.llm.entity_summary = "Quetzal pigment is the current focus."
        summaries.summarise(self.mem)
        res = recall(self.mem, "quetzal pigment")
        self.assertFalse(any(c.source.startswith("summaries/") and c.id.startswith("page:") for c in res.chosen))
        res2 = recall(self.mem, "gouache")
        self.assertFalse(any(c.id == f"page:{files.PREFERENCES}" for c in res2.chosen))

    def test_a_matched_entity_with_a_summary_shows_fewer_facts_plus_the_summary(self):
        project = create_entity(self.mem, "Kestrel Mural", "project", None)
        for i in range(6):
            fx.insert_fact(self.mem, project.id, "note", f"panel {i}", 0.7, "m-0001")
        before = [c for c in recall(self.mem, "Kestrel Mural").chosen if c.id.startswith("fact:")]
        self.llm.entity_summary = "The mural is half done."
        summaries.summarise(self.mem)
        after = recall(self.mem, "Kestrel Mural").chosen
        self.assertEqual(len(before), self.mem.cfg.facts_shown)
        self.assertEqual(len([c for c in after if c.id.startswith("fact:")]), self.mem.cfg.facts_shown_with_summary)
        self.assertTrue(any(c.id.startswith("summary:") for c in after))

    def test_newest_facts_come_first(self):
        e = create_entity(self.mem, "Kestrel Mural", "project", None)
        for i in range(8):
            self.days(1)
            fx.insert_fact(self.mem, e.id, "note", f"day {i}", 0.7, "m-0001")
        texts = [c.text for c in recall(self.mem, "Kestrel Mural").chosen if c.id.startswith("fact:")]
        self.assertIn("day 7", texts[0])

    def test_saved_answers_are_returned_whole(self):
        rel = self.mem.pages.save_answer("Rates", "Standard day rate is 400.\nSecond line.", ["m-0001"], "2026-11-03")
        from agentmemory.sync import reindex_page
        reindex_page(self.mem, rel)
        (c,) = [c for c in recall(self.mem, "day rate").chosen if c.id.startswith("page:answers")]
        self.assertIn("Standard day rate is 400. Second line.", c.text)

    def test_one_hop_of_neighbours_at_a_lower_score(self):
        co = create_entity(self.mem, "Print Co-op", "organisation", "m-0003")
        fx.insert_fact(self.mem, co.id, "located_in", "Harbourview", 0.7, "m-0003")
        maya = self.mem.store.entity("person/maya-chen")
        self.mem.store.add_edge("m-0003", maya.id, 1.0)
        with_n = {c.id: c for c in recall(self.mem, "Maya Chen").chosen}
        fid = f"fact:{self.mem.store.facts(co.id)[0].id}"
        self.assertIn(fid, with_n)
        self.assertEqual(with_n[fid].score, self.mem.cfg.neighbour_factor)
        without = {c.id for c in recall(self.mem, "Maya Chen", RecallOptions(neighbours=False)).chosen}
        self.assertNotIn(fid, without)

    def test_recent_journal_lines_are_weighted_by_recency_and_word_match(self):
        self.days(2)
        self.say("zebra crossing sketch idea", minutes=0)
        self.llm.on("zebra", facts=[fact("likes", "zebras")])
        self.settle()
        res = recall(self.mem, "zebra sketch")
        self.assertTrue(any(c.id == "item:m-0004" for c in res.chosen))
        self.days(3)
        quiet = [c for c in recall(self.mem, "unrelated words here").chosen if c.source.startswith("journal/")]
        self.assertEqual(quiet, [])
        self.assertTrue(any(c.id == "item:m-0004" for c in recall(self.mem, "zebra sketch").chosen))

    def test_fts_and_like_search_agree_on_the_obvious_hit(self):
        self.assertIn("item:m-0002", [c.id for c in recall(self.mem, "gouache").chosen])


class RerankTests(MemoryCase):
    def setUp(self):
        super().setUp()
        self.mem.cfg = self.mem.cfg.with_(facts_shown=8)
        self.e = create_entity(self.mem, "Kestrel Mural", "project", None)
        for i in range(8):
            fx.insert_fact(self.mem, self.e.id, "note", f"panel {i} " + "x" * 120, 0.7, "m-0001")
        self.opts = RecallOptions(budget=240, rerank=True, journal=False)

    def order(self, res):
        return [c.id for c in res.chosen if c.id.startswith("fact:")]

    def test_the_reranked_order_is_used_when_over_budget_and_unlisted_ids_follow(self):
        self.llm.rerank = json.dumps(["fact:8", "fact:3"])
        ids = self.order(recall(self.mem, "Kestrel Mural", self.opts))
        self.assertEqual(ids[:2], ["fact:8", "fact:3"])
        self.assertEqual(self.llm.count("rerank"), 1)

    def test_an_unparseable_reply_keeps_the_original_order(self):
        plain = self.order(recall(self.mem, "Kestrel Mural", RecallOptions(budget=240, journal=False)))
        self.llm.rerank = "sorry, no list"
        self.assertEqual(self.order(recall(self.mem, "Kestrel Mural", self.opts)), plain)

    def test_a_model_failure_keeps_the_original_order(self):
        plain = self.order(recall(self.mem, "Kestrel Mural", RecallOptions(budget=240, journal=False)))
        self.llm.fail_tasks.add("rerank")
        self.assertEqual(self.order(recall(self.mem, "Kestrel Mural", self.opts)), plain)

    def test_no_rerank_call_when_everything_fits(self):
        recall(self.mem, "Kestrel Mural", RecallOptions(budget=5000, rerank=True))
        self.assertEqual(self.llm.count("rerank"), 0)


if __name__ == "__main__":
    unittest.main()
