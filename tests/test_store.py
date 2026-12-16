import unittest

from agentmemory import open_memory, sync
from agentmemory import facts as fx
from agentmemory.config import Config
from agentmemory.store import Store
from tests.helpers import MemoryCase, fact


class SearchTests(unittest.TestCase):
    def check(self, use_fts):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            st = Store(f"{d}/x.db", use_fts=use_fts)
            st.index_doc("item", "a", "Printing zines with Maya at the co-op")
            st.index_doc("item", "b", "Gouache on cold-press paper")
            st.index_doc("page", "a", "Printing page")
            hits = [k for k, _ in st.search("item", "zines printing")]
            self.assertEqual(hits, ["a"])
            self.assertEqual([k for k, _ in st.search("item", "gouache paper")], ["b"])
            self.assertEqual(st.search("item", "the and of"), [])
            st.index_doc("item", "a", "Rewritten text")
            self.assertEqual(st.search("item", "zines"), [])
            self.assertEqual(st.fts, use_fts)
            st.close()

    def test_fts5(self):
        self.check(True)

    def test_like_fallback(self):
        self.check(False)


class FallbackMemoryTests(MemoryCase):
    use_fts = False

    def test_recall_works_on_the_like_fallback(self):
        from agentmemory.recall import recall
        self.send("I love gouache paint", facts=[fact("likes", "gouache")])
        self.assertFalse(self.mem.store.fts)
        self.assertIn("item:m-0001", [c.id for c in recall(self.mem, "gouache").chosen])


class RebuildTests(MemoryCase):
    def build(self):
        self.send("home", facts=[fact("lives_in", "Harbourview")])
        self.send("I love gouache", facts=[fact("likes", "gouache")])
        self.send("Coffee with Maya Chen", mentions=[{"name": "Maya Chen", "kind": "person"}],
                  facts=[fact("works_at", "the print co-op", subject="Maya Chen")])
        self.days(3)
        self.send("moved", facts=[fact("lives_in", "Millbrook", explicit_change=True)])

    def shape(self):
        facts = [(f.id, f.subject, f.predicate, f.object, f.evidence, f.confidence, f.source, f.valid_to is None, f.superseded_by)
                 for f in self.mem.store.facts(live_only=False)]
        ents = [(e.id, e.kind, e.name, tuple(e.aliases), e.status, e.evidence) for e in self.mem.store.entities(True)]
        return facts, ents

    def test_dropping_the_index_and_rebuilding_restores_it_from_the_pages(self):
        self.build()
        before = self.shape()
        for table in ("entities", "facts", "docs", "items"):
            self.mem.store.run(f"DELETE FROM {table}")
        counts = sync.rebuild(self.mem)
        self.assertEqual(self.shape(), before)
        self.assertEqual((counts["entities"], counts["facts"]), (len(before[1]), len(before[0])))
        self.assertEqual(counts["items"], 4)
        self.assertEqual(self.mem.store.item("m-0002")["text"], "I love gouache")

    def test_a_rebuild_keeps_the_working_state_and_search_still_works(self):
        self.build()
        qs = self.mem.store.all("SELECT * FROM questions")
        sync.rebuild(self.mem)
        self.assertEqual(len(self.mem.store.all("SELECT * FROM questions")), len(qs))
        self.assertTrue(self.mem.store.search("page", "Millbrook"))
        self.assertTrue(self.mem.store.search("item", "gouache"))

    def test_a_deleted_database_file_is_rebuilt_from_the_pages(self):
        import os
        self.build()
        before = self.shape()[0]
        self.mem.close()
        os.remove(f"{self.dir}/memory.db")
        self.mem = open_memory(self.dir, Config(user_name="Tessa Marlow"), llm=self.llm, clock=self.clock)
        sync.rebuild(self.mem)
        self.assertEqual(self.shape()[0], before)

    def test_decayed_steps_survive_a_rebuild(self):
        from agentmemory import curate
        self.send("tool", facts=[fact("uses", "Krita", confidence=0.8)])
        self.days(self.mem.cfg.decay_period_days)
        curate.decay(self.mem)
        sync.rebuild(self.mem)
        f = [f for f in self.mem.store.facts() if f.predicate == "uses"][0]
        self.assertEqual(f.decay_steps, 1)
        self.assertEqual(curate.decay(self.mem), 0)


class PageFormatTests(MemoryCase):
    def test_a_fact_line_round_trips(self):
        from agentmemory import files
        f = fx.insert_fact(self.mem, "user", "likes", "paint (oil) until Friday", 0.65, None)
        line = files.fact_line(f)
        parsed = files.parse_fact_line(line)
        self.assertEqual((parsed["object"], parsed["source"], parsed["confidence"]), ("paint (oil) until Friday", None, 0.65))
        f.valid_to = "2026-11-09T00:00:00"
        f.superseded_by = 7
        parsed = files.parse_fact_line(files.fact_line(f))
        self.assertEqual((parsed["was"], parsed["until"], parsed["by"], parsed["object"]), (True, "2026-11-09", 7, "paint (oil) until Friday"))

    def test_saving_the_same_answer_twice_puts_the_dated_update_on_top(self):
        pages = self.mem.pages
        rel = pages.save_answer("Day rate", "It is 400.", ["m-1"], "2026-11-03")
        pages.save_answer("Day rate", "It is now 450.", ["m-9"], "2026-11-20")
        text = pages.read(rel)
        self.assertLess(text.index("It is now 450."), text.index("It is 400."))
        self.assertLess(text.index("## 2026-11-20"), text.index("## 2026-11-03"))
        self.assertEqual(text.count("# Day rate"), 1)
        self.assertIn("Sources: m-9", text)


if __name__ == "__main__":
    unittest.main()
