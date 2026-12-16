import unittest

from agentmemory import audit, curate, questions, repair
from agentmemory import facts as fx
from agentmemory.resolve import create_entity
from tests.helpers import MemoryCase, fact


class ContradictionAnswerTests(MemoryCase):
    def setUp(self):
        super().setUp()
        self.send("rate one", facts=[fact("hourly_rate", "60")])
        self.send("rate two", facts=[fact("hourly_rate", "75")])
        (self.q,) = [q for q in questions.open_questions(self.mem) if q["kind"] == "contradiction"]

    def test_the_old_value_wins(self):
        questions.answer(self.mem, self.q["id"], "old")
        self.assertEqual([f.object for f in self.live("hourly_rate")], ["60"])
        self.assertEqual(self.mem.store.one("SELECT status FROM questions WHERE id=?", (self.q["id"],))["status"], "answered")

    def test_the_new_value_wins_and_the_old_line_is_marked_was(self):
        questions.answer(self.mem, self.q["id"], "new")
        self.assertEqual([f.object for f in self.live("hourly_rate")], ["75"])
        self.assertIn("- was hourly_rate: 60 until", self.page("identity.md"))

    def test_undo_round_trip_restores_the_old_value_and_the_page(self):
        questions.answer(self.mem, self.q["id"], "new")
        change = self.mem.store.one("SELECT id FROM changelog WHERE actor='human'")["id"]
        before = self.page("identity.md")
        questions.undo(self.mem, change)
        self.assertEqual([f.object for f in self.live("hourly_rate")], ["60"])
        page = self.page("identity.md")
        self.assertEqual(page.count("\n- hourly_rate:"), 1)
        self.assertIn("- was hourly_rate: 75", page)
        self.assertNotEqual(before, page)
        with self.assertRaises(ValueError):
            questions.undo(self.mem, change)

    def test_a_closed_question_cannot_be_answered_again(self):
        questions.answer(self.mem, self.q["id"], "old")
        with self.assertRaises(ValueError):
            questions.answer(self.mem, self.q["id"], "new")

    def test_a_bad_answer_leaves_the_question_open(self):
        with self.assertRaises(ValueError):
            questions.answer(self.mem, self.q["id"], "maybe")
        self.assertIn("contradiction", self.open_kinds())


class UndoTests(MemoryCase):
    def test_an_explicit_change_can_be_undone(self):
        self.send("home", facts=[fact("lives_in", "Harbourview")])
        self.send("moved", facts=[fact("lives_in", "Millbrook", explicit_change=True)])
        questions.undo(self.mem, self.mem.store.one("SELECT id FROM changelog WHERE kind='supersede'")["id"])
        self.assertEqual([f.object for f in self.live("lives_in")], ["Harbourview"])

    def test_archiving_an_entity_is_undone_by_restoring_its_status(self):
        e = create_entity(self.mem, "Maya Chen", "person", None)
        (q,) = questions.open_questions(self.mem)
        questions.answer(self.mem, q["id"], "no")
        self.assertEqual(self.mem.store.entity(e.id).status, "archived")
        self.assertNotIn("Maya Chen", self.page("index.md"))
        questions.undo(self.mem, self.mem.store.one("SELECT id FROM changelog")["id"])
        self.assertEqual(self.mem.store.entity(e.id).status, "proposed")
        self.assertIn("Maya Chen", self.page("index.md"))

    def test_a_merge_moves_facts_and_undo_splits_it(self):
        keep = create_entity(self.mem, "Maya", "person", "m-0001")
        drop = create_entity(self.mem, "Maya Chen", "person", "m-0002")
        fx.insert_fact(self.mem, drop.id, "works_at", "the print co-op", 0.8, "m-0002")
        fx.insert_fact(self.mem, keep.id, "likes", "zines", 0.8, "m-0001")
        audit.audit(self.mem)
        (q,) = [q for q in questions.open_questions(self.mem) if q["kind"] == "duplicate"]
        questions.answer(self.mem, q["id"], "merge")
        merged = self.mem.store.entity(keep.id)
        self.assertIn("Maya Chen", merged.aliases)
        self.assertEqual(self.mem.store.entity(drop.id).status, "archived")
        self.assertEqual({f.predicate for f in self.mem.store.facts(keep.id)}, {"works_at", "likes"})
        self.assertIn("works_at: the print co-op", self.page(keep and merged.page))
        self.assertIn("m-0002", self.mem.store.entity_items(keep.id))
        questions.undo(self.mem, self.mem.store.one("SELECT id FROM changelog WHERE kind='merge'")["id"])
        self.assertEqual([f.predicate for f in self.mem.store.facts(drop.id)], ["works_at"])
        self.assertEqual([f.predicate for f in self.mem.store.facts(keep.id)], ["likes"])
        self.assertEqual(self.mem.store.entity(drop.id).status, "proposed")
        self.assertNotIn("works_at", self.page(merged.page))
        self.assertIn("works_at: the print co-op", self.page(drop.page))
        self.assertNotIn("Maya Chen", self.mem.store.entity(keep.id).aliases)
        self.assertNotIn("m-0002", self.mem.store.entity_items(keep.id))

    def test_a_fold_can_be_undone(self):
        self.mem.ensure_user()
        for _ in range(2):
            fx.insert_fact(self.mem, "user", "uses", "Krita", 0.5, "m-0001")
        curate.dedupe(self.mem)
        questions.undo(self.mem, self.mem.store.one("SELECT id FROM changelog WHERE kind='fold'")["id"])
        self.assertEqual(len(self.live("uses")), 2)
        self.assertEqual(self.mem.store.fact(1).evidence, 1)

    def test_a_tag_merge_answer_is_undone(self):
        for i, tag in enumerate(["home", "home", "work", "work", "work", "hobbbby"]):
            self.mem.store.add_item(f"m-{i}", "t", self.mem.now_stamp(), "chat", [tag], "done")
        audit.audit(self.mem)
        (q,) = [q for q in questions.open_questions(self.mem) if q["kind"] == "tag_merge"]
        questions.answer(self.mem, q["id"], "hobby")
        self.assertEqual(self.mem.store.item("m-5")["tags"], '["hobby"]')
        questions.undo(self.mem, self.mem.store.one("SELECT id FROM changelog WHERE kind='retag'")["id"])
        self.assertEqual(self.mem.store.item("m-5")["tags"], '["hobbbby"]')

    def test_linking_a_mention_is_undone(self):
        e = create_entity(self.mem, "Maya Chen", "person", None)
        self.mem.store.add_question("entity_link", "k", {"mention": "Mayu", "kind": "person",
                                                         "candidates": [e.id], "item_id": "m-0007"}, self.mem.now_stamp())
        qid = [q for q in questions.open_questions(self.mem) if q["kind"] == "entity_link"][0]["id"]
        questions.answer(self.mem, qid, e.id)
        self.assertIn("Mayu", self.mem.store.entity(e.id).aliases)
        questions.undo(self.mem, self.mem.store.one("SELECT id FROM changelog WHERE kind='link'")["id"])
        self.assertNotIn("Mayu", self.mem.store.entity(e.id).aliases)
        self.assertEqual(self.mem.store.entity_items(e.id), [])


class StaleAndRepairTests(MemoryCase):
    def test_confirming_and_retiring_stale_facts(self):
        self.send("krita note", facts=[fact("uses", "Krita")])
        self.send("procreate note", facts=[fact("uses", "Procreate")])
        self.days(self.mem.cfg.stale_days + 1)
        audit.audit(self.mem)
        qs = [q for q in questions.open_questions(self.mem) if q["kind"] == "confirm"]
        questions.answer(self.mem, qs[0]["id"], "yes")
        questions.answer(self.mem, qs[1]["id"], "no")
        self.assertEqual([f.object for f in self.live("uses")], ["Krita"])
        self.assertEqual(self.live("uses")[0].evidence, 2)
        self.assertIn("- was uses: Procreate", self.page("identity.md"))

    def test_repair_finds_replaced_facts_still_shown_as_current_and_dry_runs_by_default(self):
        self.send("home", facts=[fact("lives_in", "Harbourview")])
        f = self.mem.store.fact(1)
        f.valid_to = self.mem.now_stamp()  # replaced in the index but the page line was never marked
        self.mem.store.save_fact(f)
        self.assertEqual(repair.repair(self.mem), [1])
        self.assertIn("- lives_in: Harbourview", self.page("identity.md"))
        self.assertEqual(repair.repair(self.mem, apply=True), [1])
        self.assertIn("- was lives_in: Harbourview", self.page("identity.md"))
        self.assertEqual(repair.repair(self.mem), [])

    def test_describe_gives_a_readable_line_for_every_question_kind(self):
        self.send("rate one", facts=[fact("hourly_rate", "60")], tags=[{"tag": "work", "confidence": 0.1}])
        self.send("rate two", facts=[fact("hourly_rate", "75")], mentions=[{"name": "Maya Chen", "kind": "person"}])
        for q in questions.open_questions(self.mem):
            self.assertTrue(questions.describe(self.mem, q))


if __name__ == "__main__":
    unittest.main()
