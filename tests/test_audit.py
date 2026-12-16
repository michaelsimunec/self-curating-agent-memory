import unittest

from agentmemory import audit, questions
from agentmemory import facts as fx
from agentmemory.resolve import create_entity
from tests.helpers import MemoryCase


class AuditTests(MemoryCase):
    def two_homes(self):
        self.mem.ensure_user()
        a = fx.insert_fact(self.mem, "user", "lives_in", "Harbourview", 0.8, "m-0001")
        self.days(3)
        b = fx.insert_fact(self.mem, "user", "lives_in", "Millbrook", 0.8, "m-0002")
        return a, b

    def test_contradictions_propose_the_newest_as_winner(self):
        a, b = self.two_homes()
        report = audit.audit(self.mem)
        self.assertEqual(report.raised["contradiction"], 1)
        (q,) = [q for q in questions.open_questions(self.mem) if q["kind"] == "contradiction"]
        self.assertEqual((q["payload"]["old"], q["payload"]["new_id"], q["payload"]["proposed"]), ([a.id], b.id, "new"))

    def test_keys_already_open_are_skipped(self):
        self.two_homes()
        audit.audit(self.mem)
        again = audit.audit(self.mem)
        self.assertEqual((again.found["contradiction"], again.raised["contradiction"]), (1, 0))

    def test_a_recently_dismissed_key_is_skipped_until_it_expires(self):
        a = create_entity(self.mem, "Maya", "person", None)
        b = create_entity(self.mem, "Maya Chen", "person", None)
        audit.audit(self.mem)
        (q,) = [q for q in questions.open_questions(self.mem) if q["kind"] == "duplicate"]
        questions.answer(self.mem, q["id"], "no")
        self.days(self.mem.cfg.dismissed_days - 1)
        self.assertEqual(audit.audit(self.mem).raised["duplicate"], 0)
        self.days(3)
        self.assertEqual(audit.audit(self.mem).raised["duplicate"], 1)
        self.assertEqual({a.id, b.id}, {"person/maya", "person/maya-chen"})

    def test_likely_duplicates_by_name_alias_and_first_name(self):
        create_entity(self.mem, "Maya", "person", None)
        create_entity(self.mem, "Maya Chen", "person", None)
        create_entity(self.mem, "Maya Okafor", "person", None)
        pal = create_entity(self.mem, "Bobby", "person", None)
        pal.aliases.append("Rob")
        self.mem.store.save_entity(pal)
        create_entity(self.mem, "Rob", "person", None)
        audit.audit(self.mem)
        pairs = sorted((q["payload"]["a"], q["payload"]["b"]) for q in questions.open_questions(self.mem) if q["kind"] == "duplicate")
        self.assertEqual(pairs, [("person/bobby", "person/rob"), ("person/maya", "person/maya-chen"),
                                 ("person/maya", "person/maya-okafor")])

    def test_orphans_have_no_facts_and_no_messages(self):
        create_entity(self.mem, "Lonely Topic", "topic", None)
        linked = create_entity(self.mem, "Birchwood", "project", "m-0001")
        audit.audit(self.mem)
        orphans = [q["payload"]["entity_id"] for q in questions.open_questions(self.mem) if q["kind"] == "orphan"]
        self.assertEqual(orphans, ["topic/lonely-topic"])
        self.assertNotIn(linked.id, orphans)

    def test_tags_used_once_become_merge_questions(self):
        for i, tag in enumerate(["work", "work", "work", "home", "home", "hobbbby"]):
            self.mem.store.add_item(f"m-{i}", "text", self.mem.now_stamp(), "chat", [tag], "done")
        audit.audit(self.mem)
        (q,) = [q for q in questions.open_questions(self.mem) if q["kind"] == "tag_merge"]
        self.assertEqual(q["payload"]["tag"], "hobbbby")

    def test_old_once_seen_facts_become_confirm_questions(self):
        self.mem.ensure_user()
        f = fx.insert_fact(self.mem, "user", "uses", "Krita", 0.7, "m-0001")
        self.days(self.mem.cfg.stale_days + 1)
        audit.audit(self.mem)
        (q,) = [q for q in questions.open_questions(self.mem) if q["kind"] == "confirm"]
        self.assertEqual(q["payload"]["fact_id"], f.id)

    def test_a_fact_in_a_contradiction_is_not_also_asked_as_stale(self):
        a, b = self.two_homes()
        self.days(self.mem.cfg.stale_days + 1)
        audit.audit(self.mem)
        self.assertEqual([k for k in self.open_kinds() if k == "confirm"], [])
        self.assertIn("contradiction", self.open_kinds())

    def test_a_note_with_the_counts_is_written_to_the_journal(self):
        self.two_homes()
        audit.audit(self.mem)
        self.assertIn("audit (raised/found): contradiction 1/1", self.page(f"journal/{self.mem.day()}.md"))


if __name__ == "__main__":
    unittest.main()
