import unittest

from agentmemory import questions
from agentmemory.extract import Mention
from agentmemory.resolve import create_entity, resolve_mention
from tests.helpers import MemoryCase


class ResolveTests(MemoryCase):
    def mention(self, name, kind="person", item="m-0001"):
        return resolve_mention(self.mem, Mention(name, kind), item)

    def test_a_new_person_is_proposed_with_a_question(self):
        e = self.mention("Maya Chen")
        self.assertEqual((e.status, e.id), ("proposed", "person/maya-chen"))
        self.assertEqual(self.open_kinds(), ["entity_create"])
        self.assertTrue(self.mem.pages.exists("entities/person/maya-chen.md"))

    def test_a_new_project_is_proposed_on_first_mention(self):
        self.assertEqual(self.mention("Birchwood Book", "project").status, "proposed")

    def test_other_kinds_wait_for_a_repeat_mention(self):
        self.assertIsNone(self.mention("Harbourview", "place"))
        self.assertEqual(self.mem.store.entities()[0].id, "user")
        e = self.mention("Harbourview", "place")
        self.assertEqual(e.id, "place/harbourview")
        self.assertEqual(self.open_kinds(), ["entity_create"])

    def test_the_repeat_count_persists_across_reopening(self):
        self.mention("Harbourview", "place")
        from agentmemory import open_memory
        self.mem.close()
        self.mem = open_memory(self.dir, self.mem.cfg, clock=self.clock)
        self.assertIsNotNone(self.mention("Harbourview", "place"))

    def test_exact_name_and_alias_link_without_a_question(self):
        e = self.mention("Maya Chen")
        e.aliases.append("Mayu")
        self.mem.store.save_entity(e)
        self.assertEqual(self.mention("maya  chen").id, e.id)
        self.assertEqual(self.mention("Mayu").id, e.id)
        self.assertEqual(self.open_kinds(), ["entity_create"])

    def test_a_single_close_hit_links(self):
        e = self.mention("Maya Chen")
        self.assertEqual(self.mention("Maya").id, e.id)

    def test_two_close_hits_raise_an_entity_link_question(self):
        self.mention("Maya Chen")
        self.mention("Maya Okafor")
        self.assertIsNone(self.mention("Maya"))
        self.assertIn("entity_link", self.open_kinds())

    def test_clearly_separated_hits_link_the_best_at_reduced_confidence(self):
        a = create_entity(self.mem, "Birchwood Picture Book", "project", None)
        create_entity(self.mem, "Birchwood Poster", "project", None)
        got = self.mention("Birchwood Picture Boo", "project", "m-0009")
        self.assertEqual(got.id, a.id)
        edge = self.mem.store.one("SELECT confidence FROM edges WHERE item_id='m-0009'")
        self.assertEqual(edge["confidence"], self.mem.cfg.reduced_link_factor)

    def test_answering_none_links_nothing(self):
        self.mention("Maya Chen")
        self.mention("Maya Okafor")
        self.mention("Maya", item="m-0005")
        qid = next(q["id"] for q in questions.open_questions(self.mem) if q["kind"] == "entity_link")
        questions.answer(self.mem, qid, "none")
        self.assertEqual(self.mem.store.one("SELECT COUNT(*) AS n FROM edges WHERE item_id='m-0005'")["n"], 0)

    def test_answering_an_id_links_and_stores_the_mention_as_an_alias(self):
        self.mention("Maya Chen")
        okafor = self.mention("Maya Okafor")
        self.mention("Maya", item="m-0005")
        qid = next(q["id"] for q in questions.open_questions(self.mem) if q["kind"] == "entity_link")
        questions.answer(self.mem, qid, okafor.id)
        self.assertIn("Maya", self.mem.store.entity(okafor.id).aliases)
        self.assertEqual(self.mem.store.entity_items(okafor.id).count("m-0005"), 1)

    def test_the_user_is_never_proposed(self):
        self.assertEqual(self.mention("user").id, "user")
        self.assertEqual(self.mention("Tessa Marlow").id, "user")


if __name__ == "__main__":
    unittest.main()
