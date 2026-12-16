import unittest

from agentmemory import questions
from agentmemory.write import write_manual_fact
from tests.helpers import MemoryCase, fact


class FactWriteTests(MemoryCase):
    def test_a_repeated_fact_adds_nothing_but_raises_evidence(self):
        self.send("I live in Harbourview", facts=[fact("lives_in", "Harbourview", confidence=0.6)])
        self.days(1)
        self.send("Still in harbourview  ", facts=[fact("lives_in", "harbourview", confidence=0.9)])
        (f,) = self.live("lives_in")
        self.assertEqual((f.evidence, f.confidence), (2, 0.9))
        self.assertEqual(f.last_confirmed[:10], self.clock.now().strftime("%Y-%m-%d"))
        self.assertEqual(len(self.mem.store.facts(live_only=False)), 1)

    def test_a_repeat_keeps_the_higher_confidence(self):
        self.send("one", facts=[fact("likes", "gouache", confidence=0.9)])
        self.send("two", facts=[fact("likes", "gouache", confidence=0.4)])
        self.assertEqual(self.live("likes")[0].confidence, 0.9)

    def test_a_multi_valued_predicate_adds_alongside(self):
        self.send("one", facts=[fact("likes", "gouache")])
        self.send("two", facts=[fact("likes", "ink")])
        self.assertEqual({f.object for f in self.live("likes")}, {"gouache", "ink"})

    def test_a_predicate_repeated_in_one_extraction_adds_alongside(self):
        self.send("two pets", facts=[fact("has_pet", "a cat"), fact("has_pet", "a dog")])
        self.assertEqual(len(self.live("has_pet")), 2)
        self.assertEqual(self.open_kinds(), ["category"])

    def test_a_different_value_without_explicit_change_raises_a_contradiction(self):
        self.send("rate one", facts=[fact("hourly_rate", "60")])
        self.send("rate two", facts=[fact("hourly_rate", "75")])
        (old,) = self.live("hourly_rate")
        self.assertEqual(old.object, "60")
        self.assertIn("contradiction", self.open_kinds())
        q = next(q for q in questions.open_questions(self.mem) if q["kind"] == "contradiction")
        self.assertEqual((q["payload"]["old"], q["payload"]["new_fact"]["object"]), ([old.id], "75"))

    def test_the_same_contradiction_is_not_asked_twice(self):
        self.send("rate one", facts=[fact("hourly_rate", "60")])
        self.send("rate two", facts=[fact("hourly_rate", "75")])
        self.send("rate three", facts=[fact("hourly_rate", "75")])
        self.assertEqual(self.open_kinds().count("contradiction"), 1)

    def test_an_explicit_change_supersedes_and_marks_the_old_line_was(self):
        self.send("home", facts=[fact("lives_in", "Harbourview")])
        self.days(5)
        self.send("moved", facts=[fact("lives_in", "Millbrook", explicit_change=True)])
        (new,) = self.live("lives_in")
        old = self.mem.store.fact(1)
        self.assertEqual((new.object, old.superseded_by, old.live), ("Millbrook", new.id, False))
        page = self.page("identity.md")
        self.assertIn("- was lives_in: Harbourview until", page)
        self.assertIn("- lives_in: Millbrook", page)
        self.assertEqual(page.count("\n- lives_in:"), 1)
        self.assertNotIn("contradiction", self.open_kinds())

    def test_the_entity_page_is_created_on_the_first_write(self):
        self.send("meet", mentions=[{"name": "Maya Chen", "kind": "person"}],
                  facts=[fact("works_at", "the print co-op", subject="Maya Chen")])
        self.assertIn("works_at: the print co-op", self.page("entities/person/maya-chen.md"))
        self.assertIn("status: proposed", self.page("entities/person/maya-chen.md"))

    def test_an_unresolvable_subject_goes_to_the_journal_only(self):
        self.send("odd", facts=[fact("owns", "a boat", subject="Somebody Unknown")])
        self.assertEqual(self.mem.store.facts(), [])
        self.assertIn("unlinked fact: Somebody Unknown owns a boat", self.page(f"journal/{self.mem.day()}.md"))

    def test_a_fact_with_no_source_is_manual_low_confidence_and_asked_first(self):
        self.send("I like ink", facts=[fact("likes", "ink")])
        outcome = write_manual_fact(self.mem, "user", "occupation", "illustrator")
        (f,) = self.live("occupation")
        self.assertEqual((outcome, f.source), ("added", None))
        self.assertLessEqual(f.confidence, self.mem.cfg.manual_confidence)
        self.assertIn("src manual", self.page("identity.md"))
        first = questions.open_questions(self.mem)[0]
        self.assertEqual((first["kind"], first["payload"]["reason"]), ("confirm", "no source"))

    def test_each_message_gets_a_truncated_journal_line_and_the_index_refreshes(self):
        long_text = "word " * 100
        self.send(long_text, mentions=[{"name": "Maya Chen", "kind": "person"}])
        line = self.mem.pages.journal_lines(self.mem.day())[0]
        self.assertIn("[m-0001]", line)
        self.assertTrue(line.endswith("..."))
        self.assertLess(len(line), 200)
        self.assertIn("Maya Chen", self.page("index.md"))

    def test_preferences_go_to_their_own_page(self):
        self.send("I love gouache", facts=[fact("likes", "gouache")])
        self.assertIn("likes: gouache", self.page("preferences.md"))
        self.assertNotIn("likes:", self.page("identity.md"))


class TagTests(MemoryCase):
    def test_only_vocabulary_tags_are_kept(self):
        self.send("paint", facts=[fact("likes", "gouache")], tags=[{"tag": "hobby", "confidence": 0.9},
                                                                    {"tag": "nonsense", "confidence": 0.9}])
        self.assertEqual(self.mem.store.item("m-0001")["tags"], '["hobby"]')

    def test_low_confidence_tags_raise_a_category_question(self):
        self.send("hmm", facts=[fact("likes", "gouache")], tags=[{"tag": "hobby", "confidence": 0.1}])
        self.assertEqual(self.open_kinds(), ["category"])

    def test_a_second_classifier_is_tried_before_asking(self):
        self.mem.tag_fallback = lambda text, vocab: [("work", 0.9)]
        self.send("hmm", facts=[fact("likes", "gouache")])
        self.assertEqual(self.mem.store.item("m-0001")["tags"], '["work"]')
        self.assertEqual(self.open_kinds(), [])

    def test_an_answer_outside_the_suggestions_is_saved_as_a_correction(self):
        self.send("hmm", facts=[fact("likes", "gouache")], tags=[{"tag": "hobby", "confidence": 0.1}])
        (q,) = questions.open_questions(self.mem)
        questions.answer(self.mem, q["id"], "home")
        row = self.mem.store.one("SELECT * FROM corrections")
        self.assertEqual((row["wrong"], row["right"]), ("hobby", "home"))
        self.send("again", facts=[fact("likes", "ink")], tags=[{"tag": "hobby", "confidence": 0.9}])
        self.assertIn("should be \"home\"", self.llm.calls[-1][1])

    def test_an_answer_inside_the_suggestions_is_not_a_correction(self):
        self.send("hmm", facts=[fact("likes", "gouache")], tags=[{"tag": "hobby", "confidence": 0.1}])
        (q,) = questions.open_questions(self.mem)
        questions.answer(self.mem, q["id"], "hobby")
        self.assertIsNone(self.mem.store.one("SELECT * FROM corrections"))

    def test_an_unknown_tag_answer_is_refused(self):
        self.send("hmm", facts=[fact("likes", "gouache")])
        (q,) = questions.open_questions(self.mem)
        with self.assertRaises(ValueError):
            questions.answer(self.mem, q["id"], "madeup")


if __name__ == "__main__":
    unittest.main()
