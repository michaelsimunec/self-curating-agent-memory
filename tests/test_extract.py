import json
import unittest

from agentmemory.extract import ExtractionError, extract, parse_extraction
from tests.helpers import MemoryCase, fact


class ParseTests(unittest.TestCase):
    def test_takes_first_brace_block_and_defaults_optionals(self):
        reply = 'Sure! {"facts": [{"subject": "user", "predicate": "Lives In", "object": "Millbrook"}]} {"x": 1}'
        ex = parse_extraction(reply, 0.7)
        self.assertEqual(ex.facts[0].predicate, "lives_in")
        self.assertEqual(ex.facts[0].confidence, 0.7)
        self.assertFalse(ex.facts[0].explicit_change)
        self.assertFalse(ex.trivial)

    def test_braces_inside_strings_do_not_end_the_block(self):
        ex = parse_extraction('{"facts": [{"subject": "user", "predicate": "note", "object": "a } b"}]}', 0.5)
        self.assertEqual(ex.facts[0].object, "a } b")

    def test_malformed_replies_raise_a_clear_error(self):
        for bad in ("no json here", '{"facts": "nope"}', '{"facts": [', ""):
            with self.assertRaises(ExtractionError):
                parse_extraction(bad, 0.7)

    def test_bad_entries_are_dropped_and_unknown_kinds_become_topics(self):
        ex = parse_extraction(json.dumps({"mentions": [{"name": "Mill", "kind": "weird"}, {"name": ""}, 3],
                                          "facts": [{"subject": "", "predicate": "x", "object": "y"}, "z"]}), 0.7)
        self.assertEqual([(m.name, m.kind) for m in ex.mentions], [("Mill", "topic")])
        self.assertEqual(ex.facts, [])

    def test_confidence_is_clamped(self):
        ex = parse_extraction(json.dumps({"facts": [{"subject": "user", "predicate": "a", "object": "b",
                                                     "confidence": 9}]}), 0.7)
        self.assertEqual(ex.facts[0].confidence, 1.0)


class PromptTests(unittest.TestCase):
    def test_prompt_carries_vocabulary_corrections_and_known_names(self):
        seen = []

        def llm(system, prompt):
            seen.append(prompt)
            return '{"trivial": true}'

        extract(llm, [("m-1", "hello")], ("work", "home"), [("a note", "work", "home")], ["Maya Chen"])
        self.assertIn("work, home", seen[0])
        self.assertIn("should be \"home\"", seen[0])
        self.assertIn("Maya Chen", seen[0])
        self.assertIn("1. hello", seen[0])

    def test_a_model_error_becomes_an_extraction_error(self):
        from agentmemory.model import ModelError

        def llm(system, prompt):
            raise ModelError("down")

        with self.assertRaises(ExtractionError):
            extract(llm, [("m-1", "hi")], (), [], [])


class IntakeTests(MemoryCase):
    def test_empty_text_is_skipped(self):
        from agentmemory import batch
        self.assertIsNone(batch.ingest(self.mem, "   \n"))
        self.assertEqual(self.llm.calls, [])

    def test_trivial_message_with_nothing_extracted_writes_nothing(self):
        self.send("thanks, that is all", trivial=True)
        self.assertEqual(self.mem.pages.journal_days(), [])
        self.assertEqual(self.mem.store.item("m-0001")["status"], "trivial")
        self.assertEqual(self.mem.store.facts(), [])

    def test_a_scripted_fact_reaches_the_page(self):
        self.send("I live in Harbourview", facts=[fact("lives_in", "Harbourview")])
        self.assertIn("lives_in: Harbourview", self.page("identity.md"))


if __name__ == "__main__":
    unittest.main()
