import unittest

from agentmemory import batch, safety
from tests.helpers import MemoryCase, fact


class SafetyTests(unittest.TestCase):
    def test_credentials_keys_cards_and_government_numbers_are_recognised(self):
        for text in ("my password is hunter22", "key: sk-" + "a" * 24, "token = " + "abcd1234efgh",
                     "-----BEGIN RSA PRIVATE KEY-----", "card 4242 4242 4242 4242", "SIN 123-45-6789",
                     "AKIA" + "A" * 16):
            self.assertIsNotNone(safety.secret_reason(text), text)

    def test_ordinary_text_is_not_flagged(self):
        for text in ("I sketched for 3 hours, order 1234 shipped", "the key lime pie was great", "call 555-0142"):
            self.assertIsNone(safety.secret_reason(text), text)

    def test_sensitive_categories_need_an_explicit_ask(self):
        self.assertEqual(safety.sensitive_reason("takes medication daily"), "sensitive-category data")
        self.assertIsNone(safety.sensitive_reason("takes medication daily", "please remember this"))
        self.assertIsNone(safety.sensitive_reason("likes gouache"))


class SafetyFlowTests(MemoryCase):
    def test_a_secret_looking_message_is_kept_only_as_a_refusal(self):
        key = "sk-" + "x" * 24
        self.llm.on("anything", facts=[fact("likes", "ink")])
        item = batch.ingest(self.mem, f"my invoice tool key is {key}", auto_flush=False)
        self.assertEqual(self.mem.store.item(item)["status"], "refused")
        self.assertNotIn(key, self.mem.store.item(item)["text"])
        self.settle()
        self.assertEqual(self.llm.count("extract"), 0)
        self.assertNotIn(key, "".join(self.mem.pages.read(p) for p in self.mem.pages.all_pages()))
        self.assertIn("[refused: the message held an API key or token]", self.page(f"journal/{self.mem.day()}.md"))

    def test_a_secret_fact_from_the_model_is_refused_and_noted(self):
        self.send("note", facts=[fact("login", "password is swordfish1")])
        self.assertEqual(self.mem.store.facts(), [])
        self.assertIn("refused a fact from [m-0001]: a credential", self.page(f"journal/{self.mem.day()}.md"))

    def test_sensitive_facts_are_refused_unless_asked_for(self):
        self.send("my therapy is on Tuesdays", facts=[fact("has", "therapy on Tuesdays")])
        self.assertEqual(self.mem.store.facts(), [])
        self.send("please remember my medication is daily", facts=[fact("takes", "medication daily")])
        self.assertEqual(len(self.mem.store.facts()), 1)

    def test_manual_facts_cannot_hold_secrets(self):
        from agentmemory.write import write_manual_fact
        with self.assertRaises(ValueError):
            write_manual_fact(self.mem, "user", "login", "password: hunter22")

    def test_only_an_explicit_change_supersedes_without_asking(self):
        self.send("home", facts=[fact("lives_in", "Harbourview")])
        self.send("maybe", facts=[fact("lives_in", "Millbrook")])
        self.assertEqual(self.live("lives_in")[0].object, "Harbourview")


if __name__ == "__main__":
    unittest.main()
