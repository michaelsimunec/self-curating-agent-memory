import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from agentmemory.cli import main


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = str(Path(self.tmp.name) / "mem")

    def run_cli(self, *args, expect=0):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(["--home", self.home, "--stub", "--now", "2026-11-02T09:00:00", *args])
        self.assertEqual(code, expect, err.getvalue())
        return out.getvalue()

    def test_init_ingest_flush_recall_with_the_stub(self):
        self.assertIn("memory ready", self.run_cli("init"))
        self.assertIn("queued m-0001", self.run_cli("ingest", "I moved to Millbrook last week", "--no-flush"))
        self.assertIn("1 batch(es), 0 failed", self.run_cli("flush"))
        out = self.run_cli("recall", "where do I live")
        self.assertIn("lives_in: Millbrook", out)
        self.assertIn("(source: ", out)

    def test_questions_answer_and_undo(self):
        self.run_cli("ingest", "I live in Harbourview", "--no-flush")
        self.run_cli("ingest", "I moved to Millbrook", "--no-flush")
        self.run_cli("flush")
        self.assertIn("[category]", self.run_cli("questions"))
        qs = json.loads(self.run_cli("questions", "--json"))
        self.assertTrue(qs)
        self.assertIn("tag set to hobby", self.run_cli("answer", str(qs[0]["id"]), "hobby"))
        self.assertIn("undid change", self.run_cli("undo", "1"))
        self.run_cli("undo", "1", expect=1)

    def test_curate_audit_rebuild_repair_and_remember(self):
        self.run_cli("ingest", "Coffee with Maya Chen", "--no-flush")
        self.run_cli("flush")
        self.assertIn("journal lines added", self.run_cli("curate"))
        self.assertIn("audit (raised/found)", self.run_cli("audit"))
        self.assertIn("rebuilt", self.run_cli("rebuild"))
        self.assertIn("0 replaced fact(s)", self.run_cli("repair"))
        self.assertEqual(self.run_cli("remember", "user", "occupation", "illustrator").strip(), "added")

    def test_eval_against_a_key(self):
        self.run_cli("ingest", "I moved to Millbrook last week", "--no-flush")
        self.run_cli("flush")
        key = Path(self.tmp.name) / "key.json"
        key.write_text(json.dumps({"questions": [{"id": "q1", "question": "Where do I live?", "terms": ["Millbrook"]}]}))
        out = self.run_cli("eval", "--key", str(key))
        self.assertIn("had 1, partly 0, missed 0, unjudged 0", out)
        self.assertIn("write checks:", out)
        self.assertIn("maintenance counts:", out)

    def test_an_empty_message_and_a_bad_answer_are_handled(self):
        self.assertIn("empty message skipped", self.run_cli("ingest", "   "))
        self.run_cli("answer", "99", "yes", expect=1)


if __name__ == "__main__":
    unittest.main()
