"""Tests for agent/safety.py (no network)."""
import os, sys, tempfile, unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "agent"))
import safety as S

FAKE = "ghp_" + "a" * 36


class Clean(unittest.TestCase):
    def test_strips_ansi(self):
        self.assertEqual(S.clean("\x1b[31;1mError\x1b[0m ok"), "Error ok")

    def test_redacts_known_secret_and_patterns(self):
        out = S.clean(f"token={FAKE} other=mysecretvalue123", ["mysecretvalue123"])
        self.assertNotIn(FAKE, out)
        self.assertNotIn("mysecretvalue123", out)
        self.assertIn("[REDACTED]", out)

    def test_no_false_positive_on_words_ending_in_sk(self):
        text = "disk-usage-monitoring-report-for-the-run"
        self.assertEqual(S.clean(text), text)

    def test_short_secret_ignored(self):
        self.assertEqual(S.clean("abc abc", ["abc"]), "abc abc")


class Audit(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)

    def write(self, rel, data, mode="w"):
        p = os.path.join(self.d.name, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, mode) as f:
            f.write(data)

    def test_clean_files_pass(self):
        self.write("journal/a.md", "all good")
        self.assertEqual(S.audit(self.d.name, ["journal/a.md"]), [])

    def test_protected_paths_blocked(self):
        self.write("agent/agentd.py", "x")
        self.write(".github/workflows/w.yml", "x")
        self.assertEqual(len(S.audit(self.d.name, ["agent/agentd.py", ".github/workflows/w.yml"])), 2)

    def test_secret_blocked(self):
        self.write("results/r.json", FAKE)
        self.write("results/s.txt", "value mysecretvalue123 here")
        bad = S.audit(self.d.name, ["results/r.json", "results/s.txt"], ["mysecretvalue123"])
        self.assertEqual(len(bad), 2)

    def test_big_file_blocked(self):
        self.write("results/big.bin", b"0" * (S.MAX_BYTES + 1), "wb")
        self.assertEqual(len(S.audit(self.d.name, ["results/big.bin"])), 1)

    def test_deleted_file_ignored(self):
        self.assertEqual(S.audit(self.d.name, ["gone.txt"]), [])


if __name__ == "__main__":
    unittest.main()
