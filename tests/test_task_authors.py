"""Unit tests for the task-author allowlist (no network)."""
import os, sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "agent"))
import routing as R

W = {"id": "w1", "vram_gb": 8.0}


def issue(n, login=None, assoc="COLLABORATOR", labels=("agent-task",)):
    d = {"number": n, "labels": [{"name": l} for l in labels], "author_association": assoc}
    if login is not None: d["user"] = {"login": login}
    return d


class TaskAuthors(unittest.TestCase):
    def test_no_allowlist_keeps_old_behaviour(self):
        self.assertTrue(R.eligible(W, issue(1)))
        self.assertTrue(R.eligible(W, issue(1), []))
        self.assertTrue(R.eligible(W, issue(1), None))

    def test_allowlisted_author_accepted_case_insensitive(self):
        self.assertTrue(R.eligible(W, issue(1, "Prady4The4Bady"), ["prady4the4bady"]))

    def test_other_collaborator_rejected(self):
        self.assertFalse(R.eligible(W, issue(1, "someone-else"), ["prady4the4bady"]))

    def test_missing_user_rejected_when_allowlist_set(self):
        self.assertFalse(R.eligible(W, issue(1), ["prady4the4bady"]))

    def test_allowlist_does_not_bypass_trust_check(self):
        self.assertFalse(R.eligible(W, issue(1, "prady4the4bady", assoc="NONE"), ["prady4the4bady"]))

    def test_pick_skips_disallowed_and_stays_first_come_first_served(self):
        a, b, c = issue(3, "intruder"), issue(5, "prady4the4bady"), issue(4, "prady4the4bady")
        self.assertEqual(R.pick(W, [a, b, c], ["prady4the4bady"])["number"], 4)
        self.assertEqual(R.pick(W, [a, b, c])["number"], 3)

    def test_untargeted_task_open_to_any_worker(self):
        i = issue(1, "prady4the4bady")
        self.assertTrue(R.eligible({"id": "x", "vram_gb": 0}, i, ["prady4the4bady"]))
        self.assertTrue(R.eligible({"id": "y", "vram_gb": 0}, i, ["prady4the4bady"]))


if __name__ == "__main__":
    unittest.main()
