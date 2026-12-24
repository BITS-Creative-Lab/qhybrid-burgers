import datetime as dt, os, sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "agent"))
import reviewer as V

NOW = dt.datetime(2026, 12, 25, tzinfo=dt.timezone.utc)
SHA = "a" * 40


def pr(**kw):
    base = {"state": "open", "draft": False, "author_association": "OWNER", "created_at": "2026-12-24T10:00:00Z",
            "head": {"ref": "task/54-prady-laptop", "sha": SHA, "repo": {"full_name": "o/r"}},
            "base": {"repo": {"full_name": "o/r"}}}
    base.update(kw)
    return base


def comment(body, assoc="OWNER", cid=1):
    return {"body": body, "author_association": assoc, "id": cid}


def need(p=None, files=("results/x.json",), worker="vaibhav-laptop", verdicts=()):
    return V.needs_review(p or pr(), list(files), worker, list(verdicts), 7, NOW)


class NeedsReview(unittest.TestCase):
    def test_other_workers_pr_is_reviewed(self): self.assertTrue(need())
    def test_own_pr_skipped(self): self.assertFalse(need(worker="prady-laptop"))
    def test_own_retry_branch_skipped(self):
        p = pr(head={"ref": "task/54-prady-laptop-r1766", "sha": SHA, "repo": {"full_name": "o/r"}})
        self.assertFalse(need(p, worker="prady-laptop"))
    def test_prefix_of_other_worker_name_is_not_own(self): self.assertTrue(need(worker="prady"))
    def test_protected_paths_skipped(self):
        self.assertFalse(need(files=["agent/agentd.py"]))
        self.assertFalse(need(files=["results/x.json", ".github/workflows/ci.yml"]))
        self.assertTrue(need(files=["docs/agent/notes.md"]))
    def test_non_task_branch_skipped(self):
        self.assertFalse(need(pr(head={"ref": "feat/x", "sha": SHA, "repo": {"full_name": "o/r"}})))
    def test_fork_skipped(self):
        self.assertFalse(need(pr(head={"ref": "task/1-x", "sha": SHA, "repo": {"full_name": "evil/r"}})))
    def test_draft_closed_untrusted_skipped(self):
        self.assertFalse(need(pr(draft=True)))
        self.assertFalse(need(pr(state="closed")))
        self.assertFalse(need(pr(author_association="NONE")))
    def test_old_pr_skipped(self): self.assertFalse(need(pr(created_at="2026-12-01T00:00:00Z")))
    def test_already_reviewed_skipped_until_new_commit(self):
        v = V.parse_verdicts([comment("PASS vaibhav-laptop aaaaaaa tests: ran 3")])
        self.assertFalse(need(verdicts=v))
        newer = pr(head={"ref": "task/54-prady-laptop", "sha": "b" * 40, "repo": {"full_name": "o/r"}})
        self.assertTrue(need(newer, verdicts=v))


class Verdicts(unittest.TestCase):
    def test_parse_ignores_untrusted_and_other_comments(self):
        got = V.parse_verdicts([comment("PASS w1 aaaaaaa tests: ran 1"), comment("PASS w2 aaaaaaa", "NONE"),
                                comment("looks good"), comment("FAIL w3 bbbbbbb x", cid=5)])
        self.assertEqual([(v["verdict"], v["worker"]) for v in got], [("PASS", "w1"), ("FAIL", "w3")])
    def test_tally_latest_wins_and_other_commits_ignored(self):
        v = V.parse_verdicts([comment("FAIL w1 aaaaaaa x", cid=1), comment("PASS w1 aaaaaaa x", cid=2),
                              comment("FAIL w2 bbbbbbb x", cid=3)])
        self.assertEqual(V.tally(v, SHA), {"w1": "PASS"})


class Body(unittest.TestCase):
    def test_pass(self):
        b = V.verdict_body("w1", SHA, 0, "Ran 119 tests in 90.1s\n\nOK (skipped=2)\n")
        self.assertTrue(b.startswith("PASS w1 aaaaaaa tests: ran 119, passed 117, skipped 2, failed 0"))
        self.assertEqual(V.parse_verdicts([comment(b)])[0]["verdict"], "PASS")
    def test_fail_counts_failures_and_errors(self):
        b = V.verdict_body("w1", SHA, 1, "Ran 10 tests in 1s\n\nFAILED (failures=1, errors=2)\n")
        self.assertTrue(b.startswith("FAIL w1 aaaaaaa tests: ran 10, passed 7, skipped 0, failed 3"))
        self.assertIn("exit code 1", b)
    def test_no_tests_or_timeout_is_fail(self):
        self.assertTrue(V.verdict_body("w1", SHA, 0, "").startswith("FAIL"))
        self.assertTrue(V.verdict_body("w1", SHA, 124, "TIMEOUT Ran 5 tests").startswith("FAIL"))


if __name__ == "__main__":
    unittest.main()
