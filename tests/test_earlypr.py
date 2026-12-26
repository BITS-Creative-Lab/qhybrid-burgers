import os, subprocess, sys, tempfile, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "agent"))
import earlypr as E


def git(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


class FakeGH:
    def __init__(self, graphql=None):
        self.calls, self.graphql = [], graphql if graphql is not None else {}

    def post(self, path, body):
        self.calls.append(("POST", path, body))
        return {"number": 11, "node_id": "PR_x", "html_url": "https://example/pull/11", "id": 1}

    def patch(self, path, body):
        self.calls.append(("PATCH", path, body))
        return {}

    def req(self, method, path, body=None, **p):
        self.calls.append((method, path, body))
        return self.graphql


class Repo(unittest.TestCase):
    def setUp(self):
        E._s.clear()
        self.tmp = tempfile.TemporaryDirectory()
        t = self.tmp.name
        self.origin = os.path.join(t, "origin.git")
        subprocess.run(["git", "init", "--bare", "-b", "main", self.origin], check=True, capture_output=True)
        seed = os.path.join(t, "seed")
        subprocess.run(["git", "clone", self.origin, seed], check=True, capture_output=True)
        for k, v in (("user.name", "t"), ("user.email", "t@t")):
            git(seed, "config", k, v)
        open(os.path.join(seed, "a.txt"), "w").write("a")
        git(seed, "add", "-A"); git(seed, "commit", "-m", "init"); git(seed, "push", "origin", "HEAD:main")
        self.wd = os.path.join(t, "issue-5-w1")
        subprocess.run(["git", "clone", self.origin, self.wd], check=True, capture_output=True)
        for k, v in (("user.name", "t"), ("user.email", "t@t")):
            git(self.wd, "config", k, v)
        git(self.wd, "checkout", "-b", "task/5-w1", "origin/main")
        self.gh = FakeGH()

    def tearDown(self):
        self.tmp.cleanup()

    def sync(self, now, audit=lambda wd, names: []):
        return E.sync_pr(self.wd, "tok", self.gh, 5, "w1", "Do it", "main", audit, now=now)

    def remote_branches(self):
        return git(self.origin, "branch", "--list", "task/*")

    def test_nothing_to_push_opens_no_pr(self):
        st = self.sync(1000)
        self.assertNotIn("pr", st)
        self.assertEqual(self.gh.calls, [])
        self.assertEqual(self.remote_branches(), "")

    def test_nothing_yet_does_not_start_the_throttle(self):
        self.sync(1000)
        open(os.path.join(self.wd, "b.txt"), "w").write("b")
        st = self.sync(1060)
        self.assertEqual(st["pr"], 11)

    def test_first_change_pushes_branch_and_opens_draft_pr(self):
        open(os.path.join(self.wd, "b.txt"), "w").write("b")
        st = self.sync(1000)
        self.assertEqual(st["pr"], 11)
        self.assertIn("task/5-w1", self.remote_branches())
        method, path, body = self.gh.calls[0]
        self.assertEqual((method, path), ("POST", "/pulls"))
        self.assertTrue(body["draft"])
        self.assertEqual((body["head"], body["base"], body["title"]), ("task/5-w1", "main", "Task #5: Do it"))

    def test_throttled_then_pushes_new_work_without_second_pr(self):
        open(os.path.join(self.wd, "b.txt"), "w").write("b")
        self.sync(1000)
        open(os.path.join(self.wd, "c.txt"), "w").write("c")
        self.sync(1100)
        self.assertEqual(git(self.origin, "log", "--oneline", "task/5-w1").count("WIP"), 1)
        self.sync(1000 + E.PUSH_EVERY + 1)
        self.assertEqual(git(self.origin, "log", "--oneline", "task/5-w1").count("WIP"), 2)
        self.assertEqual(sum(1 for c in self.gh.calls if c[1] == "/pulls"), 1)

    def test_audit_problem_blocks_commit_and_push(self):
        open(os.path.join(self.wd, "b.txt"), "w").write("b")
        st = self.sync(1000, audit=lambda wd, names: ["secret in b.txt"])
        self.assertIn("safety audit", st["err"])
        self.assertEqual(git(self.wd, "diff", "--cached", "--name-only"), "")
        self.assertEqual(self.remote_branches(), "")
        self.assertNotIn("pr", st)

    def test_existing_remote_branch_turns_early_pr_off(self):
        other = os.path.join(self.tmp.name, "other")
        subprocess.run(["git", "clone", self.origin, other], check=True, capture_output=True)
        git(other, "config", "user.name", "t"); git(other, "config", "user.email", "t@t")
        git(other, "checkout", "-b", "task/5-w1"); open(os.path.join(other, "z.txt"), "w").write("z")
        git(other, "add", "-A"); git(other, "commit", "-m", "old"); git(other, "push", "origin", "task/5-w1")
        open(os.path.join(self.wd, "b.txt"), "w").write("b")
        st = self.sync(1000)
        self.assertIn("already exists", st["off"])
        self.assertEqual(self.gh.calls, [])
        self.sync(5000)
        self.assertEqual(self.gh.calls, [])

    def test_finish_marks_ready_or_reports_failure(self):
        st = {"pr": 11, "node": "PR_x"}
        self.assertTrue(E.finish(self.gh, st, "T", "B"))
        self.assertEqual(self.gh.calls[0], ("PATCH", "/pulls/11", {"title": "T", "body": "B"}))
        self.assertFalse(E.finish(FakeGH({"errors": [{"message": "no"}]}), st, "T", "B"))
        self.assertFalse(E.finish(FakeGH(), {"pr": 11}, "T", "B"))

    def test_report_comments_on_the_early_pr(self):
        open(os.path.join(self.wd, "b.txt"), "w").write("b")
        self.sync(1000)
        self.assertEqual(E.report(self.gh, 5, "w1", "Task failed"), 11)
        self.assertEqual(self.gh.calls[-1], ("POST", "/issues/11/comments", {"body": "Task failed"}))
        self.assertIsNone(E.report(self.gh, 6, "w1", "x"))


if __name__ == "__main__":
    unittest.main()
