import os, subprocess, sys, tempfile, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agent"))
import sync


def g(cwd, *a):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=cwd,
                          capture_output=True, text=True, check=True).stdout.strip()


class SyncTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        t = self.tmp.name
        self.origin, self.work, self.other = (os.path.join(t, x) for x in ("origin", "work", "other"))
        os.makedirs(self.origin)
        g(self.origin, "init", "--bare", "-b", "main")
        g(t, "clone", self.origin, self.other)
        for name in ("a.txt", "b.txt"):
            open(os.path.join(self.other, name), "w").write("1\n")
        g(self.other, "add", "-A"); g(self.other, "commit", "-m", "init"); g(self.other, "push", "origin", "HEAD:main")
        g(t, "clone", self.origin, self.work)
        g(self.work, "checkout", "-b", "task/1-w", "origin/main")
        g(self.work, "config", "user.name", "t"); g(self.work, "config", "user.email", "t@t")
        open(os.path.join(self.work, ".git", "council_base"), "w").write("main")

    def push_other(self, name, text, msg):
        open(os.path.join(self.other, name), "w").write(text)
        g(self.other, "add", "-A"); g(self.other, "commit", "-m", msg); g(self.other, "push", "origin", "HEAD:main")

    def test_current(self):
        self.assertEqual(sync.merge_main(self.work, None)["status"], "current")

    def test_fast_forward_keeps_uncommitted_work(self):
        open(os.path.join(self.work, "new.txt"), "w").write("mine\n")
        self.push_other("b.txt", "2\n", "update b")
        r = sync.merge_main(self.work, None)
        self.assertEqual(r["status"], "fast-forwarded")
        self.assertEqual(open(os.path.join(self.work, "b.txt")).read(), "2\n")
        self.assertTrue(os.path.exists(os.path.join(self.work, "new.txt")))
        self.assertEqual(sync.merge_main(self.work, None)["status"], "current")

    def test_merge_commit_when_branch_has_commits(self):
        open(os.path.join(self.work, "mine.txt"), "w").write("x\n")
        g(self.work, "add", "-A"); g(self.work, "commit", "-m", "mine")
        self.push_other("b.txt", "2\n", "update b")
        self.assertEqual(sync.merge_main(self.work, None)["status"], "merged")
        self.assertEqual(sync.branch_files(self.work), ["mine.txt"])

    def test_conflict_is_aborted_and_reported(self):
        open(os.path.join(self.work, "a.txt"), "w").write("mine\n")
        g(self.work, "add", "-A"); g(self.work, "commit", "-m", "mine")
        self.push_other("a.txt", "theirs\n", "update a")
        r = sync.merge_main(self.work, None)
        self.assertEqual(r["status"], "conflict")
        self.assertEqual(r["files"], ["a.txt"])
        self.assertEqual(open(os.path.join(self.work, "a.txt")).read(), "mine\n")
        self.assertEqual(g(self.work, "status", "--porcelain"), "")

    def test_overlapping_uncommitted_edit_is_deferred_not_lost(self):
        open(os.path.join(self.work, "a.txt"), "w").write("unsaved\n")
        self.push_other("a.txt", "theirs\n", "update a")
        r = sync.merge_main(self.work, None)
        self.assertEqual(r["status"], "deferred")
        self.assertEqual(open(os.path.join(self.work, "a.txt")).read(), "unsaved\n")
        self.assertEqual(r["also_edited"], ["a.txt"])

    def test_describe_flags_agent_changes(self):
        res = {"status": "fast-forwarded", "behind": 1, "old": "a", "new": "b", "changed": ["agent/x.py"]}
        self.assertIn("restart this worker", sync.describe(res))

    def test_overlaps_filters_own_branch_and_other_bases(self):
        class FakeGH:
            def get(self, path, **kw):
                if path == "/pulls":
                    return [{"number": 5, "head": {"ref": "task/2-v"}, "base": {"ref": "main"}},
                            {"number": 6, "head": {"ref": "task/1-w"}, "base": {"ref": "main"}},
                            {"number": 7, "head": {"ref": "old"}, "base": {"ref": "exp"}}]
                return [{"filename": "a.txt"}, {"filename": "z.txt"}]
        self.assertEqual(sync.overlaps(FakeGH(), ["a.txt", "q.txt"], "task/1-w", "main"), {5: ["a.txt"]})


if __name__ == "__main__":
    unittest.main()
