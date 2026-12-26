import os, subprocess, sys, tempfile, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "agent"))
import supervisor as S


def g(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def put(repo, rel, text):
    p = os.path.join(repo, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w").write(text)


class Pure(unittest.TestCase):
    def test_needs_restart(self):
        self.assertTrue(S.needs_restart(["docs/a.md", "agent/agentd.py"]))
        self.assertTrue(S.needs_restart(["agent\\taskcheck.py"]))
        self.assertTrue(S.needs_restart(["agent/config.example.json"]))
        for files in ([], ["results/x.json", "AGENTS.md", "tests/test_x.py"], ["agent/config.json"], ["agent/__pycache__/a.pyc"]):
            self.assertFalse(S.needs_restart(files))

    def test_roster_status(self):
        body = '<!--worker:{"id": "w1", "status": "idle", "task": null}-->\n**w1** - idle'
        other = '<!--worker:{"id": "w2", "status": "busy"}-->\n**w2**'
        self.assertEqual(S.roster_status([{"body": other}, {"body": body}], "w1"), "idle")
        self.assertEqual(S.roster_status([{"body": other}], "w1"), None)
        busy = '<!--worker:{"id": "w1", "status": "reviewing PR #9"}-->'
        self.assertEqual(S.roster_status([{"body": busy}], "w1"), "reviewing PR #9")
        self.assertIsNone(S.roster_status([{"body": "<!--worker:{broken-->\n"}], "w1"))


class Repos(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = self.tmp.name
        self.origin = os.path.join(t, "o.git")
        subprocess.run(["git", "init", "--bare", "-b", "main", self.origin], check=True, capture_output=True)
        self.dev = os.path.join(t, "dev")
        self.local = os.path.join(t, "local")
        subprocess.run(["git", "clone", self.origin, self.dev], check=True, capture_output=True)
        for k, v in (("user.name", "t"), ("user.email", "t@t")): g(self.dev, "config", k, v)
        put(self.dev, "agent/a.py", "1"); put(self.dev, "docs/d.md", "1")
        g(self.dev, "add", "-A"); g(self.dev, "commit", "-m", "init"); g(self.dev, "push", "origin", "HEAD:main")
        subprocess.run(["git", "clone", self.origin, self.local], check=True, capture_output=True)
        for k, v in (("user.name", "t"), ("user.email", "t@t")): g(self.local, "config", k, v)

    def tearDown(self):
        self.tmp.cleanup()

    def push(self, rel, text):
        put(self.dev, rel, text)
        g(self.dev, "add", "-A"); g(self.dev, "commit", "-m", rel); g(self.dev, "push", "origin", "HEAD:main")

    def test_up_to_date(self):
        self.assertIsNone(S.check_update(self.local, None))

    def test_docs_only_change_needs_no_restart_and_fast_forwards(self):
        self.push("docs/d.md", "2")
        u = S.check_update(self.local, None)
        self.assertEqual(u["files"], ["docs/d.md"])
        self.assertFalse(S.needs_restart(u["files"]))
        self.assertEqual(S.apply_update(self.local), u["remote"])
        self.assertEqual(open(os.path.join(self.local, "docs/d.md")).read(), "2")
        self.assertIsNone(S.check_update(self.local, None))

    def test_agent_change_is_detected(self):
        self.push("agent/a.py", "2"); self.push("docs/d.md", "3")
        u = S.check_update(self.local, None)
        self.assertTrue(S.needs_restart(u["files"]))
        S.apply_update(self.local)
        self.assertEqual(open(os.path.join(self.local, "agent/a.py")).read(), "2")

    def test_local_commit_ahead_is_not_an_update(self):
        put(self.local, "x.txt", "x"); g(self.local, "add", "-A"); g(self.local, "commit", "-m", "local")
        self.assertIsNone(S.check_update(self.local, None))

    def test_refuses_off_main_and_diverged(self):
        self.push("agent/a.py", "2")
        S.check_update(self.local, None)
        g(self.local, "checkout", "-b", "other")
        with self.assertRaises(RuntimeError): S.apply_update(self.local)
        g(self.local, "checkout", "main")
        put(self.local, "y.txt", "y"); g(self.local, "add", "-A"); g(self.local, "commit", "-m", "diverge")
        with self.assertRaises(RuntimeError): S.apply_update(self.local)


if __name__ == "__main__":
    unittest.main()
