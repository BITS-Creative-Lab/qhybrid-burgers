import contextlib, io, os, sys, tempfile, types, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "agent"))
import progress


def task_text(d):
    p = os.path.join(d, "TASK.md")
    if not os.path.exists(p):
        return ""
    with open(p, encoding="utf-8") as f:
        return f.read()


class OverlapNote(unittest.TestCase):
    def setUp(self):
        progress._state.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_nothing_written_when_no_overlap_from_the_start(self):
        progress._note_overlap(self.d, {})
        self.assertEqual(task_text(self.d), "")

    def test_note_written_once_per_change(self):
        progress._note_overlap(self.d, {5: ["results/a.json", "docs/x.md"]})
        progress._note_overlap(self.d, {5: ["results/a.json", "docs/x.md"]})
        t = task_text(self.d)
        self.assertEqual(t.count("## UPDATE"), 1)
        self.assertIn("PR #5: results/a.json, docs/x.md", t)
        progress._note_overlap(self.d, {5: ["results/a.json"], 9: ["docs/x.md"]})
        self.assertEqual(task_text(self.d).count("## UPDATE"), 2)

    def test_note_when_overlap_clears(self):
        progress._note_overlap(self.d, {5: ["a"]})
        progress._note_overlap(self.d, {})
        progress._note_overlap(self.d, {})
        t = task_text(self.d)
        self.assertEqual(t.count("## UPDATE"), 2)
        self.assertIn("no other open PR touches your files any more", t)


class ReviewTick(unittest.TestCase):
    def test_review_folder_prints_console_line_only(self):
        with tempfile.TemporaryDirectory() as d:
            wd = os.path.join(d, "review-7-vaibhav-laptop")
            os.makedirs(wd)
            log = os.path.join(d, "out.log")
            with open(log, "w") as f:
                f.write("test_a ... ok\ntest_b ... ok\n")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                progress.tick(wd, log, 125)
            out = buf.getvalue()
            self.assertIn("[review] PR #7 vaibhav-laptop: running tests, 2.1 min", out)
            self.assertIn("test_b ... ok", out)
            self.assertEqual(os.listdir(wd), [])

    def test_unknown_folder_is_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "out.log")
            with open(log, "w") as f:
                f.write("x")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                progress.tick(d, log, 5)
            self.assertEqual(buf.getvalue(), "")


class ReviewLiveComment(unittest.TestCase):
    def test_review_tick_edits_the_live_comment_without_leaking_the_token(self):
        calls = []

        class FakeGH:
            def __init__(self, repo, token): pass
            def patch(self, path, body): calls.append((path, body))

        fake = types.ModuleType("ghapi")
        fake.GH = FakeGH
        old = sys.modules.get("ghapi")
        sys.modules["ghapi"] = fake
        env = progress._cfg()["token_env"]
        os.environ[env] = "SECRET-TOKEN"
        try:
            with tempfile.TemporaryDirectory() as d:
                wd = os.path.join(d, "review-7-w2")
                os.makedirs(wd)
                log = os.path.join(d, "out.log")
                with open(log, "w") as f:
                    f.write("test_a ... ok\nSECRET-TOKEN leaked?\n")
                progress._state[("review_cid", wd)] = 99
                with contextlib.redirect_stdout(io.StringIO()):
                    progress.tick(wd, log, 60)
        finally:
            del os.environ[env]
            if old is None:
                del sys.modules["ghapi"]
            else:
                sys.modules["ghapi"] = old
        self.assertEqual(calls[0][0], "/issues/comments/99")
        self.assertIn("Test run in progress", calls[0][1]["body"])
        self.assertNotIn("SECRET-TOKEN", calls[0][1]["body"])


if __name__ == "__main__":
    unittest.main()
