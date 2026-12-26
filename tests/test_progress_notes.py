import contextlib, io, os, sys, tempfile, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "agent"))
import progress


def task_text(d):
    p = os.path.join(d, "TASK.md")
    return open(p, encoding="utf-8").read() if os.path.exists(p) else ""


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
            open(log, "w").write("test_a ... ok\ntest_b ... ok\n")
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
            open(log, "w").write("x")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                progress.tick(d, log, 5)
            self.assertEqual(buf.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
