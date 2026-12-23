"""Retry behaviour: RESET clears failed/blocked state, old work dirs are removed even when read-only."""
import os, stat, sys, tempfile, unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "agent"))
import routing as R
import fsutil


def c(i, body, assoc="OWNER"):
    return {"id": i, "body": body, "author_association": assoc}


class ResetPending(unittest.TestCase):
    def test_reset_after_failure(self):
        self.assertTrue(R.reset_pending([c(1, "CLAIM a x"), c(2, "Failed on `w`: boom\nPost `RESET` to retry."), c(3, "RESET")]))
        self.assertTrue(R.reset_pending([c(2, "Blocked on `w`: limits"), c(3, "RESET")]))

    def test_no_reset_or_old_reset(self):
        self.assertFalse(R.reset_pending([c(1, "CLAIM a x"), c(2, "Failed on `w`: boom")]))
        self.assertFalse(R.reset_pending([c(1, "RESET"), c(2, "CLAIM a x"), c(3, "Failed on `w`: boom")]))

    def test_untrusted_reset_ignored(self):
        self.assertFalse(R.reset_pending([c(2, "Failed on `w`: boom"), c(3, "RESET", assoc="NONE")]))

    def test_strip_busy_keeps_other_labels(self):
        i = {"labels": [{"name": "agent-task"}, {"name": "state:failed"}, {"name": "target:x"}]}
        self.assertEqual([l["name"] for l in R.strip_busy(i)["labels"]], ["agent-task", "target:x"])
        j = {"labels": [{"name": "agent-task"}, {"name": "state:failed"}], "author_association": "OWNER"}
        self.assertFalse(R.eligible({"id": "x", "vram_gb": 0}, j))
        self.assertTrue(R.eligible({"id": "x", "vram_gb": 0}, R.strip_busy(j)))


class RmtreeForce(unittest.TestCase):
    def test_removes_readonly_files(self):
        d = os.path.join(tempfile.mkdtemp(), "old")
        os.makedirs(os.path.join(d, "sub"))
        p = os.path.join(d, "sub", "obj")
        open(p, "w").write("x")
        os.chmod(p, stat.S_IREAD)
        fsutil.rmtree_force(d)
        self.assertFalse(os.path.exists(d))

    def test_missing_path_is_fine(self):
        fsutil.rmtree_force(os.path.join(tempfile.mkdtemp(), "nope"))


if __name__ == "__main__":
    unittest.main()
