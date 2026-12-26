import os, sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "agent"))
import taskcheck as T

REJECTED_RUN = (r"! permission requested: external_directory (C:\Users\prady\counkill-work\issue-70-prady-laptop\*); auto-rejecting" "\n"
                "Error: The user rejected permission to use this specific tool call.")


class HasReport(unittest.TestCase):
    def test_report_in_results_counts(self):
        self.assertTrue(T.has_report(["journal/x.md", "results/REPORT_gpu_sweep_w1.md"]))
        self.assertTrue(T.has_report(["results\\REPORT_gpu_sweep_w1.md"]))

    def test_other_files_do_not_count(self):
        self.assertFalse(T.has_report([]))
        self.assertFalse(T.has_report(["journal/2026-12-26_w1_issue70.md"]))
        self.assertFalse(T.has_report(["results/exp/REPORT_x.md", "docs/REPORT_x.md", "results/REPORT_x.txt", "results/notes.md"]))


class Messages(unittest.TestCase):
    def test_permission_trouble_detected_in_the_real_failed_run(self):
        self.assertTrue(T.permission_trouble(REJECTED_RUN))
        self.assertFalse(T.permission_trouble("Ran 119 tests OK"))
        self.assertFalse(T.permission_trouble(None))

    def test_failure_message(self):
        self.assertIn("rule 8", T.failure_message("Ran 3 tests"))
        self.assertNotIn("permission", T.failure_message("Ran 3 tests"))
        self.assertIn("permission check", T.failure_message(REJECTED_RUN))

    def test_nudge_tells_agent_to_stay_in_folder(self):
        self.assertIn("relative paths", T.NUDGE)
        self.assertIn("REPORT", T.NUDGE)


if __name__ == "__main__":
    unittest.main()
