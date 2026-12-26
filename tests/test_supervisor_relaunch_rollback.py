import os, sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "agent"))
import supervisor


class RollbackNeededTests(unittest.TestCase):
    def test_early_error_rolls_back(self):
        self.assertTrue(supervisor.rollback_needed(1, 5))
        self.assertTrue(supervisor.rollback_needed(-1, supervisor.SELF_EARLY_DEATH - 1))

    def test_clean_exit_does_not(self):
        self.assertFalse(supervisor.rollback_needed(0, 5))

    def test_late_error_does_not(self):
        self.assertFalse(supervisor.rollback_needed(1, supervisor.SELF_EARLY_DEATH))
        self.assertFalse(supervisor.rollback_needed(1, 3600))


if __name__ == "__main__":
    unittest.main()
