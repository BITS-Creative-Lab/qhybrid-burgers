import os, sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "agent"))
import supervisor


class SelfRestartTests(unittest.TestCase):
    def test_supervisor_change_needs_self_restart(self):
        self.assertTrue(supervisor.needs_self_restart(["agent/supervisor.py"]))

    def test_imported_modules_need_self_restart(self):
        self.assertTrue(supervisor.needs_self_restart(["README.md", "agent/agentd.py"]))
        self.assertTrue(supervisor.needs_self_restart(["agent\\ghapi.py"]))

    def test_other_agent_files_do_not(self):
        self.assertFalse(supervisor.needs_self_restart(["agent/prompts.md", "agent/config.json"]))

    def test_non_agent_files_do_not(self):
        self.assertFalse(supervisor.needs_self_restart(["results/x.json", "docs/a.md", "tests/supervisor.py"]))

    def test_empty(self):
        self.assertFalse(supervisor.needs_self_restart([]))


if __name__ == "__main__":
    unittest.main()
