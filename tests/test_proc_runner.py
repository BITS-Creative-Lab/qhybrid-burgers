import os, re, sys, time, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "agent"))
try:
    import psutil
    import proc_runner
except ImportError:
    psutil = None

PARENT_EXITS_CHILD_LIVES = (
    "import subprocess, sys, time\n"
    "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
    "print('CHILD', c.pid, flush=True)\n"
    "time.sleep(2)\n"
)


def _alive(pid):
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


@unittest.skipIf(psutil is None, "psutil is required")
class ProcRunner(unittest.TestCase):
    def test_leftover_child_does_not_block_and_is_killed(self):
        t0 = time.time()
        rc, out = proc_runner.run_agent([sys.executable, "-c", PARENT_EXITS_CHILD_LIVES], ".", os.environ.copy(),
                                        60, {}, lambda p: p.kill())
        self.assertLess(time.time() - t0, 30)
        self.assertEqual(rc, 0)
        pid = int(re.search(r"CHILD (\d+)", out).group(1))
        for _ in range(20):
            if not _alive(pid): break
            time.sleep(0.25)
        self.assertFalse(_alive(pid))

    def test_timeout_returns_124(self):
        t0 = time.time()
        rc, out = proc_runner.run_agent([sys.executable, "-c", "import time; time.sleep(120)"], ".", os.environ.copy(),
                                        2, {}, lambda p: p.kill())
        self.assertEqual(rc, 124)
        self.assertTrue(out.startswith("TIMEOUT"))
        self.assertLess(time.time() - t0, 30)


if __name__ == "__main__":
    unittest.main()
