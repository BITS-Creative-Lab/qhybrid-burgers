import os, sys, tempfile, time, unittest

import psutil

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agent"))
import proc_runner

SLEEPER = "import time; time.sleep(300)"


def _alive(pid):
    try:
        p = psutil.Process(pid)
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _kill(p):
    p.kill()


class OrphanSweep(unittest.TestCase):
    def _pidfile(self):
        fd, path = tempfile.mkstemp(suffix=".pid")
        os.close(fd)
        self.addCleanup(lambda: os.path.exists(path) and os.remove(path))
        return path

    def test_orphan_left_after_parent_exits_is_killed(self):
        pidfile = self._pidfile()
        parent = ("import subprocess, sys; "
                  f"c = subprocess.Popen([sys.executable, '-c', {SLEEPER!r}]); "
                  f"open({pidfile!r}, 'w').write(str(c.pid))")
        rc, _ = proc_runner.run_agent([sys.executable, "-c", parent], ".", os.environ.copy(), 30, {}, _kill)
        self.assertEqual(rc, 0)
        pid = int(open(pidfile).read())
        time.sleep(1)
        self.assertFalse(_alive(pid), "orphaned helper was not killed")

    def test_timeout_returns_124_and_kills_child(self):
        pidfile = self._pidfile()
        parent = ("import subprocess, sys, time; "
                  f"c = subprocess.Popen([sys.executable, '-c', {SLEEPER!r}]); "
                  f"open({pidfile!r}, 'w').write(str(c.pid)); time.sleep(300)")
        t0 = time.time()
        rc, out = proc_runner.run_agent([sys.executable, "-c", parent], ".", os.environ.copy(), 4, {}, _kill)
        self.assertEqual(rc, 124)
        self.assertLess(time.time() - t0, 25)
        self.assertTrue(out.startswith("TIMEOUT"))
        pid = int(open(pidfile).read())
        time.sleep(1)
        self.assertFalse(_alive(pid), "child survived the timeout")


if __name__ == "__main__":
    unittest.main()
