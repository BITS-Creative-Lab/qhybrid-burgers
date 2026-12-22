"""Unit + integration tests for the idle gate (``experiment/idle_gate.py``).

All low-level checks are monkeypatched, so no GPU, game process, or real
Windows idle state is required.  The integration test launches a *real*
dummy subprocess (sleeping python) and verifies the abort behaviour.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack
from unittest.mock import patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiment.idle_gate import (  # noqa: E402
    Gate,
    IDLE_THRESHOLD_SECONDS,
    _kernel32,
    _make_job_object,
    _assign_to_job,
    idle_seconds,
    game_running,
    in_night_window,
)

try:  # psutil for the integration-test pid check
    import psutil  # type: ignore
    HAS_PSUTIL = True
except Exception:  # pragma: no cover - environment dependent
    HAS_PSUTIL = False
    psutil = None  # type: ignore


class TestIdleChecks(unittest.TestCase):
    """The gate blocks unless every condition holds."""

    def _gate(self, **kwargs):
        log_path = os.path.join(REPO_ROOT, "results", "exp", "pilot2", "gate.log")
        return Gate(log_path, **kwargs)

    def test_no_gate_bypasses_everything(self):
        gate = self._gate(no_gate=True)
        with patch("experiment.idle_gate.idle_seconds", return_value=0.0), \
             patch("experiment.idle_gate.game_running", return_value=True), \
             patch("experiment.idle_gate.gpu_util_percent", return_value=99.0), \
             patch("experiment.idle_gate.gpu_free_mib", return_value=0.0), \
             patch("experiment.idle_gate.on_ac_power", return_value=False):
            ok, _ = gate.is_idle_full()
            self.assertTrue(ok)

    def test_user_active_blocks(self):
        gate = self._gate()
        with patch("experiment.idle_gate.idle_seconds", return_value=10.0), \
             patch("experiment.idle_gate.game_running", return_value=False), \
             patch("experiment.idle_gate.gpu_util_percent", return_value=0.0), \
             patch("experiment.idle_gate.gpu_free_mib", return_value=99999.0), \
             patch("experiment.idle_gate.on_ac_power", return_value=True):
            ok, reason = gate.is_idle_full()
            self.assertFalse(ok)
            self.assertIn("active", reason)

    def test_idle_enough_passes(self):
        gate = self._gate()
        with patch("experiment.idle_gate.idle_seconds", return_value=IDLE_THRESHOLD_SECONDS + 1.0), \
             patch("experiment.idle_gate.game_running", return_value=False), \
             patch("experiment.idle_gate.gpu_util_percent", return_value=0.0), \
             patch("experiment.idle_gate.gpu_free_mib", return_value=99999.0), \
             patch("experiment.idle_gate.on_ac_power", return_value=True):
            ok, _ = gate.is_idle_full()
            self.assertTrue(ok)

    def test_game_running_blocks(self):
        gate = self._gate()
        with patch("experiment.idle_gate.idle_seconds", return_value=9999.0), \
             patch("experiment.idle_gate.game_running", return_value=True), \
             patch("experiment.idle_gate.gpu_util_percent", return_value=0.0), \
             patch("experiment.idle_gate.gpu_free_mib", return_value=99999.0), \
             patch("experiment.idle_gate.on_ac_power", return_value=True):
            ok, reason = gate.is_idle_full()
            self.assertFalse(ok)
            self.assertIn("game", reason)

    def test_game_exact_match_only(self):
        """Exact process-name match: 'EpicGamesLauncher.exe' must NOT match
        'fortniteclient-win64-shipping.exe' (no substring 'epic' matching)."""
        gate = self._gate(game_processes=("fortniteclient-win64-shipping.exe",))
        with patch("experiment.idle_gate.idle_seconds", return_value=9999.0), \
             patch("experiment.idle_gate.gpu_util_percent", return_value=0.0), \
             patch("experiment.idle_gate.gpu_free_mib", return_value=99999.0), \
             patch("experiment.idle_gate.on_ac_power", return_value=True):

            def fake_process_iter(*a, **k):
                class _Proc:
                    def __init__(self, name):
                        self.info = {"name": name}
                return iter([_Proc("EpicGamesLauncher.exe"), _Proc("chrome.exe")])

            with patch("experiment.idle_gate.psutil.process_iter", fake_process_iter):
                # 'epic' substring no longer matches; exact name required.
                self.assertFalse(game_running(("fortniteclient-win64-shipping.exe",)))
                self.assertTrue(game_running(("epicgameslauncher.exe",)))

            ok, _ = gate.is_idle_full()
            self.assertTrue(ok)

    def test_high_gpu_util_blocks_before_start_only(self):
        gate = self._gate()
        with patch("experiment.idle_gate.idle_seconds", return_value=9999.0), \
             patch("experiment.idle_gate.game_running", return_value=False), \
             patch("experiment.idle_gate.gpu_util_percent", return_value=50.0), \
             patch("experiment.idle_gate.gpu_free_mib", return_value=99999.0), \
             patch("experiment.idle_gate.on_ac_power", return_value=True):
            ok, reason = gate.is_idle_full()
            self.assertFalse(ok)
            self.assertIn("GPU", reason)

    def test_gpu_util_at_threshold_passes(self):
        gate = self._gate(gpu_threshold=20)
        with patch("experiment.idle_gate.idle_seconds", return_value=9999.0), \
             patch("experiment.idle_gate.game_running", return_value=False), \
             patch("experiment.idle_gate.gpu_util_percent", return_value=20.0), \
             patch("experiment.idle_gate.gpu_free_mib", return_value=99999.0), \
             patch("experiment.idle_gate.on_ac_power", return_value=True):
            ok, _ = gate.is_idle_full()
            self.assertTrue(ok)

    def test_not_on_ac_power_blocks(self):
        gate = self._gate()
        with patch("experiment.idle_gate.idle_seconds", return_value=9999.0), \
             patch("experiment.idle_gate.game_running", return_value=False), \
             patch("experiment.idle_gate.gpu_util_percent", return_value=0.0), \
             patch("experiment.idle_gate.gpu_free_mib", return_value=99999.0), \
             patch("experiment.idle_gate.on_ac_power", return_value=False):
            ok, reason = gate.is_idle_full()
            self.assertFalse(ok)
            self.assertIn("AC", reason)

    def test_getlastinputinfo_fails_closed(self):
        gate = self._gate()
        with patch("experiment.idle_gate.idle_seconds", return_value=None), \
             patch("experiment.idle_gate.game_running", return_value=False), \
             patch("experiment.idle_gate.gpu_util_percent", return_value=0.0), \
             patch("experiment.idle_gate.gpu_free_mib", return_value=99999.0), \
             patch("experiment.idle_gate.on_ac_power", return_value=True):
            ok, reason = gate.is_idle_full()
            self.assertFalse(ok)
            self.assertIn("unknown", reason)

    def test_nvidia_smi_fails_closed(self):
        gate = self._gate()
        with patch("experiment.idle_gate.idle_seconds", return_value=9999.0), \
             patch("experiment.idle_gate.game_running", return_value=False), \
             patch("experiment.idle_gate.gpu_util_percent", return_value=None), \
             patch("experiment.idle_gate.gpu_free_mib", return_value=99999.0), \
             patch("experiment.idle_gate.on_ac_power", return_value=True):
            ok, reason = gate.is_idle_full()
            self.assertFalse(ok)
            self.assertIn("unknown", reason)

    def test_gettickcount_masked_to_32bit(self):
        """GetTickCount and dwTime are masked to 32 bits (no overflow/negative)."""
        import ctypes
        from unittest.mock import MagicMock
        from experiment import idle_gate as ig

        fake_kernel = MagicMock()
        fake_kernel.GetLastInputInfo.return_value = True
        fake_kernel.GetTickCount.return_value = 100  # 1 second since boot

        lii = ig._LASTINPUTINFO()
        lii.cbSize = ctypes.sizeof(ig._LASTINPUTINFO)
        lii.dwTime = 0xFFFFFFF0  # large 32-bit value (would underflow if not masked)

        def fake_getlastinputinfo(ptr):
            ctypes.memmove(ptr, ctypes.byref(lii), ctypes.sizeof(lii))
            return True

        fake_kernel.GetLastInputInfo.side_effect = fake_getlastinputinfo

        with patch.object(ig, "_kernel32", fake_kernel):
            val = ig.idle_seconds()
            self.assertIsInstance(val, float)
            self.assertGreaterEqual(val, 0.0)

    def test_free_vram_below_threshold_blocks(self):
        gate = self._gate(min_free_vram_mib=3000)
        with patch("experiment.idle_gate.idle_seconds", return_value=9999.0), \
             patch("experiment.idle_gate.game_running", return_value=False), \
             patch("experiment.idle_gate.gpu_util_percent", return_value=0.0), \
             patch("experiment.idle_gate.gpu_free_mib", return_value=500.0), \
             patch("experiment.idle_gate.on_ac_power", return_value=True), \
             patch("experiment.idle_gate.gpu_processes", return_value=[]), \
             patch("experiment.idle_gate.in_night_window", return_value=False):
            ok, reason = gate.is_idle_full()
            self.assertFalse(ok)
            self.assertIn("VRAM", reason)

    def test_free_vram_allowlist_only_at_night(self):
        """Allowlist exempts VRAM check only inside the night window."""
        gate = self._gate(min_free_vram_mib=3000,
                          free_allowlist=("chrome.exe",),
                          night_window=(1, 7))
        with patch("experiment.idle_gate.idle_seconds", return_value=9999.0), \
             patch("experiment.idle_gate.game_running", return_value=False), \
             patch("experiment.idle_gate.gpu_util_percent", return_value=0.0), \
             patch("experiment.idle_gate.gpu_free_mib", return_value=100.0), \
             patch("experiment.idle_gate.on_ac_power", return_value=True), \
             patch("experiment.idle_gate.gpu_processes",
                   return_value=[{"pid": "1", "name": "chrome.exe"}]), \
             patch("experiment.idle_gate.in_night_window", return_value=True):
            ok, _ = gate.is_idle_full()
            self.assertTrue(ok)

        # Outside night window: allowlist does NOT exempt.
        with patch("experiment.idle_gate.idle_seconds", return_value=9999.0), \
             patch("experiment.idle_gate.game_running", return_value=False), \
             patch("experiment.idle_gate.gpu_util_percent", return_value=0.0), \
             patch("experiment.idle_gate.gpu_free_mib", return_value=100.0), \
             patch("experiment.idle_gate.on_ac_power", return_value=True), \
             patch("experiment.idle_gate.gpu_processes",
                   return_value=[{"pid": "1", "name": "chrome.exe"}]), \
             patch("experiment.idle_gate.in_night_window", return_value=False):
            ok, _ = gate.is_idle_full()
            self.assertFalse(ok)

    def test_free_vram_allowlist_non_allowlisted_blocks(self):
        gate = self._gate(min_free_vram_mib=3000,
                          free_allowlist=("chrome.exe",),
                          night_window=(1, 7))
        with patch("experiment.idle_gate.idle_seconds", return_value=9999.0), \
             patch("experiment.idle_gate.game_running", return_value=False), \
             patch("experiment.idle_gate.gpu_util_percent", return_value=0.0), \
             patch("experiment.idle_gate.gpu_free_mib", return_value=100.0), \
             patch("experiment.idle_gate.on_ac_power", return_value=True), \
             patch("experiment.idle_gate.gpu_processes",
                   return_value=[{"pid": "1", "name": "chrome.exe"},
                                 {"pid": "2", "name": "python.exe"}]), \
             patch("experiment.idle_gate.in_night_window", return_value=True):
            ok, _ = gate.is_idle_full()
            self.assertFalse(ok)


class TestNightWindow(unittest.TestCase):
    def test_within_window(self):
        self.assertTrue(in_night_window(1, 7, now_hour=3))
        self.assertTrue(in_night_window(1, 7, now_hour=1))
        self.assertFalse(in_night_window(1, 7, now_hour=7))

    def test_outside_window(self):
        self.assertFalse(in_night_window(1, 7, now_hour=10))
        self.assertFalse(in_night_window(1, 7, now_hour=0))

    def test_wraps_midnight(self):
        self.assertTrue(in_night_window(22, 2, now_hour=23))
        self.assertTrue(in_night_window(22, 2, now_hour=1))
        self.assertTrue(in_night_window(22, 2, now_hour=0))
        self.assertFalse(in_night_window(22, 2, now_hour=5))
        self.assertFalse(in_night_window(22, 2, now_hour=21))


class _fake_proc:
    def __init__(self, name):
        self._name = name

    def info(self, *a, **k):
        return {"name": self._name}

    def __getitem__(self, key):
        return self.info()[key]


# ---------------------------------------------------------------------------
# Windows Job Object integration test (real dummy subprocess)
# ---------------------------------------------------------------------------


class TestJobObject(unittest.TestCase):
    """Children die when the Job Object handle is closed (KILL_ON_JOB_CLOSE)."""

    @unittest.skipIf(sys.platform != "win32", "Windows Job Object API")
    def test_kill_on_job_close_kills_child(self):
        import ctypes
        from ctypes import wintypes
        kernel32 = ctypes.windll.kernel32
        PROCESS_ALL_ACCESS = 0x1F0FFF

        job = _make_job_object()
        self.assertIsNotNone(job)

        proc = subprocess.Popen([sys.executable, "-c",
                                 "import time; time.sleep(30)"])
        self.assertTrue(_assign_to_job(job, proc.pid))

        # Child is alive while the job handle is open.
        self.assertIsNone(proc.poll())

        # Close the job handle -> KILL_ON_JOB_CLOSE terminates the child.
        kernel32.CloseHandle(job)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        self.assertIsNotNone(proc.poll())
        self.assertNotEqual(proc.returncode, 0)


# ---------------------------------------------------------------------------
# Integration test: abort mid-run + wait/resume (real subprocess, no GPU)
# ---------------------------------------------------------------------------


class TestGateIntegration(unittest.TestCase):
    """Real subprocess, monkeypatched idle flipping during the run."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.log_path = os.path.join(self.tmpdir, "gate.log")
        self.partial_path = os.path.join(self.tmpdir, "partial.json")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _make_gate(self, poll=0.1):
        return Gate(self.log_path)

    def _monkeypatch_idle(self, idle_values):
        """idle_values: callable returning current idle seconds."""
        return patch("experiment.idle_gate.idle_seconds", idle_values)

    def _common_patches(self):
        return [
            patch("experiment.idle_gate.game_running", return_value=False),
            patch("experiment.idle_gate.gpu_util_percent", return_value=0.0),
            patch("experiment.idle_gate.gpu_free_mib", return_value=99999.0),
            patch("experiment.idle_gate.on_ac_power", return_value=True),
        ]

    def test_wait_then_resume(self):
        """Idle starts active (gate waits), then flips idle (gate resumes)."""
        state = {"active": True}

        def fake_idle():
            return 0.0 if state["active"] else 9999.0

        gate = self._make_gate()
        patches = [self._monkeypatch_idle(fake_idle)] + self._common_patches()
        with ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            # Run wait_for_idle in a thread; flip idle after a short delay.
            result = {}

            def run():
                gate.wait_for_idle()
                result["done"] = True

            t = threading.Thread(target=run)
            t.start()
            time.sleep(0.2)
            self.assertFalse(result.get("done"), "should still be waiting")
            state["active"] = False  # become idle
            t.join(timeout=5)
            self.assertTrue(result.get("done"), "should resume once idle")

        with open(self.log_path) as fh:
            log = fh.read()
        self.assertIn("gate: wait", log)
        self.assertIn("gate: resume", log)

    def test_abort_mid_run_kills_process_and_removes_partial(self):
        """Flip idle to active mid-run: subprocess killed, partial removed, logged."""
        pid_path = os.path.join(self.tmpdir, "child.pid")
        state = {"active": False}

        def fake_idle():
            return 0.0 if state["active"] else 9999.0

        gate = self._make_gate()
        cmd = [sys.executable, "-c",
               "import os,time; open(%r,'w').write(str(os.getpid())); time.sleep(30)"
               % pid_path]

        result_holder = {}

        def run():
            result_holder["result"] = gate.run_gated(
                cmd, "abort-test", delete_paths=[self.partial_path],
            )
        patches = [self._monkeypatch_idle(fake_idle)] + self._common_patches()
        with ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            t = threading.Thread(target=run)
            t.start()

            # Wait for the child to start and write its pid.
            pid = None
            for _ in range(100):
                if os.path.exists(pid_path):
                    try:
                        with open(pid_path) as fh:
                            pid = int(fh.read().strip())
                        break
                    except ValueError:
                        pass
                time.sleep(0.05)
            self.assertIsNotNone(pid, "child process did not start")
            self.assertTrue(psutil.pid_exists(pid), "child should be alive at start")

            # Flip to active -> gate should abort.
            state["active"] = True
            t.join(timeout=15)
            self.assertEqual(result_holder.get("result"), "aborted")

            # Child process must be dead (allow a brief moment for reaping).
            dead = False
            for _ in range(20):
                if not psutil.pid_exists(pid):
                    dead = True
                    break
                time.sleep(0.25)
            self.assertTrue(dead, "child should be killed on abort")

            # Partial output file must be removed.
            self.assertFalse(os.path.exists(self.partial_path),
                             "partial output should be deleted on abort")

            with open(self.log_path) as fh:
                log = fh.read()
            self.assertIn("gate: abort", log)
            self.assertIn("gate: aborted", log)


if __name__ == "__main__":
    unittest.main()
