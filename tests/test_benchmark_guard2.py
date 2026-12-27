"""Unit tests for the Windows-tolerant guard in experiment.benchmark_quantum_fm_clean2.

nvidia-smi is faked.  The guard must pass on an idle machine with display-only
(type G) processes, refuse on a compute process (type C or C+G) other than this
run's own PID, refuse when any utilization reading is above 5%, and refuse when
used GPU memory is above 1024 MiB.
"""

import os
import subprocess
import unittest
from unittest.mock import patch

import experiment.benchmark_quantum_fm_clean2 as m


def _fake_completed_process(stdout, returncode=0, stderr=""):
    return subprocess.CompletedProcess(["nvidia-smi"], returncode, stdout, stderr)


PROCESSES_HEADER = """\
+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
| GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|=========================================================================================|
"""

PROCESSES_FOOTER = "+-----------------------------------------------------------------------------------------+\n"


def make_table(*rows):
    return PROCESSES_HEADER + "".join(rows) + PROCESSES_FOOTER


TABLE_DISPLAY = make_table(
    "|    0   N/A  N/A            1108    G    C:\\Windows\\explorer.exe               N/A      |\n",
    "|    0   N/A  N/A            3152    G    ...TextInputHost.exe                   N/A      |\n",
)

TABLE_EMPTY = make_table()


class FakeSMI:
    """Fake subprocess.run for nvidia-smi calls."""

    def __init__(self, table, mem_mib, utils):
        self.table = table
        self.mem_mib = mem_mib
        self.utils = iter(utils)
        self._last = 0

    def __call__(self, cmd, **kwargs):
        if cmd[0] != "nvidia-smi":
            raise AssertionError("unexpected command: %r" % (cmd,))
        if len(cmd) == 1:  # plain nvidia-smi -> process table with Type column
            return _fake_completed_process(self.table)
        if "--query-gpu=memory.used" in cmd:
            return _fake_completed_process("%d\n" % self.mem_mib)
        # clocks.current.sm,clocks.current.graphics,temperature.gpu,utilization.gpu
        try:
            util = next(self.utils)
        except StopIteration:
            util = self._last
        self._last = util
        return _fake_completed_process("1500,1500,42,%d\n" % util)


EXPECTED_THRESHOLDS = {
    "utilization_refuse_percent": 5.0,
    "utilization_readings": 5,
    "utilization_reading_gap_s": 1,
    "memory_refuse_mib": 1024.0,
}


class GuardTests(unittest.TestCase):
    def _guard(self, fake_smi):
        with patch.object(m.subprocess, "run", side_effect=fake_smi), \
             patch.object(m.time, "sleep"):
            return m.check_guard()

    def test_pass_idle_with_display_processes(self):
        ok, info = self._guard(FakeSMI(TABLE_DISPLAY, 640, [1, 2, 3, 4, 5]))
        self.assertTrue(ok)
        self.assertEqual(info["utilization_readings_percent"], [1, 2, 3, 4, 5])
        self.assertEqual(info["utilization_max_percent"], 5)
        self.assertEqual(info["memory_used_mib"], 640.0)
        self.assertEqual(info["guard_thresholds"], EXPECTED_THRESHOLDS)
        self.assertEqual(info["refused_processes"], [])
        allowed = info["allowed_processes"]
        self.assertEqual(len(allowed), 2)
        self.assertTrue(all(p["type"] == "G" for p in allowed))
        self.assertEqual([p["name"] for p in allowed],
                         ["C:\\Windows\\explorer.exe", "...TextInputHost.exe"])

    def test_own_compute_process_is_allowed(self):
        pid = os.getpid()
        table = make_table(
            "|    0   N/A  N/A            1108    G    C:\\Windows\\explorer.exe               N/A      |\n",
            "|    0   N/A  N/A            %d    C+G   python.exe                         N/A      |\n" % pid,
        )
        ok, info = self._guard(FakeSMI(table, 640, [1, 1, 1, 1, 1]))
        self.assertTrue(ok)
        self.assertEqual(info["own_process"], [{"pid": pid, "name": "python.exe",
                                                "type": "C+G", "memory": "N/A"}])
        self.assertEqual(info["refused_processes"], [])

    def test_refuse_compute_process_other_than_own(self):
        table = make_table(
            "|    0   N/A  N/A            1108    G    C:\\Windows\\explorer.exe               N/A      |\n",
            "|    0   N/A  N/A            9999    C    cuda_compute.exe                   400MiB   |\n",
        )
        ok, info = self._guard(FakeSMI(table, 640, [1, 1, 1, 1, 1]))
        self.assertFalse(ok)
        self.assertEqual(len(info["refused_processes"]), 1)
        self.assertEqual(info["refused_processes"][0]["pid"], 9999)
        self.assertEqual(info["refused_processes"][0]["type"], "C")
        self.assertTrue(any("compute" in r for r in info["refuse_reasons"]))

    def test_refuse_utilization_above_5_percent(self):
        ok, info = self._guard(FakeSMI(TABLE_EMPTY, 640, [1, 1, 6, 1, 1]))
        self.assertFalse(ok)
        self.assertEqual(info["utilization_max_percent"], 6)
        self.assertTrue(any("utilization" in r for r in info["refuse_reasons"]))

    def test_refuse_memory_above_1024_mib(self):
        ok, info = self._guard(FakeSMI(TABLE_EMPTY, 2000, [1, 1, 1, 1, 1]))
        self.assertFalse(ok)
        self.assertEqual(info["memory_used_mib"], 2000.0)
        self.assertTrue(any("memory" in r for r in info["refuse_reasons"]))

    def test_at_threshold_is_allowed(self):
        ok, info = self._guard(FakeSMI(TABLE_EMPTY, 1024, [5, 5, 5, 5, 5]))
        self.assertTrue(ok)
        self.assertEqual(info["refuse_reasons"], [])


if __name__ == "__main__":
    unittest.main()
