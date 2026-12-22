"""Unit tests for the idle gate (``experiment/idle_gate.py``).

All low-level checks are monkeypatched, so no GPU, game process, or real
Windows idle state is required.
"""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in __import__("sys").path:
    __import__("sys").path.insert(0, REPO_ROOT)

from experiment.idle_gate import (  # noqa: E402
    Gate,
    IDLE_THRESHOLD_SECONDS,
    in_night_window,
    idle_seconds,
)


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
             patch("experiment.idle_gate.on_ac_power", return_value=False):
            ok, _ = gate.is_idle()
            self.assertTrue(ok)

    def test_user_active_blocks(self):
        gate = self._gate()
        with patch("experiment.idle_gate.idle_seconds", return_value=10.0), \
             patch("experiment.idle_gate.game_running", return_value=False), \
             patch("experiment.idle_gate.gpu_util_percent", return_value=0.0), \
             patch("experiment.idle_gate.on_ac_power", return_value=True):
            ok, reason = gate.is_idle()
            self.assertFalse(ok)
            self.assertIn("active", reason)

    def test_idle_enough_passes(self):
        gate = self._gate()
        with patch("experiment.idle_gate.idle_seconds", return_value=IDLE_THRESHOLD_SECONDS + 1.0), \
             patch("experiment.idle_gate.game_running", return_value=False), \
             patch("experiment.idle_gate.gpu_util_percent", return_value=0.0), \
             patch("experiment.idle_gate.on_ac_power", return_value=True):
            ok, _ = gate.is_idle()
            self.assertTrue(ok)

    def test_game_running_blocks(self):
        gate = self._gate()
        with patch("experiment.idle_gate.idle_seconds", return_value=9999.0), \
             patch("experiment.idle_gate.game_running", return_value=True), \
             patch("experiment.idle_gate.gpu_util_percent", return_value=0.0), \
             patch("experiment.idle_gate.on_ac_power", return_value=True):
            ok, reason = gate.is_idle()
            self.assertFalse(ok)
            self.assertIn("game", reason)

    def test_high_gpu_util_blocks(self):
        gate = self._gate()
        with patch("experiment.idle_gate.idle_seconds", return_value=9999.0), \
             patch("experiment.idle_gate.game_running", return_value=False), \
             patch("experiment.idle_gate.gpu_util_percent", return_value=50.0), \
             patch("experiment.idle_gate.on_ac_power", return_value=True):
            ok, reason = gate.is_idle()
            self.assertFalse(ok)
            self.assertIn("GPU", reason)

    def test_gpu_util_at_threshold_passes(self):
        gate = self._gate(gpu_threshold=20)
        with patch("experiment.idle_gate.idle_seconds", return_value=9999.0), \
             patch("experiment.idle_gate.game_running", return_value=False), \
             patch("experiment.idle_gate.gpu_util_percent", return_value=20.0), \
             patch("experiment.idle_gate.on_ac_power", return_value=True):
            ok, _ = gate.is_idle()
            self.assertTrue(ok)

    def test_not_on_ac_power_blocks(self):
        gate = self._gate()
        with patch("experiment.idle_gate.idle_seconds", return_value=9999.0), \
             patch("experiment.idle_gate.game_running", return_value=False), \
             patch("experiment.idle_gate.gpu_util_percent", return_value=0.0), \
             patch("experiment.idle_gate.on_ac_power", return_value=False):
            ok, reason = gate.is_idle()
            self.assertFalse(ok)
            self.assertIn("AC", reason)

    def test_first_blocking_condition_reported(self):
        """Only the first failing condition is reported."""
        gate = self._gate()
        with patch("experiment.idle_gate.idle_seconds", return_value=5.0), \
             patch("experiment.idle_gate.game_running", return_value=True), \
             patch("experiment.idle_gate.gpu_util_percent", return_value=99.0), \
             patch("experiment.idle_gate.on_ac_power", return_value=False):
            ok, reason = gate.is_idle()
            self.assertFalse(ok)
            self.assertIn("active", reason)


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


if __name__ == "__main__":
    unittest.main()
