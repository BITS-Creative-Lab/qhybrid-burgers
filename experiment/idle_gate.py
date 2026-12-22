"""Idle gate for Windows training machines.

Conditions (all must hold before *and* during a run):

* user idle time >= ``IDLE_THRESHOLD_SECONDS`` (Windows ``GetLastInputInfo``)
* no game process running (Fortnite / Epic Games / ...)
* ``nvidia-smi`` GPU utilization < ``GPU_UTIL_THRESHOLD`` percent
* AC power connected

The :class:`Gate` waits for idle before each run and aborts a run if the user
becomes active mid-run.  Runs are launched in a subprocess at
``BELOW_NORMAL`` priority so they never interfere with interactive use, and
the GPU is freed when a run is aborted.

The low-level checks are module-level functions so unit tests can monkeypatch
them without a GPU or a real Windows session.
"""

from __future__ import annotations

import ctypes
import datetime
import os
import subprocess
import sys
import time
from typing import Callable, List, Optional, Tuple

try:  # psutil is a project dependency but may be absent in test envs
    import psutil  # type: ignore
    HAS_PSUTIL = True
except Exception:  # pragma: no cover - environment dependent
    HAS_PSUTIL = False
    psutil = None  # type: ignore

IDLE_THRESHOLD_SECONDS = 10.0 * 60.0
GPU_UTIL_THRESHOLD = 20
POLL_INTERVAL = 5.0

GAME_PROCESS_SUBSTRINGS = (
    "fortnite",
    "epicgames",
    "epic",
    "pubg",
    "call of duty",
    "overwatch",
    "valorant",
    "rocket league",
    "apex legends",
)


# ---------------------------------------------------------------------------
# Low-level checks (module-level so tests can monkeypatch them)
# ---------------------------------------------------------------------------


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]


class _SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_byte),
        ("BatteryFlag", ctypes.c_byte),
        ("BatteryLifePercent", ctypes.c_byte),
        ("Reserved1", ctypes.c_byte),
        ("BatteryLifeTime", ctypes.c_ulong),
        ("BatteryFullLifeTime", ctypes.c_ulong),
    ]


def idle_seconds() -> float:
    """Seconds since last user input (Windows ``GetLastInputInfo``)."""
    if sys.platform != "win32":
        return float("inf")  # non-Windows: treat as idle
    lii = _LASTINPUTINFO()
    lii.cbSize = ctypes.sizeof(_LASTINPUTINFO)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(lii)):
        return float("inf")
    tick = ctypes.windll.kernel32.GetTickCount()
    return max(0.0, (tick - lii.dwTime) / 1000.0)


def on_ac_power() -> bool:
    """True if on AC power (Windows ``GetSystemPowerStatus``)."""
    if sys.platform != "win32":
        return True
    status = _SYSTEM_POWER_STATUS()
    if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return status.ACLineStatus == 1
    return True  # unknown -> allow (desktop without battery)


def game_running() -> bool:
    """True if a game process appears to be running."""
    if not HAS_PSUTIL:
        return False
    assert psutil is not None
    for proc in psutil.process_iter(["name"]):
        try:
            name = (proc.info.get("name") or "").lower()
        except Exception:
            continue
        for sub in GAME_PROCESS_SUBSTRINGS:
            if sub in name:
                return True
    return False


def gpu_util_percent() -> Optional[float]:
    """GPU utilization % via ``nvidia-smi``, or ``None`` if unavailable."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if out.returncode != 0:
            return None
        line = out.stdout.strip().splitlines()[0]
        return float(line)
    except Exception:  # pragma: no cover - environment dependent
        return None


def in_night_window(
    start_hour: int, end_hour: int, now_hour: Optional[int] = None
) -> bool:
    """True if current local hour is in ``[start_hour, end_hour)`` (wraps midnight)."""
    if now_hour is None:
        now_hour = datetime.datetime.now().hour
    if start_hour < end_hour:
        return start_hour <= now_hour < end_hour
    return now_hour >= start_hour or now_hour < end_hour


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------


class Gate:
    """Wait for idle before runs; abort a run if the user becomes active."""

    def __init__(
        self,
        log_path: str,
        idle_threshold: float = IDLE_THRESHOLD_SECONDS,
        gpu_threshold: int = GPU_UTIL_THRESHOLD,
        night_window: Optional[tuple] = None,
        no_gate: bool = False,
    ) -> None:
        self.log_path = log_path
        self.idle_threshold = idle_threshold
        self.gpu_threshold = gpu_threshold
        self.night_window = night_window
        self.no_gate = no_gate
        d = os.path.dirname(log_path)
        if d:
            os.makedirs(d, exist_ok=True)

    # -- logging ----------------------------------------------------------
    def log(self, msg: str) -> None:
        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write("%s %s\n" % (stamp, msg))

    # -- condition checks -------------------------------------------------
    def is_idle(self) -> Tuple[bool, str]:
        """Return ``(ok, reason)`` whether all gate conditions hold."""
        if self.no_gate:
            return True, "gate disabled (--no-gate)"
        idle = idle_seconds()
        if idle < self.idle_threshold:
            return False, "user active (%.0fs idle)" % idle
        if game_running():
            return False, "game process running"
        util = gpu_util_percent()
        if util is not None and util > self.gpu_threshold:
            return False, "GPU util %d%% > %d%%" % (int(util), self.gpu_threshold)
        if not on_ac_power():
            return False, "not on AC power"
        if self.night_window is not None:
            start, end = self.night_window
            if not in_night_window(start, end):
                return False, "outside night window %02d-%02d" % (start, end)
        return True, "idle"

    def wait_for_idle(self, poll: float = POLL_INTERVAL) -> None:
        """Block until all gate conditions hold, logging each wait."""
        while True:
            ok, reason = self.is_idle()
            if ok:
                self.log("gate: resume (%s)" % reason)
                return
            self.log("gate: wait (%s)" % reason)
            time.sleep(poll)

    # -- run a subprocess under the gate ----------------------------------
    def run_gated(
        self,
        cmd: List[str],
        tag: str,
        delete_paths: Optional[List[str]] = None,
        poll: float = POLL_INTERVAL,
    ) -> str:
        """Run ``cmd`` in a below-normal-priority subprocess.

        Waits for idle first.  While running, polls idle state; if the user
        becomes active, terminates the subprocess, deletes any partial output
        files, logs the abort, and returns ``"aborted"``.  Returns ``"done"``
        on normal completion, ``"failed"`` on non-zero exit.
        """
        self.wait_for_idle()

        startupinfo = None
        creationflags = 0
        if sys.platform == "win32":
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            creationflags |= subprocess.CREATE_BELOW_NORMAL_PRIORITY_CLASS  # type: ignore[attr-defined]

        proc = subprocess.Popen(cmd, startupinfo=startupinfo, creationflags=creationflags)

        try:
            while proc.poll() is None:
                ok, reason = self.is_idle()
                if not ok:
                    self.log("gate: abort (%s) - killing %s" % (reason, tag))
                    proc.terminate()
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    if delete_paths:
                        for p in delete_paths:
                            try:
                                if os.path.exists(p):
                                    os.remove(p)
                            except OSError:
                                pass
                    self.log("gate: aborted %s" % tag)
                    return "aborted"
                time.sleep(poll)
        except KeyboardInterrupt:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise

        rc = proc.returncode
        if rc != 0:
            self.log("gate: %s exited %d" % (tag, rc))
            if delete_paths:
                for p in delete_paths:
                    try:
                        if os.path.exists(p):
                            os.remove(p)
                    except OSError:
                        pass
            return "failed"
        self.log("gate: done %s" % tag)
        return "done"
