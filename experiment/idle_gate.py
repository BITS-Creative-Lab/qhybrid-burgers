"""Idle gate for Windows training machines.

Conditions (all must hold *before* a run starts):

* user idle time >= ``IDLE_THRESHOLD_SECONDS`` (Windows ``GetLastInputInfo``)
* no game process running (exact process-name match, configurable list)
* ``nvidia-smi`` GPU utilization < ``GPU_UTIL_THRESHOLD`` percent
* free VRAM >= ``min_free_vram_mib`` (unless allowlisted at night)
* AC power connected
* optional night window

While a job is running, only user-activity / game / AC-power are re-checked;
GPU utilization and VRAM are NOT re-checked (a started job is allowed to
finish).

Fail-closed: if ``GetLastInputInfo`` fails or ``nvidia-smi`` errors, report
"unknown -> not idle".

Children are launched in a Windows Job Object with ``KILL_ON_JOB_CLOSE`` when
the structure can be set up (best effort), and are always tracked by PID so the
process tree can be killed via psutil on abort.  Runs are launched at
``BELOW_NORMAL`` priority so they never interfere with interactive use.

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
from typing import List, Optional, Sequence, Tuple

try:  # psutil is a project dependency but may be absent in test envs
    import psutil  # type: ignore
    HAS_PSUTIL = True
except Exception:  # pragma: no cover - environment dependent
    HAS_PSUTIL = False
    psutil = None  # type: ignore

IDLE_THRESHOLD_SECONDS = 10.0 * 60.0
GPU_UTIL_THRESHOLD = 20
DEFAULT_MIN_FREE_VRAM_MIB = 3000
POLL_INTERVAL = 5.0

# Exact process names (compared case-insensitively) treated as games.
DEFAULT_GAME_PROCESSES: Tuple[str, ...] = ("fortniteclient-win64-shipping.exe",)

# Windows Job Object constants.
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_JobObjectExtendedLimitInformation = 9
_PROCESS_ALL_ACCESS = 0x1F0FFF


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


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
    ]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_ulonglong),
        ("PerJobUserTimeLimit", ctypes.c_ulonglong),
        ("LimitFlags", ctypes.c_ulong),
        ("MinimumWorkingSetSize", ctypes.c_ulonglong),
        ("MaximumWorkingSetSize", ctypes.c_ulonglong),
        ("ActiveProcessLimit", ctypes.c_ulong),
        ("Affinity", ctypes.c_ulonglong),
        ("PriorityClass", ctypes.c_ulong),
        ("SchedulingClass", ctypes.c_ulong),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_ulonglong),
        ("JobMemoryLimit", ctypes.c_ulonglong),
        ("PeakProcessMemoryUsed", ctypes.c_ulonglong),
        ("PeakJobMemoryUsed", ctypes.c_ulonglong),
    ]


_kernel32 = ctypes.windll.kernel32 if sys.platform == "win32" else None  # type: ignore[assignment]
_user32 = ctypes.windll.user32 if sys.platform == "win32" else None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Low-level checks (module-level so tests can monkeypatch them)
# ---------------------------------------------------------------------------


def idle_seconds() -> Optional[float]:
    """Seconds since last user input (Windows ``GetLastInputInfo``).

    Returns ``None`` if the call fails (fail-closed -> not idle).
    """
    if sys.platform != "win32":
        return float("inf")  # non-Windows: treat as idle
    if _kernel32 is None:
        return None
    lii = _LASTINPUTINFO()
    lii.cbSize = ctypes.sizeof(_LASTINPUTINFO)
    if not _user32.GetLastInputInfo(ctypes.byref(lii)):
        return None
    tick = _kernel32.GetTickCount() & 0xFFFFFFFF  # mask to 32-bit
    dw_time = lii.dwTime & 0xFFFFFFFF
    return max(0.0, (tick - dw_time) / 1000.0)


def on_ac_power() -> bool:
    """True if on AC power (Windows ``GetSystemPowerStatus``).

    Returns True if the call fails (desktop without a battery).
    """
    if sys.platform != "win32":
        return True
    if _kernel32 is None:
        return True
    status = _SYSTEM_POWER_STATUS()
    if _kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return status.ACLineStatus == 1
    return True


def game_running(game_processes: Sequence[str] = DEFAULT_GAME_PROCESSES) -> bool:
    """True if any process in ``game_processes`` (exact name match) is running."""
    if not HAS_PSUTIL:
        return False
    assert psutil is not None
    names = {name.lower() for name in game_processes}
    for proc in psutil.process_iter(["name"]):
        try:
            name = (proc.info.get("name") or "").lower()
        except Exception:
            continue
        if name in names:
            return True
    return False


def gpu_util_percent() -> Optional[float]:
    """GPU utilization % via ``nvidia-smi``, or ``None`` if unavailable (fail closed)."""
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


def gpu_free_mib() -> Optional[float]:
    """Free GPU memory in MiB via ``nvidia-smi``, or ``None`` if unavailable."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free",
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


def gpu_processes() -> Optional[List[dict]]:
    """GPU-using compute processes via ``nvidia-smi``, or ``None`` if unavailable.

    Each entry is ``{"pid": str, "name": str}``.  Used for the free-VRAM
    allowlist: if the only GPU users are allowlisted processes, the VRAM check
    may pass.
    """
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if out.returncode != 0:
            return None
        procs: List[dict] = []
        for line in out.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0]:
                procs.append({"pid": parts[0], "name": parts[1]})
        return procs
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
# Windows Job Object helpers (best effort)
# ---------------------------------------------------------------------------


def _make_job_object():
    """Create a Job Object with ``KILL_ON_JOB_CLOSE``.

    Returns the handle, or ``None`` if creation/setup failed.  When the last
    handle to the job is closed (e.g. the sweep process is killed), every
    process assigned to the job is terminated.  The layout of the limit
    information structure is finicky across Windows versions, so setup failure
    is not fatal: callers should also track PIDs and kill the process tree via
    :func:`kill_process_tree`.
    """
    if _kernel32 is None:
        return None
    h = _kernel32.CreateJobObjectW(None, None)
    if not h or h == -1:
        return None
    info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    size = ctypes.sizeof(info)
    if not _kernel32.SetInformationJobObject(
        h, _JobObjectExtendedLimitInformation, ctypes.byref(info), size
    ):
        # Structure layout mismatch on this Windows version; the bare job
        # object still exists but KILL_ON_JOB_CLOSE is not set.  Keep the
        # handle so callers can still assign processes, but the auto-kill on
        # external sweep death won't apply (psutil tree kill covers aborts).
        return h
    return h


def _assign_to_job(job_handle, pid: int) -> bool:
    """Assign process ``pid`` to the job.  Best-effort; returns False on failure."""
    if _kernel32 is None or job_handle is None:
        return False
    hproc = _kernel32.OpenProcess(_PROCESS_ALL_ACCESS, False, pid)
    if not hproc:
        return False
    ok = _kernel32.AssignProcessToJobObject(job_handle, hproc)
    _kernel32.CloseHandle(hproc)
    return bool(ok)


def kill_process_tree(pid: int) -> None:
    """Kill ``pid`` and all of its descendants via psutil.

    Best-effort: processes that have already exited are ignored.
    """
    if not HAS_PSUTIL:
        return
    assert psutil is not None
    try:
        proc = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    except Exception:  # pragma: no cover - environment dependent
        return
    children = []
    try:
        children = proc.children(recursive=True)
    except Exception:  # pragma: no cover - environment dependent
        children = []
    for child in children:
        try:
            child.kill()
        except Exception:  # pragma: no cover - environment dependent
            pass
    try:
        proc.kill()
    except Exception:  # pragma: no cover - environment dependent
        pass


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
        min_free_vram_mib: int = DEFAULT_MIN_FREE_VRAM_MIB,
        free_allowlist: Optional[Sequence[str]] = None,
        game_processes: Optional[Sequence[str]] = None,
        night_window: Optional[Tuple[int, int]] = None,
        no_gate: bool = False,
    ) -> None:
        self.log_path = log_path
        self.idle_threshold = idle_threshold
        self.gpu_threshold = gpu_threshold
        self.min_free_vram_mib = min_free_vram_mib
        self.free_allowlist = tuple(name.lower() for name in (free_allowlist or ()))
        self.game_processes = tuple(
            name.lower() for name in (game_processes or DEFAULT_GAME_PROCESSES)
        )
        self.night_window = night_window
        self.no_gate = no_gate
        # Job Object handles and tracked PIDs stay alive for the sweep lifetime
        # so that running children survive, but are killed if the sweep process
        # itself is killed (KILL_ON_JOB_CLOSE) or explicitly aborted
        # (psutil tree kill).
        self._job_handles: List[int] = []
        self._tracked_pids: List[int] = []
        d = os.path.dirname(log_path)
        if d:
            os.makedirs(d, exist_ok=True)

    # -- logging ----------------------------------------------------------
    def log(self, msg: str) -> None:
        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write("%s %s\n" % (stamp, msg))

    # -- condition checks -------------------------------------------------
    def is_idle_full(self, now_hour: Optional[int] = None) -> Tuple[bool, str]:
        """Full pre-start check: idle, game, GPU util, free VRAM, AC, night."""
        if self.no_gate:
            return True, "gate disabled (--no-gate)"
        idle = idle_seconds()
        if idle is None:
            return False, "unknown: GetLastInputInfo failed -> not idle"
        if idle < self.idle_threshold:
            return False, "user active (%.0fs idle)" % idle
        if game_running(self.game_processes):
            return False, "game process running"
        util = gpu_util_percent()
        if util is None:
            return False, "unknown: nvidia-smi failed -> not idle"
        if util > self.gpu_threshold:
            return False, "GPU util %d%% > %d%%" % (int(util), self.gpu_threshold)
        free = gpu_free_mib()
        if free is None:
            return False, "unknown: nvidia-smi memory.free failed -> not idle"
        if free < self.min_free_vram_mib:
            # free-allowlist exemption only applies inside the night window
            in_window = (
                self.night_window is not None
                and bool(self.free_allowlist)
                and in_night_window(self.night_window[0], self.night_window[1], now_hour=now_hour)
            )
            if in_window:
                procs = gpu_processes()
                if procs is None:
                    return False, "unknown: nvidia-smi compute-apps failed -> not idle"
                non_allowlisted = [
                    p for p in procs if (p.get("name") or "").lower() not in self.free_allowlist
                ]
                if not non_allowlisted:
                    return True, "idle (VRAM below threshold, covered by free-allowlist at night)"
            return False, "not enough free VRAM (%.0f MiB < %d MiB)" % (
                free,
                self.min_free_vram_mib,
            )
        if not on_ac_power():
            return False, "not on AC power"
        if self.night_window is not None:
            start, end = self.night_window
            if not in_night_window(start, end, now_hour=now_hour):
                return False, "outside night window %02d-%02d" % (start, end)
        return True, "idle"

    def is_idle_running(self, now_hour: Optional[int] = None) -> Tuple[bool, str]:
        """Mid-run check: user-activity / game / AC only.  NO GPU checks.

        A started job is allowed to finish even if GPU util goes up.
        """
        if self.no_gate:
            return True, "gate disabled"
        idle = idle_seconds()
        if idle is None:
            return False, "unknown: GetLastInputInfo failed -> not idle"
        if idle < self.idle_threshold:
            return False, "user active (%.0fs idle)" % idle
        if game_running(self.game_processes):
            return False, "game process running"
        if not on_ac_power():
            return False, "not on AC power"
        return True, "running"

    def wait_for_idle(self, poll: float = POLL_INTERVAL, now_hour: Optional[int] = None) -> None:
        """Block until all gate conditions hold, logging each wait."""
        while True:
            ok, reason = self.is_idle_full(now_hour=now_hour)
            if ok:
                self.log("gate: resume (%s)" % reason)
                return
            self.log("gate: wait (%s)" % reason)
            time.sleep(poll)

    # -- job object / process lifecycle -----------------------------------
    def _track(self, job_handle, pid: int) -> None:
        if job_handle is not None:
            self._job_handles.append(job_handle)
        self._tracked_pids.append(pid)

    def _release_job(self, job_handle) -> None:
        if job_handle is None:
            return
        try:
            if job_handle in self._job_handles:
                self._job_handles.remove(job_handle)
        except ValueError:
            pass
        try:
            if sys.platform == "win32" and _kernel32 is not None:
                _kernel32.CloseHandle(job_handle)
        except Exception:
            pass

    def _kill_tracked(self) -> None:
        """Kill all tracked process trees (best effort)."""
        for pid in list(self._tracked_pids):
            kill_process_tree(pid)
        self._tracked_pids.clear()
        self._close_jobs()

    def _close_jobs(self) -> None:
        while self._job_handles:
            h = self._job_handles.pop()
            try:
                if sys.platform == "win32" and _kernel32 is not None:
                    _kernel32.CloseHandle(h)
            except Exception:
                pass

    # -- run a subprocess under the gate ----------------------------------
    def run_gated(
        self,
        cmd: List[str],
        tag: str,
        delete_paths: Optional[List[str]] = None,
        poll: float = POLL_INTERVAL,
        now_hour: Optional[int] = None,
    ) -> str:
        """Run ``cmd`` in a below-normal-priority subprocess.

        Waits for idle first.  While running, polls idle state *without* GPU
        checks; if the user becomes active, terminates the subprocess (and its
        process tree), deletes any partial output files, logs the abort, and
        returns ``"aborted"``.  Returns ``"done"`` on normal completion,
        ``"failed"`` on non-zero exit.
        """
        self.wait_for_idle(poll=poll, now_hour=now_hour)

        startupinfo = None
        creationflags = 0
        if sys.platform == "win32":
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            creationflags |= getattr(subprocess, "CREATE_BELOW_NORMAL_PRIORITY_CLASS", 0)  # type: ignore[attr-defined]

        proc = subprocess.Popen(cmd, startupinfo=startupinfo, creationflags=creationflags)

        # Assign to a Job Object with KILL_ON_JOB_CLOSE (best effort) so the
        # child dies if this sweep process is killed.
        job_handle = None
        if sys.platform == "win32" and _kernel32 is not None:
            job_handle = _make_job_object()
            if job_handle is not None:
                _assign_to_job(job_handle, proc.pid)
        self._track(job_handle, proc.pid)

        try:
            while proc.poll() is None:
                ok, reason = self.is_idle_running(now_hour=now_hour)
                if not ok:
                    self.log("gate: abort (%s) - killing %s" % (reason, tag))
                    proc.terminate()
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    kill_process_tree(proc.pid)
                    if delete_paths:
                        for p in delete_paths:
                            try:
                                if os.path.exists(p):
                                    os.remove(p)
                            except OSError:
                                pass
                    self._release_job(job_handle)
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
            kill_process_tree(proc.pid)
            self._release_job(job_handle)
            raise

        self._release_job(job_handle)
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
