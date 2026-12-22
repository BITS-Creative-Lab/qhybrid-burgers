"""External safety monitor for GPU/heavy runs.

Usage:
    python guard_monitor.py --prefix <output_prefix> [--timeout 480] [--interval 0.25] -- <command...>

Kills the child process tree when ANY of:
  * available system RAM < 15% of total physical RAM
  * GPU temperature >= 85 C
  * GPU VRAM used > 97% of total VRAM
  * wall-clock run time > timeout seconds (default 480 s = 8 min)

Writes:
  <prefix>.log            child stdout/stderr
  <prefix>.samples.csv    telemetry samples
  <prefix>.summary.json   aggregate summary + kill reason

Exit code: child's exit code, or 99 if the monitor killed the run.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import psutil

FREE_RAM_FRAC_MIN = 0.15
GPU_TEMP_MAX_C = 85.0
VRAM_FRAC_MAX = 0.97


def iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="milliseconds")


class Telemetry:
    def __init__(self):
        self.nv = None
        self.handle = None
        self.mode = "nvidia-smi"
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv = pynvml
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.mode = "nvml"
        except Exception as e:  # pragma: no cover - fallback path
            self.init_error = repr(e)

    def gpu_info(self):
        """Static GPU description: name, total bytes, driver."""
        if self.nv:
            m = self.nv.nvmlDeviceGetMemoryInfo(self.handle)
            name = self.nv.nvmlDeviceGetName(self.handle)
            if isinstance(name, bytes):
                name = name.decode(errors="replace")
            return {
                "name": name,
                "total_bytes": int(m.total),
                "driver": self.nv.nvmlSystemGetDriverVersion(),
                "cuda_driver_version": int(self.nv.nvmlSystemGetCudaDriverVersion()),
            }
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True).stdout.strip().splitlines()[0]
        name, total_mib, drv = [x.strip() for x in out.split(",")]
        return {"name": name, "total_bytes": int(float(total_mib) * 2**20), "driver": drv, "cuda_driver_version": None}

    def sample(self):
        """Returns (free_ram_bytes, ram_total_bytes, temp_c, vram_used_bytes, vram_total_bytes)."""
        vm = psutil.virtual_memory()
        if self.nv:
            temp = float(self.nv.nvmlDeviceGetTemperature(self.handle, self.nv.NVML_TEMPERATURE_GPU))
            m = self.nv.nvmlDeviceGetMemoryInfo(self.handle)
            return int(vm.available), int(vm.total), temp, int(m.used), int(m.total)
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True).stdout.strip().splitlines()[0]
        t, u, tot = [float(x.strip()) for x in out.split(",")]
        return int(vm.available), int(vm.total), t, int(u * 2**20), int(tot * 2**20)


def kill_tree(pid):
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                           capture_output=True, text=True, timeout=30)
        else:
            import signal
            os.killpg(os.getpgid(pid), signal.SIGKILL)
    except Exception:
        pass
    try:
        p = psutil.Process(pid)
        for c in p.children(recursive=True):
            try:
                c.kill()
            except Exception:
                pass
        p.kill()
    except Exception:
        pass


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        sys.exit("usage: guard_monitor.py --prefix PREFIX [--timeout 480] [--interval 0.25] -- <command...>")
    split = argv.index("--")
    own, cmd = argv[:split], argv[split + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--timeout", type=float, default=480.0)
    ap.add_argument("--interval", type=float, default=0.25)
    a = ap.parse_args(own)
    if not cmd:
        sys.exit("no command given after --")

    os.makedirs(os.path.dirname(os.path.abspath(a.prefix)), exist_ok=True)
    tel = Telemetry()
    gpu = tel.gpu_info()

    # Baseline sample before starting the child.
    base = tel.sample()
    base_t = time.time()

    log_path = a.prefix + ".log"
    csv_path = a.prefix + ".samples.csv"
    sum_path = a.prefix + ".summary.json"

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    logf = open(log_path, "wb")
    t0 = time.monotonic()
    start_wall = time.time()
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)

    fields = ["elapsed_s", "wall_time_utc", "free_ram_bytes", "free_ram_pct", "gpu_temp_c",
              "vram_used_bytes", "vram_total_bytes", "vram_used_pct"]
    rows = []
    kill_reason = None
    failures = 0
    consecutive_fail = 0
    last_err = None
    peak = {"temp": base[2], "vram_used": base[3], "vram_total": base[4],
            "min_free_ram": base[0], "ram_total": base[1]}
    samples = 0

    def record(elapsed, s):
        nonlocal samples, peak
        free_b, tot_b, temp, used, vtot = s
        row = {
            "elapsed_s": round(elapsed, 3),
            "wall_time_utc": iso(time.time()),
            "free_ram_bytes": free_b,
            "free_ram_pct": round(100.0 * free_b / tot_b, 3),
            "gpu_temp_c": temp,
            "vram_used_bytes": used,
            "vram_total_bytes": vtot,
            "vram_used_pct": round(100.0 * used / vtot, 3),
        }
        rows.append(row)
        samples += 1
        peak["temp"] = max(peak["temp"], temp)
        peak["vram_used"] = max(peak["vram_used"], used)
        peak["vram_total"] = max(peak["vram_total"], vtot)
        peak["min_free_ram"] = min(peak["min_free_ram"], free_b)
        peak["ram_total"] = tot_b
        return row

    base_row = record(0.0, base)

    while True:
        rc = proc.poll()
        elapsed = time.monotonic() - t0
        if rc is not None:
            break
        try:
            s = tel.sample()
            consecutive_fail = 0
        except Exception as e:
            failures += 1
            consecutive_fail += 1
            last_err = repr(e)
            if consecutive_fail >= 8:  # ~2 s of lost telemetry at 0.25 s interval
                kill_reason = f"telemetry lost for {consecutive_fail} consecutive polls (possible driver reset): {last_err}"
                kill_tree(proc.pid)
                break
            time.sleep(a.interval)
            continue

        row = record(elapsed, s)
        free_b, tot_b, temp, used, vtot = s
        if free_b < FREE_RAM_FRAC_MIN * tot_b:
            kill_reason = (f"free RAM < 15% (available {free_b/2**30:.3f} GiB of {tot_b/2**30:.3f} GiB = "
                           f"{100.0*free_b/tot_b:.2f}%)")
        elif temp >= GPU_TEMP_MAX_C:
            kill_reason = f"GPU temp >= 85 C ({temp:.0f} C)"
        elif used > VRAM_FRAC_MAX * vtot:
            kill_reason = (f"VRAM used > 97% ({used/2**20:.1f} MiB of {vtot/2**20:.1f} MiB = "
                           f"{100.0*used/vtot:.2f}%)")
        elif elapsed > a.timeout:
            kill_reason = f"run longer than {a.timeout:.0f} s ({elapsed:.1f} s)"
        if kill_reason:
            kill_tree(proc.pid)
            break
        time.sleep(a.interval)

    # Let the process die after a monitor kill; collect final telemetry.
    try:
        rc = proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        kill_tree(proc.pid)
        rc = proc.wait(timeout=10)
    logf.close()
    end_wall = time.time()
    duration = time.monotonic() - t0
    if kill_reason is None:
        # Normal exit: one final sample for the record.
        try:
            record(duration, tel.sample())
        except Exception as e:
            failures += 1
            last_err = repr(e)

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    summary = {
        "command": cmd,
        "cwd": os.getcwd(),
        "gpu": gpu,
        "telemetry_backend": tel.mode,
        "thresholds": {
            "free_ram_pct_min": FREE_RAM_FRAC_MIN * 100,
            "gpu_temp_c_max": GPU_TEMP_MAX_C,
            "vram_used_pct_max": VRAM_FRAC_MAX * 100,
            "timeout_s": a.timeout,
        },
        "definition_free_ram": "psutil.virtual_memory().available / total (same available figure the harness uses)",
        "sample_interval_s": a.interval,
        "samples": samples,
        "started_utc": iso(start_wall),
        "ended_utc": iso(end_wall),
        "duration_s": round(duration, 3),
        "child_exit_code": rc,
        "killed_by_monitor": kill_reason is not None,
        "kill_reason": kill_reason,
        "telemetry_failures": failures,
        "last_telemetry_error": last_err,
        "baseline": {
            "free_ram_bytes": base[0],
            "ram_total_bytes": base[1],
            "gpu_temp_c": base[2],
            "vram_used_bytes": base[3],
            "vram_total_bytes": base[4],
            "vram_free_bytes": base[4] - base[3],
        },
        "peaks": {
            "peak_gpu_temp_c": peak["temp"],
            "peak_vram_used_bytes": peak["vram_used"],
            "peak_vram_used_mib": round(peak["vram_used"] / 2**20, 1),
            "peak_vram_used_pct": round(100.0 * peak["vram_used"] / peak["vram_total"], 2),
            "vram_total_bytes": peak["vram_total"],
            "min_free_ram_bytes": peak["min_free_ram"],
            "min_free_ram_gib": round(peak["min_free_ram"] / 2**30, 3),
            "min_free_ram_pct": round(100.0 * peak["min_free_ram"] / peak["ram_total"], 2),
            "ram_total_bytes": peak["ram_total"],
        },
    }
    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[monitor] exit={rc} killed={kill_reason is not None} reason={kill_reason} "
          f"duration={duration:.1f}s samples={samples}")
    print(f"[monitor] peak: temp={peak['temp']}C vram={peak['vram_used']/2**20:.1f}/{peak['vram_total']/2**20:.1f}MiB "
          f"({100.0*peak['vram_used']/peak['vram_total']:.2f}%) "
          f"min_free_ram={peak['min_free_ram']/2**30:.3f}GiB ({100.0*peak['min_free_ram']/peak['ram_total']:.2f}%)")
    print(f"[monitor] summary: {sum_path}")
    return 99 if kill_reason is not None else rc


if __name__ == "__main__":
    sys.exit(main())
