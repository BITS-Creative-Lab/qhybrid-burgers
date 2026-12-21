"""Hardware probe: detects CPU, RAM and GPUs and derives safe limits."""
import os, platform, shutil, subprocess, math


def _read_int(path):
    try:
        with open(path) as f:
            v = f.read().strip()
        return None if v in ("max", "") else int(v)
    except Exception:
        return None


def _process_cap():
    """Hard limits that the OS free-RAM figure ignores: cgroup (containers) and RLIMIT_AS.
    Returns (limit_bytes, remaining_bytes) or None if no limit applies."""
    best = None

    def add(limit, used):
        nonlocal best
        if limit is None or limit >= 2**60:
            return
        rem = max(0, limit - (used or 0))
        if best is None or rem < best[1]:
            best = (limit, rem)

    add(_read_int("/sys/fs/cgroup/memory.max"), _read_int("/sys/fs/cgroup/memory.current"))
    add(_read_int("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
        _read_int("/sys/fs/cgroup/memory/memory.usage_in_bytes"))
    try:
        import resource
        soft = resource.getrlimit(resource.RLIMIT_AS)[0]
        if soft != resource.RLIM_INFINITY:
            vms = None
            try:
                with open("/proc/self/statm") as f:
                    vms = int(f.read().split()[0]) * resource.getpagesize()
            except Exception:
                pass
            add(soft, vms)
    except Exception:
        pass
    return best


def _ram_system():
    try:
        import psutil
        vm = psutil.virtual_memory()
        return int(vm.total), int(vm.available)
    except ImportError:
        pass
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":")
                info[k] = int(v.split()[0]) * 1024
        return info["MemTotal"], info.get("MemAvailable", info["MemFree"])
    except Exception:
        pass
    if os.name == "nt":
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                        ("tpf", ctypes.c_ulonglong), ("apf", ctypes.c_ulonglong),
                        ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong),
                        ("ae", ctypes.c_ulonglong)]
        s = MS(); s.l = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return int(s.tp), int(s.ap)
    return None, None


def _ram():
    total, avail = _ram_system()
    cap = _process_cap()
    if cap is not None and total is not None:
        total = min(total, cap[0])
        avail = min(avail, cap[1])
    elif cap is not None:
        total, avail = cap
    return total, avail


def ram_available():
    return _ram()[1]


def gpu_temp_c():
    """Hottest NVIDIA GPU temperature in C, or None if unknown."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
        temps = [int(x) for x in out.split() if x.strip().isdigit()]
        return max(temps) if temps else None
    except Exception:
        return None


def _gpus():
    gpus = []
    try:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                free, total = torch.cuda.mem_get_info(i)
                gpus.append({"index": i, "name": p.name, "total_bytes": int(total),
                             "free_bytes": int(free), "backend": "cuda"})
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            gpus.append({"index": 0, "name": "Apple MPS", "total_bytes": None,
                         "free_bytes": None, "backend": "mps"})
    except ImportError:
        pass
    if not gpus and shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
                                  "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
            for i, line in enumerate(out.strip().splitlines()):
                n, t, f = [x.strip() for x in line.split(",")]
                gpus.append({"index": i, "name": n, "total_bytes": int(t) * 2**20,
                             "free_bytes": int(f) * 2**20, "backend": "nvidia-smi"})
        except Exception:
            pass
    return gpus


def probe(safe_fraction=0.6, bytes_per_amp=8, overhead=3):
    """Return specs plus limits that stay below safe_fraction of free memory."""
    total, avail = _ram()
    gpus = _gpus()
    limits = {"cpu_threads": os.cpu_count() or 1}
    if avail:
        limits["ram_budget_bytes"] = int(avail * safe_fraction)
        limits["max_qubits_cpu"] = min(34, int(math.log2(max(2, limits["ram_budget_bytes"] / (bytes_per_amp * overhead)))))
    gpu_budget = [int(g["free_bytes"] * safe_fraction) for g in gpus if g.get("free_bytes")]
    if gpu_budget:
        limits["gpu_budget_bytes"] = gpu_budget
        limits["max_qubits_gpu"] = min(34, int(math.log2(max(2, max(gpu_budget) / (bytes_per_amp * overhead)))))
    return {"host": platform.node(), "os": platform.platform(),
            "cpu": platform.processor() or platform.machine(),
            "ram_total_bytes": total, "ram_available_bytes": avail,
            "gpus": gpus, "limits": limits, "safe_fraction": safe_fraction}
