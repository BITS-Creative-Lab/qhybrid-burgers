"""Burgers' equation harness that scales itself to the device and stops before its limit.

Stages: (1) probe hardware, (2) generate Burgers data on a ramped grid,
(3) ramp a statevector until the memory/time/temperature guard trips.
It never allocates beyond safe_fraction of free memory, so it should not crash the machine.
"""
import argparse, json, os, platform, time
import numpy as np
from hwprobe import probe, ram_available, gpu_temp_c

TEMP_LIMIT_C = 85


def burgers_batch(nu, n, batch, t_end=1.0, dt=1e-3, seed=0):
    """Pseudo-spectral Burgers solver (integrating-factor RK4). Returns (u0, uT)."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n, d=1.0 / n)
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    u0 = np.zeros((batch, n))
    for m in range(1, 4):
        u0 += rng.normal(size=(batch, 1)) / m * np.sin(m * x + rng.uniform(0, 2 * np.pi, (batch, 1)))
    kmax = (2 * n) // 3
    mask = (np.abs(k) < kmax / 2).astype(float)
    lin = -nu * k ** 2
    umax = 1.5 * float(np.abs(u0).max()) + 1e-9
    dt = min(dt, 1.5 / ((n / 3) * umax))
    steps = int(np.ceil(t_end / dt))
    dt = t_end / steps
    E, E2 = np.exp(lin * dt), np.exp(lin * dt / 2)

    def nl(vh):
        u = np.fft.ifft(vh * mask, axis=-1).real
        return -0.5j * k * np.fft.fft(u * u, axis=-1)

    vh = np.fft.fft(u0, axis=-1)
    for _ in range(steps):
        a = nl(vh)
        b = nl(E2 * (vh + dt / 2 * a))
        c = nl(E2 * vh + dt / 2 * b)
        d = nl(E * vh + dt * E2 * c)
        vh = (E * vh + dt / 6 * (E * a + 2 * E2 * (b + c) + d)) * mask
    return u0, np.fft.ifft(vh, axis=-1).real


def guard(budget_bytes, need_bytes, t0, max_s, last_s=0.0, growth=4.5, host_ram=True):
    last_s = max(0.0, last_s)
    if time.perf_counter() - t0 + last_s * growth > max_s:
        return "time budget (predicted next step too long)"
    if need_bytes > budget_bytes:
        return "memory budget"
    a = ram_available() if host_ram else None
    if a is not None and need_bytes > a * 0.6:
        return "free RAM low"
    if time.perf_counter() - t0 > max_s:
        return "time budget"
    T = gpu_temp_c()
    if T is not None and T >= TEMP_LIMIT_C:
        return f"GPU temp {T}C"
    return None


def ramp_burgers(limits, max_s, nus=(0.1, 0.01, 0.001), n_start=64, n_cap=4096, batch=16):
    out, t0, n = [], time.perf_counter(), n_start
    budget = limits.get("ram_budget_bytes", 2**30)
    while n <= n_cap:
        need = batch * n * 16 * 30
        why = guard(budget, need, t0, max_s, out[-1]["seconds"] if out else 0.0)
        if why:
            return out, why
        t1 = time.perf_counter()
        for nu in nus:
            u0, uT = burgers_batch(nu, n, batch, t_end=0.2, dt=2e-3)
            if not np.isfinite(uT).all():
                return out, f"solver unstable at grid {n}, nu {nu}"
        out.append({"grid": n, "batch": batch, "viscosities": list(nus),
                    "seconds": round(max(0.0, time.perf_counter() - t1), 3), "est_bytes": need})
        n *= 2
    return out, "reached cap"


def _pool(xp):
    return xp.get_default_memory_pool() if hasattr(xp, "get_default_memory_pool") else None


def ramp_qubits(limits, max_s, use_gpu=True, push=False, step=1):
    """Ramp a statevector one qubit at a time. On GPU the real peak memory is measured
    and used to predict the next step (each qubit doubles it). An out-of-memory error
    is caught and reported as a stop reason instead of crashing the run."""
    xp, dev = np, "cpu"
    cap = limits.get("max_qubits_cpu", 20)
    budget = limits.get("ram_budget_bytes", 2**30)
    try:
        if use_gpu and "max_qubits_gpu" in limits:
            import cupy as xp  # optional
            dev, cap, budget = "gpu-cupy", limits["max_qubits_gpu"], max(limits["gpu_budget_bytes"])
    except ImportError:
        xp = np
    if push:
        cap = max(cap, 34)
    out, t0, measured = [], time.perf_counter(), 0
    pool = _pool(xp) if dev != "cpu" else None
    for q in range(8, cap + 1, step):
        need = max((2 ** q) * 8 * 3, 2 * measured)
        why = guard(budget, need, t0, max_s, out[-1]["seconds"] if out else 0.0, host_ram=(dev == "cpu"))
        if why:
            return out, dev, why
        t1 = time.perf_counter()
        try:
            psi = xp.zeros(2 ** q, dtype=xp.complex64)
            psi[0] = 1
            h = 1 / np.sqrt(2)
            for target in range(q):  # Hadamard on every qubit
                v = psi.reshape(2 ** (q - target - 1), 2, 2 ** target)
                a, b = v[:, 0, :].copy(), v[:, 1, :].copy()
                v[:, 0, :], v[:, 1, :] = h * (a + b), h * (a - b)
            norm = float(xp.sum(xp.abs(psi) ** 2))
            assert abs(norm - 1) < 1e-3
            rec = {"qubits": q, "seconds": round(max(0.0, time.perf_counter() - t1), 3), "bytes": need}
            if pool is not None:
                measured = int(pool.total_bytes())
                rec["measured_peak_bytes"] = measured
            out.append(rec)
            del psi, a, b, v
        except MemoryError:
            psi = a = b = v = None
            if pool is not None:
                pool.free_all_blocks()
            return out, dev, f"out of memory (caught) at {q} qubits"
        if pool is not None:
            pool.free_all_blocks()
    return out, dev, "reached cap"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["probe", "ramp"], default="ramp")
    ap.add_argument("--safe-fraction", type=float, default=0.6)
    ap.add_argument("--max-minutes", type=float, default=10)
    ap.add_argument("--push-to-limit", action="store_true", help="raise the qubit cap so a real guard ends the run")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    specs = probe(a.safe_fraction)
    rep = {"specs": specs}
    print(json.dumps(specs, indent=2, default=str))
    if a.mode == "ramp":
        s = a.max_minutes * 60
        rep["burgers"], rep["burgers_stop"] = ramp_burgers(specs["limits"], s / 2)
        rep["qubits"], rep["qubit_device"], rep["qubits_stop"] = ramp_qubits(specs["limits"], s / 2, push=a.push_to_limit)
        print("Burgers stopped:", rep["burgers_stop"], "| largest grid:", rep["burgers"][-1]["grid"] if rep["burgers"] else None)
        print("Qubits stopped:", rep["qubits_stop"], "| largest:", rep["qubits"][-1]["qubits"] if rep["qubits"] else None)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{platform.node()}_report.json")
    with open(path, "w") as f:
        json.dump(rep, f, indent=2, default=str)
    print("Report written to", path)


if __name__ == "__main__":
    main()
