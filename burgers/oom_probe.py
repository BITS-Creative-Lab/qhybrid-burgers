"""Safe live test of the out-of-memory catch.

Caps CuPy's own memory pool (CUPY_GPU_MEMORY_LIMIT) and bypasses the harness guard,
so CuPy raises OutOfMemoryError (a MemoryError subclass) inside ramp_qubits at a size
far below the card's real VRAM. Nothing near the physical limit is touched.
Run only for this probe; the guard stays active in run_burgers.py itself.
Usage: python burgers/oom_probe.py [limit_gib=2]
"""
import os, sys, json

limit_gib = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
os.environ["CUPY_GPU_MEMORY_LIMIT"] = str(int(limit_gib * 2**30))
sys.path.insert(0, os.path.dirname(__file__))
import run_burgers as rb  # noqa: E402
import hwprobe  # noqa: E402

lim = hwprobe.probe()["limits"]
if "max_qubits_gpu" not in lim:
    sys.exit("No CUDA GPU/CuPy detected; this probe needs a GPU.")
lim["max_qubits_gpu"] = 34
lim["gpu_budget_bytes"] = [2**40]
lim["ram_budget_bytes"] = 2**40
rb.guard = lambda *a, **k: None
out, dev, why = rb.ramp_qubits(lim, 120, push=True)
res = {"device": dev, "pool_limit_gib": limit_gib, "largest_ok_qubits": out[-1]["qubits"] if out else None,
       "stop_reason": why, "last_steps": out[-3:]}
print(json.dumps(res, indent=2))
assert dev == "gpu-cupy", "did not run on the GPU"
assert why.startswith("out of memory (caught)"), "OOM was not caught: " + why
print("PASS: out-of-memory was caught live and the run ended cleanly")
