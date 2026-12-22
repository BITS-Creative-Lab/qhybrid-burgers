"""Run: python -m unittest discover -s tests -v   (from the repo root)"""
import os, subprocess, sys, tempfile, unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "burgers"))
import hwprobe as hp
import run_burgers as rb

LIM = {"ram_budget_bytes": 4 * 2**30, "max_qubits_cpu": 20}


class Solver(unittest.TestCase):
    def test_mean_conserved_and_energy_decays(self):
        u0, uT = rb.burgers_batch(0.05, 256, 8, t_end=0.5)
        self.assertLess(np.abs(u0.mean(1) - uT.mean(1)).max(), 1e-10)
        self.assertTrue(((uT**2).sum(1) < (u0**2).sum(1)).all())

    def test_grid_convergence(self):
        ref = rb.burgers_batch(0.05, 512, 4, t_end=0.5)[1]
        e = [np.abs(rb.burgers_batch(0.05, n, 4, t_end=0.5)[1] - ref[:, ::512 // n]).max() for n in (64, 128, 256)]
        self.assertTrue(e[0] > e[1] > e[2])
        self.assertLess(e[2], 1e-4)

    def test_finite_across_regimes(self):
        for n in (64, 256, 1024):
            for nu in (1.0, 0.1, 0.01, 0.001, 0.0001):
                self.assertTrue(np.isfinite(rb.burgers_batch(nu, n, 2, t_end=0.2, dt=2e-3)[1]).all(), (n, nu))

    def test_deterministic(self):
        a = rb.burgers_batch(0.01, 128, 4, t_end=0.2)[1]
        self.assertTrue(np.array_equal(a, rb.burgers_batch(0.01, 128, 4, t_end=0.2)[1]))


class Guards(unittest.TestCase):
    def test_memory_budget(self):
        self.assertEqual(rb.ramp_burgers({"ram_budget_bytes": 1000}, 10)[1], "memory budget")

    def test_time_budget(self):
        self.assertIn("time budget", rb.ramp_burgers(LIM, 0.0)[1])

    def test_free_ram_low(self):
        orig, rb.ram_available = rb.ram_available, lambda: 10_000
        try:
            self.assertEqual(rb.ramp_burgers(LIM, 10)[1], "free RAM low")
        finally:
            rb.ram_available = orig

    def test_gpu_temperature(self):
        orig, rb.gpu_temp_c = rb.gpu_temp_c, lambda: 90
        try:
            self.assertEqual(rb.ramp_burgers(LIM, 10)[1], "GPU temp 90C")
            self.assertEqual(rb.ramp_qubits(LIM, 10)[2], "GPU temp 90C")
        finally:
            rb.gpu_temp_c = orig

    def test_qubit_ramp_runs(self):
        out, dev, why = rb.ramp_qubits(LIM, 20)
        self.assertEqual(dev, "cpu")
        self.assertEqual(out[-1]["qubits"], 20)


class QubitRamp(unittest.TestCase):
    def test_steps_one_qubit(self):
        out = rb.ramp_qubits(LIM, 20)[0]
        self.assertEqual([r["qubits"] for r in out][:3], [8, 9, 10])

    def test_push_to_limit_ends_on_a_real_guard(self):
        small = {"ram_budget_bytes": 200 * 2**20, "max_qubits_cpu": 20}
        out, dev, why = rb.ramp_qubits(small, 60, push=True)
        self.assertEqual(why, "memory budget")
        self.assertGreater(out[-1]["qubits"], 20)

    def test_gpu_path_measures_peak_and_frees_pool(self):
        import types
        class Pool:
            hold = 0; freed = 0
            def total_bytes(s): return s.hold
            def free_all_blocks(s): s.freed += 1; s.hold = 0
        pool = Pool()
        fake = types.ModuleType("cupy")
        def zeros(n, dtype=None):
            pool.hold = int(n) * 80
            return np.zeros(n, dtype=dtype)
        fake.zeros, fake.complex64 = zeros, np.complex64
        fake.abs, fake.sum = np.abs, np.sum
        fake.get_default_memory_pool = lambda: pool
        sys.modules["cupy"] = fake
        try:
            lim = {"max_qubits_gpu": 14, "gpu_budget_bytes": [2**30], "ram_budget_bytes": 2**30}
            out, dev, why = rb.ramp_qubits(lim, 30)
        finally:
            del sys.modules["cupy"]
        self.assertEqual(dev, "gpu-cupy")
        self.assertIn("measured_peak_bytes", out[-1])
        self.assertGreaterEqual(pool.freed, len(out))


class Clock(unittest.TestCase):
    def test_wall_clock_going_backwards_is_harmless(self):
        import time
        seq = iter(range(10**6, 0, -1000))
        orig = time.time
        time.time = lambda: next(seq)
        try:
            out, dev, why = rb.ramp_qubits(LIM, 20)
        finally:
            time.time = orig
        self.assertTrue(all(r["seconds"] >= 0 for r in out))

    def test_negative_last_step_does_not_loosen_guard(self):
        self.assertIsNone(rb.guard(2**40, 1, rb.time.perf_counter(), 100, last_s=-5.0))
        self.assertIn("time budget", rb.guard(2**40, 1, rb.time.perf_counter(), 10, last_s=-5.0 + 5.0 + 100.0))

    def test_oom_is_caught_when_allocation_fails(self):
        import types
        class Pool:
            def total_bytes(s): return 0
            def free_all_blocks(s): pass
        fake = types.ModuleType("cupy")
        def zeros(n, dtype=None):
            if n > 2 ** 12:
                raise MemoryError("simulated pool limit")
            return np.zeros(n, dtype=dtype)
        fake.zeros, fake.complex64 = zeros, np.complex64
        fake.abs, fake.sum = np.abs, np.sum
        fake.get_default_memory_pool = lambda: Pool()
        sys.modules["cupy"] = fake
        orig = rb.guard
        rb.guard = lambda *a, **k: None
        try:
            lim = {"max_qubits_gpu": 20, "gpu_budget_bytes": [2**40], "ram_budget_bytes": 2**40}
            out, dev, why = rb.ramp_qubits(lim, 30)
        finally:
            rb.guard = orig
            del sys.modules["cupy"]
        self.assertEqual(why, "out of memory (caught) at 13 qubits")
        self.assertEqual(out[-1]["qubits"], 12)

    def test_gpu_state_is_not_limited_by_low_host_ram(self):
        import types
        class Pool:
            def total_bytes(s): return 0
            def free_all_blocks(s): pass
        fake = types.ModuleType("cupy")
        fake.zeros, fake.complex64 = np.zeros, np.complex64
        fake.abs, fake.sum = np.abs, np.sum
        fake.get_default_memory_pool = lambda: Pool()
        sys.modules["cupy"] = fake
        orig, rb.ram_available = rb.ram_available, lambda: 1000
        try:
            lim = {"max_qubits_gpu": 12, "gpu_budget_bytes": [2**30], "ram_budget_bytes": 2**30}
            out, dev, why = rb.ramp_qubits(lim, 30)
        finally:
            rb.ram_available = orig
            del sys.modules["cupy"]
        self.assertEqual(dev, "gpu-cupy")
        self.assertEqual(why, "reached cap")
        self.assertEqual(out[-1]["qubits"], 12)


class Probe(unittest.TestCase):
    def test_probe_keys(self):
        p = hp.probe()
        self.assertIn("limits", p)
        self.assertGreaterEqual(p["limits"]["cpu_threads"], 1)

    def test_unknown_ram_falls_back(self):
        orig = hp._ram
        hp._ram = lambda: (None, None)
        try:
            lim = hp.probe()["limits"]
            self.assertNotIn("ram_budget_bytes", lim)
            self.assertTrue(len(rb.ramp_burgers(lim, 0.5)[0]) >= 1)
        finally:
            hp._ram = orig


@unittest.skipUnless(sys.platform.startswith("linux"), "RLIMIT_AS test is Linux-only")
class HardLimit(unittest.TestCase):
    CODE = """
import resource, sys
resource.setrlimit(resource.RLIMIT_AS, (int(sys.argv[2]) * 2**20,) * 2)
sys.path.insert(0, sys.argv[3])
import run_burgers as rb, hwprobe as hp
lim = hp.probe()["limits"]
if sys.argv[1] == "unguarded":
    rb.guard = lambda *a, **k: None
    lim["max_qubits_cpu"] = 30
try:
    out, dev, why = rb.ramp_qubits(lim, 20)
    print("OK", out[-1]["qubits"], why)
except MemoryError:
    print("CRASH")
"""

    def run_mode(self, mode):
        d = os.path.join(os.path.dirname(__file__), "..", "burgers")
        return subprocess.run([sys.executable, "-c", self.CODE, mode, "900", d],
                              capture_output=True, text=True, timeout=120).stdout.strip()

    def test_guard_prevents_crash_under_hard_limit(self):
        self.assertTrue(self.run_mode("guarded").startswith("OK"))

    def test_without_guard_oom_is_caught_not_crash(self):
        res = self.run_mode("unguarded")
        self.assertIn("out of memory (caught)", res)
        self.assertNotEqual(res, "CRASH")


if __name__ == "__main__":
    unittest.main()
