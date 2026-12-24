"""Tests for ``experiment.analyze`` (task #40). CPU-only, numpy only.

Each test runs in well under 5 s. Synthetic ``real_<adapter>_seed<seed>.json``
files are written to a temp directory with known per-seed differences.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    import numpy as np  # noqa: F401  (analyze requires numpy)
except ImportError:  # pragma: no cover - environment dependent
    np = None

from experiment import analyze

ADAPTERS = analyze.ADAPTERS
SEEDS = list(range(10))


def make_values(d_classical, d_ablated):
    """Per-adapter shock_relative_l2 values realizing the given differences.

    lora_fm = 1.0 (classical minimum), fourier_fm = mlp_fm = 101.0, so
    D_classical = quantum_fm - 1.0 and the sensitivity difference uses
    min(fourier_fm, mlp_fm) = 101.0 (reported only, never decides).
    """
    quantum = 1.0 + d_classical
    return {
        "quantum_fm": quantum,
        "quantum_ablated_fm": quantum - d_ablated,
        "lora_fm": 1.0,
        "fourier_fm": 101.0,
        "mlp_fm": 101.0,
    }


def write_seed_files(tmp_dir, seed, values, hardware=None):
    record_base = {
        "seed": int(seed),
        "metrics": {
            "shock_relative_l2": 0.0,
            "relative_l2": 0.0,
            "nonshock_relative_l2": 0.0,
        },
        "device": "cpu",
        "torch_version": "cpu-only",
        "python_version": "3.12.10",
    }
    if hardware:
        record_base.update(hardware)
    for adapter in ADAPTERS:
        record = dict(record_base)
        record["adapter"] = adapter
        record["metrics"]["shock_relative_l2"] = float(values[adapter])
        record["metrics"]["relative_l2"] = float(values[adapter])
        record["metrics"]["nonshock_relative_l2"] = float(values[adapter])
        path = os.path.join(tmp_dir, analyze.result_filename(adapter, seed))
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(record, handle)


def run_analyze(tmp_dir, seeds, allow_partial=False):
    out = os.path.join(tmp_dir, "analysis.json")
    argv = ["--in-dir", tmp_dir, "--seeds"] + [str(s) for s in seeds] + ["--out", out]
    if allow_partial:
        argv.append("--allow-partial")
    rc = analyze.main(argv=argv)
    data = None
    if rc == 0:
        with open(out, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    return rc, data


@unittest.skipUnless(np is not None, "numpy is required for analyze tests")
class AnalyzeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _write_all(self, per_seed):
        for seed, values in per_seed.items():
            write_seed_files(self.tmp.name, seed, make_values(**values))

    def test_clear_success_when_both_cis_below_zero(self):
        per_seed = {seed: dict(d_classical=-0.5, d_ablated=-0.4) for seed in SEEDS}
        self._write_all(per_seed)
        rc, data = run_analyze(self.tmp.name, SEEDS)
        self.assertEqual(rc, 0)
        self.assertFalse(data["exploratory"])
        self.assertEqual(data["decision"], "success")
        self.assertEqual(data["n_seeds"], 10)
        self.assertEqual(data["git_sha"], analyze.git_sha())
        for name in ("D_classical", "D_ablated"):
            self.assertTrue(data["summary"][name]["ci_below_zero"])
            self.assertLess(data["summary"][name]["ci"][1], 0.0)
        # Sensitivity is reported but never decides.
        self.assertIn("D_classical_sensitivity", data["summary"])
        # Per-seed values are exactly as constructed.
        self.assertEqual(data["per_seed"][0]["D_classical"], -0.5)
        self.assertEqual(data["per_seed"][0]["D_ablated"], -0.4)

    def test_clear_positive_differences_give_negative_result(self):
        per_seed = {seed: dict(d_classical=0.5, d_ablated=0.4) for seed in SEEDS}
        self._write_all(per_seed)
        rc, data = run_analyze(self.tmp.name, SEEDS)
        self.assertEqual(rc, 0)
        self.assertEqual(data["decision"], "negative")
        self.assertFalse(data["exploratory"])
        self.assertGreater(data["summary"]["D_classical"]["ci"][0], 0.0)

    def test_mixed_signs_give_negative_result(self):
        # D_ablated is clearly negative, but D_classical straddles zero:
        # the AND rule must still yield a negative result.
        d_classicals = [-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
        per_seed = {
            seed: dict(d_classical=d_classicals[seed], d_ablated=-0.4)
            for seed in SEEDS
        }
        self._write_all(per_seed)
        rc, data = run_analyze(self.tmp.name, SEEDS)
        self.assertEqual(rc, 0)
        self.assertEqual(data["decision"], "negative")
        self.assertFalse(data["summary"]["D_classical"]["ci_below_zero"])

    def test_deterministic_on_repeat(self):
        per_seed = {seed: dict(d_classical=-0.5, d_ablated=-0.4) for seed in SEEDS}
        self._write_all(per_seed)
        _, first = run_analyze(self.tmp.name, SEEDS)
        _, second = run_analyze(self.tmp.name, SEEDS)
        self.assertEqual(first, second)

    def test_fewer_than_ten_seeds_refused_without_allow_partial(self):
        per_seed = {seed: dict(d_classical=-0.5, d_ablated=-0.4) for seed in range(3)}
        self._write_all(per_seed)
        rc, _ = run_analyze(self.tmp.name, [0, 1, 2], allow_partial=False)
        self.assertNotEqual(rc, 0)

    def test_allow_partial_labels_exploratory_without_decision(self):
        per_seed = {seed: dict(d_classical=-0.5, d_ablated=-0.4) for seed in range(3)}
        self._write_all(per_seed)
        rc, data = run_analyze(self.tmp.name, [0, 1, 2], allow_partial=True)
        self.assertEqual(rc, 0)
        self.assertTrue(data["exploratory"])
        self.assertIsNone(data["decision"])
        self.assertEqual(data["n_seeds"], 3)

    def test_missing_file_fails_with_clear_message(self):
        for seed in SEEDS:
            write_seed_files(
                self.tmp.name, seed, make_values(d_classical=-0.5, d_ablated=-0.4)
            )
        os.remove(os.path.join(self.tmp.name, "real_lora_fm_seed0.json"))
        rc, _ = run_analyze(self.tmp.name, SEEDS, allow_partial=False)
        self.assertNotEqual(rc, 0)

    def test_summary_contains_git_sha_and_bootstrap_config(self):
        per_seed = {seed: dict(d_classical=-0.5, d_ablated=-0.4) for seed in SEEDS}
        self._write_all(per_seed)
        _, data = run_analyze(self.tmp.name, SEEDS)
        self.assertEqual(data["bootstrap"]["n_resamples"], 10_000)
        self.assertEqual(data["bootstrap"]["rng_seed"], 2026)
        self.assertIsInstance(data["git_sha"], str)
        self.assertGreater(len(data["git_sha"]), 0)


if __name__ == "__main__":
    unittest.main()
