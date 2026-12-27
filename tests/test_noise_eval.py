"""CPU-only unit tests for ``experiment/noise_eval.py``.

Uses a small random base/adapter and synthetic data; no real checkpoints, no
training, no GPU, and no existing tests or source files are modified.
"""

from __future__ import annotations

import io
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    import numpy as np
    import torch

    from experiment.models import BaseOperator, build_adapter
    from experiment.noise_eval import (
        MissingCheckpointError,
        _write_record,
        evaluate_with_noise,
        load_adapter_checkpoint,
        main,
        record_path,
        validate_noise_spec,
    )

    HAVE_TORCH = True
except ImportError:  # pragma: no cover - environment dependent
    HAVE_TORCH = False

# Small CPU-friendly feature-map adapter: n_qubits=2, layers=1 at width 8.
TINY_BUDGET = 48.0
GRID_N = 32
BATCH = 4


def _synthetic_split():
    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 2.0 * math.pi, GRID_N, endpoint=False)
    u0 = np.sin(x)[None, :] + 0.1 * rng.standard_normal((BATCH, GRID_N))
    uT = np.tanh(2.0 * np.sin(x))[None, :] + 0.05 * rng.standard_normal(
        (BATCH, GRID_N)
    )
    return {"u0": u0.astype(np.float32), "uT": uT.astype(np.float32)}


@unittest.skipUnless(HAVE_TORCH, "torch is required for noise evaluation tests")
class NoiseEvalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.device = torch.device("cpu")
        self.base = BaseOperator(width=8, modes=4, blocks=1)
        self.base.eval()
        self.base.requires_grad_(False)
        self.adapter = build_adapter(
            "quantum_fm", self.base, budget=TINY_BUDGET
        )
        # The feature-map head is zero-initialised; randomise it so noise in the
        # adapter's quantum branch can affect the model output.
        with torch.no_grad():
            self.adapter.head.weight.normal_(std=0.1)
            self.adapter.head.bias.normal_(std=0.05)
        self.adapter.eval()
        self.split = _synthetic_split()
        self.dx = 2.0 * math.pi / GRID_N
        self.eval_batch = 2

    def _eval(self, noise_type, strength, noise_seed=123):
        return evaluate_with_noise(
            self.base,
            self.adapter,
            self.split,
            self.device,
            self.eval_batch,
            self.dx,
            noise_type,
            strength,
            noise_seed=noise_seed,
        )

    def test_strength_zero_reproduces_noiseless_metric(self):
        baseline = self._eval("baseline", 0.0)
        self.assertEqual(
            set(baseline),
            {"relative_l2", "shock_relative_l2", "nonshock_relative_l2"},
        )
        for noise_type in ("depolarizing", "readout"):
            with self.subTest(noise_type=noise_type):
                zero = self._eval(noise_type, 0.0)
                self.assertEqual(zero, baseline)
                for value in zero.values():
                    self.assertTrue(math.isfinite(value))

    def test_missing_checkpoint_gives_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "real_quantum_fm_seed0.pt")
            with self.assertRaises(MissingCheckpointError) as ctx:
                load_adapter_checkpoint(
                    missing,
                    "quantum_fm",
                    self.base,
                    self.device,
                    budget=TINY_BUDGET,
                )
            message = str(ctx.exception)
            self.assertIn("checkpoint", message.lower())
            self.assertIn(missing, message)
            self.assertIsInstance(ctx.exception, FileNotFoundError)

            # The CLI also stops with a clear message and writes no records.
            out_dir = os.path.join(tmp, "out")
            ckpt_dir = os.path.join(tmp, "checkpoints")
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                rc = main(
                    [
                        "--adapters",
                        "quantum_fm",
                        "--seeds",
                        "0",
                        "--noise-types",
                        "depolarizing",
                        "--device",
                        "cpu",
                        "--out-dir",
                        out_dir,
                        "--checkpoint-dir",
                        ckpt_dir,
                    ]
                )
            self.assertEqual(rc, 2)
            self.assertIn("checkpoint", stderr.getvalue().lower())
            self.assertFalse(os.path.exists(out_dir))

    def test_records_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = {"marker": "first", "value": 1}
            path = _write_record(
                tmp, "quantum_fm", 0, "depolarizing", 0.01, first
            )
            self.assertEqual(
                path,
                record_path(tmp, "quantum_fm", 0, "depolarizing", 0.01),
            )
            with open(path, "rb") as handle:
                before = handle.read()
            os.utime(path, (1_000_000_000, 1_000_000_000))
            mtime_before = os.path.getmtime(path)

            second = {"marker": "second", "value": 2}
            path_again = _write_record(
                tmp, "quantum_fm", 0, "depolarizing", 0.01, second
            )
            self.assertEqual(path_again, path)
            with open(path, "rb") as handle:
                after = handle.read()
            self.assertEqual(after, before)
            self.assertEqual(os.path.getmtime(path), mtime_before)
            self.assertEqual(os.listdir(tmp), [os.path.basename(path)])

            # A different strength gets its own new record file.
            other_path = _write_record(
                tmp, "quantum_fm", 0, "depolarizing", 0.05, second
            )
            self.assertNotEqual(other_path, path)
            self.assertEqual(len(os.listdir(tmp)), 2)

    def test_invalid_strengths_raise(self):
        invalid_shots = (0, -5, 1.5, float("nan"), float("inf"), "abc", None, True)
        for shots in invalid_shots:
            with self.subTest(noise_type="shots", strength=shots):
                with self.assertRaises(ValueError):
                    self._eval("shots", shots)

        invalid_probs = (-0.1, 1.1, float("nan"), float("inf"), "abc", None, True)
        for noise_type in ("depolarizing", "readout"):
            for p in invalid_probs:
                with self.subTest(noise_type=noise_type, strength=p):
                    with self.assertRaises(ValueError):
                        self._eval(noise_type, p)

        with self.assertRaises(ValueError):
            validate_noise_spec("baseline", 0.01)
        with self.assertRaises(ValueError):
            validate_noise_spec("not_a_noise_type", 0.01)
        with self.assertRaises(ValueError):
            self._eval("not_a_noise_type", 0.01)

    def test_active_noise_is_reproducible_and_restores_simulator(self):
        base_state = {
            name: tensor.detach().clone()
            for name, tensor in self.base.state_dict().items()
        }
        original_sim = self.adapter.sim
        for noise_type, strength in (
            ("shots", 64),
            ("depolarizing", 0.05),
            ("readout", 0.05),
        ):
            with self.subTest(noise_type=noise_type):
                first = self._eval(noise_type, strength, noise_seed=77)
                self.assertIs(self.adapter.sim, original_sim)
                second = self._eval(noise_type, strength, noise_seed=77)
                self.assertIs(self.adapter.sim, original_sim)
                self.assertEqual(first, second)
        for name, tensor in self.base.state_dict().items():
            self.assertTrue(torch.equal(tensor, base_state[name]), msg=name)


if __name__ == "__main__":
    unittest.main()
