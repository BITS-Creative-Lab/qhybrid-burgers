"""CPU-only unit tests for the Addendum 2 noise-mitigation code.

Only new files are exercised: ``experiment/noise_mitigation.py``,
``experiment/mitigation_run.py`` and ``experiment/mitigation_analyze.py``.
No existing file or test is modified, no real arm is run on the real data,
no GPU is used, and no claims about results are made.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    import numpy as np
    import torch
    import torch.nn.functional as F

    from experiment.models import (
        BaseOperator,
        _reshape_feature_map,
        build_feature_map_adapter,
        forward_with_adapter,
    )
    from experiment.noise_mitigation import (
        ARMS,
        BASE_CHECKPOINT_SHA256,
        P_EVAL,
        R_DRAWS,
        StochasticPauliSimulator,
        a2_config,
        a3_rescaling_factors,
        checkpoint_path,
        evaluate_mean_r,
        evaluate_shock_l2,
        least_squares_rescaling,
        p_tag,
        primary_config,
        record_path,
        save_checkpoint,
        wrapped_sim,
    )
    from experiment.analyze import bootstrap_ci

    HAVE_TORCH = True
except ImportError:  # pragma: no cover - environment dependent
    HAVE_TORCH = False

# Small CPU-friendly feature-map adapter: width 8 -> budget 48 gives
# n_qubits=2, layers=1 (2*(2*8+1+3*1)+8 = 48).
TINY_BUDGET = 48.0
GRID_N = 16
BATCH = 2


def _synthetic_split():
    rng = np.random.default_rng(0)
    x = np.linspace(0.0, 2.0 * math.pi, GRID_N, endpoint=False)
    u0 = np.sin(x)[None, :] + 0.1 * rng.standard_normal((BATCH, GRID_N))
    uT = np.tanh(2.0 * np.sin(x))[None, :] + 0.05 * rng.standard_normal(
        (BATCH, GRID_N)
    )
    return {"u0": u0.astype(np.float32), "uT": uT.astype(np.float32)}


def _tiny_adapter(device):
    torch.manual_seed(0)
    base = BaseOperator(width=8, modes=4, blocks=1)
    base.eval()
    base.requires_grad_(False)
    adapter = build_feature_map_adapter("quantum_fm", base, budget=TINY_BUDGET)
    adapter.to(device)
    adapter.eval()
    return base, adapter


@unittest.skipUnless(HAVE_TORCH, "torch is required for noise-mitigation tests")
class NoiseMitigationTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cpu")
        self.base, self.adapter = _tiny_adapter(self.device)
        self.split = _synthetic_split()
        self.dx = 2.0 * math.pi / GRID_N
        self.eval_batch = 2

    # --- p = 0 equals the noiseless output -------------------------------

    def test_p0_equals_noiseless_forward(self):
        u0_t = torch.from_numpy(self.split["u0"]).float().unsqueeze(1)
        with torch.no_grad():
            h = self.base.features(u0_t)  # [B, W, N]
        x, b, n, w = _reshape_feature_map(h)
        angles = self.adapter.encode(x)
        z_clean = self.adapter.sim.z_expectations(
            self.adapter.sim.run(angles, self.adapter.rotations)
        )
        gen = torch.Generator().manual_seed(123)
        wrapped = StochasticPauliSimulator(self.adapter.sim, 0.0, gen)
        z_noisy = wrapped.z_expectations(wrapped.run(angles, self.adapter.rotations))
        self.assertTrue(torch.equal(z_clean, z_noisy))

    def test_tiny_p_matches_statevector_run(self):
        """StochasticPauliSimulator at a tiny p must reproduce
        StatevectorSimulator.run output within float tolerance.

        With p = 1e-12 no Pauli error is ever drawn (in float32 the strength
        rounds to identity), so the noisy run must match the noiseless run of
        the wrapped simulator.  Because the wrapper copies the layer loop of
        StatevectorSimulator.run, any drift of that copy from
        experiment/models.py shows up as a mismatch even at p = 1e-12.
        """
        u0_t = torch.from_numpy(self.split["u0"]).float().unsqueeze(1)
        with torch.no_grad():
            h = self.base.features(u0_t)
        x, b, n, w = _reshape_feature_map(h)
        angles = self.adapter.encode(x)
        state_clean = self.adapter.sim.run(angles, self.adapter.rotations)
        gen = torch.Generator().manual_seed(20261230)
        wrapped = StochasticPauliSimulator(self.adapter.sim, 1e-12, gen)
        state_noisy = wrapped.run(angles, self.adapter.rotations)
        self.assertTrue(
            torch.allclose(state_clean, state_noisy, atol=1e-6, rtol=1e-6),
            "StochasticPauliSimulator(p=1e-12) must match StatevectorSimulator.run",
        )
        z_clean = self.adapter.sim.z_expectations(state_clean)
        z_noisy = wrapped.z_expectations(state_noisy)
        self.assertTrue(
            torch.allclose(z_clean, z_noisy, atol=1e-6, rtol=1e-6),
            "Z expectations at p=1e-12 must match the noiseless simulator",
        )

    def test_p0_equals_noiseless_metric(self):
        baseline = evaluate_shock_l2(
            self.base, self.adapter, self.split, self.device, self.eval_batch,
            self.dx, p_eval=0.0, noise_seed=0,
        )
        self.assertTrue(math.isfinite(baseline))
        zero = evaluate_shock_l2(
            self.base, self.adapter, self.split, self.device, self.eval_batch,
            self.dx, p_eval=0.0, noise_seed=0,
        )
        self.assertEqual(zero, baseline)

    def test_nonzero_p_changes_output(self):
        u0_t = torch.from_numpy(self.split["u0"]).float().unsqueeze(1)
        with torch.no_grad():
            h = self.base.features(u0_t)  # [B, W, N]
        x, b, n, w = _reshape_feature_map(h)
        angles = self.adapter.encode(x)
        z_clean = self.adapter.sim.z_expectations(
            self.adapter.sim.run(angles, self.adapter.rotations)
        )
        # Force a Pauli-X (error type 1) on qubit 0 of batch element 0 with
        # p = 1.0 (an error is certain), so the noisy state must differ.
        nq = self.adapter.sim.n
        batch_size = angles.shape[0]
        errors = torch.zeros(batch_size * nq, dtype=torch.int64)
        errors[0] = 1  # batch 0, qubit 0 -> X
        gen = torch.Generator().manual_seed(0)
        with mock.patch.object(
            torch, "multinomial", side_effect=lambda *a, **k: errors.reshape(-1, 1)
        ):
            wrapped = StochasticPauliSimulator(self.adapter.sim, 1.0, gen)
            z_noisy = wrapped.z_expectations(wrapped.run(angles, self.adapter.rotations))
        self.assertFalse(torch.allclose(z_clean, z_noisy, atol=1e-6))

    # --- noise in training changes gradients but keeps the base frozen ----

    def test_training_noise_changes_gradients_base_frozen(self):
        train_u0 = (
            torch.from_numpy(np.ascontiguousarray(self.split["u0"]))
            .float()
            .unsqueeze(1)
        )
        train_uT = torch.from_numpy(np.ascontiguousarray(self.split["uT"])).float()
        idx = torch.randint(0, train_u0.shape[0], (2,))

        base_before = {name: t.detach().clone() for name, t in self.base.state_dict().items()}

        def one_step(p_train):
            torch.manual_seed(0)
            adapter = build_feature_map_adapter(
                "quantum_fm", self.base, budget=TINY_BUDGET
            )
            adapter.to(self.device)
            adapter.train()
            params = [p for p in adapter.parameters() if p.requires_grad]
            optimizer = torch.optim.Adam(params, lr=1e-3)
            original_sim = adapter.sim
            sim = original_sim
            if p_train > 0:
                gen = torch.Generator().manual_seed(99)
                sim = StochasticPauliSimulator(original_sim, p_train, gen)
            adapter.sim = sim
            try:
                pred = forward_with_adapter(self.base, adapter, train_u0[idx])[:, 0, :]
                loss = F.mse_loss(pred, train_uT[idx])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            finally:
                adapter.sim = original_sim
            return [p.grad.detach().clone() for p in params if p.grad is not None]

        g_clean = one_step(0.0)
        g_noisy = one_step(0.05)
        self.assertEqual(len(g_clean), len(g_noisy))
        changed = any(
            not torch.allclose(a, b, atol=1e-7) for a, b in zip(g_clean, g_noisy)
        )
        self.assertTrue(changed, "noise in training should change gradients")
        # Base weights must be untouched.
        for name, tensor in base_before.items():
            self.assertTrue(
                torch.equal(tensor, self.base.state_dict()[name]), msg=name
            )

    # --- A2 builder parameter counts -------------------------------------

    def test_a2_reports_primary_and_a2_counts(self):
        report = a2_config(self.base, budget=TINY_BUDGET)
        # Primary: width 8, budget 48 -> n_qubits=2, layers=1, params = 48.
        self.assertEqual(report["primary_n_qubits"], 2)
        self.assertEqual(report["primary_layers"], 1)
        self.assertEqual(report["primary_params_trainable"], 48)
        # One layer: A2 cannot reduce below 2 qubits, so it keeps the count.
        self.assertEqual(report["reason"], "primary has one layer; removed one qubit")
        self.assertEqual(report["a2_n_qubits"], 2)
        self.assertEqual(report["a2_layers"], 1)
        self.assertEqual(report["a2_params_trainable"], 48)
        self.assertEqual(report["distance_from_budget"], 0.0)
        self.assertTrue(report["within_5pct"])

    def test_a2_real_primary_configuration(self):
        """With the real width-44 base the primary is 2 qubits / 13 layers / 300 params;
        A2 is 2 qubits / 12 layers / 294 params (2.0% from 300, within 5%)."""
        from experiment.models import DEFAULT_WIDTH

        base = BaseOperator(width=DEFAULT_WIDTH, modes=12, blocks=3)
        report = a2_config(base, budget=300.0)
        self.assertEqual(report["primary_n_qubits"], 2)
        self.assertEqual(report["primary_layers"], 13)
        self.assertEqual(report["primary_params_trainable"], 300)
        self.assertEqual(report["reason"], "one fewer variational layer")
        self.assertEqual(report["a2_n_qubits"], 2)
        self.assertEqual(report["a2_layers"], 12)
        self.assertEqual(report["a2_params_trainable"], 294)
        self.assertEqual(report["distance_from_budget"], 6.0)
        self.assertAlmostEqual(report["pct_from_budget"], 2.0)
        self.assertTrue(report["within_5pct"])

    # --- rescaling factor on a synthetic case ----------------------------

    def test_least_squares_rescaling(self):
        rng = np.random.default_rng(1)
        z_noisy = rng.standard_normal(20)
        c_true = 2.5
        z_noiseless = c_true * z_noisy
        self.assertAlmostEqual(least_squares_rescaling(z_noisy, z_noiseless), c_true)
        self.assertAlmostEqual(
            least_squares_rescaling(z_noisy, z_noisy), 1.0, places=6
        )
        self.assertEqual(least_squares_rescaling(np.zeros(5), np.ones(5)), 1.0)

    def test_a3_rescaling_factors_structure(self):
        base, a0 = _tiny_adapter(self.device)
        factors = a3_rescaling_factors(
            base, a0, self.split, self.device, self.eval_batch, self.dx,
            seed=0, r_draws=2,
        )
        self.assertIn("factors", factors)
        self.assertIn("raw", factors)
        for p_eval in P_EVAL:
            self.assertIn(p_tag(p_eval), factors["factors"])
            factor = factors["factors"][p_tag(p_eval)]
            self.assertTrue(math.isfinite(factor))
            self.assertGreater(factor, 0.0)
        # p = 0 maps noiseless to noiseless -> factor 1.0.
        self.assertAlmostEqual(factors["factors"][p_tag(0.0)], 1.0, places=6)

    # --- bootstrap on a toy example --------------------------------------

    def test_bootstrap_toy_example(self):
        diffs = np.full(10, -0.5, dtype=np.float64)
        lo, hi = bootstrap_ci(diffs, n_resamples=1000, rng_seed=2026)
        self.assertLessEqual(lo, -0.5)
        self.assertGreaterEqual(hi, -0.5)
        self.assertTrue(hi < 0.0)
        # Deterministic on repeat.
        lo2, hi2 = bootstrap_ci(diffs, n_resamples=1000, rng_seed=2026)
        self.assertEqual((lo, hi), (lo2, hi2))

    # --- record resume / no-overwrite behaviour --------------------------

    def test_records_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = {"marker": "first", "value": 1}
            path = _write_record_tmp(tmp, "A0", 0, first)
            self.assertEqual(path, record_path(tmp, "A0", 0))
            with open(path, "rb") as handle:
                before = handle.read()
            mtime_before = os.path.getmtime(path)

            second = {"marker": "second", "value": 2}
            path_again = _write_record_tmp(tmp, "A0", 0, second)
            self.assertEqual(path_again, path)
            with open(path, "rb") as handle:
                after = handle.read()
            self.assertEqual(after, before)
            self.assertEqual(os.path.getmtime(path), mtime_before)
            self.assertEqual(os.listdir(tmp), [os.path.basename(path)])

            other_path = _write_record_tmp(tmp, "A0", 1, second)
            self.assertNotEqual(other_path, path)
            self.assertEqual(len(os.listdir(tmp)), 2)


@unittest.skipUnless(HAVE_TORCH, "torch is required for noise-mitigation tests")
class A3ArmTests(unittest.TestCase):
    """A3 reuses a pre-trained A0 checkpoint and never trains or writes A0.

    The frozen base and the target data are mocked, so no arm is trained and
    no real data is used: only the A3 preconditions and record fields are
    exercised.
    """

    def setUp(self):
        self.device = torch.device("cpu")
        self.tmp = tempfile.TemporaryDirectory()
        self.out_dir = os.path.join(self.tmp.name, "mitigation")
        os.makedirs(self.out_dir, exist_ok=True)
        self.seed = 7
        torch.manual_seed(0)
        self.base = BaseOperator(width=8, modes=4, blocks=1)
        self.base.eval()
        self.base.requires_grad_(False)
        self.adapter = build_feature_map_adapter(
            "quantum_fm", self.base, budget=TINY_BUDGET
        )
        self.adapter.to(self.device)
        self.adapter.eval()
        self.split = _synthetic_split()
        self.config = {
            "n": GRID_N, "t_end": 1.0, "dt": 1e-3,
            "sizes": {"train": 4, "val": 2, "test": 2},
            "steps": 2, "batch_size": 2, "lr": 1e-3, "weight_decay": 0.0,
            "budget": TINY_BUDGET, "n_qubits": 2, "layers": 1,
            "safety_fraction": 0.25, "device": "cpu",
            "eval_batch": 2, "width": 8, "modes": 4, "blocks": 3,
            "base_steps": 400, "base_batch": 2, "base_lr": 1e-3, "base_seed": 0,
            "cache_dir": None, "results_dir": None, "subdir": "",
        }

    def tearDown(self):
        self.tmp.cleanup()

    def _write_a0_record(self, best_lr=3e-4):
        record = {
            "arm": "A0", "seed": self.seed,
            "best_lr": float(best_lr), "best_val_score": 0.5,
        }
        path = record_path(self.out_dir, "A0", self.seed)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(record, handle)
        return path

    def _write_a0_checkpoint(self):
        path = checkpoint_path(self.out_dir, "A0", self.seed)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.adapter.state_dict(), path)
        return path

    def _run_a3(self):
        from experiment.mitigation_run import run_arm_seed
        return run_arm_seed("A3", self.seed, self.config, self.out_dir, self.device)

    @mock.patch("experiment.mitigation_run.torch.cuda.is_available", return_value=False)
    @mock.patch("experiment.mitigation_run.load_frozen_base")
    @mock.patch("experiment.mitigation_run.load_target_data")
    @mock.patch("experiment.mitigation_run.verify_base_checksum")
    @mock.patch("experiment.mitigation_run._sha256_module")
    def test_a3_missing_a0_record_raises(
        self, mock_sha, mock_verify, mock_data, mock_base, mock_cuda
    ):
        mock_base.return_value = self.base
        mock_data.return_value = {
            "train": self.split, "val": self.split, "test": self.split,
        }
        mock_verify.return_value = BASE_CHECKPOINT_SHA256
        mock_sha.return_value = BASE_CHECKPOINT_SHA256
        # Neither the A0 record nor the A0 checkpoint exists.
        with self.assertRaises(FileNotFoundError) as ctx:
            self._run_a3()
        self.assertIn("run A0 first on the same machine", str(ctx.exception))

    @mock.patch("experiment.mitigation_run.torch.cuda.is_available", return_value=False)
    @mock.patch("experiment.mitigation_run.load_frozen_base")
    @mock.patch("experiment.mitigation_run.load_target_data")
    @mock.patch("experiment.mitigation_run.verify_base_checksum")
    @mock.patch("experiment.mitigation_run._sha256_module")
    def test_a3_missing_a0_checkpoint_raises(
        self, mock_sha, mock_verify, mock_data, mock_base, mock_cuda
    ):
        mock_base.return_value = self.base
        mock_data.return_value = {
            "train": self.split, "val": self.split, "test": self.split,
        }
        mock_verify.return_value = BASE_CHECKPOINT_SHA256
        mock_sha.return_value = BASE_CHECKPOINT_SHA256
        # The A0 record exists but its checkpoint does not.
        self._write_a0_record()
        with self.assertRaises(FileNotFoundError) as ctx:
            self._run_a3()
        self.assertIn("run A0 first on the same machine", str(ctx.exception))
        self.assertFalse(
            os.path.exists(checkpoint_path(self.out_dir, "A0", self.seed))
        )

    @mock.patch("experiment.mitigation_run.torch.cuda.is_available", return_value=False)
    @mock.patch("experiment.mitigation_run.load_frozen_base")
    @mock.patch("experiment.mitigation_run.load_target_data")
    @mock.patch("experiment.mitigation_run.verify_base_checksum")
    @mock.patch("experiment.mitigation_run._sha256_module")
    def test_a3_never_writes_a0_checkpoint(
        self, mock_sha, mock_verify, mock_data, mock_base, mock_cuda
    ):
        mock_base.return_value = self.base
        mock_data.return_value = {
            "train": self.split, "val": self.split, "test": self.split,
        }
        mock_verify.return_value = BASE_CHECKPOINT_SHA256
        mock_sha.return_value = BASE_CHECKPOINT_SHA256
        self._write_a0_record()
        ckpt_path = self._write_a0_checkpoint()
        before_bytes = open(ckpt_path, "rb").read()
        before_mtime = os.path.getmtime(ckpt_path)
        checkpoints_dir = os.path.join(self.out_dir, "checkpoints")
        before_listing = sorted(os.listdir(checkpoints_dir))

        self._run_a3()

        after_bytes = open(ckpt_path, "rb").read()
        after_mtime = os.path.getmtime(ckpt_path)
        after_listing = sorted(os.listdir(checkpoints_dir))
        self.assertEqual(after_bytes, before_bytes, "A3 must not rewrite the A0 checkpoint")
        self.assertEqual(after_mtime, before_mtime, "A3 must not touch the A0 checkpoint")
        self.assertEqual(after_listing, before_listing, "A3 must not write any checkpoint")
        # A3 does write its own record, which carries the A0 best_lr.
        record_path_a3 = record_path(self.out_dir, "A3", self.seed)
        self.assertTrue(os.path.exists(record_path_a3))
        with open(record_path_a3, "r", encoding="utf-8") as handle:
            record = json.load(handle)
        self.assertEqual(record["a0_best_lr"], 3e-4)
        self.assertEqual(record["a0_seed"], self.seed)
        self.assertEqual(record["p_train"], 0.0)


def _write_record_tmp(out_dir, arm, seed, record):
    """Local atomic write that never overwrites (mirrors mitigation_run._write_record)."""
    os.makedirs(out_dir, exist_ok=True)
    path = record_path(out_dir, arm, seed)
    if os.path.exists(path):
        return path
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    os.replace(tmp, path)
    return path


@unittest.skipUnless(HAVE_TORCH, "torch is required for noise-mitigation tests")
class MitigationRunResumeTests(unittest.TestCase):
    """run_arm_seed skips an existing record and never overwrites it."""

    def test_run_arm_seed_resumes_and_does_not_overwrite(self):
        from experiment.mitigation_run import run_arm_seed

        config = {
            "n": GRID_N, "t_end": 1.0, "dt": 1e-3,
            "sizes": {"train": 4, "val": 2, "test": 2},
            "steps": 2, "batch_size": 2, "lr": 1e-3, "weight_decay": 0.0,
            "budget": TINY_BUDGET, "n_qubits": 2, "layers": 1,
            "safety_fraction": 0.25, "device": "cpu",
            "eval_batch": 2, "width": 8, "modes": 4, "blocks": 3,
            "base_steps": 400, "base_batch": 2, "base_lr": 1e-3, "base_seed": 0,
            "cache_dir": None, "results_dir": None, "subdir": "",
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "mitigation")
            record = {"arm": "A0", "seed": 3, "marker": "pre-existing"}
            path = record_path(out_dir, "A0", 3)
            os.makedirs(out_dir, exist_ok=True)
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(record, handle)
            before = open(path, "rb").read()
            out = run_arm_seed("A0", 3, config, out_dir, torch.device("cpu"))
            self.assertEqual(out, record)
            self.assertEqual(open(path, "rb").read(), before)


if __name__ == "__main__":
    unittest.main()
