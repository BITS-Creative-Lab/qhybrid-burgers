"""Tests for the adapter experiment scaffold (`experiment/`).

Run with the project venv from the repo root:
``.venv\\Scripts\\python.exe -m unittest discover -s tests -v``

The tests skip cleanly when numpy or torch is not installed (for example in a
bare WSL interpreter), and everything here runs on CPU.
"""

import json
import math
import os
import sys
import tempfile
import time
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    import numpy as np
except ImportError:  # pragma: no cover - environment dependent
    np = None

try:
    import torch

    from experiment.models import (
        ALL_ADAPTERS,
        DEFAULT_BUDGET,
        DEFAULT_QUBITS,
        MATCHED_ADAPTERS,
        BaseOperator,
        QuantumAdapter,
        StatevectorSimulator,
        build_adapter,
        count_parameters,
        forward_with_adapter,
        H_MATRIX,
        trainable_parameter_count,
    )
    from experiment.train import (
        Config,
        RUN_ADAPTERS,
        _sha256_module,
        load_base,
        pretrain_base,
        run,
        smoke,
        sweep_lr,
    )

    HAVE_TORCH = True
except ImportError:  # pragma: no cover - environment dependent
    HAVE_TORCH = False

try:
    if np is not None:
        from experiment import metrics as M
        from experiment.data import make_split

        HAVE_NUMPY = True
    else:
        HAVE_NUMPY = False
except ImportError:  # pragma: no cover - environment dependent
    HAVE_NUMPY = False


# Tiny configuration shared by the training tests.  It uses the real solver
# and the real training loop, just at a size that finishes in seconds on CPU.
TINY = dict(
    n=32,
    t_end=0.1,
    dt=2e-3,
    sizes={"train": 8, "val": 4, "test": 4},
    width=12,
    modes=4,
    blocks=1,
    base_steps=2,
    base_batch=4,
    steps=2,
    batch_size=4,
    eval_batch=4,
    device="cpu",
    n_qubits=4,
    layers=1,
    budget=385,
)


def _metric_knapsack_ok(testcase, adapter_name, params, budget):
    if adapter_name == "no_adapter":
        testcase.assertEqual(params, 0)
        return
    testcase.assertGreater(params, 0)
    testcase.assertLessEqual(
        abs(params - budget) / budget,
        0.05,
        msg=f"{adapter_name} has {params} params, budget is {budget}",
    )


@unittest.skipUnless(HAVE_TORCH, "torch is required for experiment model tests")
class DefaultsAndBudgets(unittest.TestCase):
    def test_preregistered_defaults(self):
        cfg = Config()
        self.assertEqual(cfg.n, 128)
        self.assertEqual(cfg.t_end, 1.0)
        self.assertEqual(cfg.dt, 1e-3)
        self.assertEqual(cfg.sizes, {"train": 128, "val": 32, "test": 64})
        self.assertEqual(cfg.steps, 500)
        self.assertEqual(cfg.batch_size, 16)
        self.assertEqual(cfg.lr, 1e-3)
        self.assertEqual(cfg.budget, 5000)
        self.assertEqual(cfg.n_qubits, 10)
        self.assertEqual(cfg.layers, 2)
        self.assertEqual(cfg.base_steps, 400)
        self.assertEqual(cfg.base_batch, 16)

    def test_adapter_names(self):
        for name in (
            "quantum",
            "quantum_ablated",
            "lora",
            "fourier",
            "mlp",
            "no_adapter",
        ):
            self.assertIn(name, ALL_ADAPTERS)
        self.assertEqual(set(MATCHED_ADAPTERS), {
            "quantum",
            "quantum_ablated",
            "lora",
            "fourier",
            "mlp",
        })
        self.assertEqual(
            set(RUN_ADAPTERS),
            set(ALL_ADAPTERS) | {"full_finetune"},
        )

    def test_base_operator_size_and_shape(self):
        base = BaseOperator()
        params = count_parameters(base)
        self.assertGreaterEqual(params, 100_000)
        self.assertLessEqual(params, 300_000)
        self.assertEqual(params, 145_465)
        x = torch.randn(3, 1, 128)
        with torch.no_grad():
            y = base(x)
        self.assertEqual(tuple(y.shape), (3, 1, 128))
        self.assertTrue(torch.isfinite(y).all())

    def test_matched_adapters_within_five_percent_of_default_budget(self):
        base = BaseOperator()
        counts = {}
        for name in MATCHED_ADAPTERS:
            adapter = build_adapter(name, base, budget=DEFAULT_BUDGET)
            n = count_parameters(adapter)
            counts[name] = n
            self.assertLessEqual(
                abs(n - DEFAULT_BUDGET) / DEFAULT_BUDGET,
                0.05,
                msg=f"{name} has {n} params vs budget {DEFAULT_BUDGET}",
            )
            self.assertEqual(n, trainable_parameter_count(adapter))
        self.assertEqual(count_parameters(build_adapter("no_adapter", base)), 0)
        # The ablated control must match the entangled quantum adapter exactly.
        self.assertEqual(counts["quantum"], counts["quantum_ablated"])

    def test_matched_adapters_within_five_percent_of_tiny_budget(self):
        base = BaseOperator(width=12, modes=4, blocks=1)
        for name in MATCHED_ADAPTERS:
            adapter = build_adapter(
                name,
                base,
                budget=TINY["budget"],
                n_qubits=TINY["n_qubits"],
                layers=TINY["layers"],
            )
            _metric_knapsack_ok(self, name, count_parameters(adapter), TINY["budget"])

    def test_factor_defaults(self):
        self.assertEqual(DEFAULT_QUBITS, 10)
        self.assertEqual(DEFAULT_BUDGET, 5000)
        base = BaseOperator()
        full = build_adapter("quantum", base)
        abl = build_adapter("quantum_ablated", base)
        self.assertTrue(full.entangle)
        self.assertFalse(abl.entangle)


@unittest.skipUnless(HAVE_TORCH, "torch is required for experiment model tests")
class SimulatorTests(unittest.TestCase):
    def test_bell_state_probs_and_correlations(self):
        sim = StatevectorSimulator(2, entangle=True)
        state = sim.zero_state(1)
        state = sim.apply_gate(state, H_MATRIX, 0)
        state = sim.cnot(state, 0, 1)
        probs = (state.real ** 2 + state.imag ** 2)[0]
        expected = torch.tensor([0.5, 0.0, 0.0, 0.5])
        self.assertTrue(torch.allclose(probs, expected, atol=1e-6))
        z = sim.z_expectations(state)[0]
        self.assertTrue(torch.allclose(z, torch.zeros(2), atol=1e-6))
        self.assertAlmostEqual(float(sim.correlation(state, 0, 1)[0]), 1.0, places=6)

    def test_norm_preserved_for_entangling_and_ablated_circuits(self):
        torch.manual_seed(0)
        angles = torch.randn(5, 6) * 0.7
        rotations = torch.randn(2, 3, 6) * 0.4
        for entangle in (True, False):
            sim = StatevectorSimulator(6, entangle=entangle)
            psi = sim.run(angles, rotations)
            norm = (psi.real ** 2 + psi.imag ** 2).sum(dim=-1)
            self.assertTrue(
                torch.allclose(norm, torch.ones_like(norm), atol=1e-5),
                msg=f"entangle={entangle} norms {norm}",
            )

    def test_ablated_entanglers_give_product_state(self):
        torch.manual_seed(1)
        angles = torch.randn(4, 6) * 0.7
        rotations = torch.randn(2, 3, 6) * 0.4
        ablated = StatevectorSimulator(6, entangle=False)
        psi = ablated.run(angles, rotations)
        purities = torch.stack(
            [ablated.reduced_purity(psi, q) for q in range(6)], dim=1
        )
        self.assertTrue(
            torch.allclose(purities, torch.ones_like(purities), atol=1e-5),
            msg=f"ablated purities {purities}",
        )
        entangled = StatevectorSimulator(6, entangle=True)
        psi_e = entangled.run(angles, rotations)
        purities_e = torch.stack(
            [entangled.reduced_purity(psi_e, q) for q in range(6)], dim=1
        )
        self.assertLess(float(purities_e.max()), 0.99)
        self.assertLess(float(purities_e.min()), 0.9)

    def test_qubit_bounds(self):
        with self.assertRaises(ValueError):
            StatevectorSimulator(1)
        with self.assertRaises(ValueError):
            StatevectorSimulator(15)
        with self.assertRaises(ValueError):
            StatevectorSimulator(2, safety_fraction=0.0)
        self.assertEqual(StatevectorSimulator(14).n, 14)

    def test_gradients_flow_to_every_quantum_parameter(self):
        torch.manual_seed(0)
        adapter = QuantumAdapter(
            width=12,
            n_qubits=4,
            bins=8,
            layers=1,
            entangle=True,
            budget=385,
        )
        h = torch.randn(2, 12, 32)
        out = adapter(h)
        self.assertEqual(tuple(out.shape), (2, 12, 32))
        loss = (out ** 2).sum()
        loss.backward()
        names = []
        for name, param in adapter.named_parameters():
            names.append(name)
            self.assertIsNotNone(param.grad, msg=f"no gradient for {name}")
            self.assertTrue(torch.isfinite(param.grad).all(), msg=f"non-finite {name}")
            self.assertGreater(
                float(param.grad.abs().max()),
                0.0,
                msg=f"zero gradient for {name}",
            )
        self.assertIn("rotations", names)
        self.assertIn("encode.weight", names)
        self.assertIn("encode.bias", names)
        self.assertIn("head.weight", names)
        self.assertIn("head.bias", names)

    def test_ablated_matches_count_but_not_output(self):
        torch.manual_seed(2)
        full = QuantumAdapter(
            width=12, n_qubits=4, bins=8, layers=2, entangle=True, budget=385
        )
        abl = QuantumAdapter(
            width=12, n_qubits=4, bins=8, layers=2, entangle=False, budget=385
        )
        self.assertEqual(count_parameters(full), count_parameters(abl))
        abl.load_state_dict(full.state_dict())
        torch.manual_seed(3)
        h = torch.randn(3, 12, 32)
        with torch.no_grad():
            diff = (full(h) - abl(h)).abs().max()
        self.assertGreater(float(diff), 1e-3)

    def test_simulator_is_deterministic(self):
        torch.manual_seed(4)
        angles = torch.randn(3, 5) * 0.9
        rotations = torch.randn(2, 3, 5) * 0.3
        a = StatevectorSimulator(5).run(angles, rotations)
        b = StatevectorSimulator(5).run(angles, rotations)
        self.assertTrue(torch.equal(a, b))


@unittest.skipUnless(HAVE_NUMPY, "numpy is required for metric/data tests")
class MetricsTests(unittest.TestCase):
    def _square_wave(self, n=64, batch=2):
        half = n // 2
        row = np.empty(n, dtype=np.float64)
        row[:half] = 1.0
        row[half:] = -1.0
        ref = np.stack([row, -row] if batch == 2 else [row])
        return ref

    def test_shock_mask_on_synthetic_step_function(self):
        n = 64
        half = 32
        ref = self._square_wave(n, batch=2)
        dx = 1.0
        # |du/dx| with dx=1 is 1 at cells {n-1, 0, half-1, half}, zero elsewhere.
        raw = M.shock_mask(ref, dx=dx, dilate=0)
        expected_raw = np.zeros(n, dtype=bool)
        for idx in (n - 1, 0, half - 1, half):
            expected_raw[idx] = True
        self.assertEqual(raw[0].tolist(), expected_raw.tolist())
        self.assertEqual(raw[1].tolist(), expected_raw.tolist())

        # Dilation by 3 widens each of the two adjacent pairs to 8 cells
        # (periodic wrapping around 0 for the boundary pair).
        dilated = M.shock_mask(ref, dx=dx, dilate=3)
        expected = np.zeros(n, dtype=bool)
        for center in (n - 1, 0, half - 1, half):
            for shift in range(-3, 4):
                expected[(center + shift) % n] = True
        self.assertEqual(dilated[0].tolist(), expected.tolist())
        self.assertEqual(dilated[1].tolist(), expected.tolist())
        self.assertEqual(int(dilated[0].sum()), 16)

        # A constant field has no shock region.
        const = np.ones((2, n))
        self.assertFalse(M.shock_mask(const, dx=dx, dilate=3).any())

    def test_relative_l2_on_synthetic_step_and_mask(self):
        n = 64
        ref = self._square_wave(n, batch=2)
        dx = 1.0
        mask = M.shock_mask(ref, dx=dx, dilate=3)
        diff = np.zeros_like(ref)
        diff[0, mask[0]] = 0.25
        pred = ref + diff
        errors = M.all_errors(pred, ref, dx=dx)

        # Metrics pool all samples in the batch, and only batch 0 differs.
        expected_shock = math.sqrt(
            np.sum(diff[mask] ** 2) / np.sum(ref[mask] ** 2)
        )
        expected_all = math.sqrt(np.sum(diff ** 2) / np.sum(ref ** 2))
        self.assertAlmostEqual(errors["shock_relative_l2"], expected_shock, places=12)
        self.assertAlmostEqual(errors["nonshock_relative_l2"], 0.0, places=12)
        self.assertAlmostEqual(errors["relative_l2"], expected_all, places=12)

        # [B, 1, N] input is accepted and gives the same result.
        errors3 = M.all_errors(pred[:, None, :], ref[:, None, :], dx=dx)
        self.assertAlmostEqual(
            errors3["shock_relative_l2"], errors["shock_relative_l2"], places=12
        )

    def test_constant_reference_has_nan_shock_error(self):
        const = np.ones((2, 64))
        errors = M.all_errors(const + 0.1, const, dx=1.0)
        self.assertTrue(math.isnan(errors["shock_relative_l2"]))
        self.assertAlmostEqual(errors["nonshock_relative_l2"], 0.1, places=12)
        self.assertAlmostEqual(errors["relative_l2"], 0.1, places=12)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            M.relative_l2(np.zeros((2, 8)), np.zeros((3, 8)))
        with self.assertRaises(ValueError):
            M.relative_l2(np.zeros((2, 8)), np.zeros((2, 8)), mask=np.ones((2, 4)))

    def test_periodic_gradient_matches_cosine_on_sine(self):
        n = 128
        x = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        dx = 2.0 * math.pi / n
        grad = M.periodic_gradient(np.sin(x)[None, :], dx=dx)[0]
        error = np.abs(grad - np.cos(x)).max()
        self.assertLess(float(error), 1e-2)


@unittest.skipUnless(HAVE_NUMPY, "numpy is required for metric/data tests")
class DataTests(unittest.TestCase):
    def test_small_split_shapes_metadata_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            kwargs = dict(
                size=4, n=32, t_end=0.05, dt=2e-3, cache_dir=tmp
            )
            split = make_split("target", "val", **kwargs)
            self.assertEqual(split["u0"].shape, (4, 32))
            self.assertEqual(split["uT"].shape, (4, 32))
            self.assertEqual(split["u0"].dtype, np.float32)
            self.assertEqual(split["uT"].dtype, np.float32)
            self.assertTrue(np.isfinite(split["u0"]).all())
            self.assertTrue(np.isfinite(split["uT"]).all())
            meta = split["meta"]
            self.assertEqual(meta["regime"], "target")
            self.assertEqual(meta["split"], "val")
            self.assertEqual(meta["nu"], 0.005)
            self.assertEqual(meta["seed"], 202)
            self.assertEqual(meta["size"], 4)
            self.assertEqual(meta["n"], 32)
            self.assertEqual(meta["t_end"], 0.05)
            self.assertEqual(meta["dt"], 2e-3)
            path = os.path.join(tmp, "target_val_n32_b4.npz")
            self.assertTrue(os.path.exists(path))

            # Exact cache hit returns bit-identical arrays.
            cached = make_split("target", "val", **kwargs)
            self.assertTrue(np.array_equal(cached["u0"], split["u0"]))
            self.assertTrue(np.array_equal(cached["uT"], split["uT"]))
            self.assertEqual(cached["meta"], meta)

            # Stale metadata (different t_end) is not reused.
            stale = make_split(
                "target", "val", size=4, n=32, t_end=0.07, dt=2e-3, cache_dir=tmp
            )
            self.assertEqual(stale["meta"]["t_end"], 0.07)
            self.assertFalse(np.array_equal(stale["uT"], split["uT"]))

            # Going back regenerates the original deterministic data.
            again = make_split("target", "val", **kwargs)
            self.assertTrue(np.array_equal(again["uT"], split["uT"]))


@unittest.skipUnless(HAVE_TORCH, "torch is required for experiment training tests")
class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.cfg = Config(
            cache_dir=os.path.join(cls._tmp.name, "cache"),
            results_dir=os.path.join(cls._tmp.name, "results"),
            **TINY,
        )
        cls.ckpt = pretrain_base(cls.cfg, device=torch.device("cpu"), force=True)
        cls.base = load_base(cls.cfg, device=torch.device("cpu"))

    def test_records_base_unchanged_and_param_counts(self):
        h0 = _sha256_module(self.base)
        records = {}
        for name in RUN_ADAPTERS:
            record = run(name, 0, self.cfg, base=self.base, save=False)
            records[name] = record
            self.assertEqual(record["adapter"], name)
            self.assertEqual(record["seed"], 0)
            self.assertEqual(record["steps"], TINY["steps"])
            self.assertEqual(len(record["train_loss_curve"]), TINY["steps"])
            self.assertGreater(record["wall_time_s"], 0.0)
            self.assertEqual(set(record["metrics"]), {
                "relative_l2",
                "shock_relative_l2",
                "nonshock_relative_l2",
            })
            for value in record["metrics"].values():
                self.assertTrue(math.isfinite(value), msg=f"{name}: {value}")
            # The original frozen base object is never modified, even by
            # full_finetune, which trains a deep copy instead.
            self.assertTrue(record["base_unchanged"], msg=name)
            self.assertEqual(record["base_checksum_before"], h0)
            self.assertEqual(record["base_checksum_after"], h0)
            if name == "full_finetune":
                self.assertFalse(record["base_frozen"])
                self.assertTrue(record["model_changed"])
                # The deep copy starts from the base weights and then moves.
                self.assertEqual(record["model_checksum_before"], h0)
                self.assertNotEqual(
                    record["model_checksum_after"], record["model_checksum_before"]
                )
                self.assertEqual(
                    record["params_trainable"], record["base_params"]
                )
                self.assertEqual(
                    record["params_trainable"], record["params_total"]
                )
            else:
                self.assertTrue(record["base_frozen"])
                self.assertIsNone(record["model_changed"])
                self.assertEqual(
                    record["params_trainable"], record["params_total"]
                )
                _metric_knapsack_ok(
                    self, name, record["params_trainable"], TINY["budget"]
                )
        self.assertEqual(_sha256_module(self.base), h0)

    def test_saved_json_matches_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(
                cache_dir=self.cfg.cache_dir,
                results_dir=tmp,
                **{**TINY, "subdir": "unit"},
            )
            # Reuse the already-pretrained base rather than retraining it.
            base = load_base(self.cfg, device=torch.device("cpu"))
            record = run("mlp", 3, cfg, base=base, save=True)
            path = os.path.join(tmp, "unit", "mlp_seed3_steps2.json")
            self.assertTrue(os.path.exists(path))
            with open(path, "r", encoding="utf-8") as handle:
                saved = json.load(handle)
            self.assertEqual(saved["adapter"], "mlp")
            self.assertEqual(saved["seed"], 3)
            self.assertEqual(saved["metrics"], record["metrics"])
            self.assertEqual(saved["params_trainable"], record["params_trainable"])
            self.assertTrue(saved["base_unchanged"])

    def test_determinism_same_seed_on_cpu(self):
        h0 = _sha256_module(self.base)
        for name in ("quantum", "mlp"):
            first = run(name, 5, self.cfg, base=self.base, save=False)
            second = run(name, 5, self.cfg, base=self.base, save=False)
            self.assertEqual(first["train_loss_curve"], second["train_loss_curve"])
            self.assertEqual(first["metrics"], second["metrics"])
            self.assertEqual(first["val_metrics"], second["val_metrics"])
        # Same seed gives the same adapter initialization as well.
        torch.manual_seed(7)
        a = build_adapter(
            "quantum",
            BaseOperator(width=12, modes=4, blocks=1),
            budget=TINY["budget"],
            n_qubits=TINY["n_qubits"],
            layers=TINY["layers"],
        )
        torch.manual_seed(7)
        b = build_adapter(
            "quantum",
            BaseOperator(width=12, modes=4, blocks=1),
            budget=TINY["budget"],
            n_qubits=TINY["n_qubits"],
            layers=TINY["layers"],
        )
        for (ka, va), (kb, vb) in zip(a.state_dict().items(), b.state_dict().items()):
            self.assertEqual(ka, kb)
            self.assertTrue(torch.equal(va, vb))
        self.assertEqual(_sha256_module(self.base), h0)

    def test_sweep_lr_selects_on_validation_shock_metric(self):
        result = sweep_lr(
            "mlp",
            0,
            self.cfg,
            lrs=(1e-3, 3e-3),
            base=self.base,
            save=False,
        )
        self.assertEqual(len(result["rows"]), 2)
        scores = [row["score"] for row in result["rows"]]
        self.assertEqual(result["best_lr"], result["rows"][scores.index(min(scores))]["lr"])
        self.assertEqual(result["best_score"], min(scores))
        for row in result["rows"]:
            self.assertEqual(row["run"]["lr"], row["lr"])
            self.assertEqual(
                row["score"], row["run"]["val_metrics"]["shock_relative_l2"]
            )

    def test_smoke_two_seeds_all_adapters_under_three_minutes(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(
                cache_dir=self.cfg.cache_dir,
                results_dir=tmp,
                **TINY,
            )
            started = time.perf_counter()
            records = smoke(
                cfg,
                seeds=(0, 1),
                steps=20,
                adapters=RUN_ADAPTERS,
                subdir="smoke",
            )
            elapsed = time.perf_counter() - started
            self.assertLess(elapsed, 180.0, msg=f"smoke took {elapsed:.1f}s")
            self.assertEqual(len(records), 2 * len(RUN_ADAPTERS))
            seen = {(r["adapter"], r["seed"]) for r in records}
            expected = {
                (name, seed) for name in RUN_ADAPTERS for seed in (0, 1)
            }
            self.assertEqual(seen, expected)
            out_dir = os.path.join(tmp, "smoke")
            files = sorted(os.listdir(out_dir))
            self.assertEqual(len(files), 2 * len(RUN_ADAPTERS))
            self.assertIn("quantum_seed0_steps20.json", files)
            self.assertIn("full_finetune_seed1_steps20.json", files)
            for record in records:
                self.assertEqual(record["steps"], 20)
                self.assertTrue(record["base_unchanged"])
                if record["adapter"] != "full_finetune":
                    _metric_knapsack_ok(
                        self,
                        record["adapter"],
                        record["params_trainable"],
                        TINY["budget"],
                    )
                    self.assertIn(
                        record["adapter"],
                        MATCHED_ADAPTERS + ("no_adapter",),
                    )


if __name__ == "__main__":
    unittest.main()
