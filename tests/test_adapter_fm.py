"""Tests for the feature-map (pointwise) adapters added in `exp-adapter-redesign-1`.

These tests exercise only the *new* ``_fm`` adapters.  The original adapters and
``experiment/PREREGISTRATION.md`` are left untouched, and no existing test is
modified.

Run with the project venv from the repo root:
``.venv\\Scripts\\python.exe -m unittest tests.test_adapter_fm -v``
"""

import os
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    import torch

    from experiment.models import (
        DEFAULT_BUDGET,
        FM_ADAPTERS,
        BaseOperator,
        build_adapter,
        count_parameters,
        forward_with_adapter,
        trainable_parameter_count,
    )

    HAVE_TORCH = True
except ImportError:  # pragma: no cover - environment dependent
    HAVE_TORCH = False

# Small CPU-friendly configuration mirroring TINY in test_experiment.py.
TINY = dict(
    width=8,
    modes=4,
    blocks=1,
    n=32,
    budget=385,
    n_qubits=4,
    layers=1,
)


def _feature_map(base, batch=2):
    """A random feature map ``(B, W, N)`` like the base's last hidden map."""
    return torch.randn(batch, base.width, TINY["n"])


@unittest.skipUnless(HAVE_TORCH, "torch is required for experiment model tests")
class FeatureMapAdapterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.base = BaseOperator(
            width=TINY["width"], modes=TINY["modes"], blocks=TINY["blocks"]
        )

    def test_output_shape_matches_feature_map(self):
        """Every fm adapter returns a residual of the same (B, W, N) shape."""
        h = _feature_map(self.base)
        for name in FM_ADAPTERS:
            adapter = build_adapter(
                name,
                self.base,
                budget=TINY["budget"],
                n_qubits=TINY["n_qubits"],
                layers=TINY["layers"],
            )
            adapter.eval()
            with torch.no_grad():
                out = adapter(h)
            self.assertEqual(tuple(out.shape), tuple(h.shape), msg=name)
            self.assertTrue(torch.isfinite(out).all(), msg=name)

    def test_parameter_count_within_five_percent(self):
        """Each fm adapter is sized within 5% of the tiny budget."""
        base = self.base
        for name in FM_ADAPTERS:
            adapter = build_adapter(
                name,
                base,
                budget=TINY["budget"],
                n_qubits=TINY["n_qubits"],
                layers=TINY["layers"],
            )
            n = count_parameters(adapter)
            dev = abs(n - TINY["budget"]) / TINY["budget"]
            self.assertLessEqual(
                dev,
                0.05,
                msg=f"{name} has {n} params vs budget {TINY['budget']} (dev {dev:.1%})",
            )
            self.assertEqual(n, trainable_parameter_count(adapter), msg=name)

    def test_zero_residual_at_init(self):
        """The zero-initialised last linear makes the residual exactly zero."""
        h = _feature_map(self.base)
        for name in FM_ADAPTERS:
            adapter = build_adapter(
                name,
                self.base,
                budget=TINY["budget"],
                n_qubits=TINY["n_qubits"],
                layers=TINY["layers"],
            )
            adapter.eval()
            with torch.no_grad():
                out = adapter(h)
            self.assertTrue(
                torch.equal(out, torch.zeros_like(out)),
                msg=f"{name} residual at init is not exactly zero",
            )

    def test_nonzero_gradient_to_adapter_after_one_step(self):
        """The adapter receives a usable (non-zero) gradient after one step.

        Note: because the last linear is zero-initialised so the residual is
        exactly zero at init, upstream parameters are gradient-blocked at step
        one (dLoss/d(upstream) = dLoss/d(out) @ last_weight = ... @ 0).  The
        last linear and the adapter's total gradient are non-zero, so the
        adapter is trainable (upstream learns from step two onwards).
        """
        h = _feature_map(self.base)
        for name in FM_ADAPTERS:
            adapter = build_adapter(
                name,
                self.base,
                budget=TINY["budget"],
                n_qubits=TINY["n_qubits"],
                layers=TINY["layers"],
            )
            adapter.train()
            out = adapter(h)
            target = torch.randn_like(out)
            loss = (out - target).pow(2).sum()  # dLoss/d(out) = 2(out-target) != 0 at out=0
            loss.backward()
            total = 0.0
            last_layer = 0.0
            for param_name, param in adapter.named_parameters():
                self.assertIsNotNone(param.grad, msg=f"{name}: no gradient for {param_name}")
                self.assertTrue(torch.isfinite(param.grad).all(), msg=f"{name}: non-finite {param_name}")
                g = float(param.grad.abs().sum().item())
                total += g
                # The last linear (head/fc2/B/dec) receives the output gradient.
                if any(k in param_name for k in ("fc2", "head", "dec", "B")):
                    last_layer += g
            self.assertGreater(total, 0.0, msg=f"{name}: adapter has zero total gradient")
            self.assertGreater(last_layer, 0.0, msg=f"{name}: last linear has zero gradient")

    def test_base_weights_unchanged_by_adapter_forward_and_step(self):
        """Running an fm adapter never touches the frozen base weights."""
        # Raw model input is (B, 1, N), not the (B, W, N) feature map.
        x = torch.randn(2, 1, TINY["n"])
        h0 = _sha256(self.base)
        for name in FM_ADAPTERS:
            adapter = build_adapter(
                name,
                self.base,
                budget=TINY["budget"],
                n_qubits=TINY["n_qubits"],
                layers=TINY["layers"],
            )
            adapter.train()
            opt = torch.optim.Adam(adapter.parameters(), lr=1e-3)
            out = forward_with_adapter(self.base, adapter, x)[:, 0, :]
            target = torch.zeros_like(out)
            loss = torch.nn.functional.mse_loss(out, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            self.assertEqual(_sha256(self.base), h0, msg=name)

    def test_quantum_ablated_fm_is_exact_product_state(self):
        """The entanglement-ablated quantum fm adapter yields a product state."""
        torch.manual_seed(1)
        adapter = build_adapter(
            "quantum_ablated_fm",
            self.base,
            budget=TINY["budget"],
            n_qubits=TINY["n_qubits"],
            layers=TINY["layers"],
        )
        adapter.eval()
        h = _feature_map(self.base, batch=1)
        x = h.permute(0, 2, 1).reshape(-1, self.base.width)  # [N, W]
        angles = adapter.encode(x)  # [N, n_qubits]
        state = adapter.sim.run(angles, adapter.rotations)  # [N, 2**n_qubits]
        purities = torch.stack(
            [adapter.sim.reduced_purity(state, q) for q in range(adapter.n_qubits)]
        )
        self.assertTrue(
            torch.allclose(purities, torch.ones_like(purities), atol=1e-5),
            msg=f"ablated purities {purities}",
        )


def _sha256(module):
    import hashlib

    digest = hashlib.sha256()
    for name in sorted(module.state_dict()):
        tensor = module.state_dict()[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


if __name__ == "__main__":
    unittest.main()
