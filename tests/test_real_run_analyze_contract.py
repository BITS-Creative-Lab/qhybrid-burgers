"""Contract test: records written by experiment.real_run are readable by experiment.analyze.

Skipped unless torch, real_run.py and analyze.py are all present on the same branch
(i.e. after both task PRs are merged). Validation numbers differ from test numbers on purpose, so
reading the wrong split changes the decision.
"""
import os, sys, tempfile, unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import torch
    from experiment import real_run
except Exception:
    torch = real_run = None
try:
    from experiment import analyze
except Exception:
    analyze = None


@unittest.skipUnless(real_run is not None and analyze is not None,
                     "needs torch, experiment/real_run.py and experiment/analyze.py together")
class DriverAnalyzerContract(unittest.TestCase):
    def test_analyze_reads_test_split_from_driver_records(self):
        base = torch.nn.Linear(2, 2)
        seeds = list(range(10))
        with tempfile.TemporaryDirectory() as tmp:
            for seed in seeds:
                for adapter in analyze.ADAPTERS:
                    test_value = 0.40 if adapter == "quantum_fm" else 0.50
                    rec = {"seed": seed, "gpu_name": None, "torch_version": torch.__version__}
                    rec.update(real_run._adapter_record(
                        adapter, seed, None, base, None, None, 1.0, 1e-3,
                        {"shock_relative_l2": test_value}, {"shock_relative_l2": 0.99}, 300))
                    real_run._write_record(tmp, adapter, seed, rec)
            out = os.path.join(tmp, "analysis.json")
            result = analyze.analyze(tmp, seeds, out, False)
        self.assertEqual(result["decision"], "success")
        self.assertAlmostEqual(result["per_seed"][0]["quantum_fm"], 0.40)
        self.assertAlmostEqual(result["per_seed"][0]["best_classical"], 0.50)
        self.assertEqual(result["per_seed"][0]["hardware"]["torch_version"], torch.__version__)


if __name__ == "__main__":
    unittest.main()
