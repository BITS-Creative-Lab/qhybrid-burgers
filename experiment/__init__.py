"""Experiment scaffold: quantum adapter vs parameter-matched classical adapters.

The heavy modules (data, metrics, models, train) are intentionally not imported
here so that lightweight tooling can import the package without numpy/torch.
"""

import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "results", "exp")
CACHE_DIR = os.path.join(RESULTS_DIR, "cache")

__all__ = ["REPO_ROOT", "RESULTS_DIR", "CACHE_DIR"]
