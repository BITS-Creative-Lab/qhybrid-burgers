# 2026-12-23 prady-laptop - issue #21: Run test suite and report

- worker: prady-laptop (Windows, GPU: NVIDIA GeForce RTX 4060 Laptop GPU)
- base: main @ 67306fd
- models tried: openrouter/nvidia/nemotron-3-ultra-550b-a55b:free
- finished with: openrouter/nvidia/nemotron-3-ultra-550b-a55b:free
- wall time: 1.9 min
- python: 3.12.12

## Agent output (tail)

```
sures_peak_and_frees_pool) ... ok
test_push_to_limit_ends_on_a_real_guard (test_harness.QubitRamp.test_push_to_limit_ends_on_a_real_guard) ... ok
test_steps_one_qubit (test_harness.QubitRamp.test_steps_one_qubit) ... ok
test_deterministic (test_harness.Solver.test_deterministic) ... ok
test_finite_across_regimes (test_harness.Solver.test_finite_across_regimes) ... ok
test_grid_convergence (test_harness.Solver.test_grid_convergence) ... ok
test_mean_conserved_and_energy_decays (test_harness.Solver.test_mean_conserved_and_energy_decays) ... ok

----------------------------------------------------------------------
Ran 76 tests in 18.650s

OK (skipped=26)

$ python --version
Python 3.12.12

$ python -c "import torch; print(torch.__version__)" 2>&1 || echo "not installed"
Traceback (most recent call last):
  File "<string>", line 1, in <module>
ModuleNotFoundError: No module named 'torch'
not installed

$ New-Item -ItemType Directory -Path "results" -Force
Directory: C:\Users\prady\council-work\issue-21-prady-laptop

Mode                 LastWriteTime         Length Name
----                 -------------         ------ ----
d----         23 Dec 2026 10:41 AM                results

← Write results/REPORT_testsuite_prady-laptop.md
Wrote file successfully.

→ Read results/REPORT_testsuite_prady-laptop.md
Done. The test suite ran successfully with 76 tests total (50 passed, 26 skipped, 0 failed) in 18.650s. The report has been written to `results/REPORT_testsuite_prady-laptop.md`.

```
