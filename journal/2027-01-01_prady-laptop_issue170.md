# 2027-01-01 prady-laptop - issue #170: Mac baseline: environment record, test run, float64/complex128 audit (read-only, sheehan-macbook)

- worker: prady-laptop (Windows, GPU: NVIDIA GeForce RTX 4060 Laptop GPU)
- base: main @ 4bf2006
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 4.9 min
- python: 3.12.12

## Agent output (tail)

```
 git status --short
?? results/REPORT_mac_baseline_prady-laptop.md

Done. Summary:

**Report written:** `results/REPORT_mac_baseline_prady-laptop.md` (new file only; nothing else modified — `git status` shows only the untracked report).

**Key results:**
- **Step 1 (env):** Git SHA `4bf20065230b973c7c5f939d285a9809248086af`, branch `task/170-prady-laptop`, Python 3.12.12, torch 2.6.0+cu124. **Not available:** macOS version/chip/RAM and MPS-on-macOS — this worker is Windows (win32/PowerShell), not macOS. `torch.backends.mps.is_available()` = `False` here because it's Windows (CUDA backend), not because macOS lacks MPS.
- **Step 2 (tests):** `python -m unittest discover tests` → Ran 195, Passed 193, Skipped 2, Failed 0, Errors 0. The 2 skipped are `RLIMIT_AS` Linux-only tests in `test_harness.py`. No failed/errored tests.
- **Step 3 (audit):** 8 hits across `experiment/` and `tests/`. `StatevectorSimulator` runs in **complex64 by default** (complex128 only opt-in via float64 input); the `np.float64` hits are CPU-only numpy (metrics/analyze/tests) and don't execute on MPS.
- **Step 4 (MPS smoke):** Skipped — no MPS on Windows. Step 3 shows default path is complex64, but it couldn't be verified on a Mac.
- **Step 5 (PR #148 compare):** Not applicable — no failing tests to compare.

**Deviations (noted in report):** no new venv created (existing env with torch already used); Mac-specific steps impossible on Windows; no commit made (per AGENTS.md, not committing unless asked).

```
