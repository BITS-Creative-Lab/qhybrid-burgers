# 2026-12-24 prady-laptop - issue #26: Re-run test suite with torch installed and report

- worker: prady-laptop (Windows, GPU: NVIDIA GeForce RTX 4060 Laptop GPU)
- base: main @ 9358ec8
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 3.7 min
- python: 3.12.12

## Agent output (tail)

```
 mode='w' encoding='cp1252'>
  open(p, "w").write("x")
ResourceWarning: Enable tracemalloc to get the object allocation traceback
...........................................ss...........
----------------------------------------------------------------------
Ran 84 tests in 34.202s

OK (skipped=2)

✱ Grep "skip" in tests · 9 matches

$ python -m unittest discover tests -v 2>&1 | Select-String -Pattern "skip|SKIP"
test_guard_prevents_crash_under_hard_limit (test_harness.HardLimit.test_guard_prevents_crash_under_hard_limit) ... 
skipped 'RLIMIT_AS test is Linux-only'
test_without_guard_oom_is_caught_not_crash (test_harness.HardLimit.test_without_guard_oom_is_caught_not_crash) ... 
skipped 'RLIMIT_AS test is Linux-only'
OK (skipped=2)

← Write results/REPORT_testsuite_torch_prady-laptop.md
Wrote file successfully.

Task complete. Summary:

- `python -m unittest discover tests`: **84 tests run, 82 passed, 2 skipped, 0 failed**, wall time 34.202s
- Torch: **2.6.0+cu124**, CUDA **True**, GPU **NVIDIA GeForce RTX 4060 Laptop GPU**
- Python: **3.12.12**
- Skipped tests: `test_harness.HardLimit.test_guard_prevents_crash_under_hard_limit` and `test_harness.HardLimit.test_without_guard_oom_is_caught_not_crash` — both "RLIMIT_AS test is Linux-only" (worker is Windows)
- Report written to `results/REPORT_testsuite_torch_prady-laptop.md` with the 'Not tested' section.

No existing files modified, no experiment/training scripts run, no secrets written, PowerShell only.

```
