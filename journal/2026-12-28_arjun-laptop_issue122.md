# 2026-12-28 arjun-laptop - issue #122: Cross-GPU noise results comparison table (arjun-laptop)

- worker: arjun-laptop (Windows, GPU: NVIDIA GeForce RTX 5060 Laptop GPU)
- base: main @ 76cbc25
- models tried: opencode/deepseek-v4.1-flash-free
- finished with: opencode/deepseek-v4.1-flash-free
- wall time: 7.8 min
- python: 3.12.10

## Agent output (tail)

```
ed noise results report (arjun-laptop)
9a8c3d0 WIP task #122 [arjun-laptop]
4d3e4c5 Task #100: Smoke test: hardware specs (adhyayan-laptop) (#101)
76cbc25 Task #122: add combined noise results report (arjun-laptop)
 results/REPORT_noise_combined_arjun-laptop.md | 101 ++++++++++++++++++++++++++
 1 file changed, 101 insertions(+)
> build · deepseek-v4.1-flash-free
Done. Summary:

- Pulled `origin/main` and ran `python -m unittest discover tests`: **195 tests, OK (skipped=2), 0 failures/errors** (two runs, both passing).
- Read the required docs, noise reports, summary scripts, and JSON records.
- Added `docs/NOISE_RESULTS_COMBINED.md` with:
  - a 26-row combined table covering both adapters, all noise types/strengths, worker means, pairwise plain-subtraction differences, and per-row source JSON patterns;
  - shots/readout differences around `~1e-5` or smaller vs depolarizing differences `0.0007675303` to `0.0103945565`;
  - note that all workers share the same harness `noise_seed` despite nonzero depolarizing differences, with the cause left under Open questions;
  - missing/inconsistent figures list (missing baseline rows in two reports, differing decimal precision, metadata difference in vaibhav seed-0 records);
  - exploratory/outside-decision-rule statement.
- Added `results/REPORT_noise_combined_arjun-laptop.md` with commands, files read, test counts, results, problems, and Not tested.
- Committed the new files on `task/122-arjun-laptop`; no existing files were edited.

```
