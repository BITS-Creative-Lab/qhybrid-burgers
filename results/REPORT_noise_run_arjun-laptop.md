# Report: Task #117 — noise evaluation matrix on fresh checkpoints (arjun-laptop)

- **Worker:** arjun-laptop
- **Branch:** `task/117-arjun-laptop`
- **Date:** 2026-12-28
- **GPU / environment:** NVIDIA GeForce RTX 5060 Laptop GPU; torch `2.11.0+cu128`, CUDA available; Python `3.12.10` (Windows).

**All noise results below are exploratory and outside the preregistered decision
rule.** They are descriptive numbers only, do not enter the decision rule, and
are not evidence for or against any hypothesis.

## Commands run

1. `git pull origin main` — `Already up to date.`
2. Baseline test suite: `python -m unittest discover tests` —
   **Ran 195 tests in 111.458s — OK (skipped=2)**.
3. Checkpoint regeneration into a fresh output folder:

   ```
   python -m experiment.real_run --adapters quantum_fm quantum_ablated_fm \
     --seeds 0 1 2 3 4 5 6 7 8 9 \
     --out-dir results/exp/real_ckpt_arjun-laptop
   ```

   Exit code 0. `real-run driver finished in 6299.6s; base unchanged = True`.
   The run produced 20 checkpoints named
   `results/exp/real_ckpt_arjun-laptop/checkpoints/real_<adapter>_seed<seed>.pt`
   (each 3801 bytes; gitignored, not committed) and 30 metric JSONs
   (`real_no_adapter_seed0..9.json` plus the 20 adapter JSONs), committed.

4. Checkpoint comparison against `results/exp/real/` (new `shock_relative_l2`
   minus earlier `shock_relative_l2`): see table below.
5. Noise harness, one-seed check first:

   ```
   python -m experiment.noise_eval \
     --checkpoint-dir results/exp/real_ckpt_arjun-laptop/checkpoints \
     --out-dir results/noise/arjun-laptop --seeds 0
   ```

   Exit code 0; 26 records written (2 adapters × 13 conditions), 19.8s,
   base unchanged. Then the full default matrix:

   ```
   python -m experiment.noise_eval \
     --checkpoint-dir results/exp/real_ckpt_arjun-laptop/checkpoints \
     --out-dir results/noise/arjun-laptop
   ```

   Exit code 0; existing seed-0 records skipped; finished in 32.5s, base
   unchanged. **260 JSON records** in total under `results/noise/arjun-laptop`
   (20 noiseless baselines + 240 matrix records = 2 adapters × 10 seeds ×
   (1 baseline + 12 matrix conditions)).
6. Summary script: `python -m experiment.noise_summary_arjun` — exit code 0;
   full table pasted below.
7. Full test suite after all changes: `python -m unittest discover tests` —
   **Ran 195 tests in 85.885s — OK (skipped=2)**, exit code 0.

No pip install or model download was needed.

## Checkpoint comparison (new vs `results/exp/real/`)

| Adapter | Seed | New shock_relative_l2 | Earlier shock_relative_l2 | Difference (new − earlier) |
|---|---:|---:|---:|---:|
| quantum_fm | 0 | 0.491651678656 | 0.491652107780 | -4.291e-07 |
| quantum_fm | 1 | 0.498544487432 | 0.498544919081 | -4.316e-07 |
| quantum_fm | 2 | 0.501514243528 | 0.501515107125 | -8.636e-07 |
| quantum_fm | 3 | 0.499709762906 | 0.499710725356 | -9.624e-07 |
| quantum_fm | 4 | 0.497955879602 | 0.497956271686 | -3.921e-07 |
| quantum_fm | 5 | 0.504916930505 | 0.504917389206 | -4.587e-07 |
| quantum_fm | 6 | 0.492685228075 | 0.492686008327 | -7.803e-07 |
| quantum_fm | 7 | 0.502910949213 | 0.502911336850 | -3.876e-07 |
| quantum_fm | 8 | 0.495485847347 | 0.495486324831 | -4.775e-07 |
| quantum_fm | 9 | 0.521165857986 | 0.521166569705 | -7.117e-07 |
| quantum_ablated_fm | 0 | 0.500475610810 | 0.500475901512 | -2.907e-07 |
| quantum_ablated_fm | 1 | 0.497797884010 | 0.497797849318 | +3.469e-08 |
| quantum_ablated_fm | 2 | 0.502421554662 | 0.502421715579 | -1.609e-07 |
| quantum_ablated_fm | 3 | 0.510096093391 | 0.510096166794 | -7.340e-08 |
| quantum_ablated_fm | 4 | 0.524278134023 | 0.524345256561 | -6.712e-05 |
| quantum_ablated_fm | 5 | 0.523247992023 | 0.523248689504 | -6.975e-07 |
| quantum_ablated_fm | 6 | 0.522077788108 | 0.522078388897 | -6.008e-07 |
| quantum_ablated_fm | 7 | 0.506955592124 | 0.506954174259 | +1.418e-06 |
| quantum_ablated_fm | 8 | 0.506898179084 | 0.506896921569 | +1.258e-06 |
| quantum_ablated_fm | 9 | 0.502159644959 | 0.502159906570 | -2.616e-07 |

## Noise summary table

Output of `python -m experiment.noise_summary_arjun` (full table; descriptive
numbers only, no confidence intervals, no p-values, no decision rule):

```
Descriptive summary only (exploratory; outside the preregistered decision rule). Sample standard deviation uses ddof=1.
adapter             noise_type    strength  n_seeds  mean_shock_rel_l2  sample_std  baseline_mean
------------------  ------------  --------  -------  -----------------  ----------  -------------
quantum_ablated_fm  depolarizing  0         10       0.509641           0.010008    0.509641
quantum_ablated_fm  depolarizing  0.001     10       0.534120           0.011905    0.509641
quantum_ablated_fm  depolarizing  0.01      10       0.673381           0.052255    0.509641
quantum_ablated_fm  depolarizing  0.05      10       0.938742           0.117337    0.509641
quantum_ablated_fm  readout       0         10       0.509641           0.010008    0.509641
quantum_ablated_fm  readout       0.001     10       0.509674           0.010017    0.509641
quantum_ablated_fm  readout       0.01      10       0.510024           0.010112    0.509641
quantum_ablated_fm  readout       0.05      10       0.512613           0.010787    0.509641
quantum_ablated_fm  shots         64        10       0.520721           0.015362    0.509641
quantum_ablated_fm  shots         256       10       0.513407           0.011322    0.509641
quantum_ablated_fm  shots         1024      10       0.510376           0.010017    0.509641
quantum_ablated_fm  shots         4096      10       0.509823           0.010019    0.509641
quantum_fm          depolarizing  0         10       0.500654           0.008357    0.500654
quantum_fm          depolarizing  0.001     10       0.513603           0.010965    0.500654
quantum_fm          depolarizing  0.01      10       0.609376           0.025923    0.500654
quantum_fm          depolarizing  0.05      10       0.838728           0.041227    0.500654
quantum_fm          readout       0         10       0.500654           0.008357    0.500654
quantum_fm          readout       0.001     10       0.500650           0.008364    0.500654
quantum_fm          readout       0.01      10       0.500662           0.008419    0.500654
quantum_fm          readout       0.05      10       0.501712           0.008628    0.500654
quantum_fm          shots         64        10       0.510962           0.019326    0.500654
quantum_fm          shots         256       10       0.504401           0.010631    0.500654
quantum_fm          shots         1024      10       0.501285           0.009319    0.500654
quantum_fm          shots         4096      10       0.500983           0.008715    0.500654
```

## Files added / committed

- `experiment/noise_summary_arjun.py` — new descriptive summary script.
- `results/noise/arjun-laptop/*.json` — 260 noise records.
- `results/exp/real_ckpt_arjun-laptop/*.json` — 30 regenerated real-run metric
  JSONs. The 20 `.pt` checkpoint files remain gitignored and uncommitted.
- `results/REPORT_noise_run_arjun-laptop.md` — this report.

No existing tracked file, test, `experiment/PREREGISTRATION*.md`, `burgers/`,
`agent/` or `.github/` was edited.

## Problems

- The full 20-sweep real-run regeneration took 6299.6s (~105 min) on this
  laptop; it stayed within the 5-hour budget and the frozen base checksum was
  unchanged before/after (`base unchanged = True`).
- Differences from the earlier real run are small, mostly around 1e-7 to 1e-6
  in `shock_relative_l2`; one pair (`quantum_ablated_fm` seed 4) differs by
  `-6.712e-05`. This is consistent with the accepted non-bit-identical GPU
  behavior noted in the addendum; no training protocol or config was changed.
- During the long background run the branch wrapper made intermediate WIP
  commits; final files are included on `task/117-arjun-laptop`. Temporary log
  files created during execution were removed and are not part of the final
  results.

## Not tested

- No combined shot + readout noise conditions, no training-time noise, no
  density-matrix depolarizing simulation, and no original `quantum` /
  `quantum_ablated` adapters.
- No other noise strengths, seeds, datasets/splits, or GPU models.
- No confidence intervals, p-values, hypothesis test, or decision-rule
  computation; the noise results are exploratory and outside the preregistered
  decision rule.
- No repeated-shot averaging beyond the harness's deterministic per-condition
  noise seed.
