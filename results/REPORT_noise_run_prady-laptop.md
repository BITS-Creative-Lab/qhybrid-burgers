# Report: Task #115 noise evaluation matrix (prady-laptop)

Branch: `task/115-prady-laptop` (ahead of `origin/main` by 23 commits). HEAD = `047e666ad0c646a4484111830a5f8c296cf718ea` ("WIP task #115 [prady-laptop]").

## Goal
Produce the exploratory noise-test results from `docs/NOISE_TEST_PLAN.md` on fresh checkpoints generated in this work folder, then run the noise harness and write a descriptive summary. Noise results are exploratory and **outside the preregistered decision rule**; nothing here claims a hypothesis result.

## Specs
- Adapters: `quantum_fm`, `quantum_ablated_fm`
- Seeds: 0..9 (10 seeds)
- Config matching the earlier real run: budget=300, steps=500, batch_size=16, n=128, t_end=1.0, dt=1e-3, eval_batch=64, device=cuda (RTX 4060 Laptop GPU)
- Fresh checkpoint output folder: `results/exp/real_ckpt_prady-laptop/` (nothing existing overwritten)
- Noise matrix (default, all three noise types): shots {64, 256, 1024, 4096}, depolarizing {0, 1e-3, 1e-2, 5e-2}, readout {0, 1e-3, 1e-2, 5e-2}, plus a shared noiseless baseline per (adapter, seed)
- Noise output: `results/noise/prady-laptop/` (one JSON record per condition; existing records skipped, never overwritten)
- New file only: `experiment/noise_summary.py`
- `.pt` checkpoints: gitignored (`*.pt`), NOT committed

## Commands run

1. `git pull origin main` — already up to date.
2. `python -m unittest discover tests` — run 1 (before changes).
3. `python -m experiment.real_run --adapters quantum_fm quantum_ablated_fm --seeds 0 1 2 3 4 5 6 7 8 9 --budget 300 --steps 500 --out-dir results/exp/real_ckpt_prady-laptop`
   - First attempt hit the shell timeout (~2h) partway through; resumed with the same command (harness skips existing records).
   - Final: `real-run driver finished in 780.9s; base unchanged = True`.
4. Python snippet comparing `shock_relative_l2` between `results/exp/real/` and `results/exp/real_ckpt_prady-laptop/` for all 20 pairs.
5. `python -m experiment.noise_eval --seeds 0 --checkpoint-dir results/exp/real_ckpt_prady-laptop/checkpoints --out-dir results/noise/prady-laptop` (one-seed smoke test: finished 4.0s, base unchanged).
   - `python -m experiment.noise_eval --checkpoint-dir results/exp/real_ckpt_prady-laptop/checkpoints --out-dir results/noise/prady-laptop` (full matrix: finished 22.4s, base unchanged).
6. `python -m experiment.noise_summary --out-dir results/noise/prady-laptop`.
7. `python -m unittest discover tests` — run 2 (after changes).

## Test counts
- Run 1 (before changes): **195 tests, OK (skipped=2)**, 138.181s.
- Run 2 (after changes): **195 tests, OK (skipped=2)**, 138.342s.
No test failures.

## Checkpoint comparison table
New shock_relative_l2 vs earlier `results/exp/real/`. Seeds 0-4 are bit-identical (diff 0.0000000000). Seeds 5-9 differ by ~1e-7 to 2e-6, consistent with the addendum's note that GPU runs are not bit-identical across runs. Checkpoint files: 20 of `real_<adapter>_seed<seed>.pt` confirmed under `results/exp/real_ckpt_prady-laptop/checkpoints/`.

| adapter | seed | old | new | diff (new-old) |
|---|---:|---:|---:|---:|
| quantum_fm | 0 | 0.4916521078 | 0.4916521078 | +0.0000000000 |
| quantum_fm | 1 | 0.4985449191 | 0.4985449191 | +0.0000000000 |
| quantum_fm | 2 | 0.5015151071 | 0.5015151071 | +0.0000000000 |
| quantum_fm | 3 | 0.4997107254 | 0.4997107254 | +0.0000000000 |
| quantum_fm | 4 | 0.4979562717 | 0.4979562717 | +0.0000000000 |
| quantum_fm | 5 | 0.5049173892 | 0.5049173168 | -0.0000000724 |
| quantum_fm | 6 | 0.4926860083 | 0.4926858303 | -0.0000001781 |
| quantum_fm | 7 | 0.5029113369 | 0.5029112895 | -0.0000000474 |
| quantum_fm | 8 | 0.4954863248 | 0.4954862686 | -0.0000000562 |
| quantum_fm | 9 | 0.5211665697 | 0.5211664956 | -0.0000000741 |
| quantum_ablated_fm | 0 | 0.5004759015 | 0.5004759015 | +0.0000000000 |
| quantum_ablated_fm | 1 | 0.4977978493 | 0.4977978493 | +0.0000000000 |
| quantum_ablated_fm | 2 | 0.5024217156 | 0.5024217156 | +0.0000000000 |
| quantum_ablated_fm | 3 | 0.5100961668 | 0.5100961668 | +0.0000000000 |
| quantum_ablated_fm | 4 | 0.5243452566 | 0.5243452566 | +0.0000000000 |
| quantum_ablated_fm | 5 | 0.5232486895 | 0.5232486066 | -0.0000000829 |
| quantum_ablated_fm | 6 | 0.5220783889 | 0.5220783725 | -0.0000000164 |
| quantum_ablated_fm | 7 | 0.5069541743 | 0.5069561169 | +0.0000019426 |
| quantum_ablated_fm | 8 | 0.5068969216 | 0.5068975200 | +0.0000005985 |
| quantum_ablated_fm | 9 | 0.5021599066 | 0.5021598763 | -0.0000000303 |

Pairs compared: 20.

## Summary table (from `experiment/noise_summary.py`)
Descriptive numbers only: n = number of seeds, mean and sample_std of `shock_relative_l2` across seeds, baseline_mean = per-adapter noiseless (strength 0) mean across seeds. No confidence intervals, no p-values, no decision rule.

```
Noise-evaluation summary (descriptive only, exploratory, outside the decision rule)
records dir: results/noise/prady-laptop

adapter                  noise_type     strength     n           mean     sample_std   baseline_mean
----------------------------------------------------------------------------------------------------
quantum_ablated_fm       baseline       0           10   0.5096477382   0.0100186320    0.5096477382
quantum_ablated_fm       depolarizing   0           10   0.5096477382   0.0100186320    0.5096477382
quantum_ablated_fm       depolarizing   0.001       10   0.5320119826   0.0096512869    0.5096477382
quantum_ablated_fm       depolarizing   0.01        10   0.6774473430   0.0544495405    0.5096477382
quantum_ablated_fm       depolarizing   0.05        10   0.9403774454   0.1168691826    0.5096477382
quantum_ablated_fm       readout        0           10   0.5096477382   0.0100186320    0.5096477382
quantum_ablated_fm       readout        0.001       10   0.5096813051   0.0100278098    0.5096477382
quantum_ablated_fm       readout        0.01        10   0.5100310186   0.0101223570    0.5096477382
quantum_ablated_fm       readout        0.05        10   0.5126167750   0.0107939208    0.5096477382
quantum_ablated_fm       shots          64          10   0.5207432591   0.0153979493    0.5096477382
quantum_ablated_fm       shots          256         10   0.5134415629   0.0113843477    0.5096477382
quantum_ablated_fm       shots          1024        10   0.5103780819   0.0100190620    0.5096477382
quantum_ablated_fm       shots          4096        10   0.5098457927   0.0100548599    0.5096477382
quantum_fm               baseline       0           10   0.5006546332   0.0083574463    0.5006546332
quantum_fm               depolarizing   0           10   0.5006546332   0.0083574463    0.5006546332
quantum_fm               depolarizing   0.001       10   0.5128351809   0.0125799424    0.5006546332
quantum_fm               depolarizing   0.01        10   0.6035351739   0.0245048047    0.5006546332
quantum_fm               depolarizing   0.05        10   0.8308429937   0.0494166049    0.5006546332
quantum_fm               readout        0           10   0.5006546332   0.0083574463    0.5006546332
quantum_fm               readout        0.001       10   0.5006508551   0.0083636936    0.5006546332
quantum_fm               readout        0.01        10   0.5006626749   0.0084187877    0.5006546332
quantum_fm               readout        0.05        10   0.5017124740   0.0086275975    0.5006546332
quantum_fm               shots          64          10   0.5109777371   0.0193169122    0.5006546332
quantum_fm               shots          256         10   0.5043990736   0.0106291904    0.5006546332
quantum_fm               shots          1024        10   0.5012873210   0.0093178778    0.5006546332
quantum_fm               shots          4096        10   0.5009845987   0.0087140005    0.5006546332

sample_std is the sample standard deviation (n-1) across seeds.
baseline_mean is the per-adapter noiseless (strength 0) mean across seeds.
```

Number of records written: **260** noise JSON records under `results/noise/prady-laptop/` (130 per adapter: 10 seeds × 13 conditions = 3 noise types × 4 strengths + shared baseline). Re-run metric JSONs under `results/exp/real_ckpt_prady-laptop/`: 30 (20 adapter + 10 no_adapter). All records share `git_sha = 047e666... = HEAD` and `base_unchanged = true`.

## Problems
- The first `real_run` invocation exceeded the shell time limit (~2h) partway through; the harness is resumable (skips existing records), so re-running the same command completed the remaining seeds without recomputing finished ones. Total real-run wall time 780.9s.
- No other problems. Base checkpoint checksum verified unchanged before and after all runs.

## Not tested
- No `experiment/models.py`, `experiment/real_run.py`, `experiment/noise_channels.py`, existing tests, `burgers/`, `agent/`, or `.github/` files were edited (rule 3/12).
- No `.pt` checkpoint files were committed (gitignored).
- No confidence intervals, p-values, or decision-rule claims are made (exploratory only).
- Original `quantum`/`quantum_ablated` adapters were not noise-tested (only `quantum_fm` and `quantum_ablated_fm`, per the plan's matrix).
- Density-matrix depolarizing: the harness uses the stochastic-Pauli approximation (statevector), not a true density-matrix channel.
- Depolarizing/readout/shot noise combined (only single noise type per record).

## Statement on the decision rule
All noise results in this report are **exploratory and outside the preregistered decision rule**. The decision rule in `experiment/PREREGISTRATION.md` (paired bootstrap 95% CIs on `D_classical` and `D_ablated`, computed by `experiment/analyze.py`) concerns the noiseless shock-region relative L2 on TARGET test for seeds 0..9. Noise results do not enter it and cannot change a go/no-go. They are reported separately, with numbers and what was not tested, and never as evidence for or against the primary hypothesis.
