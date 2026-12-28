# Combined noise results across workers

Task #122 (arjun-laptop). This document combines the exploratory noise
evaluation results from three workers (RTX 4060, RTX 5050, RTX 5060) side by
side using the existing JSON records and pinned summary script only. CPU only;
no GPU was used, no training was run, and no new statistics were computed other
than the plain subtractions required below.

**All noise results here are exploratory and outside the preregistered decision
rule.** They report numbers only and make no claim about any hypothesis.

## Sources

- Per-worker noise JSON records (260 records each: 2 adapters x 10 seeds x
  13 conditions):
  - `results/noise/prady-laptop/` (RTX 4060 Laptop GPU; report
    `results/REPORT_noise_run_prady-laptop.md`)
  - `results/noise/vaibhav-laptop/` (RTX 5050 Laptop GPU; report
    `results/REPORT_noise_run_vaibhav-laptop.md`)
  - `results/noise/arjun-laptop/` (RTX 5060 Laptop GPU; report
    `results/REPORT_noise_run_arjun-laptop.md`)
- Pinned summary script used for every worker's mean values:
  `python -m experiment.noise_summary --out-dir results/noise/<worker>`
  (`experiment/noise_summary.py`). The per-worker reports also cite
  `experiment/noise_summary_vaibhav.py` and `experiment/noise_summary_arjun.py`.
- Background documents read: `AGENTS.md`, `docs/NOISE_TEST_PLAN.md`,
  `experiment/PREREGISTRATION_ADDENDUM_1.md`.

## Combined table

Means are the 10-decimal `mean` values printed by the pinned
`experiment/noise_summary.py` on each worker's JSON records (n = 10 seeds per
row; every worker has seeds 0..9 for both adapters and all conditions). Each
mean is copied from those summary outputs, which match the values pasted in the
three per-worker reports at the precision those reports print (10 decimals for
prady-laptop, 6 decimals for vaibhav-laptop and arjun-laptop). Differences are
plain subtraction of the displayed 10-decimal means: prady - vaibhav,
prady - arjun, and vaibhav - arjun. No unit conversion is needed
(`shock_relative_l2` is dimensionless).

| adapter | noise_type | strength | prady-laptop mean | vaibhav-laptop mean | arjun-laptop mean | prady - vaibhav | prady - arjun | vaibhav - arjun | source JSON files per worker (seeds 0..9) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| quantum_fm | baseline | 0 | 0.5006546332 | 0.5006547031 | 0.5006540865 | -0.0000000699 | +0.0000005467 | +0.0000006166 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_fm_seed0..9_baseline_s0.json` |
| quantum_fm | depolarizing | 0 | 0.5006546332 | 0.5006547031 | 0.5006540865 | -0.0000000699 | +0.0000005467 | +0.0000006166 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_fm_seed0..9_depolarizing_s0.json` |
| quantum_fm | depolarizing | 0.001 | 0.5128351809 | 0.5149577132 | 0.5136027112 | -0.0021225323 | -0.0007675303 | +0.0013550020 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_fm_seed0..9_depolarizing_s0.001.json` |
| quantum_fm | depolarizing | 0.01 | 0.6035351739 | 0.6058402087 | 0.6093762725 | -0.0023050348 | -0.0058410986 | -0.0035360638 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_fm_seed0..9_depolarizing_s0.01.json` |
| quantum_fm | depolarizing | 0.05 | 0.8308429937 | 0.8283332506 | 0.8387278071 | +0.0025097431 | -0.0078848134 | -0.0103945565 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_fm_seed0..9_depolarizing_s0.05.json` |
| quantum_fm | readout | 0 | 0.5006546332 | 0.5006547031 | 0.5006540865 | -0.0000000699 | +0.0000005467 | +0.0000006166 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_fm_seed0..9_readout_s0.json` |
| quantum_fm | readout | 0.001 | 0.5006508551 | 0.5006509240 | 0.5006503076 | -0.0000000689 | +0.0000005475 | +0.0000006164 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_fm_seed0..9_readout_s0.001.json` |
| quantum_fm | readout | 0.01 | 0.5006626749 | 0.5006627440 | 0.5006621424 | -0.0000000691 | +0.0000005325 | +0.0000006016 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_fm_seed0..9_readout_s0.01.json` |
| quantum_fm | readout | 0.05 | 0.5017124740 | 0.5017125457 | 0.5017120026 | -0.0000000717 | +0.0000004714 | +0.0000005431 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_fm_seed0..9_readout_s0.05.json` |
| quantum_fm | shots | 64 | 0.5109777371 | 0.5109776689 | 0.5109624346 | +0.0000000682 | +0.0000153025 | +0.0000152343 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_fm_seed0..9_shots_s64.json` |
| quantum_fm | shots | 256 | 0.5043990736 | 0.5044021938 | 0.5044005729 | -0.0000031202 | -0.0000014993 | +0.0000016209 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_fm_seed0..9_shots_s256.json` |
| quantum_fm | shots | 1024 | 0.5012873210 | 0.5012863539 | 0.5012853404 | +0.0000009671 | +0.0000019806 | +0.0000010135 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_fm_seed0..9_shots_s1024.json` |
| quantum_fm | shots | 4096 | 0.5009845987 | 0.5009853861 | 0.5009834637 | -0.0000007874 | +0.0000011350 | +0.0000019224 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_fm_seed0..9_shots_s4096.json` |
| quantum_ablated_fm | baseline | 0 | 0.5096477382 | 0.5096474967 | 0.5096408473 | +0.0000002415 | +0.0000068909 | +0.0000066494 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_ablated_fm_seed0..9_baseline_s0.json` |
| quantum_ablated_fm | depolarizing | 0 | 0.5096477382 | 0.5096474967 | 0.5096408473 | +0.0000002415 | +0.0000068909 | +0.0000066494 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_ablated_fm_seed0..9_depolarizing_s0.json` |
| quantum_ablated_fm | depolarizing | 0.001 | 0.5320119826 | 0.5332373476 | 0.5341199388 | -0.0012253650 | -0.0021079562 | -0.0008825912 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_ablated_fm_seed0..9_depolarizing_s0.001.json` |
| quantum_ablated_fm | depolarizing | 0.01 | 0.6774473430 | 0.6795422550 | 0.6733810239 | -0.0020949120 | +0.0040663191 | +0.0061612311 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_ablated_fm_seed0..9_depolarizing_s0.01.json` |
| quantum_ablated_fm | depolarizing | 0.05 | 0.9403774454 | 0.9476874211 | 0.9387424043 | -0.0073099757 | +0.0016350411 | +0.0089450168 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_ablated_fm_seed0..9_depolarizing_s0.05.json` |
| quantum_ablated_fm | readout | 0 | 0.5096477382 | 0.5096474967 | 0.5096408473 | +0.0000002415 | +0.0000068909 | +0.0000066494 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_ablated_fm_seed0..9_readout_s0.json` |
| quantum_ablated_fm | readout | 0.001 | 0.5096813051 | 0.5096810782 | 0.5096744408 | +0.0000002269 | +0.0000068643 | +0.0000066374 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_ablated_fm_seed0..9_readout_s0.001.json` |
| quantum_ablated_fm | readout | 0.01 | 0.5100310186 | 0.5100308800 | 0.5100244462 | +0.0000001386 | +0.0000065724 | +0.0000064338 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_ablated_fm_seed0..9_readout_s0.01.json` |
| quantum_ablated_fm | readout | 0.05 | 0.5126167750 | 0.5126171763 | 0.5126125197 | -0.0000004013 | +0.0000042553 | +0.0000046566 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_ablated_fm_seed0..9_readout_s0.05.json` |
| quantum_ablated_fm | shots | 64 | 0.5207432591 | 0.5207423772 | 0.5207213052 | +0.0000008819 | +0.0000219539 | +0.0000210720 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_ablated_fm_seed0..9_shots_s64.json` |
| quantum_ablated_fm | shots | 256 | 0.5134415629 | 0.5134335018 | 0.5134068418 | +0.0000080611 | +0.0000347211 | +0.0000266600 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_ablated_fm_seed0..9_shots_s256.json` |
| quantum_ablated_fm | shots | 1024 | 0.5103780819 | 0.5103804319 | 0.5103757506 | -0.0000023500 | +0.0000023313 | +0.0000046813 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_ablated_fm_seed0..9_shots_s1024.json` |
| quantum_ablated_fm | shots | 4096 | 0.5098457927 | 0.5098476073 | 0.5098233510 | -0.0000018146 | +0.0000224417 | +0.0000242563 | `results/noise/{prady-laptop,vaibhav-laptop,arjun-laptop}/noise_quantum_ablated_fm_seed0..9_shots_s4096.json` |

Within each worker, `baseline`, `depolarizing` strength 0 and `readout` strength
0 have identical values; they are separate records in the JSON sets and are
kept as separate rows above.

## Shots/readout versus depolarizing differences

- **Shots and readout (and baseline / zero-strength rows):** worker-to-worker
  mean differences are about 1e-5 or smaller. The baseline, zero-strength and
  readout rows have absolute differences from 0.0000000689 to 0.0000068909;
  the shots rows have absolute differences from 0.0000000682 to 0.0000347211.
  The largest absolute difference in these rows is 0.0000347211
  (`quantum_ablated_fm`, shots 256, prady - arjun).
- **Depolarizing (nonzero strengths 0.001, 0.01, 0.05):** worker-to-worker
  mean differences are 0.0007675303 to 0.0103945565 in magnitude, larger than
  every baseline/readout/shots difference in the table. The largest absolute
  depolarizing difference is 0.0103945565 (`quantum_fm`, depolarizing 0.05,
  vaibhav - arjun).
- Every worker's JSON records use the **same harness `noise_seed`** for the
  same condition (for example, `noise_quantum_fm_seed0_depolarizing_s0.01.json`
  has `noise_seed = 960303655` in all three workers). The nonzero depolarizing
  differences therefore occur despite the identical harness `noise_seed`. No
  cause is assigned here; see Open questions.

## Figures missing or inconsistent between workers

- **Missing baseline rows in two per-worker summaries:** the summary table in
  `REPORT_noise_run_prady-laptop.md` (from `experiment/noise_summary.py`)
  includes the `baseline` row for both adapters, whereas the summary tables in
  `REPORT_noise_run_vaibhav-laptop.md` and
  `REPORT_noise_run_arjun-laptop.md` omit the `baseline` row (their summary
  scripts skip the `baseline` noise type). All three workers do have the
  baseline JSON records (20 per worker) and a `baseline_mean` column, and the
  combined table includes the baseline rows from the JSON records.
- **Different printed precision:** prady-laptop's summary table prints means
  and standard deviations to 10 decimal places; vaibhav-laptop and
  arjun-laptop print 6 decimal places. At the reported precision all three
  reports agree with the pinned `experiment/noise_summary.py` values; the
  combined table uses the 10-decimal pinned-script values.
- **No condition or seed count is missing:** all three workers have 260 JSON
  records, both adapters, seeds 0..9 (n = 10), all 3 noise types and all
  strengths in `docs/NOISE_TEST_PLAN.md`.
- **Non-figure metadata difference:** in `results/noise/vaibhav-laptop/`, the
  13 seed-0 `quantum_fm` JSON records have `config.adapters = ["quantum_fm"]`,
  while all other noise records across the three workers have
  `config.adapters = ["quantum_fm", "quantum_ablated_fm"]`. This does not
  change any table value, but it is a record-level inconsistency between
  workers.

## Open questions

- Why do nonzero depolarizing mean `shock_relative_l2` values differ between
  workers despite the same harness `noise_seed`? The cause was not
  investigated or explained here.
- Would relative or percentage differences, ratios, confidence intervals,
  p-values, significance tests, or a comparison against seed-to-seed variation
  show anything? Those quantities need more than plain subtraction or a unit
  conversion, so they are not computed here.
- Should `baseline`, `depolarizing` strength 0 and `readout` strength 0 be
  reported as one shared noiseless row rather than three identical rows? This
  document keeps the source records separate.

## Decision-rule statement

All noise results in this document are exploratory and outside the
preregistered decision rule. The decision rule in `experiment/PREREGISTRATION.md`
(paired bootstrap 95% CIs on `D_classical` and `D_ablated` via
`experiment/analyze.py`) concerns the noiseless shock-region relative L2 on
TARGET test for seeds 0..9. These noise numbers do not enter it and cannot
change a go/no-go, and no claim is made for or against any hypothesis.
