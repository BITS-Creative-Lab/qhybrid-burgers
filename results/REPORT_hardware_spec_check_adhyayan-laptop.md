# Report: fact-check of docs/HARDWARE_SPEC_DRAFT.md (Task #124, worker adhyayan-laptop)

## Specs / environment

- Worker branch: `task/124-adhyayan-laptop` (checked out, up to date with `origin/main`)
- Machine: this laptop, no GPU, ~7.7 GB RAM. Reading, tabulating and writing only. No training, no GPU use, no hypothesis claim.
- Draft under check: `docs/HARDWARE_SPEC_DRAFT.md`
- Rule: new files only. No existing file was edited. This report is a new file under `results/`.

## Commands run (TASK.md step 1)

1. `git pull origin main` → `Already up to date.` (branch `task/124-adhyayan-laptop` == `origin/main`)
2. `python -m unittest discover tests` → **Ran 195 tests, 192 passed, 1 failed, 2 skipped**
   - Failure: `test_push_to_limit_ends_on_a_real_guard` (test_harness.QubitRamp) —
     `AssertionError: 'free RAM low' != 'memory budget'`. Recorded; not part of this fact-check.
   - 2 skipped tests.
   - All test writes went to `%LOCALAPPDATA%\Temp\...`; nothing under `results/` was modified
     (`git status --short` is clean after the run).

## Source files read

- `docs/HARDWARE_SPEC_DRAFT.md` (the draft under check)
- `docs/NOISE_TEST_PLAN.md` (noise matrix source cited by the draft)
- `experiment/models.py` (for `MAX_QUBITS` / `ValueError` line numbers cited by the draft)
- `results/exp/real/analysis.json`
- `results/REPORT_analysis_seeds0-9_prady-laptop.md`
- `results/REPORT_gpu_sweep_prady-laptop.md`
- `results/REPORT_gpu_sweep_vaibhav-laptop.md`
- `results/REPORT_quantum_fm_resource_vaibhav-laptop.md`
- `results/REPORT_noise_plan_prady-laptop.md`
- `results/REPORT_noise_channels_fix_prady-laptop.md`
- JSON files under `results/exp/`:
  - `quantum_resource_sweep_prady-laptop.json` (table rows 1-3)
  - `quantum_resource_sweep.json` (table rows 4-6)
  - `quantum_resource_sweep_vaibhav-laptop.json` (table rows 7-9)
  - `quantum_fm_resource_vaibhav-laptop.json` (table rows 10-11)
  - `quantum_resource_extra_prady-laptop.json` (`[]`)
  - `quantum_resource_extra_vaibhav-laptop.json` (`[]`)
- Checkpoint files under `results/exp/checkpoints/`:
  - `base_w44_m12_b3_s1200_seed0.pt`, `base_w44_m12_b3_s400_seed0.pt`
- Filesystem state of `results/noise/` (the draft claims it does not exist)

## Check table — every table row and every cited number

Legend: MATCH = draft equals source; MISMATCH = draft differs from source (both values given);
SOURCE MISSING = cited source file does not exist.

### A. Hardware table (draft section 1) — per-row check

The draft table has 11 data rows but 12 pipe-separated values per row (an extra cell, the real
`total_vram_mib`, is inserted). Interpreting the columns by their intended meaning:

| Draft row | Source JSON | Qubits | Layers | Batch size | Step time (median ms) | Peak alloc. VRAM | Peak res. VRAM | Total VRAM/GPU | GPU | Torch/CUDA | Source file |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `quantum_resource_sweep_prady-laptop.json` (n_qubits=10, torch 2.6.0) | MATCH 10 | MATCH 2 | MATCH 16 | MISMATCH draft=16, source=44.991615295410156 | MISMATCH draft=44.991615295410156 (=source step time), source=22.58447265625 | MISMATCH draft=22.58447265625 (=source peak alloc.), source=28.0 | MISMATCH draft cell=28.0 (=source peak res.), source=8187.5 (stray cell 8187.5 = source total_vram, misplaced) | MATCH RTX 4060 Laptop GPU | MATCH 2.6.0+cu124 / 12.4 | MATCH |
| 2 | same JSON (n_qubits=12) | MATCH 12 | MATCH 2 | MATCH 16 | MISMATCH draft=16, source=71.19026947021484 | MISMATCH draft=71.19026947021484, source=37.82568359375 | MISMATCH draft=37.82568359375, source=44.0 | MISMATCH draft cell=44.0, source=8187.5 | MATCH RTX 4060 Laptop GPU | MATCH 2.6.0+cu124 / 12.4 | MATCH |
| 3 | same JSON (n_qubits=14) | MATCH 14 | MATCH 2 | MATCH 16 | MISMATCH draft=16, source=89.39929962158203 | MISMATCH draft=89.39929962158203, source=111.92724609375 | MISMATCH draft=111.92724609375, source=130.0 | MISMATCH draft cell=130.0, source=8187.5 | MATCH RTX 4060 Laptop GPU | MATCH 2.6.0+cu124 / 12.4 | MATCH |
| 4 | `quantum_resource_sweep.json` (n_qubits=10, torch 2.14.1) | MATCH 10 | MATCH 2 | MATCH 16 | MISMATCH draft=16, source=173.32345581054688 | MISMATCH draft=173.32345581054688, source=22.27978515625 | MISMATCH draft=22.27978515625, source=28.0 | MISMATCH draft cell=28.0, source=8187.5 | MATCH RTX 4060 Laptop GPU | MATCH 2.14.1+cu130 / 13.0 | MATCH |
| 5 | same JSON (n_qubits=12) | MATCH 12 | MATCH 2 | MATCH 16 | MISMATCH draft=16, source=202.71417236328125 | MISMATCH draft=202.71417236328125, source=37.82568359375 | MISMATCH draft=37.82568359375, source=44.0 | MISMATCH draft cell=44.0, source=8187.5 | MATCH RTX 4060 Laptop GPU | MATCH 2.14.1+cu130 / 13.0 | MATCH |
| 6 | same JSON (n_qubits=14) | MATCH 14 | MATCH 2 | MATCH 16 | MISMATCH draft=16, source=239.0391082763672 | MISMATCH draft=239.0391082763672, source=111.92724609375 | MISMATCH draft=111.92724609375, source=130.0 | MISMATCH draft cell=130.0, source=8187.5 | MATCH RTX 4060 Laptop GPU | MATCH 2.14.1+cu130 / 13.0 | MATCH |
| 7 | `quantum_resource_sweep_vaibhav-laptop.json` (n_qubits=10) | MATCH 10 | MATCH 2 | MATCH 16 | MISMATCH draft=16, source=42.38361740112305 | MISMATCH draft=42.38361740112305, source=70.02978515625 | MISMATCH draft=70.02978515625, source=72.0 | MISMATCH draft cell=72.0, source=8150.5625 | MATCH RTX 5050 Laptop GPU | MATCH 2.14.1+cu130 / 13.0 | MATCH |
| 8 | same JSON (n_qubits=12) | MATCH 12 | MATCH 2 | MATCH 16 | MISMATCH draft=16, source=69.1527328491211 | MISMATCH draft=69.1527328491211, source=85.57568359375 | MISMATCH draft=85.57568359375, source=88.0 | MISMATCH draft cell=88.0, source=8150.5625 | MATCH RTX 5050 Laptop GPU | MATCH 2.14.1+cu130 / 13.0 | MATCH |
| 9 | same JSON (n_qubits=14) | MATCH 14 | MATCH 2 | MATCH 16 | MISMATCH draft=16, source=84.96550750732422 | MISMATCH draft=84.96550750732422, source=159.67724609375 | MISMATCH draft=159.67724609375, source=174.0 | MISMATCH draft cell=174.0, source=8150.5625 | MATCH RTX 5050 Laptop GPU | MATCH 2.14.1+cu130 / 13.0 | MATCH |
| 10 | `quantum_fm_resource_vaibhav-laptop.json` (adapter `quantum_fm`, n_qubits=2) | MATCH 2 | MATCH 13 | MATCH 16 | MISMATCH draft=16, source=134.21029663085938 | MISMATCH draft=134.21029663085938, source=68.291015625 | MISMATCH draft=68.291015625, source=70.0 | MISMATCH draft cell=70.0, source=8150.5625 | MATCH RTX 5050 Laptop GPU | MATCH 2.14.1+cu130 / 13.0 | MATCH |
| 11 | same JSON (adapter `quantum_ablated_fm`, n_qubits=2) | MATCH 2 | MATCH 13 | MATCH 16 | MISMATCH draft=16, source=223.78799438476562 | MISMATCH draft=223.78799438476562, source=68.2900390625 | MISMATCH draft=68.2900390625, source=70.0 | MISMATCH draft cell=70.0, source=8150.5625 | MATCH RTX 5050 Laptop GPU | MATCH 2.14.1+cu130 / 13.0 | MATCH |

**Systematic finding (all 11 rows):** the draft's "Step time (median ms)" column contains `16` in every row — that is the batch size, not `step_time_median_ms`. The real `step_time_median_ms` values (44.99–223.79 ms) appear shifted into the "Peak allocated VRAM" column; "Peak reserved VRAM" holds the previous field; and the cell under "Total VRAM per GPU (MiB)" holds `peak_reserved_mib` (28.0 / 72.0 / 88.0 / 174.0 / 70.0) while the true `total_vram_mib` (8187.5 or 8150.5625) appears as a stray extra cell. GPU, torch/CUDA, qubits, layers, batch size and source-file citations all match.

### B. `quantum_resource_extra_*.json` (draft section 1, paragraph 2)

- Draft: both files contain `[]` (no successful JSON lines).
- Source: `results/exp/quantum_resource_extra_prady-laptop.json` = `[]` ✓ MATCH; `results/exp/quantum_resource_extra_vaibhav-laptop.json` = `[]` ✓ MATCH.

### C. `MAX_QUBITS = 14` and the 16/18-qubit guard (draft sections 1-2, 4)

- Draft: `n_qubits=16` raises `ValueError: n_qubits must be in [2, 14], got 16` (`MAX_QUBITS = 14`, `experiment/models.py:34,306`); `--n-qubits 18` not attempted; not an OOM.
- Verified in `experiment/models.py`: line 34 `MAX_QUBITS = 14` ✓; line 306 `max_qubits: int = MAX_QUBITS` ✓; line 311 raises `ValueError(f"n_qubits must be in [2, {max_qubits}], got {n_qubits}")` → for 16: `n_qubits must be in [2, 14], got 16` ✓. Extra files are `[]` ✓. MATCH.

### D. Simulator method claims (draft section 2)

- Fresh subprocess per qubit count; pre-registered default config (target train split, batch 16, width 44, 2 layers, budget 5000) → matches `method` field in sweep JSONs ✓ MATCH (rows 1-9; rows 10-11 use the addendum budget-300 config).
- Simulator state bytes 131072/524288/2097152 and peak-estimate bytes 524288/2097152/8388608 for 10/12/14 qubits → matches `simulator_state_bytes` / `simulator_peak_estimate_bytes` ✓ MATCH.
- Peak allocated/reserved from `torch.cuda.max_memory_allocated`/`max_memory_reserved` after resetting stats post-warmup ✓ MATCH (`method` field).
- `safety_budget_bytes` = 25% of free VRAM at first simulator call: 1862270976 (RTX 4060 rows), 1850736640 (RTX 5050 rows) → source: prady/sweep = 1862270976, vaibhav/fm = 1850736640 ✓ MATCH.
- Step time includes forward, MSE loss, backward, Adam step ✓ MATCH (`method` field).
- Warmup 3 steps, timed 15 steps → `warmup_steps=3`, `timed_steps=15` ✓ MATCH.
- Device: `cuda` ✓ MATCH (CUDA torch versions; GPU rows).
- Addendum config (`quantum_fm`, budget 300, n_qubits capped at 6 → measured as 2 qubits, 13 layers) measured only on RTX 5050 (rows 10-11); not on RTX 4060 → `quantum_fm_resource_vaibhav-laptop.json` is RTX 5050 only; no RTX 4060 fm JSON exists ✓ MATCH.

### E. Noise (draft sections 3-4) — MAJOR MISMATCH

- Draft section 3: "None of the noise conditions have been measured. No noise evaluation exists (`results/noise/` does not exist; no noise JSON records)."
- Reality: `results/noise/` EXISTS and is **tracked on `main`** (`git ls-files results/noise` returns files). It contains **781 noise JSON records** (≈2.25 MB) across `arjun-laptop`, `prady-laptop`, `vaibhav-laptop`, `smoke` subdirectories, including `noise_quantum_fm_seed*`, `noise_quantum_ablated_fm_seed*` for seeds 0-9 across shots {64,256,1024,4096}, depolarizing {0,1e-3,1e-2,5e-2}, readout {0,1e-3,1e-2,5e-2}, plus baselines.
- Verdict: **MISMATCH** — the draft's claim that `results/noise/` does not exist and that no noise records exist is false. Noise records for the exact plan matrix (3 types × 4 strengths × 10 seeds × 2 adapters = 240 conditions + baselines) are present on disk. Also stale: draft calls `experiment/noise_channels.py`/`noise_eval.py` "future work", but `results/REPORT_noise_channels_fix_prady-laptop.md` documents that `experiment/noise_channels.py` was already fixed (task #86).
- Noise matrix numbers themselves (shots {64,256,1024,4096}; depolarizing {0,1e-3,1e-2,5e-2}; readout {0,1e-3,1e-2,5e-2}; adapters `quantum_fm`/`quantum_ablated_fm`; seeds 0..9; metric shock-region relative L2 on TARGET test; `eval_batch=64`, one batch; 240 records) match `docs/NOISE_TEST_PLAN.md` section 3 ✓ MATCH.
- `experiment/real_run.py` does not persist trained adapter weights (`run_adapter` calls `sweep_lr_instrumented(..., save=False)`; `_write_record` serializes JSON only) → matches `REPORT_noise_plan_prady-laptop.md` and `NOISE_TEST_PLAN.md` section 2 ✓ MATCH.

### F. Addendum named base checkpoint (draft section 4)

- Draft: `results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt` (sha256 `e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4`, 145,465 parameters); the `quantum_fm` resource measurement loaded `base_w44_m12_b3_s400_seed0.pt` instead.
- Verified: file exists at `results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt` ✓ MATCH (path). Parameter count = 145,465 (sum of tensor `numel`, loaded via torch) ✓ MATCH. sha256 of the file = `53EAEF74DD9352373514D0386D35ACF9CFA3AC6F856B33CA445D40CC8C4EC77B` ≠ draft's `e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4` → **MISMATCH** on sha256. (The s400 checkpoint sha256 = `E045EF443795D27BABD8405E3B10EB2B4C1BD033283CD8D81C76F6400E60ABD3`, also not the draft's value.)
- "measurement loaded base_w44_m12_b3_s400_seed0.pt instead" → confirmed by `REPORT_quantum_fm_resource_vaibhav-laptop.md` (§Problems) ✓ MATCH.

### G. Analysis report (results/exp/real/analysis.json, cited via REPORT_analysis_seeds0-9_prady-laptop.md)

Not a source for the hardware table; cross-checked for consistency. `decision` = "success", `n_seeds`=10, seeds 0-9, adapters quantum_fm/quantum_ablated_fm/lora_fm/fourier_fm/mlp_fm, D_classical mean -0.03644 CI [-0.04049,-0.03147] ci_below_zero=true. Consistent with the report. No figure from this file is asserted in the draft, so no check needed.

## Step 4 — spelling of worker / person names

Checked worker names and GPU model names across the draft and the reports it cites:

- Worker names cited: `prady-laptop`, `vaibhav-laptop` (in source file names and report headers). All match actual report filenames and the `worker` fields in the JSONs/reports. The `git`/`ls-files` of `results/noise/` also shows `arjun-laptop` and `smoke` workers' noise records, but none are mislabeled in the draft.
- GPU model names in the draft (RTX 4060 Laptop GPU rows 1-6; RTX 5050 Laptop GPU rows 7-11) all match the `gpu` field of their cited source JSONs ✓.
- Torch/CUDA strings match each source JSON ✓.

**No name or GPU-model typos detected.** No stale worker naming found beyond the noise section (item E), which is a factual error about record existence rather than a misspelling.

## Step 5 — numbers in the draft that came from arithmetic rather than a copied value

The only arithmetic result actually appearing as a figure in the draft:

- **240** evaluation records, from `3 noise types × 4 strengths × 10 seeds × 2 adapters = 240` (draft section 3). This is an arithmetic expression, but it is *copied* from `docs/NOISE_TEST_PLAN.md` section 3, which states the same "= 240 evaluation records". So the value 240 is echoed from the plan, not independently computed by the draft author.

Section 5 of the draft ("Open questions") explicitly lists four quantities as **not computed** (arithmetic beyond unit conversion, left uncomputed per TASK.md step 4):
1. 500-step run time (500 × median step time) for each hardware-table row.
2. 4-point learning-rate sweep time per (adapter, seed).
3. Total GPU-time envelope for the 240 noise conditions plus baselines.
4. Whether `safety_budget_bytes` (25% of free VRAM) is sufficient at each qubit count on each GPU.

These appear only under "Open questions (not computed; need arithmetic beyond unit conversion)" and are correctly not presented as measured/copied figures. `145,465` parameters (checkpoint) is a direct file property (sum of tensor elements), verified MATCH above — not arithmetic performed by the draft.

## Problems / mismatches (summary)

1. **Hardware table step time is wrong in all 11 rows:** draft column = `16` (the batch size) for every row; source `step_time_median_ms` ranges 44.99–223.79 ms. → MISMATCH × 11.
2. **Hardware table VRAM columns are shifted in all 11 rows:** peak-allocated cell holds the step time, peak-reserved holds peak-allocated, total-VRAM cell holds peak-reserved, and the true total VRAM (8187.5 / 8150.5625) appears as a stray extra cell. The table also has 12 values vs 11 header columns. → MISMATCH × 11 (peak alloc / peak res / total VRAM).
3. **Draft falsely claims `results/noise/` does not exist and no noise JSON records:** `results/noise/` is tracked on `main` with 781 noise records. → MISMATCH (factual error; also makes the "none of the noise conditions have been measured" claim in section 4 false).
4. **Checkpoint sha256 mismatch:** draft cites `e18705c8...` for `base_w44_m12_b3_s1200_seed0.pt`; actual file sha256 is `53EAEF74...`. Path and 145,465 parameter count match. → MISMATCH (sha256 only).
5. **Stale wording:** draft calls `experiment/noise_channels.py`/`noise_eval.py` "future work", but `noise_channels.py` was already fixed (task #86, `REPORT_noise_channels_fix_prady-laptop.md`).

Everything else checked (Qubits/Layers/Batch/GPU/torch-CUDA/source-file columns; simulator method bytes; safety_budget_bytes 1862270976/1850736640; warmup/timed steps; MAX_QUBITS=14 at models.py:34 with the exact ValueError message; extra JSON files = `[]`; noise matrix numbers; checkpoint path and parameter count; "loaded s400 instead of s1200") = MATCH.

## Not tested

- I did not run any training or GPU work (this laptop has no GPU); no experiment code was run.
- I did not verify the exact noise-condition metric values inside the 781 `results/noise/` JSON files (existence confirmed; per-condition values not compared, as the draft does not cite them as figures).
- I did not independently verify the sha256 against any other copy of the checkpoint (only the file on disk).
- I did not check `docs/proposal.md`, `docs/schedule.md`, `docs/hardware.md`, `experiment/PREREGISTRATION.md`, `experiment/PREREGISTRATION_ADDENDUM_1.md` for figures, because the draft does not assert specific numbers from them (they are listed as "source files read" but no figure in the draft is traced to them).
- Statistics come only from the pinned source files/reports; no arithmetic was performed by me beyond verifying the parameter count and the sha256 hashes.
- The single test-suite failure (`test_push_to_limit_ends_on_a_real_guard`) was recorded but not investigated, as it is outside this fact-check's scope.

## Report file

New file only: `results/REPORT_hardware_spec_check_adhyayan-laptop.md` (this report). No existing file was edited.
