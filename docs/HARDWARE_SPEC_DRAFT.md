# Hardware / error-budget specification draft (weeks 12-15)

**Source:** derived only from results already on `main` (JSON files under `results/exp/` and the `results/REPORT_*.md` files cited in TASK.md step 8). This laptop has no GPU: reading, tabulating and writing only. No training, no GPU use, and no claim about the hypothesis. Figures are copied exactly from the files; no new statistics are computed and nothing is extrapolated. Any figure that needs arithmetic beyond a plain unit conversion is listed under Open questions, not computed here.

## Source files read

- `docs/proposal.md`, `docs/schedule.md`, `docs/hardware.md`, `docs/NOISE_TEST_PLAN.md`, `docs/NOISE_RESULTS_COMBINED.md`
- `experiment/PREREGISTRATION.md`, `experiment/PREREGISTRATION_ADDENDUM_1.md`
- `results/exp/real/analysis.json`
- `results/REPORT_analysis_seeds0-9_prady-laptop.md`
- `results/REPORT_gpu_sweep_prady-laptop.md`
- `results/REPORT_gpu_sweep_vaibhav-laptop.md`
- `results/REPORT_quantum_fm_resource_vaibhav-laptop.md`
- `results/REPORT_noise_plan_prady-laptop.md`
- `results/REPORT_noise_channels_fix_prady-laptop.md`
- `results/REPORT_noise_eval_arjun-laptop.md`
- `results/REPORT_noise_run_prady-laptop.md`, `results/REPORT_noise_run_vaibhav-laptop.md`, `results/REPORT_noise_run_arjun-laptop.md`
- `results/REPORT_noise_combined_arjun-laptop.md`, `results/REPORT_checkpoints_prady-laptop.md`
- JSON files under `results/exp/` cited by the above:
  - `results/exp/quantum_resource_sweep_prady-laptop.json`
  - `results/exp/quantum_resource_sweep.json`
  - `results/exp/quantum_resource_sweep_vaibhav-laptop.json`
  - `results/exp/quantum_fm_resource_vaibhav-laptop.json`
  - `results/exp/quantum_resource_extra_prady-laptop.json` (`[]`)
  - `results/exp/quantum_resource_extra_vaibhav-laptop.json` (`[]`)
- noise JSON records under `results/noise/` (781 records: 260 each in `results/noise/prady-laptop/`, `results/noise/vaibhav-laptop/`, `results/noise/arjun-laptop/`, plus 1 smoke record under `results/noise/smoke/record/`)

## 1. Hardware table: qubit count, layers, batch size, step time, VRAM per GPU

Step time is `step_time_median_ms` (the figure used in the report tables); each JSON also records `step_time_mean_ms`. VRAM is `peak_allocated_mib` / `peak_reserved_mib` from `torch.cuda.max_memory_allocated/max_memory_reserved`, plus `total_vram_mib` per GPU. All rows copied exactly from the source file; every row carries its source file.

| # | Qubits | Layers | Batch size | Step time (median ms) | Peak allocated VRAM (MiB) | Peak reserved VRAM (MiB) | Total VRAM per GPU (MiB) | GPU | Torch / CUDA | Source file |
|---|--------|--------|------------|-----------------------|---------------------------|--------------------------|--------------------------|-----|--------------|-------------|
| 1 | 10 | 2 | 16 | 44.991615295410156 | 22.58447265625 | 28.0 | 8187.5 | NVIDIA GeForce RTX 4060 Laptop GPU | 2.6.0+cu124 / 12.4 | results/exp/quantum_resource_sweep_prady-laptop.json |
| 2 | 12 | 2 | 16 | 71.19026947021484 | 37.82568359375 | 44.0 | 8187.5 | NVIDIA GeForce RTX 4060 Laptop GPU | 2.6.0+cu124 / 12.4 | results/exp/quantum_resource_sweep_prady-laptop.json |
| 3 | 14 | 2 | 16 | 89.39929962158203 | 111.92724609375 | 130.0 | 8187.5 | NVIDIA GeForce RTX 4060 Laptop GPU | 2.6.0+cu124 / 12.4 | results/exp/quantum_resource_sweep_prady-laptop.json |
| 4 | 10 | 2 | 16 | 173.32345581054688 | 22.27978515625 | 28.0 | 8187.5 | NVIDIA GeForce RTX 4060 Laptop GPU | 2.14.1+cu130 / 13.0 | results/exp/quantum_resource_sweep.json |
| 5 | 12 | 2 | 16 | 202.71417236328125 | 37.82568359375 | 44.0 | 8187.5 | NVIDIA GeForce RTX 4060 Laptop GPU | 2.14.1+cu130 / 13.0 | results/exp/quantum_resource_sweep.json |
| 6 | 14 | 2 | 16 | 239.0391082763672 | 111.92724609375 | 130.0 | 8187.5 | NVIDIA GeForce RTX 4060 Laptop GPU | 2.14.1+cu130 / 13.0 | results/exp/quantum_resource_sweep.json |
| 7 | 10 | 2 | 16 | 42.38361740112305 | 70.02978515625 | 72.0 | 8150.5625 | NVIDIA GeForce RTX 5050 Laptop GPU | 2.14.1+cu130 / 13.0 | results/exp/quantum_resource_sweep_vaibhav-laptop.json |
| 8 | 12 | 2 | 16 | 69.1527328491211 | 85.57568359375 | 88.0 | 8150.5625 | NVIDIA GeForce RTX 5050 Laptop GPU | 2.14.1+cu130 / 13.0 | results/exp/quantum_resource_sweep_vaibhav-laptop.json |
| 9 | 14 | 2 | 16 | 84.96550750732422 | 159.67724609375 | 174.0 | 8150.5625 | NVIDIA GeForce RTX 5050 Laptop GPU | 2.14.1+cu130 / 13.0 | results/exp/quantum_resource_sweep_vaibhav-laptop.json |
| 10 | 2 | 13 | 16 | 134.21029663085938 | 68.291015625 | 70.0 | 8150.5625 | NVIDIA GeForce RTX 5050 Laptop GPU | 2.14.1+cu130 / 13.0 | results/exp/quantum_fm_resource_vaibhav-laptop.json (adapter `quantum_fm`) |
| 11 | 2 | 13 | 16 | 223.78799438476562 | 68.2900390625 | 70.0 | 8150.5625 | NVIDIA GeForce RTX 5050 Laptop GPU | 2.14.1+cu130 / 13.0 | results/exp/quantum_fm_resource_vaibhav-laptop.json (adapter `quantum_ablated_fm`) |

Rows 1-3, 4-6: original `quantum` adapter sweep, pre-registered default config (target train split, batch 16, width 44, 2 layers, budget 5000), `n_qubits` 10/12/14.
Rows 7-9: same original-adapter sweep on the RTX 5050 Laptop GPU.
Rows 10-11: addendum config (`quantum_fm` / `quantum_ablated_fm`, budget 300, `n_qubits`/`layers` from `_quantum_fm_dims` = 2 qubits, 13 layers at width 44, exactly 300 trainable params), batch 16, width 44, budget 300.

Largest qubit count that fitted on the original sweep: **14** (both GPUs). `n_qubits=16` raises `ValueError: n_qubits must be in [2, 14], got 16` before any allocation/timing (`MAX_QUBITS = 14`, `experiment/models.py:34,306`); `--n-qubits 18` was not attempted. `results/exp/quantum_resource_extra_prady-laptop.json` and `results/exp/quantum_resource_extra_vaibhav-laptop.json` both contain `[]` (no successful JSON lines).

## 2. What the simulator needed from the GPU

From the `method` field of each sweep JSON (copied exactly):

- Each qubit count runs in a **fresh subprocess** on the pre-registered default config: target train split, batch 16, width 44, 2 layers, budget 5000.
- Simulator: pure-torch batched `StatevectorSimulator` (`experiment/models.py:299`). Simulator state bytes: 131072 (10 qubits), 524288 (12 qubits), 2097152 (14 qubits); simulator peak estimate bytes: 524288 (10), 2097152 (12), 8388608 (14).
- Peak allocated/reserved come from `torch.cuda.max_memory_allocated` / `max_memory_reserved` after **resetting stats post-warmup with base and data already resident**.
- `safety_budget_bytes` is 25% of free VRAM at the first simulator call: 1862270976 bytes (RTX 4060 rows), 1850736640 bytes (RTX 5050 rows).
- Step time includes **forward, MSE loss, backward, and Adam step**.
- Warmup 3 steps, timed 15 steps.
- Device: `cuda`.
- Hard simulator cap `MAX_QUBITS = 14`: 16 and 18 qubits are not measurable (a harness guard, not an out-of-memory condition).

The addendum's noise-test target config (`quantum_fm`, budget 300, `n_qubits` capped at 6 → measured as 2 qubits, 13 layers) was measured only on the RTX 5050 Laptop GPU (rows 10-11 above); its per-step time/VRAM on the RTX 4060 Laptop GPU is not in either sweep JSON.

## 3. Noise parameters and evaluation records (exploratory)

From `docs/NOISE_TEST_PLAN.md` section 3 (test matrix). All noise results are exploratory and outside the preregistered decision rule; they make no claim about the hypothesis.

**Noise types and strengths (proposal):**
- Finite shots: {64, 256, 1024, 4096} (exact = ∞ shots as baseline).
- Depolarizing p after each gate layer: {0, 1e-3, 1e-2, 5e-2}.
- Readout p: {0, 1e-3, 1e-2, 5e-2}.

**Conditions:** adapters `quantum_fm` (primary) and `quantum_ablated_fm` (control); seeds 0..9; metric shock-region relative L2 on TARGET test. 3 noise types × 4 strengths × 10 seeds × 2 adapters = 240 evaluation records, plus a noiseless baseline per (seed, adapter); strength 0 is shared across types. Evaluation is a single forward pass on the 64-sample TARGET test split (`eval_batch=64`, one batch).

**Evaluation records present on `main`:** `results/noise/` exists and is tracked. It contains **781 JSON noise records**: 260 each under `results/noise/prady-laptop/`, `results/noise/vaibhav-laptop/`, and `results/noise/arjun-laptop/` (each = 2 adapters × 10 seeds × 13 conditions = 20 baselines + 240 matrix records, covering all noise types/strengths above), plus 1 CPU smoke record under `results/noise/smoke/record/` (`smoke: true`, `checkpoint_trained: false`, random untrained adapter; harness check only, not a scientific result). Per-worker reports: `results/REPORT_noise_run_prady-laptop.md`, `results/REPORT_noise_run_vaibhav-laptop.md`, `results/REPORT_noise_run_arjun-laptop.md`; the combined cross-GPU table is `docs/NOISE_RESULTS_COMBINED.md`. `experiment/noise_channels.py` (fixed in Task #86, see `results/REPORT_noise_channels_fix_prady-laptop.md`) and `experiment/noise_eval.py` (see `results/REPORT_noise_eval_arjun-laptop.md`) are implemented, not future work. `experiment/real_run.py` now persists trained adapter weights via `_save_checkpoint` (see `results/REPORT_checkpoints_prady-laptop.md`); the `.pt` checkpoint files are gitignored, and the worker noise runs used fresh checkpoints under `results/exp/real_ckpt_<worker>/checkpoints/`.

## 4. Every number that is missing or unknown

Copied exactly / noted as unknown; nothing computed:

- **16-qubit and 18-qubit step time and VRAM:** not measurable — blocked by `MAX_QUBITS = 14` (`ValueError` before any allocation/timing); `--n-qubits 18` not attempted. Not an OOM outcome.
- **The 50%-VRAM gate for 18 qubits:** never reachable (no peak-allocated value at 16 qubits, so the gate could not be evaluated).
- **Noise-condition results** (shots {64, 256, 1024, 4096}; depolarizing p {0, 1e-3, 1e-2, 5e-2}; readout p {0, 1e-3, 1e-2, 5e-2}): recorded under `results/noise/` for the three workers (260 records each; exploratory, outside the preregistered decision rule). Not summarized in this hardware draft; see `docs/NOISE_RESULTS_COMBINED.md`.
- **Per-step time and VRAM for the feature-map noise-test config on the RTX 4060 Laptop GPU:** measured only on the RTX 5050 Laptop GPU (`quantum_fm_resource_vaibhav-laptop.json`, rows 10-11); not on the RTX 4060.
- **Exact per-condition noise-eval runtime:** each noise JSON record carries a `wall_time_s` field; the plan's rough envelope estimate ("seconds in total" for 240 forward passes) is not a measured total and is not repeated here.
- **The addendum's named base checkpoint** `results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt` (145,465 parameters): the addendum lists sha256 `e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4`, whereas the computed sha256 of the file on disk is `53eaef74dd9352373514d0386d35acf9cfa3ac6f856b33ca445d40cc8c4ec77b`; the two hashes disagree, and no cause for the disagreement is claimed here. The `quantum_fm` resource measurement loaded `base_w44_m12_b3_s400_seed0.pt` instead; the report states base weights do not change forward/backward time or memory (identical architecture), so this does not affect the numbers, but the addendum's named checkpoint was not separately loaded.

## 5. Open questions (not computed; need arithmetic beyond unit conversion)

Per TASK.md step 4, numbers needing arithmetic are listed here, not computed:

- 500-step run time (500 × median step time) for each row of the hardware table.
- 4-point learning-rate sweep time per (adapter, seed).
- Total GPU-time envelope for the 240 noise conditions plus baselines.
- Whether `safety_budget_bytes` (25% of free VRAM) is sufficient at each qubit count on each GPU.

## 6. Note on PR #101 / Task #100 (this laptop's own hardware report)

PR #101 (Task #100, this laptop's own hardware report) was **not reviewed** — reviewing it is not allowed (TASK.md step 5 / AGENTS.md rule about not reviewing another worker's PR by overwriting). Consequently **no fields from PR #101 / Task #100 were used** for the hardware table above. The table is built solely from the JSON and report files listed in TASK.md step 8 (source files read, section above), and each row cites its source file. If PR #101's report becomes available, its fields (GPU, total VRAM, driver, torch, CUDA, Python) should be compared against rows 1-3 / 4-6 above before any merge.
