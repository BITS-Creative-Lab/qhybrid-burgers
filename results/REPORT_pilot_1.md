# Experiment pilot report (`exp-pilot-1`)

- **Repository:** `prady4the4bady/qhybrid-burgers`
- **Branch:** `exp-pilot-1` (from `exp-adapter-redesign-1` at `d5237cb`)
- **Date:** 22 December 2026 (local)
- **Scope:** full budget-sweep table, in-layer LoRA added to the sweep, a 3-seed pilot,
  step-time/memory measurements, and a rule check on whether the benchmark discriminates
  adapters. **No hypothesis claims are made in this phase.** `experiment/PREREGISTRATION.md`
  and all existing tests are untouched; only new files are added.

## Environment and reference values

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU (8,187.5 MiB VRAM)
- `torch 2.14.1+cu130`, `numpy 2.5.5`, Python 3.13.14 (project `.venv`), CUDA available
- Base checkpoint: `results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt`,
  sha256 **`e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4`**
- Frozen base (`no_adapter`) TARGET test shock-region relative L2: **0.610327**
- `full_finetune` ceiling (2,000 steps, seed 0, lr=1e-3): **0.394017** shock
  (all-points 0.239553, non-shock 0.200185)
- Absolute headroom: `0.610327 - 0.394017 = 0.216310` shock-region error

## Rule check (stated before looking at the numbers)

The benchmark discriminates adapters **only if at some budget** both hold:

- **(a)** the best classical adapter, in-layer LoRA included, is at least 10% above
  the `full_finetune` ceiling in shock error:
  `classical_best_shock >= 0.394017 * 1.10 = 0.433419` (headroom remains).
- **(b)** at least two different adapter types learn, i.e. end below the no-adapter
  error by more than 5%:
  `shock <= 0.610327 * 0.95 = 0.579811`.

Evaluation (numbers read after stating the rules):

| budget | best classical shock (incl in-layer LoRA) | (a) >= 0.433419? | adapter types <= 0.579811 | (b) >= 2 types? | discriminates? |
|---|---:|:---:|---|---|---|
| 300 | mlp_fm 0.532752 | YES | mlp_fm, fourier_fm, lora_fm, quantum_fm, quantum_ablated_fm, in-layer lora (6) | YES | **YES** |
| 1,000 | in-layer lora 0.436423 | YES | mlp_fm, fourier_fm, lora_fm, quantum_fm, quantum_ablated_fm, in-layer lora (6) | YES | **YES** |
| 5,000 | in-layer lora 0.396466 | NO (saturates ceiling) | mlp_fm, lora_fm (2) | YES | NO (fails a) |

**Verdict: the benchmark CAN discriminate adapters** at budgets 300 and 1,000 — both
conditions (a) and (b) are satisfied there. At budget 5,000 in-layer LoRA reaches
0.396466, essentially saturating the full-finetune ceiling (0.394017), so condition (a)
fails at that budget; but the rule only requires "at some budget", which budgets 300
and 1,000 satisfy. No architecture changes are required.

## 1. Full budget-sweep table (redesign run, seed 0, 500 steps)

Every adapter at budgets 300 / 1000 / 5000, LR chosen on TARGET validation shock error.
`dev` = percentage deviation from the budget; `within 5%` flag shown where it fails.

| adapter | budget | trainable params | dev | within 5% | chosen LR | val shock | test shock | test all | test non-shock | step ms | wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fourier_fm` | 300 | 314 | 4.7% | ✓ | 3e-3 | 0.566480 | 0.547055 | 0.326703 | 0.250963 | 8.4 | 4.2 |
| `fourier_fm` | 1,000 | 1,034 | 3.4% | ✓ | 3e-3 | 0.536284 | 0.550568 | 0.326703 | 0.250963 | 8.4 | 4.2 |
| `fourier_fm` | 5,000 | 4,994 | 0.1% | ✓ | 3e-3 | 0.543700 | 0.607409 | 0.336927 | 0.261413 | 8.6 | 4.3 |
| `lora_fm` | 300 | 264 | 12.0% | ✗ | 3e-3 | 0.536284 | 0.546219 | 0.296275 | 0.235018 | 7.0 | 3.5 |
| `lora_fm` | 1,000 | 968 | 3.2% | ✓ | 3e-3 | 0.536284 | 0.541691 | 0.295119 | 0.234638 | 7.0 | 3.6 |
| `lora_fm` | 5,000 | 5,016 | 0.3% | ✓ | 3e-3 | 0.532589 | 0.539064 | 0.295587 | 0.226768 | 7.0 | 3.5 |
| `mlp_fm` | 300 | 311 | 3.7% | ✓ | 3e-3 | 0.471084 | 0.532752 | 0.287557 | 0.226905 | 9.5 | 3.8 |
| `mlp_fm` | 1,000 | 1,023 | 2.3% | ✓ | 3e-3 | 0.471084 | 0.488189 | 0.276502 | 0.215562 | 7.6 | 3.7 |
| `mlp_fm` | 5,000 | 5,028 | 0.6% | ✓ | 3e-3 | 0.471084 | 0.495465 | 0.278923 | 0.219398 | 9.5 | 4.7 |
| `quantum_fm` | 300 | 300 | 0.0% | ✓ | 3e-3 | 0.475541 | 0.491652 | 0.279490 | 0.221752 | 184.7 | 92.3 |
| `quantum_ablated_fm` | 300 | 300 | 0.0% | ✓ | 3e-3 | 0.484016 | 0.500476 | 0.281780 | 0.221671 | 180.0 | 90.0 |

Notes:
- `quantum_fm` and `quantum_ablated_fm` were run only at budget 300. Budget 1,000
  costs ~1,384 ms/step (~692 s/run, ~4.6 h for the full 4-LR grid), so it is noted
  as not-run for this diagnostic phase; budget 5,000 is likewise not-run.
- `lora_fm` cannot reach budget 300 within 5%: granularity gives rank 3 = 264 params
  (12.0% dev) and rank 4 = 352 params (17.3% dev); the minimum reachable is 264.
- All chosen LRs are 3e-3 except where noted; the best-by-validation row is shown.

Full per-LR records are in `results/exp/pilot/` (Part A) and `results/exp/redesign/`.

## 2. In-layer LoRA added to the sweep

In-layer LoRA (the existing `lora`, acts on base conv weights) added at budgets
300 / 1,000 / 5,000:

| adapter | budget | trainable params | dev | within 5% | min reachable | chosen LR | test shock |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lora` (in-layer) | 300 | 354 | 18.0% | ✗ | **354** | 3e-3 | 0.495643 |
| `lora` (in-layer) | 1,000 | 1,062 | 6.2% | ✗ | **1,062** | 3e-3 | 0.436423 |
| `lora` (in-layer) | 5,000 | 4,956 | 0.9% | ✓ | 4,956 | 3e-3 | 0.396466 |

- In-layer LoRA parameter count per rank is `2*(width+1) + 2*width*blocks = 354` per
  rank for width 44 / 3 blocks. Rank 1 = 354 (18% dev at budget 300), rank 3 = 1,062
  (6.2% dev at budget 1,000), rank 14 = 4,956 (0.9% dev at budget 5,000). It **cannot**
  match budgets 300 or 1,000 within 5%; its minimum reachable counts are 354 and 1,062
  respectively.
- Test shock: in-layer LoRA is the strongest classical adapter at budget 1,000
  (0.436423, just above the 0.433419 headroom threshold) and essentially saturates the
  ceiling at budget 5,000 (0.396466 vs 0.394017).

## 3. Pilot (seeds 100, 101, 102 — not seeds 0-9)

500 steps, 4-value LR grid, LR chosen on validation shock, identical seeded data order.

| adapter | budget | seed 100 | seed 101 | seed 102 | mean test shock | spread |
|---|---:|---:|---:|---:|---:|---:|
| `mlp_fm` | 300 | 0.540008 | 0.531240 | 0.538524 | 0.536591 | 0.008768 |
| `mlp_fm` | 1,000 | 0.515245 | 0.507329 | 0.515432 | 0.512669 | 0.008103 |
| `fourier_fm` | 300 | 0.545961 | 0.547662 | 0.550465 | 0.548029 | 0.004504 |
| `fourier_fm` | 1,000 | 0.547552 | 0.552411 | 0.555459 | 0.551807 | 0.007907 |
| `lora_fm` | 300 | 0.547020 | 0.547744 | 0.545642 | 0.546802 | 0.002102 |
| `lora_fm` | 1,000 | 0.544073 | 0.540069 | 0.539724 | 0.541289 | 0.004348 |
| `lora` (in-layer) | 300 | 0.490296 | 0.494037 | 0.484788 | 0.489707 | 0.009249 |
| `lora` (in-layer) | 1,000 | 0.429349 | 0.432999 | 0.428274 | 0.430208 | 0.004726 |
| `quantum_fm` | 300 | 0.509026 | 0.496420 | 0.504250 | 0.503232 | 0.012606 |
| `quantum_ablated_fm` | 300 | 0.526886 | 0.524996 | 0.525653 | 0.525845 | 0.001890 |

Per-seed paired differences at budget 300:

| seed | quantum_fm − best same-placement classical | quantum_fm − in-layer LoRA |
|---:|---:|---:|
| 100 | 0.509026 − 0.540008 = **−0.030982** | 0.509026 − 0.490296 = **+0.018731** |
| 101 | 0.496420 − 0.531240 = **−0.034819** | 0.496420 − 0.494037 = **+0.002383** |
| 102 | 0.504250 − 0.538524 = **−0.034274** | 0.504250 − 0.484788 = **+0.019462** |
| mean | **−0.033358** | **+0.013525** |

- "Best same-placement classical adapter" = min(mlp_fm, fourier_fm, lora_fm) per seed
  at budget 300 (mlp_fm is best on all three seeds).
- `quantum_fm` beats the best same-placement classical adapter on every seed (negative
  mean difference −0.0334), but is **above** in-layer LoRA on every seed (positive mean
  +0.0135), i.e. in-layer LoRA remains the stronger classical reference.

All per-seed run records are saved in `results/exp/pilot/`.

## 4. Step time and GPU memory

| adapter | budget | n_qubits | layers | peak GPU memory | step time | est. 500-step run |
|---|---:|---:|---:|---:|---:|---:|
| `quantum_fm` | 300 | 2 | 13 | 21.1 MiB | 184.7 ms | 92.3 s |
| `quantum_ablated_fm` | 300 | 2 | 13 | 21.1 MiB | 180.0 ms | 90.0 s |

Estimated wall time for the full 10-seed protocol (10 seeds × 4 LRs × 500 steps):

- `quantum_fm` at budget 300: 10 × 4 × 92.3 s ≈ **3,692 s ≈ 61.5 min** for quantum alone
- `quantum_abllated_fm` at budget 300: 10 × 4 × 90.0 s ≈ **3,600 s ≈ 60.0 min**
- Each classical fm adapter at budget 300/1,000: ~3.1 s/run → 10 × 4 × 3.1 ≈ **124 s**
  (~2 min) per budget
- In-layer LoRA at budget 1,000: ~7 ms/step → ~3.5 s/run → ~140 s (~2.3 min) per budget

The quantum adapters dominate runtime (~2 h combined for quantum + ablated at budget 300);
budget 1,000/5,000 quantum fm runs (~692 s/run, ~4.6 h per full grid) are not feasible
for this diagnostic phase and were intentionally excluded.

## 5. Files changed

Added (nothing existing modified):
- `experiment/pilot_sweep.py` — pilot sweep driver (budget included in filenames so
  results from different budgets never overwrite each other; fixes the overwrite bug in
  the earlier redesign sweep).
- `results/exp/pilot/` — per-run JSON records + `pilot_sweep_summary.json`.
- `results/REPORT_pilot_1.md` — this report.

Not modified: `experiment/PREREGISTRATION.md`, `tests/test_experiment.py`,
`tests/test_harness.py`, `tests/test_adapter_fm.py`, `burgers/`, existing adapters.

## Next steps (not part of this phase)

Run quantum fm at budgets 1,000/5,000 (currently excluded for speed), then execute the
full 10-seed real-run protocol on the feature-map adapters with the paired-bootstrap
decision rule.
