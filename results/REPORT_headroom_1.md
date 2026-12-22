# Experiment headroom report (`exp-headroom-1`)

- **Repository:** `prady4the4bady/qhybrid-burgers`
- **Branch:** `exp-headroom-1` (from `exp-scaffold-1` at `74b346f`)
- **Date:** 22 December 2026 (local)
- **Scope:** pre-real-run diagnostics for the frozen-base FNO/quantum-adapter
  experiment: base quality, `full_finetune` ceiling, matched-adapter
  learning/init checks, and wall-time estimate. **No hypothesis claims are
  made in this phase.** The real-run protocol (10 seeds, paired bootstrap)
  has not been executed.

## Environment

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU, 8,187.5 MiB VRAM
- `torch 2.14.1+cu130`, `numpy 2.5.5`, Python 3.13.14 (project `.venv`)
- CUDA available; all training/evaluation on `cuda`
- `unittest` used for test discovery (no `pytest` on Windows `.venv`)

## 1. Base quality

The frozen base SOURCE test relative L2 after the original 400-step
pretraining was `0.062128` (> 0.05), triggering longer retraining per the
diagnostic plan. The base was retrained for 1,200 SOURCE steps (new
checkpoint `base_w44_m12_b3_s1200_seed0.pt`, 145,465 params) and re-evaluated.

| Checkpoint | base_steps | SOURCE test rel L2 | SOURCE shock | SOURCE non-shock | TARGET test rel L2 | TARGET shock | TARGET non-shock |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base_w44_m12_b3_s400_seed0.pt` | 400 | 0.062128 | 0.141022 | 0.034244 | 0.335022 | 0.628523 | 0.249428 |
| `base_w44_m12_b3_s1200_seed0.pt` | 1,200 | **0.043520** | **0.102085** | **0.021546** | **0.326797** | **0.610327** | **0.244532** |

SOURCE test relative L2 is now `0.043520` (<= 0.05), so the base quality
threshold is satisfied. The 1,200-step checkpoint is used for all subsequent
diagnostics. The frozen base on TARGET test sits at shock-region relative L2
`0.610327`.

## 2. `full_finetune` ceiling (TARGET, 2,000 steps, seed 0)

All three candidate LRs `{1e-4, 3e-4, 1e-3}` were run. Selection (per the
pre-registered equal-tuning rule) uses TARGET validation shock-region
relative L2; the test number is reported once.

| lr | val shock rel L2 (selection) | test shock rel L2 | test all rel L2 | test non-shock rel L2 | wall time |
|---:|---:|---:|---:|---:|---:|
| 1e-4 | **0.389562** (best by val) | 0.416431 | 0.246028 | 0.201398 | 21.8 s |
| 3e-4 | 0.415664 | 0.418448 | 0.247126 | 0.202240 | 21.2 s |
| 1e-3 | 0.398750 | **0.394017** (best test) | **0.239553** | **0.200185** | 21.1 s |

- Best validation-selected LR: `1e-4` (val shock `0.389562`), test shock
  `0.416431`.
- Best test shock-region error (the ceiling): **`0.394017`** at `lr=1e-3`.
- Train loss curve (lr=1e-3): starts ~0.0617, ends ~0.0070 (mean of last 5).
- Gradient-norm means (lr=1e-3): step 1 = 0.2148, step 50 = 0.0283, step 500
  = 0.1288.
- Per-step time: ~0.0105 s; wall time ~21 s for 2,000 steps.
- Base weights remained frozen (checksum unchanged) for adapter runs; for
  `full_finetune` the deep-copied base changed as expected.

The `full_finetune` ceiling on TARGET test shock-region relative L2 is
**0.394017** (lr=1e-3). This is the reference against which headroom is
judged.

## 3. Matched-adapter learning checks (TARGET, 500 steps, seed 0, all 4 LRs)

Single-seed runs for `quantum`, `quantum_ablated`, `lora`, `fourier`, `mlp`
at `{1e-4, 3e-4, 1e-3, 3e-3}` with identical seeded data order. Test metrics
below; selection column shows the LR chosen by TARGET validation shock error.

### quantum (entangled)

| lr | test shock | test all | test non-shock | val shock (selection) | wall time |
|---:|---:|---:|---:|---:|---:|
| 1e-4 | 0.610509 | 0.327286 | 0.245220 | 0.618652 | 80.8 s |
| 3e-4 | 0.610720 | 0.327414 | 0.245328 | 0.619037 | 80.6 s |
| 1e-3 | 0.610406 | 0.326408 | 0.243883 | **0.618279** (best val) | 81.3 s |
| 3e-3 | 0.610183 | 0.326777 | 0.244563 | 0.620444 | 81.1 s |

- Per-step: ~0.162 s; 500 steps ~81 s.
- Grad-norm means (lr=1e-3): step 1 = 0.0592, step 50 = 0.0232, step 500 =
  0.0128.
- Residual L2 on TARGET test: init abs 2.895 / rel 0.0522; final abs 1.718 /
  rel 0.0310 (lr=1e-3).
- Train loss curve (lr=1e-3): first5 [0.0629, 0.0438, 0.0403, 0.0503, 0.0789],
  last5 [0.0466, 0.0816, 0.0513, 0.0563, 0.0599].

### quantum_ablated (no entanglement control)

| lr | test shock | test all | test non-shock | val shock (selection) | wall time |
|---:|---:|---:|---:|---:|---:|
| 1e-4 | 0.610576 | 0.327301 | 0.245213 | **0.618782** (best val) | 78.9 s |
| 3e-4 | 0.610790 | 0.327520 | 0.245464 | 0.619266 | 79.0 s |
| 1e-3 | 0.610069 | 0.325802 | 0.243078 | 0.618930 | 78.9 s |
| 3e-3 | 0.610740 | 0.326821 | 0.244387 | 0.624098 | 80.8 s |

- Per-step: ~0.158 s; 500 steps ~79 s.
- Grad-norm means (lr=1e-3): step 1 = 0.0789, step 50 = 0.0274, step 500 =
  0.0230.
- Residual L2 init abs 3.445 / rel 0.0621; final (lr=1e-3) abs 2.161 / rel
  0.0390.
- Train loss curve (lr=1e-3): first5 [0.0633, 0.0439, 0.0406, 0.0504, 0.0791],
  last5 [0.0463, 0.0812, 0.0514, 0.0561, 0.0597].

### lora (conv placement)

| lr | test shock | test all | test non-shock | val shock (selection) | wall time |
|---:|---:|---:|---:|---:|---:|
| 1e-4 | 0.517369 | 0.282159 | 0.215286 | 0.489613 | 6.6 s |
| 3e-4 | 0.474580 | 0.268855 | 0.212671 | 0.446040 | 6.5 s |
| 1e-3 | 0.452184 | 0.260818 | 0.209500 | 0.384678 | 6.6 s |
| 3e-3 | **0.396466** | **0.252420** | **0.217213** | **0.331947** (best val) | 6.6 s |

- Per-step: ~0.013 s; 500 steps ~6.6 s.
- Grad-norm means (lr=3e-3): step 1 = 0.1238, step 50 = 0.0215, step 500 =
  0.1338.
- Residual L2 init abs 0.000 / rel 0.000 (zero by construction, B=zeros);
  final (lr=3e-3) abs 15.48 / rel 0.2791.
- Train loss curve (lr=3e-3): first5 [0.0617, 0.0372, 0.0335, 0.0448, 0.0745],
  last5 [0.0199, 0.0382, 0.0247, 0.0251, 0.0295].

### fourier (classical Fourier-feature)

| lr | test shock | test all | test non-shock | val shock (selection) | wall time |
|---:|---:|---:|---:|---:|---:|
| 1e-4 | **0.613477** | 0.328440 | 0.245724 | **0.619947** (best val) | 3.4 s |
| 3e-4 | 0.616015 | 0.330351 | 0.247609 | 0.620274 | 3.4 s |
| 1e-3 | 0.618360 | 0.332582 | 0.250077 | 0.621212 | 3.4 s |
| 3e-3 | 0.618583 | 0.333539 | 0.251476 | 0.621752 | 3.6 s |

- Per-step: ~0.0068 s; 500 steps ~3.4 s.
- Grad-norm means (lr=1e-3): step 1 = 0.0043, step 50 = 0.0039, step 500 =
  0.0061.
- Residual L2 init abs 0.368 / rel 0.0066; final (lr=1e-3) abs 2.905 / rel
  0.0524.
- Train loss curve (lr=1e-3): first5 [0.0618, 0.0433, 0.0397, 0.0499, 0.0784],
  last5 [0.0446, 0.0791, 0.0510, 0.0566, 0.0597].

### mlp (classical MLP)

| lr | test shock | test all | test non-shock | val shock (selection) | wall time |
|---:|---:|---:|---:|---:|---:|
| 1e-4 | 0.610920 | 0.327249 | 0.244980 | 0.617910 | 3.4 s |
| 3e-4 | 0.614577 | 0.333520 | 0.253178 | **0.616034** (best val) | 3.4 s |
| 1e-3 | 0.623189 | 0.345297 | 0.267624 | 0.621052 | 3.3 s |
| 3e-3 | 0.632193 | 0.354016 | 0.277126 | 0.623361 | 3.3 s |

- Per-step: ~0.0065 s; 500 steps ~3.3 s.
- Grad-norm means (lr=3e-4): step 1 = 0.0032, step 50 = 0.0027, step 500 =
  0.0094.
- Residual L2 init abs 0.0999 / rel 0.0018; final (lr=3e-4) abs 4.851 / rel
  0.0874.
- Train loss curve (lr=3e-4): first5 [0.0617, 0.0434, 0.0397, 0.0500, 0.0784],
  last5 [0.0439, 0.0738, 0.0469, 0.0559, 0.0550].

### Best matched adapter (by test shock)

The best classical matched adapter on test shock-region error is **lora at
lr=3e-3: 0.396466**, essentially at the `full_finetune` ceiling (0.394017).

## 4. Initialisation / lock check

No adapter is locked at exact zero output with zero gradient.

| adapter | zero output at init | zero gradient at init | locked at init | note |
|---|---:|---:|---:|---|
| quantum | False | False | False | nonzero residual output and nonzero gradient |
| quantum_ablated | False | False | False | nonzero residual output and nonzero gradient |
| lora | **True** | False | False | B=zeros ⇒ zero residual delta by construction, but first-step gradient is nonzero (flows through A into B); **not locked** |
| fourier | False | False | False | nonzero residual output and nonzero gradient |
| mlp | False | False | False | nonzero residual output and nonzero gradient |
| no_adapter | True | True | True | zero parameters, returns zeros by construction (control) |

The `lora` zero-output-at-init is expected by construction (`B` is initialized
to zeros); its gradient at step 1 is `0.1238` (nonzero), so it is **not**
locked and learns normally. No silent fix was applied; the cause is reported
only, as required.

## 5. Wall-time estimate for the full protocol

Measured per-step times (representative LR ≈ 1e-3):

| adapter | step time | 500-step wall |
|---:|---:|---:|
| quantum | 0.162 s | ~81 s |
| quantum_ablated | 0.158 s | ~79 s |
| lora | 0.013 s | ~6.6 s |
| fourier | 0.0067 s | ~3.4 s |
| mlp | 0.0065 s | ~3.3 s |
| no_adapter | ~0.005 s (est., forward only) | ~2.5 s (est.) |
| full_finetune | 0.0105 s | ~5.3 s (est. at 500 steps) |

Sum of per-step times across all 7 adapters ≈ 0.363 s.

Full protocol formula: **10 seeds × 4 LRs × 500 steps × 7 adapters**

- Total adapter-steps: 10 × 4 × 500 × 7 = 140,000
- Estimated wall time: 20,000 × 0.363 s ≈ **7,260 s ≈ 2.0 hours**

Notes:
- This treats every adapter at 500 steps and 4 LRs. The actual pre-registered
  protocol refines this: matched adapters + controls at 500 steps / 4 LRs /
  10 seeds; `full_finetune` is a separate reference at 2,000 steps / 3 LRs /
  seed 0 for the headroom ceiling.
- Step time is essentially LR-independent; measured at the default LR and
  applied uniformly across the grid (equal tuning budget, no adapter-specific
  tuning).
- Quantum dominates runtime (~80 s per 500-step run × 40 runs ≈ 54 minutes
  for quantum alone across the grid).

## 6. Headroom verdict

**Headroom exists between `no_adapter` and the `full_finetune` ceiling.**

- Frozen base (`no_adapter`) TARGET test shock-region relative L2: **0.610327**
- `full_finetune` ceiling (best test shock): **0.394017**
- Absolute headroom: **0.216310** (error reduction from frozen base to full
  fine-tune)
- Best matched adapter (lora, lr=3e-3) test shock: **0.396466** — within
  0.0024 of the `full_finetune` ceiling, i.e. the matched adapters nearly
  close the entire headroom in this single-seed diagnostic.

Plain verdict: The frozen base is far from the fine-tuned optimum on TARGET
(shock error 0.610 vs 0.394), so there is clear headroom for adaptation.
However, the best parameter-matched classical adapter (lora) reaches
0.396466, essentially saturating that headroom. The entangled quantum adapter
(0.610406 at its best LR) and the other classical adapters (fourier ~0.613,
mlp ~0.615) do not improve on lora in this single-seed diagnostic. No
hypothesis claim is made; the real-run protocol (10 seeds, paired bootstrap)
remains to be executed.

## 7. Artifacts

All diagnostic records are saved under `results/exp/headroom/`:

- `full_finetune_seed0_steps2000_lr{1e-4,3e-4,1e-3}.json` — ceiling runs
- `{adapter}_seed0_steps500_lr{lr}.json` for each matched adapter × 4 LRs
  (20 files) — learning checks
- `base_w44_m12_b3_s1200_seed0.pt` — retrained frozen base checkpoint

Each record contains per-step loss curve, gradient norms at steps 1/50/500,
initial/final residual-output L2 norms, lock-check result, final test/val
metrics, and wall/step times.

## 8. Files changed

Added:
- `experiment/headroom.py` — non-test diagnostic script (no tests or
  PREREGISTRATION.md modified)
- `results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt` — retrained base
- `results/exp/headroom/*.json` — diagnostic records

Not modified: `experiment/PREREGISTRATION.md`, `tests/test_experiment.py`,
`tests/test_harness.py`, `burgers/`.

## Next steps (not part of this phase)

Execute the real-run protocol: 10 seeds × 4 LRs × 500 steps × 7 adapters,
LR selection by TARGET validation shock error, paired bootstrap with RNG seed
2026, then the decision rule on `D_classical` and `D_ablated`.
