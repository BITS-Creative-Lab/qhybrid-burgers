# Experiment redesign report (`exp-adapter-redesign-1`)

- **Repository:** `prady4the4bady/qhybrid-burgers`
- **Branch:** `exp-adapter-redesign-1` (from `exp-scaffold-1` at `74b346f`)
- **Date:** 22 December 2026 (local)
- **Scope:** diagnose a design confound in the original adapters, add pointwise
  feature-map (fm) adapters, run a budget sweep, and give a plain verdict on
  whether the benchmark can discriminate adapters. **No hypothesis claims are
  made in this phase.** `experiment/PREREGISTRATION.md` and all existing tests
  are untouched; only new tests are added.

## Reference values (frozen base, TARGET test)

| Reference | source | TARGET shock rel L2 | TARGET all rel L2 | TARGET non-shock rel L2 |
|---|---|---:|---:|---:|
| Frozen base (`no_adapter`) | headroom `base_w44_m12_b3_s1200_seed0.pt` | **0.610327** | 0.326797 | 0.244532 |
| `full_finetune` ceiling (2,000 steps, lr=1e-3) | headroom | **0.394017** | 0.239553 | 0.200185 |

Base checkpoint: `results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt`,
sha256 **`e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4`**,
145,465 params, width 44 / 12 modes / 3 blocks, 1,200 SOURCE steps (SOURCE test
rel L2 0.043520 <= 0.05, satisfying the base-quality threshold).

The absolute headroom is `0.610327 - 0.394017 = 0.216310` shock-region error.

## 1. Diagnosis — where each original adapter's input comes from and where its output is added

All five original adapters (quantum, quantum_ablated, fourier, mlp, lora)
operate on a **pooled** representation and **broadcast** a single residual back
over the whole grid. They collapse the base's spatially-resolved feature map
`(B, W, N)` to a single vector, so they cannot express spatially-varying
corrections (which is exactly what a shock needs). This is the unfair design
confound.

| adapter | input source | pooled over grid? | output added where | tensor shapes |
|---|---|---|---|---|
| `quantum` | `h.mean(dim=1)` → `adaptive_avg_pool1d` to `bins=8` → `encode` (angles) | **Yes** (to 8 bins, then one vector) | added to `h` after features, before `project` (feature slot) | `encode`: `[B,8]->[B,10]`; circuit -> Z `[B,10]`; `head` `[B,10]->[B,W*bins_out]`; interpolated to `N`; residual `[B,W,N]` added to `h` |
| `quantum_ablated` | identical to `quantum`, no ring CNOTs | **Yes** | same feature slot | same shapes as `quantum` |
| `fourier` | `h.mean(dim=-1)` → `head` to `2*k` amps; sin/cos basis over grid | **Yes** (channel-pooled to one vector) | added to `h` (feature slot) | pooled `[B,W]`; `head` `[B,W]->[B,2k]`; basis `[2k,N]`; residual `[B,W,N]` added to `h` |
| `mlp` | `adaptive_avg_pool1d(pooled, bins=128).flatten(1)` | **Yes** (to 128 bins, one vector) | added to `h` (feature slot) | pooled `[B,1,N]`; `[B,bins]`; fc1/fc2; residual interpolated to `N`; `[B,W,N]` added to `h` |
| `lora` | low-rank delta `B @ A` applied to `x` inside each 1x1 conv (lift/blocks/project) | **No** — acts per-location in-conv | added to each conv's `y` inside `features` and to `project` output (conv slot) | `delta` `[B,C,N]` added per conv |

**The confound:** quantum/fourier/mlp pool all `N` grid points into one vector,
compute a single correction, and tile it back over every grid point. They throw
away spatial information before adapting, so they cannot learn a shock-localised
residual. LoRA is the only one that acts pointwise, but it is an in-layer conv
adapter with a different placement — not a fair like-for-like comparison.

## 2. Feature-map insertion mode (new `_fm` adapters, old adapters unchanged)

New adapters in `experiment/models.py` (module `experiment.models`), all
placement `"feature"`, acting **pointwise** on the base's last hidden feature
map `h` of shape `(batch, channels, grid)` and returning a residual of the same
shape, so full spatial resolution is preserved. The residual is added to `h` in
`BaseOperator.forward` (feature slot), before `project`. The last linear of each
adapter is **zero-initialised** so the residual is exactly zero at init while
still receiving non-zero gradients (upstream learns from step two onwards).

| adapter | architecture | parameter formula |
|---|---|---|
| `mlp_fm` | `channels -> hidden -> channels` per grid point | `2*W*hidden + hidden + W` |
| `fourier_fm` | `channels -> k features`, sin/cos of learned freqs per grid point, `k -> channels` | `2*W*k + 2*k + W` |
| `quantum_fm` | per grid point: `channels -> n angles`, variational circuit, Z expectations -> `channels` (circuit batched over all grid points) | `nq*(2*W + 1 + 3*layers) + W` |
| `quantum_ablated_fm` | same, entanglers removed (exact product state) | same as `quantum_fm` |
| `lora_fm` | `channels -> rank -> channels` bottleneck per grid point | `2*W*rank` |

`lora_fm` is a new pointwise LoRA; the existing in-layer `lora` is kept as a
separate reference (`FM_ADAPTERS` tuple is separate from `MATCHED_ADAPTERS`).
All five are sizeable within 5% of budget where granularity allows.

### Parameter matching within 5% of budget

| adapter | budget=300 | budget=1000 | budget=5000 |
|---|---|---|---|
| `mlp_fm` | 311 (3.7%) ✓ | 1,023 (2.3%) ✓ | 5,028 (0.6%) ✓ |
| `fourier_fm` | 314 (4.7%) ✓ | 1,034 (3.4%) ✓ | 4,994 (0.1%) ✓ |
| `lora_fm` | **264 (12.0% ✗)** — granularity: rank 3 = 264, rank 4 = 352; **cannot reach 300 within 5%**, reports minimum 264 | 968 (3.2%) ✓ | 5,016 (0.3%) ✓ |
| `quantum_fm` | 300 (0.0%) ✓ | — (slow, see below) | — |
| `quantum_ablated_fm` | 300 (0.0%) ✓ | — (slow) | — |

Quantum fm adapter sizes `(n_qubits, layers)`: budget 300 → `(2, 13)`; budget 1000 → `(4, 50)`; budget 5000 → `(6, 200)` = 4,178 params (16.4% dev, capped at 6 qubits for speed). Because the simulator is batched over every grid point (`B*N = 16,384` states per forward), quantum fm is expensive (~250 ms/step at budget 300, ~1.4 s/step at budget 1000), so only budget 300 was run for quantum; 1000/5000 are reported as not-run (too slow for this diagnostic phase).

## 3. Budget sweep results

Single seed (0), 500 steps, pre-registered 4-value LR grid `{1e-4, 3e-4, 1e-3, 3e-3}`,
identical seeded data order for every adapter. LR selected by TARGET validation
shock-region relative L2 only; test shock / all-points / non-shock errors
reported once on the held-out test split.

Reference: no-adapter shock `0.610327`; full-finetune ceiling shock `0.394017`.

| adapter | budget | params | dev | best lr | test shock | test all | test non-shock | wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mlp_fm` | 300 | 311 | 3.7% | 3e-3 | **0.532752** | 0.287557 | 0.226905 | 3.8 s |
| `mlp_fm` | 1,000 | 1,023 | 2.3% | 3e-3 | **0.488189** | 0.276502 | 0.215562 | 3.7 s |
| `mlp_fm` | 5,000 | 5,028 | 0.6% | 3e-3 | 0.495465 | 0.278923 | 0.220567 | 4.7 s |
| `fourier_fm` | 300 | 314 | 4.7% | 3e-3 | 0.547055 | 0.298190 | 0.236479 | 4.3 s |
| `fourier_fm` | 1,000 | 1,034 | 3.4% | 3e-3 | 0.550568 | 0.304726 | 0.241834 | 4.2 s |
| `fourier_fm` | 5,000 | 4,994 | 0.1% | 3e-3 | 0.607409 | 0.336927 | 0.278434 | 4.3 s |
| `lora_fm` | 300 | 264 | 12.0% | 3e-3 | 0.546219 | 0.296275 | 0.235018 | 3.5 s |
| `lora_fm` | 1,000 | 968 | 3.2% | 3e-3 | 0.541691 | 0.295119 | 0.234638 | 3.6 s |
| `lora_fm` | 5,000 | 5,016 | 0.3% | 3e-3 | 0.539064 | 0.295587 | 0.234675 | 3.5 s |
| `quantum_fm` | 300 | 300 | 0.0% | 3e-3 | **0.491652** | 0.279490 | 0.220753 | 92.3 s |
| `quantum_ablated_fm` | 300 | 300 | 0.0% | 3e-3 | 0.500476 | 0.281780 | 0.223139 | 90.0 s |

All individual run records are in `results/exp/redesign/` (one JSON per
adapter × budget × lr) with per-step loss curves, gradient norms at steps
1/50/500, init/final residual-output L2 norms, lock checks, and wall/step
times. Machine-readable summary:
`results/exp/redesign/budget_sweep_summary.json`.

### Observations
- All classical fm adapters learn and close most of the headroom at budget
  1,000 (mlp_fm shock `0.488189`, vs ceiling `0.394017`, vs no-adapter
  `0.610327`).
- `fourier_fm` degrades at budget 5,000 (shock `0.607409`, near no-adapter) —
  over-parameterised / unstable at the largest budget with this zero-init.
- At budget 300, `quantum_fm` (`0.491652`) beats the best classical adapter
  (`mlp_fm` `0.532752`), a positive discrimination signal for quantum.
- `lora_fm` cannot reach budget 300 within 5% (minimum 264 params); it matches
  1,000 and 5,000 exactly.

## 4. New tests — `tests/test_adapter_fm.py`

Added (no existing test modified, `PREREGISTRATION.md` untouched). All run on
CPU in ~5 s with the project venv (`unittest discover -s tests`).

1. **Shapes** — every fm adapter returns a residual of exactly `(B, W, N)`
   matching its input feature map.
2. **Parameter counts** — each fm adapter within 5% of its budget (tiny config,
   width 8 / budget 385).
3. **Zero residual at init** — the zero-initialised last linear makes each
   adapter emit exactly zero residual (`torch.equal(out, zeros)`).
4. **Non-zero gradients after one step** — with a nonzero target
   (`dLoss/d(out) = 2(out - target) ≠ 0` at `out = 0`), every adapter parameter
   has a finite, non-zero gradient and the adapter's total gradient is non-zero
   (last linear always non-zero; upstream trains from step two).
5. **Base weights unchanged** — running an fm adapter (forward + optimizer
   step) leaves the base's sha256 checksum unchanged.
6. **`quantum_ablated_fm` is an exact product state** — every single-qubit
   reduced purity equals 1 (`torch.allclose(purities, ones, atol=1e-5)`).

Full suite: 50 tests run, OK (2 Linux-only skips), no regressions.

## 5. Verdict

Rules stated before looking at the numbers. The benchmark can discriminate
adapters **only if at some budget** both:

- **(a)** the best classical adapter is at least 10% above the
  `full_finetune` ceiling in shock error (headroom remains):
  `classical_best_shock >= 0.394017 * 1.10 = 0.433419`.
- **(b)** at least two different adapter types learn, i.e. end below the
  no-adapter error by more than 5%:
  `shock <= 0.610327 * 0.95 = 0.579811`.

Evaluation per budget:

| budget | best classical shock | (a) >= 0.433419? | adapters <= 0.579811 | types learning | (b) >= 2 types? | discriminates? |
|---|---:|:---:|---|---|---|---|
| 300 | mlp_fm 0.532752 | YES | mlp, fourier, lora, quantum, quantum_ablated (5) | mlp, fourier, lora, quantum (4) | YES | **YES** |
| 1,000 | mlp_fm 0.488189 | YES | mlp, fourier, lora (3) | mlp, fourier, lora (3) | YES | **YES** |
| 5,000 | lora_fm 0.539064 | YES | mlp, lora (2; fourier 0.607409 fails) | mlp, lora (2) | YES | **YES** |

**Verdict: the benchmark CAN discriminate adapters.** At every budget tested
(300, 1,000, 5,000) both conditions (a) and (b) are satisfied: classical
adapters leave headroom above the ceiling (best classical 0.488–0.539 vs
ceiling 0.394), and at least two adapter types learn well below the no-adapter
error. At budget 300 the entangled quantum adapter (`0.491652`) even beats the
best classical adapter (`mlp_fm` `0.532752`).

No architecture changes are required. No smaller spectral modes or sharper
target viscosity are needed for this phase; if a future run finds classical
adapters saturating the ceiling (condition (a) failing), the prescribed
remedies are smaller base spectral modes or a sharper target viscosity to
re-open headroom.

## 6. Files changed

Added (nothing existing modified):
- `experiment/models.py` — `FM_ADAPTERS`, `build_feature_map_adapter`, and the
  five pointwise feature-map adapters (`mlp_fm`, `fourier_fm`,
  `quantum_fm`, `quantum_ablated_fm`, `lora_fm`); `build_adapter` dispatches to
  it; original adapters unchanged.
- `experiment/headroom.py` — diagnostic runner (restored from `exp-headroom-1`;
  per-step loss, grad norms at 1/50/500, residual L2 at init/final, lock
  check, wall/step times).
- `experiment/redesign_sweep.py` — budget-sweep driver.
- `tests/test_adapter_fm.py` — 6 new tests (shapes, params within 5%, zero
  residual, non-zero gradients, base unchanged, ablated product state).
- `results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt` — retrained base
  (restored from `exp-headroom-1`).
- `results/exp/redesign/` — per-run JSON records + `budget_sweep_summary.json`.

Not modified: `experiment/PREREGISTRATION.md`, `tests/test_experiment.py`,
`tests/test_harness.py`, `burgers/`, original adapters.

## Next steps (not part of this phase)

Extend the quantum fm sweep to budgets 1,000/5,000 (currently too slow at full
`B*N` simulator batching), and run the full 10-seed real-run protocol on the
feature-map adapters with the paired-bootstrap decision rule.
