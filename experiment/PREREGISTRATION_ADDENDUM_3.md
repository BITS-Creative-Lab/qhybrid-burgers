# Pre-registration addendum 3: confirmatory run for the 20 March 2027 review

**Status: PROPOSED.** Not in force until both guides sign the sign-off section at the end. No confirmatory seed may run before then.

Date: 2026-12-31. `experiment/PREREGISTRATION.md` and Addenda 1 and 2 are unchanged and still govern everything not listed here.

## Disclosure

This addendum was written after seeing the seeds 0..9 real-run results in `results/exp/real/analysis.json`. It does not change those results or the record in `docs/GO_NOGO_DECISION.md`. It defines a separate confirmatory test on new seeds and new test data. The 20 March go/no-go is decided by this test only.

## Why a confirmatory run is needed

The seeds 0..9 result meets the Addendum 1 rule, but four things make it too weak to decide on:

1. **Ablated-control margin is fragile.** `D_ablated` mean -0.00899, 95% CI [-0.01721, -0.00070]. A one-sample t-test on the same 10 differences gives t = -2.02 (p about 0.07, two-sided).
2. **Seed 0 was seen before the redesign** (Addendum 1 disclosure). Without seed 0, the `D_ablated` CI is [-0.0179, +0.0003] and includes zero.
3. **The learning-rate grid is too narrow.** 49 of 50 adapter runs chose 3e-3, the largest value in the grid, so every adapter may be under-trained at 500 steps.
4. **Seeds 0..4 and 5..9 ran on different GPUs and torch versions** (RTX 4060 / torch 2.6.0 and RTX 5050 / torch 2.14.1).

On the checkpoint hash: `BASE_CHECKPOINT_SHA256` (`e18705c8...`) is computed by `_sha256_module`, a hash over the loaded state-dict tensors, while `53eaef74...` is the sha256 of the `.pt` file's bytes. These are different quantities, which explains why the two values differ (`results/REPORT_module_hash_prady-laptop.md`, PR #154, run with torch 2.6.0 on CPU and GPU; `results/REPORT_checkpoint_hash_trace_prady-laptop.md`, PR #152). Why `e18705c8...` was registered rather than the file hash is still not established.

## Fixed before any confirmatory run

| Item | Confirmatory rule |
|---|---|
| Adapters | `quantum_fm`, `quantum_ablated_fm`, `lora_fm`, `fourier_fm`, `mlp_fm`, plus the `no_adapter` reference. Architecture and 300-parameter budget exactly as in Addendum 1. No adapter-specific change of any kind. |
| Base | `results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt`: state-dict hash `e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4`, file hash `53eaef74dd9352373514d0386d35acf9cfa3ac6f856b33ca445d40cc8c4ec77b`. Both are checked before and after every run. |
| Seeds | 10..19 only. Seeds 0..9 are never reused for the decision. |
| Train and validation data | Unchanged: TARGET train (128, split seed 201) and validation (32, split seed 202). |
| Test data | A new TARGET test split, `confirm_test`: 256 samples, split seed 204, generated once and cached. It is never evaluated before the confirmatory runs. The old test split (seed 203) is reported as secondary only. |
| Learning rate | Grid {1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2} for every adapter, selected per adapter and seed on validation shock-region relative L2. |
| Training steps | Grid {500, 2000} for every adapter, selected jointly with the learning rate on validation. |
| Hardware | All 60 confirmatory records (5 adapters plus `no_adapter`, 10 seeds) on one machine, one GPU, one torch/CUDA/Python version, recorded in every record. |
| Metric | Shock-region relative L2 on `confirm_test`, as defined in PREREGISTRATION.md. |

## Decision rule (thresholds PROPOSED, for the guides to confirm)

With `q`, `a` and `c` the per-seed shock-region relative L2 of `quantum_fm`, `quantum_ablated_fm` and the best classical adapter, where `c(seed) = min(lora_fm, fourier_fm, mlp_fm)(seed)`:

- `D_classical(seed) = q - c`
- `D_ablated(seed) = q - a`
- `Gain = 1 - mean(q) / mean(c)`

**GO** if and only if all of these hold:

1. The 95% paired-bootstrap CI for mean `D_classical` lies strictly below zero (10,000 resamples over seeds, RNG seed 2026, as in Addendum 1).
2. `Gain >= 0.10`. The 10% bar is the GO bar. The guides may change it only when they sign, before any confirmatory run. `Gain` is always reported against both 0.05 and 0.10.
3. The 95% paired-bootstrap CI for mean `D_ablated` lies strictly below zero, **and** a one-sample t-test of `D_ablated` against zero gives two-sided p < 0.05.
4. All 60 confirmatory records exist, every base check passed, and no seed was dropped or rerun after its test evaluation.

**NO-GO** if check 4 holds and any of checks 1 to 3 fails.

**INCONCLUSIVE** if check 4 fails, or the hardware or software changed partway through. The guides then choose between finishing the missing runs and treating the result as NO-GO.

Two cases are written down now so they cannot be argued later:

- **Weak signal:** checks 1 and 3 hold but `Gain` is between 0.05 and 0.10. This counts as NO-GO. It is reported as a weak signal, and a narrow follow-up happens only if the guides ask for one. The 0.05 to 0.10 tier is always reported.
- **No entanglement effect:** checks 1 and 2 hold but check 3 fails. This counts as NO-GO. The result is reported as "a 300-parameter circuit adapter beats these classical adapters, but entanglement is not shown to matter".

Seeds 0..9 for comparison: `Gain` = 0.068, `D_ablated` p about 0.07. Under this rule they would be NO-GO, because checks 2 and 3 fail. They are not the weak-signal case, which needs check 3 to hold.

## Rules for worker agents

These thresholds are decision criteria, not targets to optimise.

1. After both guides sign, no agent may change the adapters, budget, metric, splits, seeds, learning-rate or step grids, decision rule or analysis code used for the decision. A proposed change is a new exploratory study, which cannot affect the decision.
2. No agent reads, prints or reports `confirm_test` metrics for any seed until all 60 confirmatory records are written.
3. A run that crashes before its test evaluation may be rerun once, and the crash is logged in the report. A run that finished is never rerun.
4. The decision is computed only by `experiment/analyze_confirm.py` at a pinned git SHA recorded in this file, never by hand.
5. Each report states the numbers and what was not tested. No report claims the hypothesis is confirmed.

## Implementation tasks (each a separate issue, done and merged before sign-off)

1. **Checkpoint hash.** PR #154 did this on one machine with torch 2.6.0. On the machine used for the confirmatory run, load the base file, compute `_sha256_module` and the file sha256, and confirm they match the two hashes above. Report the machine, torch version and result, and change no code.
2. **Confirm split.** Add the `confirm_test` split (256 samples, seed 204) to `experiment/data.py` as a new entry. Do not change existing splits. Add a test that it does not overlap the existing splits. Generate nothing on `confirm_test` beyond the cache.
3. **Grids.** Add `--lrs` and `--steps-grid` options to `experiment/real_run.py`. The defaults stay as they are today, so the seeds 0..9 behaviour is unchanged. Add tests.
4. **Analysis.** Write `experiment/analyze_confirm.py`, implementing checks 1 to 4 exactly as written, with a test on synthetic records covering GO, NO-GO, weak signal, no entanglement effect and INCONCLUSIVE. Numpy and the standard library only. If the t-test needs scipy, compute the Student t distribution in code and test it against known values.
5. **Pin.** Record the git SHA of tasks 2 to 4 in this file. Then both guides sign.
6. **Run.** Seeds 10..19, all adapters plus `no_adapter`, on one machine, with `--lrs 1e-4 3e-4 1e-3 3e-3 1e-2 3e-2 --steps-grid 500 2000`, evaluated on `confirm_test`.
7. **Decide.** Run `experiment/analyze_confirm.py` once and write `results/REPORT_confirm_<worker>.md`.

## Sign-off

Pinned code SHA: ____________

| Name | Role | Decision on thresholds (Gain bar 0.10 or 0.05) | Date | Signature or mail reference |
|---|---|---|---|---|
| Dr. J. Angel Arul Jothi | Guide | | | |
| Dr. Tamizharasan Periyasamy | Guide | | | |
| Pradyun Kumar Sinha | Lead | | | |
