# Pre-registration addendum 2: noise-mitigation study (exploratory)

Date: 2026-12-30. Written before any mitigation arm below has been run. `experiment/PREREGISTRATION.md` and `experiment/PREREGISTRATION_ADDENDUM_1.md` are unchanged and still govern everything not listed here.

## Status and disclosure

This study is exploratory and sits outside the decision rule. Its results cannot change the go/no-go decision or the result recorded in `results/exp/real/analysis.json`.

Disclosure: the study was designed after seeing the noise results in `results/REPORT_noise_run_*_laptop.md` and `docs/NOISE_RESULTS_COMBINED.md`. Those results showed that shot noise and readout error barely change `quantum_fm` shock-region error, while depolarizing noise does (mean 0.5007 noiseless, 0.5128 at p = 1e-3, 0.6035 at p = 1e-2, 0.8308 at p = 5e-2, from `results/REPORT_noise_run_prady-laptop.md`). The study therefore targets depolarizing noise only. The choice of arms below was made from the literature and from that observation, not from any run of the arms.

## Question

Can the loss of accuracy caused by simulated depolarizing noise be reduced, and does the quantum adapter keep its advantage over the best classical adapter under that noise?

## Noise model

The stochastic-Pauli approximation already used in the noise tests (`experiment/models.py:StatevectorSimulator.run`, `docs/NOISE_TEST_PLAN.md` section 1): after each gate layer, each qubit receives X, Y or Z with probability p/3 each, identity otherwise. This is not a true depolarizing channel and the study makes no claim about real hardware.

Evaluation noise strengths p_eval: {0, 1e-3, 3e-3, 1e-2, 5e-2}. Each evaluation averages R = 5 independent noise draws with fixed noise seeds derived from (seed, p_eval, draw index). The same R and noise seeds are used for every arm.

## Arms

All arms use the `quantum_fm` adapter family at the Addendum 1 budget (300 trainable parameters) unless stated, the same data, regimes, splits, seeds 0..9, 500 steps, batch size 16, Adam with no weight decay, and the same 4-value learning-rate grid {1e-4, 3e-4, 1e-3, 3e-3}.

- **A0 baseline.** The existing `quantum_fm` trained without noise, re-evaluated under the harness above with R = 5 draws.
- **A1a noise-aware training, p_train = 1e-3.** Same architecture, trained with the stochastic-Pauli noise at p_train = 1e-3 in the training forward pass. The learning rate is selected per seed on TARGET validation shock-region relative L2 evaluated under the same p_train.
- **A1b noise-aware training, p_train = 1e-2.** As A1a with p_train = 1e-2.
- **A2 shallower circuit.** Trained without noise, with one fewer variational layer than the primary `quantum_fm` configuration (the worker reads the primary layer count from `experiment/models.py` and records it). If the primary configuration already has one layer, A2 instead removes one qubit. The width is adjusted so the trainable parameter count is within 5% of 300 where possible; the actual count is reported.
- **A3 output rescaling (simulation-only).** The trained A0 weights, with the measured Z expectations multiplied by a single scalar per p_eval before the linear head. The scalar is the least-squares factor mapping noisy to noiseless Z expectations on the TARGET validation split. It uses noiseless reference values that real hardware would not have, so A3 is an upper bound on what rescaling could do in simulation, not a hardware method.

## Primary quantities

For each arm and seed, with E(arm, seed, p) the mean over R draws of the shock-region relative L2 on TARGET test (test split used once per arm, seed and p_eval, never for tuning):

- `Degradation(arm, seed) = E(arm, seed, 1e-2) - E(arm, seed, 0)`.
- `Gain(arm, seed) = Degradation(arm, seed) - Degradation(A0, seed)`. Negative means the arm loses less accuracy to noise than the baseline.
- `Margin(arm, seed) = E(arm, seed, 1e-2) - min(lora_fm, fourier_fm, mlp_fm)(seed)` using the noiseless real-run values in `results/exp/real/analysis.json`. Negative means the arm still beats the best classical adapter at p = 1e-2.

Secondary quantities, reported for all p_eval: the same three quantities at each p_eval, `E(arm, seed, 0)` (the cost of robustness in the noiseless case), and the parameter count of each arm.

## Analysis

Paired bootstrap 95% percentile CI for the mean of `Gain` and of `Margin` per arm, 10,000 resamples over seeds, RNG seed 2026. The analysis is computed by a pinned script in the repository, never by hand. Results are descriptive: no arm is declared a success on a threshold, no arm is dropped, and all arms are reported including those that do not help. No change of metric, seeds, arms or noise grid after the first arm is run.

## What this study does not claim

- Nothing about real quantum hardware, whose noise is not depolarizing.
- Nothing about the primary hypothesis or the go/no-go decision.
- A3 is not a hardware-applicable mitigation.
- Error-mitigation sampling cost grows exponentially with circuit depth, so shallow-circuit results do not extrapolate to deeper circuits.

## Execution

Each arm's seeds 0..9 run on one machine; the machine, GPU, torch, CUDA and Python versions are recorded in every record along with git SHA, config and seed. GPU runs are not bit-identical across machines and this is accepted. New code goes in new files only. Trained weights for every arm and seed are persisted. The frozen base checkpoint is checksum-verified before and after every run; the hash disagreement recorded in `docs/GO_NOGO_DECISION.md` (if merged) applies to this study too, and every record states which hash the verification used.
