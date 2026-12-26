# 2026-12-26 prady-laptop - issue #69: Design note: noise tests for the quantum adapter

- worker: prady-laptop (Windows, GPU: NVIDIA GeForce RTX 4060 Laptop GPU)
- base: main @ c7bdb68
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 3.0 min
- python: 3.12.12

## Agent output (tail)

```
ts, readout bit-flip) and `StatevectorSimulator.run:383` layer loop (depolarizing via stochastic Pauli after each gate/CNOT layer); both `QuantumAdapter.forward:523` and `_QuantumFeatureMapBase.forward:737` pass through these.
2. **real_run.py does not save adapter weights** — `run_adapter:201` calls the sweep with `save=False` and `_write_record:163` writes JSON only; persisting `adapter.state_dict()` under a new `results/exp/real/checkpoints/` dir is what would be needed (not implemented).
3. **Test matrix** — shots {64,256,1024,4096}, depolarizing/readout p {0,1e-3,1e-2,5e-2}, seeds 0..9, metric `shock_relative_l2` via `experiment/metrics.py:all_errors:91`. GPU estimate from `results/exp/quantum_resource_sweep_prady-laptop.json` (~26 s per 500-step run on the RTX 4060 Laptop); feature-map config (budget 300, n_qubits≤6) per-step time marked unknown.
4. **File layout** — new `experiment/noise_eval.py`, `experiment/noise_channels.py`, `tests/test_noise_eval.py`, `results/noise/`; no existing file strictly requires change.
5. **Risks/open questions** — pure statevector can't do exact depolarizing (density matrix needed), shot-vs-readout confounding, evaluation-only noise vs noise-aware training, missing saved weights.
6. **Statement** — noise results are exploratory and outside the preregistered decision rule.

No tests were run and nothing existing was modified (design-only task). `git status` shows only `docs/NOISE_TEST_PLAN.md` untracked. Not committed, per instructions.

```
