# 2026-12-24 vaibhav-laptop - issue #40: Build experiment/analyze.py (paired bootstrap, part 2 of 2)

- worker: vaibhav-laptop (Windows, GPU: NVIDIA GeForce RTX 5050 Laptop GPU)
- base: main @ d3b8c87
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 10.5 min
- python: 3.12.10

## Agent output (tail)

```
quantum_ablated_fm`, plus sensitivity `D_classical` using `min(fourier_fm, mlp_fm)` only
- Paired bootstrap over seeds: 10,000 resamples, `default_rng(2026)`, 95% percentile CI (same resampled indices for all differences, so it stays paired)
- Decision: success iff both `D_classical` and `D_ablated` CIs lie strictly below zero, otherwise negative result; sensitivity CI reported only
- Refuses <10 seeds unless `--allow-partial`, which labels output `EXPLORATORY` and prints no decision
- Writes JSON with per-seed values, means, CIs, per-seed hardware fields, git SHA, and decision; prints a short table

**`tests/test_analyze.py`** — 8 CPU-only tests on synthetic known-answer JSONs: success, clear negative result, mixed signs (negative via AND rule), determinism on repeat, <10-seed refusal, `--allow-partial` EXPLORATORY labelling, missing-file error, git SHA/bootstrap config in output.

**`results/REPORT_analyze_vaibhav-laptop.md`** — specs, commands, results, what was not tested.

## Verification
- `python -m unittest tests.test_analyze` — 8 passed
- `python -m unittest discover tests` — **101 tests ran, 0 failed, 2 skipped** (pre-existing environment skips)

No hypothesis claims made; the seeded bootstrap is deterministic (repeat runs produce byte-identical output, verified by test). No training was run and `experiment/real_run.py` was not created (that's task #39). All AGENTS.md rules followed (branch only, no edits to protected paths, small reviewable diff, report written).

```
