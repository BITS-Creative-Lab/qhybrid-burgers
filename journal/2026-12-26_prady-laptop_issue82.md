# 2026-12-26 prady-laptop - issue #82: Noise primitives for the quantum simulator, with tests

- worker: prady-laptop (Windows, GPU: NVIDIA GeForce RTX 4060 Laptop GPU)
- base: main @ fc370ab
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 9.5 min
- python: 3.12.12

## Agent output (tail)

```
results/REPORT_noise_channels_prady-laptop.md
Wrote file successfully.

Full suite: 177 tests, OK (skipped=2) — 168 baseline + 9 new, no regressions. Now writing the report.
Done. Summary of what was completed:

- **`experiment/noise_channels.py`** (new): three CPU-torch noise primitives wrapping the simulator externally, each taking explicit args and a `torch.Generator`:
  - `shot_noise_expectations(probs, signs, shots, generator)` — empirical Pauli-Z expectations from `shots` sampled bitstrings per batch element
  - `readout_bitflip(probs, p, generator)` — exact pushforward through independent per-bit flips (systematic bias, distinct from shot noise)
  - `stochastic_depolarizing(state, p, generator)` — X/Y/Z each with p/3 per qubit; docstring states it is an approximation of the true depolarizing channel, not the channel itself; preserves state norm
- **`tests/test_noise_channels.py`** (new): 9 CPU-only tests — large shots approach exact expectation within a stated bound, same seed ⇒ same result, p=0 readout/depolarizing leave input unchanged, readout p=1 negates expectations, depolarizing keeps norm 1, invalid strengths/shots raise `ValueError`
- `experiment/models.py` untouched; no eval harness, no weight saving, no training, no GPU

**Test results:** baseline 168 tests OK (skipped=2); after the change 177 tests OK (skipped=2) — all 9 new tests pass, no regressions.

**Report:** `results/REPORT_noise_channels_prady-laptop.md` written. No commit made (not requested).

```
