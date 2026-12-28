# 2026-12-28 adhyayan-laptop - issue #124: Fact-check docs/HARDWARE_SPEC_DRAFT.md against its source files (adhyayan-laptop)

- worker: adhyayan-laptop (Windows, GPU: none)
- base: main @ 0525588
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 15.4 min
- python: 3.12.10

## Agent output (tail)

```
ch size, GPU model, torch/CUDA, and source-file citations all MATCH.
3. **`results/noise/` does NOT not exist.** The draft claims it doesn't exist and no noise JSON records exist. In reality `results/noise/` is tracked on `main` with **781 noise records** (seeds 0-9 × shots/depolarizing/readout for `quantum_fm` and `quantum_ablated_fm`). → MISMATCH; also makes the "none of the noise conditions measured" claim false. Stale wording: draft calls `noise_channels.py` future work, but it was already fixed (task #86).
4. **Checkpoint sha256 mismatch.** Draft cites `e18705c8...` for `base_w44_m12_b3_s1200_seed0.pt`; actual file hash is `53EAEF74...`. Path and 145,465 parameter count MATCH.

**Matches verified:** `MAX_QUBITS = 14` at `models.py:34` with the exact `ValueError` message; extra JSON files are `[]`; `safety_budget_bytes` 1862270976/1850736640; simulator state/peak-estimate bytes; warmup 3 / timed 15; noise matrix numbers (240 = 3×4×10×2, copied from NOISE_TEST_PLAN.md); checkpoint path and parameter count; "loaded s400 instead of s1200". No worker-name or GPU-model typos detected.

**Arithmetic-derived numbers:** Only `240` (= 3×4×10×2), echoed from `docs/NOISE_TEST_PLAN.md`. Section 5 lists four quantities (500×step, 4-LR sweep, noise GPU-time envelope, safety-budget sufficiency) explicitly as *not computed* — correctly left as open questions.

**Report:** `results/REPORT_hardware_spec_check_adhyayan-laptop.md` (new file only; 17,547 bytes). No existing file was edited.

```
