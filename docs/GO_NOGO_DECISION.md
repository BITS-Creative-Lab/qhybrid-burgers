# Go/no-go decision

**Decision: GO (exploratory).** Continue to the large-model stage (weeks 8-11 of `docs/schedule.md`).

## Rule and result

Rule (`docs/proposal.md`, `experiment/PREREGISTRATION.md`, `experiment/PREREGISTRATION_ADDENDUM_1.md`): continue only if both paired-bootstrap 95% CIs (10,000 resamples, RNG seed 2026, 10 seeds) are strictly below zero.

Result (`results/exp/real/analysis.json`, `decision: success`):

- `D_classical`: mean -0.03644; 95% CI [-0.04049, -0.03147]
- `D_ablated`: mean -0.00899; 95% CI [-0.01721, -0.00070]

The rule is met.

## Decision record

- Decision made by: Pradyun Kumar Sinha
- Date: 2026-12-30
- Form of approval: approved on GitHub (this pull request)
- Recorded by: Pradyun Kumar Sinha

Guides: their names and the form of their approval are not recorded here. As reported by the team, the guides asked the team to continue to investigate the approach further. The approval is to continue the work, not a finding that the hypothesis is confirmed.

## What this decision does not claim

- Only simulated (GPU statevector) results; no quantum hardware run.
- All adapters have about 50% shock-region relative L2 error; the quantum adapter's gain is small in absolute terms (about 0.50 versus about 0.54 for the best classical adapter).
- The margin against the entanglement-ablated control is small, and the ablated control is better in seeds 1 and 9.
- Seeds 0-4 and 5-9 ran on different GPUs and software versions.
- The adapter design changed after the seed-0 pilot (Addendum 1).

## Open items

- Checkpoint hash: Addendum 1 records `e18705c8...`; the file `results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt` computes to `53eaef74...`. Cause not found.
- Post-pilot redesign (Addendum 1): accepted by Pradyun Kumar Sinha on 2026-12-30. Explicit acceptance by the guides is not recorded here.
- Cause of depolarizing differences across GPUs with the same noise seed: untraced.
- Large-model stage: parameter budget and package installation to be decided; VRAM figures in `results/` are estimates.
