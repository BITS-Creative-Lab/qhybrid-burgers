# 2026-12-28 prady-laptop - issue #123: Draft methods and results sections for the project report (prady-laptop)

- worker: prady-laptop (Windows, GPU: NVIDIA GeForce RTX 4060 Laptop GPU)
- base: main @ ec6b567
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 12.7 min
- python: 3.12.12

## Agent output (tail)

```
already up to date (branch `task/123-prady-laptop`).
- `python -m unittest discover tests` — **195 ran, 0 failed, 0 errors, 2 skipped** (2 pre-existing Linux-only RLIMIT_AS skips on Windows).
- Read all required sources: AGENTS.md, TASK.md, docs/proposal.md, docs/schedule.md, experiment/PREREGISTRATION.md, experiment/PREREGISTRATION_ADDENDUM_1.md, docs/NOISE_TEST_PLAN.md, results/exp/real/analysis.json, and all 29 results/REPORT_*.md files.

**Deliverables (new files only; no existing tracked file modified — `git diff HEAD` clean):**
1. `docs/REPORT_DRAFT.md` — Methods (data, models/adapters, training protocol, seeds, LR grid, noise plan, hardware — each with source-file citation) + Results (preregistered comparisons copied verbatim from analysis.json: per-seed table, D_classical mean -0.03644 CI [-0.04049,-0.03147] below zero, D_ablated mean -0.00899 CI [-0.01721,-0.00070] below zero, decision "success"; separate Exploratory noise section clearly outside the decision rule) + Deviations/caveats (feature-map redesign post-pilot, lora_fm under-budget, mixed hardware, checkpoint regeneration diffs up to 1.94e-06, depolarizing cross-GPU differences cause untraced) + Open items needing the guide (go/no-go not made here, per instructions).
2. `results/REPORT_report_draft_prady-laptop.md` — commands run, files read, test counts, problems, Not tested section.

No hypothesis support/rejection claim made; no training, GPU use, or new statistics performed. No secrets/env vars printed.

```
