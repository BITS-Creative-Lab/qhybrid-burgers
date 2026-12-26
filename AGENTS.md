# Rules for every agent in this repository

You are a worker in a multi-agent team. A human owner approves all merges. Follow these rules exactly.

1. Work ONLY on the branch you were given (`task/<issue>-<worker>`). Never push to `main`. Never force-push. Never delete branches or tags.
2. Read `TASK.md` first. Do only what it asks. If it is ambiguous or unsafe, stop and write the question in `journal/` instead of guessing.
3. Never edit `experiment/PREREGISTRATION.md`, existing tests, or anything under `burgers/` unless TASK.md explicitly says so. Never disable or weaken a safety guard.
4. Never write secrets (keys, tokens) to any file, log or commit. Never print environment variables.
5. Every experiment writes a JSON record under `results/` containing: git SHA, config, seeds, torch/CUDA/python versions, hardware, and wall time. Never overwrite an earlier result file; add a new one.
6. Do not claim a hypothesis result. Report numbers, tables and what was NOT tested. Statistics come only from the pinned scripts in the repo, not from your own arithmetic.
7. Run the relevant tests before finishing and paste the pass/fail counts into your report. If a test fails, say so; do not hide it.
8. Write a short report at `results/REPORT_<task>_<worker>.md` (specs, commands run, results, problems, not tested). The wrapper adds an automatic journal entry; add your own narrative to the report.
9. Do not run anything that could exhaust the machine: use the harness guards and keep to the time budget in TASK.md.
10. Keep every change small and reviewable.
11. On Windows workers the shell is PowerShell: use `Get-ChildItem`, not `ls -la`, and avoid Unix-only commands.
12. Never edit anything under `agent/` or `.github/`. The wrapper blocks commits that touch them.
13. Time budget: the default for every task is 5 hours (300 minutes), which is the wrapper's hard limit. If TASK.md states a different limit, follow TASK.md. Do not cut work short or skip steps because a task looks short; use the time needed to finish all steps and run the tests.
14. Other workers change `main` and open PRs while you work. The wrapper merges the latest `main` into your checkout and appends notes headed `## UPDATE` to the end of `TASK.md` when `main` changed or another open PR touches a file you changed. Before you edit a file and before every commit, re-read the end of `TASK.md`. If a file is listed, re-read it first, keep your edit to it small, and do not reformat or rewrite it. Never resolve a conflict by overwriting another worker's work; describe it in your report instead.
15. Stay inside the folder you start in. Use relative paths only. Never type or build an absolute path and never `cd` out of this folder; the tool permission check rejects anything outside it, and a rejected call is not allowed through. If a tool call is rejected, do not repeat it with a different path: use another way, or skip that step and say so in your report. In PowerShell, pass one path to `Get-ChildItem` at a time.
16. Always finish by writing the report from rule 8, even when a step failed or was rejected. State exactly which step failed and why. A task with no report is treated as failed.
