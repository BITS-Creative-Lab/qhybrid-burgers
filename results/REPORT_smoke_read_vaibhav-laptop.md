# Report: smoke test — read and explain `agent/supervisor.py`

Task: #95, worker: vaibhav-laptop. Read-only task; no training, no GPU use. No existing files were edited; only this report was created.

## Commands run

- `python -m unittest tests/test_supervisor_relaunch_rollback.py -v` — 3 tests ran, 3 passed, 0 failed.
- `git rev-parse HEAD` not run (report contains no experiment JSON; rule 5 JSON-record requirement applies to experiments, not this read-only smoke test).

## Files read

- `agent/supervisor.py` (178 lines) — full file read, line numbers cited below.
- `tests/test_supervisor_relaunch_rollback.py` (21 lines) — full file read.

## Answers (citing `agent/supervisor.py`)

**1. What does the supervisor do when main changes only files outside `agent/`?**

It fast-forwards the checkout to `origin/main` without restarting anything.
- `needs_restart(upd["files"])` returns `False` because no changed file starts with `agent/` (lines 30–36), so the branch at lines 141–144 is taken: `apply_update(ROOT)` fast-forwards the checkout and the log says `"pulled ... (no agent code changed, no restart)"` (line 142). The docstring (lines 5–8) states the same: changes outside `agent/` (results, docs, AGENTS.md) → fast-forward the checkout, no restart. Tasks clone main fresh anyway.

**2. What does it do when main changes a file inside `agent/`, and what must be true before it restarts the daemon?**

It stops the daemon, fast-forwards the checkout, and starts the daemon again — but only after the roster shows this worker idle, checked twice 10 s apart.
- Lines 145–158: when `needs_restart(upd["files"])` is true, it checks `status() != "idle"` at line 146, then `time.sleep(10)` and checks again at line 148; only if both checks pass does it `stop_child(child)` (line 152), `apply_update(ROOT)` (line 154), and start a new child (lines 169–170).
- Precondition (line 146–148 / docstring lines 7–8): the worker must be idle in the roster, verified twice with 10 s between checks. A task or test run in progress is never interrupted.

**3. Which files are in `SELF_FILES`, and what happens when one of them changes?**

`SELF_FILES = {"agent/supervisor.py", "agent/agentd.py", "agent/ghapi.py"}` (line 22) — the code files the running supervisor process itself imports/runs.
- `needs_self_restart(upd["files"])` (lines 39–41) becomes true, so at lines 158–168 the supervisor relaunches itself with `subprocess.call([sys.executable, ..., __file__, ...])` (line 161), then waits for the new copy. If the new copy exits with an error within `SELF_EARLY_DEATH` (300 s), `rollback_needed` is true (line 162), so it rolls the checkout back to `upd["head"]` via `git reset --hard` (line 163), adds the remote to `skip` (line 165), and carries on running the old code (line 167 log). If the new copy is healthy, `sys.exit(rc)` hands over to it (line 162).

**4. What are `EARLY_DEATH` and `SELF_EARLY_DEATH`, and what does each trigger?**

- `EARLY_DEATH = 90` (line 23), in seconds. Triggered at line 125: if the daemon exits within 90 s of an update (`time.time() - last_update["t"] < EARLY_DEATH`), the checkout is rolled back to `last_update["prev"]` and that commit of main is skipped (lines 126–128). Also used at line 131 to count repeated early crashes.
- `SELF_EARLY_DEATH = 300` (line 24), in seconds. Used by `rollback_needed` (lines 44–46): a relaunched supervisor that exits with an error after living less than 300 s triggers a rollback. Referenced at lines 162 and 166.

**5. When does the supervisor stop itself?**

- When the daemon keeps crashing at start: after an early-lived crash, `crashes` is incremented (line 131) and when `crashes >= 5`, `sys.exit("daemon keeps crashing at start; stopping the supervisor")` (line 132).
- On `KeyboardInterrupt`: line 171–172 logs "stopping" and stops the child.
- After a healthy self-relaunch: `sys.exit(rc)` at line 162 when `rollback_needed` is false, so the old supervisor process exits and the new copy runs.

## Unit tests for `rollback_needed`

File: `tests/test_supervisor_relaunch_rollback.py`, class `RollbackNeededTests` (line 7), 3 test methods, all passing:

- `test_early_error_rolls_back` (line 8): asserts `rollback_needed(1, 5)` is True (nonzero exit, lived 5 s < 300 s) and `rollback_needed(-1, SELF_EARLY_DEATH - 1)` is True (negative/abnormal exit, lived just under 300 s). So any nonzero exit code soon after start means rollback needed.
- `test_clean_exit_does_not` (line 12): asserts `rollback_needed(0, 5)` is False — exit code 0 never triggers rollback even if lived only 5 s.
- `test_late_error_does_not` (line 15): asserts `rollback_needed(1, SELF_EARLY_DEATH)` is False (lived exactly 300 s, not less) and `rollback_needed(1, 3600)` is False — an error after `SELF_EARLY_DEATH` does not trigger rollback.

Test run result: `Ran 3 tests in 0.000s — OK` (3 passed, 0 failed).

## Problems

None. The file is small and self-contained; all answers are directly readable with line citations, and all unit tests pass.

## Not tested

- Runtime behavior of the supervisor loop (`run()` at lines 106–173): not executed, since it requires a GitHub token, network access to origin/main, a roster issue, and a running daemon (line 112 exits without a token).
- `git`-level fast-forward/reset behavior (`apply_update`, `git reset --hard`) was not exercised.
- No experiment was run, so no JSON record under `results/` was written (rule 5 applies to experiments; this is a read-only smoke test).
- Nothing under `burgers/`, `experiment/PREREGISTRATION.md`, `agent/`, or `.github/` was edited (rules 3, 12); no existing file was modified (task rule: create new files only).
