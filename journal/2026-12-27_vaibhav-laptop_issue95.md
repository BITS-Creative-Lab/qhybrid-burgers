# 2026-12-27 vaibhav-laptop - issue #95: Smoke test: read and explain agent/supervisor.py (vaibhav-laptop)

- worker: vaibhav-laptop (Windows, GPU: NVIDIA GeForce RTX 5050 Laptop GPU)
- base: main @ 2f60bec
- models tried: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- finished with: nvidia/nvidia/nemotron-3.5-super-vl-120b-a12b
- wall time: 1.2 min
- python: 3.12.10

## Agent output (tail)

```
checked twice 10 s apart (lines 146–148), then `stop_child`, `apply_update`, and restart the daemon (lines 152–154, 169–170). An in-progress task/test is never interrupted.
3. **`SELF_FILES`** = `{"agent/supervisor.py", "agent/agentd.py", "agent/ghapi.py"}` (line 22). If one changes, the supervisor relaunches itself (line 161); if the new copy errors within 300 s, it rolls back to `upd["head"]`, skips that commit, and keeps running the old code (lines 162–167).
4. **`EARLY_DEATH = 90`** (line 23) — daemon dying within 90 s of an update triggers checkout rollback + skip that commit (lines 125–128). **`SELF_EARLY_DEATH = 300`** (line 24) — defines "soon after start" for a relaunched supervisor in `rollback_needed` (lines 44–46).
5. **Supervisor stops itself** when the daemon crashes at start 5+ times (line 132), on `KeyboardInterrupt` (line 171), or after a healthy self-relaunch via `sys.exit(rc)` (line 162).

## Tests

`tests/test_supervisor_relaunch_rollback.py`, class `RollbackNeededTests` — 3 tests, all passing:
- `test_early_error_rolls_back`: nonzero exit + lived < 300 s → True
- `test_clean_exit_does_not`: exit code 0 → False
- `test_late_error_does_not`: lived ≥ 300 s → False

Command: `python -m unittest tests/test_supervisor_relaunch_rollback.py -v` → `Ran 3 tests in 0.000s — OK`.

No problems encountered; nothing under `burgers/`, `agent/`, `.github/`, or `experiment/PREREGISTRATION.md` was touched, and no experiment JSON record was needed since this was read-only.

```
