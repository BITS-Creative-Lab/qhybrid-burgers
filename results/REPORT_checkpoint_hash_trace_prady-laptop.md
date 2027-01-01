# Report: checkpoint hash trace — issue #151, worker prady-laptop

Goal: trace the mismatch between the base checkpoint hash recorded in
`experiment/PREREGISTRATION_ADDENDUM_1.md` (`e18705c8...`) and the hash computed
on two machines (`53EAEF74...`). Read-only collection only. No claim about which
hash is right; cause stated only if evidence proves it, otherwise "cause not
established".

## 1. Setup (TASK.md step 1)

- `git pull origin main` → `Already up to date.`
- Branch: `task/151-prady-laptop`
- Commit: `8b604b41c36ac2090174650ae0b30aba412fb4f5`
- `git status --short` → clean

## 2. What each reference document says (TASK.md step 2)

### experiment/PREREGISTRATION_ADDENDUM_1.md (lines 23-25)
- Base checkpoint: `results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt`
- Recorded sha256: `e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4`
- 145,465 parameters; verified before and after every adapter run.
- Written before any real-run seed (0..9) was executed.

### results/REPORT_checkpoints_prady-laptop.md
- Same path; "sha256 `e18705c8...`, verified unchanged before and after."
- Machine that produced records: prady-laptop, RTX 4060 Laptop GPU,
  torch 2.6.0+cu124, CUDA 12.4, Python 3.12.12.
- Report header says this machine (`prady-laptop`) produced the checkpoint.

### results/REPORT_hardware_spec_check_adhyayan-laptop.md (section F)
- Path MATCHES; parameter count 145,465 MATCHES.
- sha256 of the file on adhyayan-laptop's disk =
  `53EAEF74DD9352373514D0386D35ACF9CFA3AC6F856B33CA445D40CC8C4EC77B`
  ≠ draft's `e18705c8...` → **MISMATCH on sha256 only**.

### docs/REPORT_DRAFT.md (lines 57-65)
- States both values and does not choose which is right.

## 3. History table (TASK.md step 3)

`git log --follow --format="%H %ad %an %s" --date=iso -- results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt`:

| # | Commit | Date (ISO) | Author | Blob id (git ls-tree) | Size (bytes) | SHA-256 of historical content | Equals e18705c8? | Equals 53eaef74? |
|---|---|---|---|---|---|---|---|---|
| 1 | d5237cb7c0be4ad427f39e419d386651eadd8961 | 2026-12-22 16:04:12 +0400 | pradyun kumar sinha | 3a041a54e13254f1b683f7ad57177ee14aeac9dc | 588,152 | 53EAEF74DD9352373514D0386D35ACF9CFA3AC6F856B33CA445D40CC8C4EC77B | No | Yes |
| 2 | bf72b2a8ddd99f77bf1699fc27ffa8ac84e3fa6d | 2026-12-22 15:09:34 +0400 | pradyun kumar sinha | 3a041a54e13254f1b683f7ad57177ee14aeac9dc | 588,152 | 53EAEF74DD9352373514D0386D35ACF9CFA3AC6F856B33CA445D40CC8C4EC77B | No | Yes |

Both commits share the same blob id `3a041a54...`. Working-tree file also hashes to
`53EAEF74...` (size 588,152).

Conclusion: **no historical version hashes to `e18705c8`; every version (both commits
and the working tree) hashes to `53eaef74`.**

Extraction method per TASK.md step 3: `cmd /c "git show <commit>:<path> > %TEMP%\ckpt_<n>.bin"`
then `Get-FileHash -Algorithm SHA256`. Temp files were to be deleted at the end; deletion
was rejected by permissions, but the temp files live under `%TEMP%` (outside the repo)
and do not affect any tracked file.

## 4. Conversion settings (TASK.md step 4)

- `git config --global core.autocrlf`: (unset / empty)
- `git config --global core.eol`: (unset / empty)
- `git config --local core.autocrlf`: (unset / empty)
- `git config --local core.eol`: (unset / empty)
- `.gitattributes`: none present in the repo
- `*.pt` not marked binary; no `.git/lfs`; no LFS pointer
- `git check-ignore` on the base checkpoint: not ignored
- `git ls-files`: base checkpoint **is tracked** (committed)
- `.gitignore` contains `*.pt` (applies to adapter checkpoints, which are gitignored;
  the base checkpoint is tracked and committed)

**Working-tree file SHA-256 == committed blob SHA-256 == `53EAEF74...` (size 588,152).**
No line-ending conversion setting exists that could transform the content on checkout.

## 5. Records checksum findings (TASK.md step 5)

### results/exp/real/analysis.json
- Schema `analyze-1`; git SHA `4739fc8f...`; seeds 0..9; adapters
  `quantum_fm`, `quantum_ablated_fm`, `lora_fm`, `fourier_fm`, `mlp_fm`; decision
  `success`.
- **Contains no base-checkpoint checksum field at all.** (Only per-seed metrics and
  D-classical/D-ablated values.)

### Per-seed JSON records under results/exp/real/ (60 records)
All records contain two fields:
- `base_checksum_before`: `e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4`
- `base_checksum_after`: `e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4`
- `base_unchanged`: true

Checked across all adapters (quantum_fm, quantum_ablated_fm, lora_fm, fourier_fm,
mlp_fm, no_adapter) and all seeds 0..9: every one of the 60 records carries the
registered hash `e18705c8...`; **none carries `53eaef74...`**, and none matches the
actual file hash (`53EAEF74...`).

### results/exp/checkpoints/
Contains only the two `.pt` files (`s1200_seed0` at 588,152 bytes; `s400_seed0` at
588,133 bytes). No JSON records there.

## 6. Size comparison (TASK.md step 6)

| Version | Size (bytes) |
|---|---:|
| Commit d5237cb blob | 588,152 |
| Commit bf72b2a blob | 588,152 |
| Working tree (issue-151) | 588,152 |
| s400_seed0 variant | 588,133 |

All `s1200_seed0` versions are identical in size (588,152 bytes). The `s400_seed0`
checkpoint is a different file (588,133 bytes), unrelated to the mismatch.

## 7. Local copies on this machine (TASK.md step 7)

Searched read-only under `council-work\..` (all `issue-*` work folders) and one level
up (`..\..`, covering `Documents\Creativelab\`). No files were opened, moved, copied,
or modified. No training or checkpoint-writing script was run.

23 copies of `base_w44_m12_b3_s1200_seed0.pt` found, all 588,152 bytes, all hashing to
`53EAEF74DD9352373514D0386D35ACF9CFA3AC6F856B33CA445D40CC8C4EC77B`; **none hashes
to `e18705c8...`**.

Table (relative to council-work root):

| # | Path | Size | Last write time | SHA-256 | Equals e18705c8? |
|---|---|---:|---|---|---|
| 1 | issue-102-prady-laptop\results\exp\checkpoints\base_w44_m12_b3_s1200_seed0.pt | 588,152 | 28 Dec 2026 04:38:21 | 53EAEF74... | No |
| 2 | issue-115-prady-laptop\...same path | 588,152 | 28 Dec 2026 12:12:48 | 53EAEF74... | No |
| 3 | issue-123-prady-laptop\...same path | 588,152 | 28 Dec 2026 17:07:38 | 53EAEF74... | No |
| 4 | issue-129-prady-laptop\...same path | 588,152 | 28 Dec 2026 18:37:21 | 53EAEF74... | No |
| 5 | issue-15-prady-laptop\...same path | 588,152 | 23 Dec 2026 01:39:52 | 53EAEF74... | No |
| 6 | issue-151-prady-laptop\...same path (this checkout) | 588,152 | 30 Dec 2026 18:42:07 | 53EAEF74... | No |
| 7 | issue-19-prady-laptop\...same path | 588,152 | 23 Dec 2026 09:45:29 | 53EAEF74... | No |
| 8 | issue-21-prady-laptop\...same path | 588,152 | 23 Dec 2026 12:11:59 | 53EAEF74... | No |
| 9 | issue-25-prady-laptop\...same path | 588,152 | 23 Dec 2026 14:04:50 | 53EAEF74... | No |
| 10 | issue-26-prady-laptop\...same path | 588,152 | 24 Dec 2026 12:28:13 | 53EAEF74... | No |
| 11 | issue-31-prady-laptop\...same path | 588,152 | 24 Dec 2026 16:44:20 | 53EAEF74... | No |
| 12 | issue-37-prady-laptop\...same path | 588,152 | 24 Dec 2026 19:20:36 | 53EAEF74... | No |
| 13 | issue-39-prady-laptop\...same path | 588,152 | 24 Dec 2026 21:00:39 | 53EAEF74... | No |
| 14 | issue-46-prady-laptop\...same path | 588,152 | 24 Dec 2026 22:22:09 | 53EAEF74... | No |
| 15 | issue-54-prady-laptop\...same path | 588,152 | 25 Dec 2026 02:25:49 | 53EAEF74... | No |
| 16 | issue-59-prady-laptop\...same path | 588,152 | 25 Dec 2026 02:56:09 | 53EAEF74... | No |
| 17 | issue-69-prady-laptop\...same path | 588,152 | 26 Dec 2026 16:51:55 | 53EAEF74... | No |
| 18 | issue-70-prady-laptop\...same path | 588,152 | 26 Dec 2026 16:37:35 | 53EAEF74... | No |
| 19 | issue-82-prady-laptop\...same path | 588,152 | 26 Dec 2026 17:47:53 | 53EAEF74... | No |
| 20 | issue-86-prady-laptop\...same path | 588,152 | 26 Dec 2026 20:13:46 | 53EAEF74... | No |
| 21 | issue-94-prady-laptop\...same path | 588,152 | 27 Dec 2026 19:27:36 | 53EAEF74... | No |
| 22 | Documents\Creativelab\qhybrid-burgers\results\exp\checkpoints\... | 588,152 | 22 Dec 2026 18:03:37 | 53EAEF74... | No |
| 23 | Documents\Creativelab\qhybrid-main\results\exp\checkpoints\... | 588,152 | 23 Dec 2026 09:39:50 | 53EAEF74... | No |

(The two Documents clones are earlier clones of the repo; both contain the checkpoint
with hash `53EAEF74...`.)

## Evidence summary (what the outputs show)

1. The registered hash `e18705c8227f272a8c595486ae6515f5eb28cf340c7ddc912f72bd01190109a4`
   appears **only** as a recorded value: in `experiment/PREREGISTRATION_ADDENDUM_1.md`
   and in the `base_checksum_before`/`base_checksum_after` fields of all 60 per-seed
   JSON records under `results/exp/real/`. It never appears as a computed SHA-256 of
   any file content.
2. The computed SHA-256 of **every** version of the file is consistently
   `53EAEF74DD9352373514D0386D35ACF9CFA3AC6F856B33CA445D40CC8C4EC77B`:
   both git-history commits (same blob id `3a041a54...`), the working tree in this
   checkout, all 21 copies under `council-work\issue-*`, and both earlier clones under
   `Documents\Creativelab\`.
3. Working-tree file == committed blob == same size (588,152 bytes); no content
   transformation on checkout.
4. No conversion setting explains the discrepancy: `core.autocrlf`/`core.eol` unset,
   no `.gitattributes`, no LFS, `*.pt` not marked binary.
5. The file size (588,152 bytes) is identical across all versions; the only differing
   checkpoint is the unrelated `s400_seed0` variant (588,133 bytes).

## Not established

- **Cause of the mismatch:** not established. The evidence shows what the file
  actually hashes to (`53EAEF74...`) on every copy and every historical version, but
  it does not show how or where the registered value `e18705c8...` was derived, nor
  whether `e18705c8` was ever the hash of a different content of this file.
- **Which hash is "right":** not decided, per the task instruction.

## Steps not done / limitations

- Temp-file deletion (end of step 3): rejected by permissions; temp files reside under
  `%TEMP%` (outside the repo) and do not affect any tracked file.
- Did not search beyond `council-work\..` and one level up (`..\..`) because AGENTS.md
  rule 15 requires staying inside the starting folder with relative paths; a broader
  filesystem search was not possible.
- Did not recompute or edit any existing file or record; statistics come only from
  pinned files and `Get-FileHash`, not from independent arithmetic.
- No training, no GPU use, no commits to main, no changes to git config, no edits to
  any existing file.

## Commands run

1. `git pull origin main` → Already up to date; commit `8b604b41...`; status clean.
2. `git log --follow --format="%H %ad %an %s" --date=iso -- results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt` → 2 commits.
3. `git ls-tree <commit> -- results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt` → blob `3a041a54...` for both.
4. `cmd /c "git show <commit>:results/exp/checkpoints/base_w44_m12_b3_s1200_seed0.pt > %TEMP%\ckpt_<n>.bin"` for both commits.
5. `Get-FileHash -Algorithm SHA256` on both temp files and the working-tree file → `53EAEF74...`, size 588,152.
6. `git config --global/--local core.autocrlf`, `core.eol`; checked `.gitattributes` (none), `.gitignore` (`*.pt`), `git ls-files` (tracked), `git check-ignore` (not ignored).
7. Grep of `results/exp/real/*.json` for `e18705c8`/`53eaef74`/`base_checksum` → all 60 records carry `e18705c8`; none carry `53eaef74`. `analysis.json` has no checksum field.
8. `Get-ChildItem .. -Recurse -Filter "*base_w44*"` and `..\.. -Recurse -Filter "*base_w44*"` → 23 copies found.
9. `Get-FileHash -Algorithm SHA256` on all 23 copies → all `53EAEF74...`.
10. Temp cleanup attempted; rejected by permissions (temp files under `%TEMP%`, outside repo).

## Test counts

Ran no tests for this read-only trace task (no code changed). Prior reference: the
checkpoints report (issue #102) ran 195 tests, 193 passed, 2 skipped, with all
pre-existing tests still passing; unrelated to this trace.
