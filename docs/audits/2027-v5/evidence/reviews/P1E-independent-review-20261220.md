# P1E independent review (read-only): legacy .fsz to .fsz3d migration

- Reviewer: `P1DEReviewer_20261220`
- Writer: `claude-p1e-writer`
- Branch: `feat/roop-ultimate-2027` at `0a15811`
- Decision: **FAIL** (one must-fix, one should-fix). Source was not edited.
- Machine-readable record: `P1E-independent-review-20261220.json` (same folder).

## Required command

`P1E.migration-tests`, cwd repo root (the worktree), through `V5_AGENT_HANDOFF/tools/run_pytest.py` with the app venv:

- Result: **15 passed, exit 0.**

## Must-fix

**P1E-R1. A plain `--apply` re-run overwrites a converted journal entry.** In `scripts/migrate_facesets_to_fsz3d.py`, when the destination already exists and no `--resume` is given, the item is planned as `SKIPPED / destination_exists_conflict` (lines 1009-1024). The SKIPPED branch then replaces the journal record (lines 1087-1100) with one that has no `backup_path` or `backup_sha256`.

Reproduced on synthetic data in a scratch directory:

- After the first `--apply`, the journal reads `CONVERTED_2D` with `backup_path`.
- After a second plain `--apply`, it reads `SKIPPED`, `backup_path` is gone, and the exit code is 0.
- The backup file is still in `_backup_v2`, but nothing in the journal points to it.
- `_is_resumed_complete` (lines 843-874) requires `CONVERTED_2D`, so `--resume` can never mark the item complete.

No data is lost: the source and the backup are intact. But the journal is wrong, and no existing test covers a plain re-run (the crash test covers only `--resume`). Fix: never replace a `CONVERTED_2D` entry with `SKIPPED`. When the destination verifies with a matching idempotence key, keep the prior record or write `SKIPPED_RESUMED` with the backup fields. Add the apply, re-apply, assert-journal test.

## Should-fix

**P1E-R2. Dropped legacy members are not reported.** The 2D wrapper copies only root PNGs and `metadata.json` (`migrate_facesets_to_fsz3d.py:679-681`). Other members are dropped, the report does not count them, and `inspect_legacy_fsz` (`:375-442`) still reports the archive as valid. The verbatim source stays in the backup, so this is not destructive, but the report hides the omission. Fix: list dropped members in the actions and counts, or mark such archives invalid for migration.

## Passed

- Dry-run is the default and `--apply` is required to write.
- The source `.fsz` is never written, moved or deleted. Confirmed by repro.
- `--apply` holds an exclusive `O_EXCL` lock and refuses a second run while it is held (`run_migration`, lines 911-933).
- Backups are created exclusively, fsynced and hash-verified against the source before they are recorded (`_create_unique_backup`, lines 605-650).
- The candidate is fully verified before publish, and the source is re-hashed just before publish (lines 1172-1185).
- Publish is no-replace (`os.rename` on Windows, `os.link` on POSIX), and a race test covers it.
- A crash after publish and before the state save is recovered as converted on `--resume`.
- Hostile input is rejected: links and junctions, ambiguous and duplicate names, EOCD bounds, size and ratio caps, encryption.
- A disk-space shortfall aborts before any write.

## Not checked

- Directory fsync for the state file (power-loss durability).
- Any run against real user facesets (out of scope; the coordinator forbids it).
