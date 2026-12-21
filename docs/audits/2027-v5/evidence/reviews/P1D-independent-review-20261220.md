# P1D independent review (read-only): FaceSet archive format and safety

- Reviewer: `P1DEReviewer_20261220`
- Writer: `claude-p1d-writer`
- Branch: `feat/roop-ultimate-2027` at `0a15811`
- Decision: **FAIL** (one must-fix, two should-fix). Source was not edited.
- Machine-readable record: `P1D-independent-review-20261220.json` (same folder).

## Required command

`P1D.archive-tests`, cwd `app` of the worktree, run through `V5_AGENT_HANDOFF/tools/run_pytest.py` with the app venv:

- Result: **102 passed, 1 warning, 3 subtests passed, exit 0.**
- My first attempt ran from the main checkout's `app` directory, which is a different tree that lacks `roop/safe_archive.py` and `POSE_BINS`. Collection failed (exit 2). That run is discarded.

## Must-fix

**P1D-R1. `migrate_legacy_fsz` rewrites its source in place by default.** `app/roop/faceset_v2.py:1373` sets `output_path = output_path or path`. The write then goes through `write_faceset_v2`, which publishes with `os.replace` at `faceset_v2.py:1026`. The legacy `.fsz` is overwritten with no backup. I reproduced this on a synthetic archive in a scratch directory. No production caller reaches the default: the callers in `test_build_faceset_v2.py:69` and `test_3dmm_uv_baker.py:571` pass an explicit destination, and the P1E migrator does not call this function. It is still exported (`faceset_v2.py:1517`) as a destructive default. Fix: require `output_path`, or refuse when it equals the input. Add a test that the source bytes are unchanged.

## Should-fix

**P1D-R2. V2 digests are optional per member.** `faceset_v2.py:1350` and `:1455` use `if expected and ...`, so a member with no digest in `integrity.sha256` is accepted unverified. This is V2 only. V3 checks every member's size and sha256 (`_parse_v3_from_zip`). Because the digests live in the same `metadata.json` the writer controls, this detects corruption, not tampering. No test covers an omitted digest. Fix: require digests for all non-metadata members, and add a test.

**P1D-R3. Crash window in `_zip_publish`.** `app/roop/safe_archive.py:296-301` moves the existing destination to a backup (line 299), then moves the new file in (line 301). A crash between the two leaves no file at the destination. The original stays in a `.faceset-unzip-backup-*` directory in the parent, and nothing restores it. No test covers this window. Fix: restore on the next run, or journal the backup before the first replace.

## Passed

- Zip member checks, EOCD and ZIP64 bounds, size and ratio caps, CRC via bounded streaming reads (`safe_archive.py`).
- V3 manifest: canonical JSON, exact member set, namespace and geometry-tier rejection (`faceset_v2.py:1195-1310`).
- V2 loaders refuse a V3 candidate (`test_faceset_v3_p1d.py:204`).
- No pickle, `np.load`, `allow_pickle`, `eval` or `exec` in the faceset paths. Pickle and executable names are blocked by extension only (`safe_archive.py:28`).

## Not checked

- No hostile-archive fuzzing and no end-to-end run of the adversarial cases.
- The `json.loads` recursion limit on deep metadata was not exercised.
- `faceset_manager.py` and `source_gallery.py` were read only at the archive entry points.
