# P1B independent review (fixed code)

- Reviewer: P1BReviewer_20261220_fixed
- Writer: claude-p1b-writer
- Decision: **PASS_WITH_LIMITS**
- Earlier FAIL record (`P1B-independent-review-20261220-current.json/.md`) is unchanged.

## Commands (worktree root, app venv interpreter)

1. `run_pytest.py app/tests/test_model_integrity.py app/tests/test_offline_operation.py app/tests/test_new_swap_models.py app/tests/test_model_registry_precision.py tests/test_stage2_model_lifecycle.py -q -p no:cacheprovider`: **123 passed, 1 skipped, exit 0.**
2. `python -m compileall -q app/roop face_engine`: **exit 0.**
3. Flake loop: `run_pytest.py app/tests/test_model_integrity.py app/tests/test_install_state.py`, 40 runs: **40 of 40 passed** (58 passed, 1 skipped each).

## SHA-256 of reviewed files

- `app/roop/model_integrity.py` cfadaad257feb3edf957b4646ecd2fbf3db8d8eda2eb489b50aa31626ef3d641
- `app/roop/utilities.py` 357715ec91f2b7cf1061b5df5a838da5fd9839fd57fc4c3666781ae4b4f90fc1
- `app/tests/test_model_integrity.py` 74cd2f182ee7458d68b7a8d3ac49a560f9a1d929f5cc7f4ada835253c620851c
- `app/tests/test_install_state.py` 8cf9c7d6a4c36ada2b3b832fdbe0664ac579563828225f74aa2360abb8692d0f
- `face_engine/utils/downloads.py` 8e3d75daf62679e5f120d50e4f03c187a7f4780b6e72f65c759dd2af21acbb1f (unchanged)

## Findings

### Resolved

1. Required pytest command green (123 passed, 1 skipped, exit 0). compileall exit 0. Flake loop 40 of 40. The earlier teardown failure no longer appears.
2. The lock reentrancy is correct (`app/roop/model_integrity.py:342-353`). A thread-local set keyed by the absolute path skips the nested acquisition, so no second descriptor opens on the same file. That would self-deadlock on Windows (msvcrt) and on POSIX (flock). App code always passes the same absolute string. Covered by `test_artifact_lock_nests_within_one_thread` (`app/tests/test_model_integrity.py:624-636`).
3. `repair_artifact` (`model_integrity.py:716-750`) re-hashes under the lock before quarantining or refetching. `test_good_bytes_published_after_the_unlocked_hash_survive_repair` covers the race, with a control that still moves bad bytes aside.
4. Every app-code writer to a model path holds the lock. Writers are `download_resumable` (lock at `:516`) and `quarantine_file`, which is only called inside the lock (`:669`, `:733`). `clip.py:110`, `setup_sidecar.py:70` and `tools/build_trt_engines.py:279` all go through `download_resumable`. `face_engine/utils/downloads.py` raises before any file operation, so it has no writer and needs no lock.

### Carried forward (owner: P1B independent review; target: P1C)

5. **No post-move digest check.** Judged: an in-app race cannot happen, because every writer takes the lock. The residual is an out-of-lock writer (a user copying into the models directory or another tool) between the locked hash and the move aside. Those bytes would be quarantined, not loadable, and removed after a verified refetch (`model_integrity.py:733-749`). I accept this as a limit. Recommended hardening: after the move, re-hash the quarantine file and rename it back if the digest differs from the rejected one.
6. **Quarantine before admission on the network path.** `repair_artifact` quarantines at `:733` and only then calls `require_admitted_entry` at `:736`. Every current caller checks admission first (`verify_and_repair`; `conditional_download` at `utilities.py:976`), so nothing reaches this path today. Recommended fix: move the admission check above the quarantine.
7. **Teardown root cause not identified; masked instead.** The fix is `ignore_cleanup_errors=True` (`test_model_integrity.py:392`, `:589`, `:640`; `test_install_state.py:16`). That passes the tests but hides cleanup failures and leaves temp directories under `app/`. Two new leftovers appeared during these runs (`app/tmpeexfjxi4`, `app/tmpjl98b56n`). Earlier leftovers `app/tmp5loewdls`, `app/tmp_2syyujr` and `app/tmpy39_vl_9` were not deleted. Add a check that the tests leave no temp directories, or move the temp root out of the app tree.

## Scope limits

I did not re-review the loader and UI/CI files in the P1B path list, the CI pinning, the sidecar setup, or the TRT and DFM loaders beyond the writer and lock paths above.
