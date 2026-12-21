# P1B independent review (current bytes)

- Reviewer: P1BReviewer_20261220_current
- Writer: claude-p1b-writer
- Decision: **FAIL**

## Commands (worktree root, app venv interpreter)

1. `app\env\Scripts\python.exe V5_AGENT_HANDOFF\tools\run_pytest.py app/tests/test_model_integrity.py app/tests/test_offline_operation.py app/tests/test_new_swap_models.py app/tests/test_model_registry_precision.py tests/test_stage2_model_lifecycle.py -q -p no:cacheprovider`: **120 passed, 1 skipped, 1 failed, exit 1.**
2. `app\env\Scripts\python.exe -m compileall -q app/roop face_engine`: **exit 0.**
3. Flake loop: `VerifyAndRepairTests` run 30 more times. 1 more failure of the same test with the same teardown error. Total 2 of 31 runs.

## SHA-256 of reviewed files

- `app/roop/model_integrity.py` ca670ac29334c5e018f68a566a0cd34c4dd3608a93103f8c0aba84e7b363e41e
- `app/roop/utilities.py` 8ace5a18894337be1f1359f40a358258e8837b347ec356ccbdaf9e5efbd715cf
- `app/roop/core.py` a0f3b1ec0ef8cfb42c1b622b286ee2045aa57a02624353e5fb3a7d5635e2634e
- `app/roop/processors/frame/face_swapper.py` fdf34b1fc6908471955b306a12ed8b6bd94a16f98110179dc609382d83482ddd
- `app/tests/test_model_integrity.py` 9688eaa0aaf7ae291d89eed4d5f6d3af4b0396d248a92190d31d41e36d251085
- `app/tests/test_offline_operation.py` 7fd52231f0ac970aba272d8c4f065cbff622b54d17b4ef2ebd5530125304ecdd
- `face_engine/utils/downloads.py` 8e3d75daf62679e5f120d50e4f03c187a7f4780b6e72f65c759dd2af21acbb1f
- `face_engine/models/zoo.py` 28d5dc32f8b546da1e5bb6f5ac2a72fb93f1488e6e8443ba178a7ca95a28e866
- `app/roop/recognition_registry.py` 4957036f46e6d136f62380c21af8dd2ec67637fd59f52561afd61910e052b237
- `app/roop/artifact_registry.py` 52f6c686002eaa1e5cdb8ab08a11421e8c6603026618f744257b0befcf4c5e57
- `app/roop/model_lifecycle.py` 9352efe38a3ceb865d78783742a8d2139002c8617c12f30ed7e529603d20701c

## Findings

### Blocked

1. **The required pytest command is not green.** `test_corrupt_model_is_quarantined_when_replacement_fails` fails at teardown. `TemporaryDirectory` cleanup of `app/tmp<random>` raises WinError 145 (directory not empty) after the test's assertions pass (`app/tests/test_model_integrity.py:388-392`, `:523-531`). It reproduced in 2 of 31 runs.
   I found no in-process writer. The test has no threads or background server, and the quarantine and lock handles are closed before the test ends. The likeliest cause is a Windows delete-pending entry held by another process on a freshly created file, but I have not proven that.
   Owner action: make the test cleanup tolerant (for example `ignore_cleanup_errors` or a bounded retry), or move the test directory out of the app tree. Then rerun the exact command until it is green. Leftover directories `app/tmp5loewdls`, `app/tmp_2syyujr` and `app/tmpy39_vl_9` were not deleted.

2. **Quarantine check-then-move race.** `verify_and_repair` hashes the file (`app/roop/model_integrity.py:878-881`), then calls `quarantine_file(path)` at `:909` without holding the artifact lock and without hashing the moved bytes. `utilities.conditional_download` does the same at `app/roop/utilities.py:993`. A concurrent writer can replace the path between the hash and the rename. After a successful refetch, `os.remove(quarantine)` at `model_integrity.py:920` deletes whatever was moved aside.
   This is not an admission bypass, because quarantine names are not loadable. It can lose or duplicate bytes and force a needless download.
   Fix: run verify, quarantine and refetch under one artifact lock. Verify the moved file's digest equals the rejected digest, and rename it back if not. Add a two-writer test for this path.

### Resolved (verified on current bytes)

3. No global TLS weakening. Search of `app/` and `face_engine/` finds no SSL default-context override, `_create_unverified_context` or `CERT_NONE`. The downloader refuses to run unless `CERT_REQUIRED` and `check_hostname` hold (`model_integrity.py:311-318`). A certificate error stops retries (`:617-619`).
4. Acquisition is pinned and fail-closed: HTTPS only, redirects refused (`:261`), hostname checked on the final URL, pre-validated addresses only, proxy and tunnels disabled (`:277-278`), and Content-Range/Content-Length envelopes checked before writes.
5. Admission and offline default hold. `fetch_entry` calls `require_admitted_entry` before network use (`:674-678`). `conditional_download` defaults to `allow_network=False` (`utilities.py:955-956`), and startup callers do not pass it. `test_default_mode_never_downloads` (`test_model_integrity.py:543-560`) covers this.
6. Publish is verified twice: `.part` is size- and SHA-256-checked before `os.replace` (`:647`), and the published file is re-hashed (`:645-656`).
7. The manifest lookup matches by suffix (`:156-168`). Admission still binds the exact registry path, so a suffix match cannot admit an unregistered file.
8. `compileall` exit 0.

## Scope limits

I did not re-review all 40+ loader and UI/CI files in the P1B path list, nor the CI pinning, the sidecar setup, or the TRT and DFM loaders. This record covers the acquisition, admission, quarantine and TLS path, the required commands, and the flaky test. Decision: FAIL until finding 1 is green and finding 2 is fixed.
