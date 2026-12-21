# Pillar P1 closure, 2026-12-21 (current evidence; receipts and ledger NOT rewritten)

## Code defects closed in this pass
| Stage | Defect | Fix | Test |
|---|---|---|---|
| P1D-R2 | V2 archive: a member missing from a listed digest table skipped the check | reject "checksum missing" (faceset_v2.py, both readers) | app/tests/test_p1d_closure.py |
| P1D-R3 | unzip moved the old file away before the swap | copy then atomic os.replace (safe_archive.py) | test_p1d_closure.py (see limit) |
| P1E-R2 + report residual | migrator hid dropped non-root members; re-run reported SKIPPED/conflict | dropped_members list+count; ALREADY_CONVERTED status (scripts/migrate_facesets_to_fsz3d.py) | test_p1e_migrate_facesets.py (+2) |
| P1G-NEW-1/2 | revoke selection shift; NUL/UNC paths | already fixed in code (api.py:2689, source_gallery.py:491) | test_p1g_source_routes_http.py (13 new HTTP route tests) |
| P1C | Start ran npm ci online and an unconditional numpy install | npm ci --offline; numpy repair only on version mismatch (start_react.js) | test_launcher_* 27 pass |
| P1C | bundle build mixed PyPI into groups with their own index; constraints only covered == | portable/bootstrap.py _wheel_command/_constraint_lines | test_p1c_offline_bootstrap.py (+5) |
| (found by GPU run) | TrajectoryCache.build left every pose NaN | solve with head_pose_from_kps | test_trajectory_cache.py 36 pass |

## Owner-authorized, local-only rights override (your choice, 2026-12-21)
- app/roop/artifact_registry.py: owner_local_approved(sha256, size); opt-in via ROOP_OWNER_LOCAL_RIGHTS; exact bytes only; any file defect fails closed; logged on first use; tools/gen_sbom.py refuses while it is set. The registry itself is unchanged (still 0 STRICT_FREE).
- Hooked into model_integrity.require_admitted_model_file, _strict_free_admitted, utilities.conditional_download (local files only) and face_engine/core/registry._strict_free_admission.
- Approval file: app/models/owner_local_rights.json (gitignored) lists 20 local weights with sha256 and size.
- Tests: app/tests/test_owner_local_rights.py (5).
- conftest.py: a gpu-marked test whose weights the rights gate refuses is reported SKIPPED with the reason (ROOP_KEEP_RIGHTS_FAILURES=1 shows the real failure).

## Owner-data evidence (on a temp COPY of app/facesets; originals unchanged)
- P1E: dry-run 36 PLANNED, apply 36 CONVERTED_2D, verify-only 36 VERIFIED_OK, resume re-run 36 SKIPPED_RESUMED (logs/final2/p1e-owner-*.json).
- P1D: 36/36 legacy archives read; 36/36 migrated .fsz3d read by the v3 reader.
- P1G: through the live /api/source routes (TestClient, override on): 36/36 owner facesets uploaded and ingested, select indexes 0/5/35 set the active identity, revoke ok. Uploaded copies and the temp migration copy were deleted afterwards.

## GPU runs
- r1 (no extras): 301 passed, 33 failed, 62 errors. r2 (+av, kornia, models, fixture): 349 passed, 10 failed, 94 errors. r3 (+override): 352 passed, 7 failed, 94 errors (conftest skip hook was added after r3 started).
- Cooperative-cancel tests (3): renders now run, but the tests need a render that is still running 5 s in; here Stage 3 never retired a frame / render finished first. Timing/hardware-bound; recorded as a limit, not fixed.

## Still open in P1 (cannot be closed without you)
- P1B pinned-artifact smoke: needs a STRICT_FREE model; the registry has none.
- P1F held-out qualification: needs real calibrated shots.
- P1C: macOS ffmpeg pins have no published checksum; no hash-locked dependency closure; install_state does not compare repository_commit (would force a reinstall after every update: your decision).
