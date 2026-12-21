# P1G — New asset management, review and offline portability handoff

**Disposition:** `PASS_WITH_LIMITS` (20261220T183103Z). Acceptance is decided by the whole-prefix validator, not by this file.

Asset management, privacy DTOs, hash-verified project media resolution, and explicit source lifecycle actions (revoke, rebake, relink, memory-only cache remove, cancel). First independent lifecycle review failed on P1G-F1..P1G-F7; all seven were fixed and verified by independent re-review (PASS_WITH_LIMITS). Carried limits include memory-only cache (no disk tier), cancel/revoke not interrupting in-flight swaps, image/folder sources unsupported for archive lifecycle ops, P1G-R3 abspath source_id, no UI for new routes, and minor P1G-NEW-1..4 findings targeting P7A/P8G.

## Checks

| Check ID | Status | Canonical evidence path |
|---|---|---|
| P1G-PRIVATE-ASSET-DTO | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1G-PRIVATE-ASSET-DTO.json |
| P1G-EXPLICIT-ASSET-LIFECYCLE | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1G-EXPLICIT-ASSET-LIFECYCLE.json |
| P1G-CACHE-AND-PORTABILITY | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1G-CACHE-AND-PORTABILITY.json |
| P1G-PROJECT-AND-RELINK-TESTS | PASS | docs/audits/2027-v5/evidence/checks/P1G-PROJECT-AND-RELINK-TESTS.json |
| P1G-AUTHORIZED-ACTIVE-SELECTION | UNVERIFIED | docs/audits/2027-v5/evidence/checks/P1G-AUTHORIZED-ACTIVE-SELECTION.json |
| P1G.INDEPENDENT-REVIEW | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1G.INDEPENDENT-REVIEW.json |

## Commands

- `python -m pytest app/tests/test_source_faceset_mapping.py app/tests/test_project_provider_identity.py app/tests/test_project_target_faces_serialization.py -q` (cwd repo root): exit 0, 27 passed, 0 skipped — `docs/audits/2027-v5/evidence/logs/P1G-asset-tests-20261220T183103Z.log`

## Limits

- No authorized L3 real-media archive-load test was run; P1G-AUTHORIZED-ACTIVE-SELECTION remains UNVERIFIED.
- P1G-NEW-1 (should_fix -> P7A): source_revoke selection index shift when revoking index < selected_input_face_index and empty source id '' vs None.
- P1G-NEW-2 (should_fix -> P7A): NUL byte ValueError in os.lstat when share_mode=False and unstripped leading-whitespace UNC check.
- P1G-NEW-4 (low -> P7A): no FastAPI HTTP-level route tests for the five /api/source/* lifecycle endpoints or direct symlink refusal test.
- Selection shift in source_revoke when revoking index < selected_input_face_index; sets active_target_selected_source_id = '' instead of None when empty.
- NUL byte path raises ValueError in os.lstat when share_mode=False; leading whitespace before UNC returns missing_file instead of unsafe_path in non-share mode.
- Minor concurrency and path-check edge cases in source_gallery.py (remove_source_cache unlocked, parent reparse check deferred to open_validated_zip, rebake/relink pre-read outside lock).
- No HTTP-level endpoint tests for the five /api/source/{revoke,rebake,relink,cache/remove,cancel} routes or direct symlink refusal.
- Derived vector cache (faceset_manager._cache) is memory-only; no disk tier exists and disk_cache_present is truthfully False.
- cancel_source_job and revoke_source do not interrupt an in-flight video swap render; cancellation only rolls back a running source re-ingest before commit.
- Image and folder sources lack _source_sha256 and return no_archive_source for rebake/relink/cache-remove.
- source_id still uses os.path.abspath(source_path), leaking local paths in DTOs (changing it breaks saved queues and 17 batch tests; awaiting owner migration decision).
- No UI controls reference /api/source/{revoke,rebake,relink,cache/remove,cancel}.
- UNVERIFIED (no authorized L3 archive-load test was run; carried as allowed by manifest).
- UNVERIFIED P1G-AUTHORIZED-ACTIVE-SELECTION: No authorized L3 archive-load and active target selection run with owner media was executed.
