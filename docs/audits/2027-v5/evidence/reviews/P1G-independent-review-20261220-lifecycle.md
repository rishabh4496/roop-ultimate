# P1G Independent Lifecycle Re-Review (2026-12-20)

- **Reviewer:** `P1G_ReReviewer_20261220_lifecycle` (read-only subagent)
- **Writer:** `antigravity-p1g-lifecycle-writer`
- **Decision:** `PASS_WITH_LIMITS`
- **Prior review:** `P1G-independent-review-20261220-ledger.json` (lifecycle gap) + first read-only lifecycle review (`FAIL`, `P1G-F1`–`P1G-F7`).

## Verified SHA-256

- `app/source_gallery.py`: `80bb045e0807a1b0695e9afba77d0154d5341815375b3dba17c5e1384abc620c`
- `app/api.py`: `aaac5eafb422fa682ad57feede5ff3c00be78e4985e7b2298eb4a338bd08a311`
- `app/roop/faceset_v2.py`: `6657d67b7263566e04f27fc2ace986fb1dbbd4f42062ee4963be6e5728d7afff`
- `app/tests/test_p1g_asset_lifecycle.py`: `abbeea1e5a414ea5ce3f16eedfe67b3c9081efc3031d3553f6c94089a6399d6a`

## Findings

All 7 prior FAIL findings (`P1G-F1`–`P1G-F7`) are **resolved**. Carried forward:
- `P1G-NEW-1` (should_fix → P7A): `source_revoke` index-shift when revoking `index < selected_input_face_index`, and `""` vs `None` when empty.
- `P1G-NEW-2` (should_fix → P7A): NUL byte `ValueError` in `os.lstat` (non-share mode) and unstripped leading-whitespace UNC check.
- `P1G-NEW-3` (low → P8G): minor lock/parent-reparse edge notes in `source_gallery.py`.
- `P1G-NEW-4` (low → P7A): HTTP-level endpoint tests for the 5 `/api/source/*` routes and direct symlink refusal test.
- Carried limits: memory-only cache (`disk_cache_present: False`), cancel/revoke not interrupting in-flight swaps, image/folder sources unsupported, `P1G-R3` abspath `source_id`, no UI controls, and `P1G-AUTHORIZED-ACTIVE-SELECTION` (`UNVERIFIED`, allowed by manifest).

## Commands Run by Reviewer

- `app/tests/test_p1g_asset_lifecycle.py` → `23 passed in 6.72s`, exit 0.
- `test_source_faceset_mapping.py`, `test_project_provider_identity.py`, `test_project_target_faces_serialization.py`, `test_source_identity_pose.py`, `test_project_media_hash.py`, `test_p1g_asset_privacy.py` → `50 passed, 1 skipped in 4.91s`, exit 0.
