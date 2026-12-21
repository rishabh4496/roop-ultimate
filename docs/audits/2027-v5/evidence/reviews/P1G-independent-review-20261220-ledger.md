# P1G independent review (ledger, after writer fixes)

- Reviewer: P1FGReviewer_20261220_fixed
- Writer: claude-p1g-writer
- Decision: **PASS_WITH_LIMITS** (conditional: the owner must explicitly accept the deferred lifecycle actions, see R4)
- The FAIL record `P1G-independent-review-20261220.json/.md` is unchanged.

## Commands

1. `P1G.asset-tests` (repo root, run_pytest.py: test_source_faceset_mapping, test_project_provider_identity, test_project_target_faces_serialization): **27 passed, exit 0.**
2. Extra (not in the required command): test_source_identity_pose.py, test_project_media_hash.py, test_p1g_asset_privacy.py, test_project_io_nle.py: **31 passed, 1 skipped, exit 0.**

## Per-check table

| Check ID | Verdict | Evidence | Paths |
|---|---|---|---|
| P1G-PRIVATE-ASSET-DTO | PASS_WITH_LIMITS | Pose labels now observed from face.pose yaw; no 'Front' default. Source id is still an absolute local path (R3, carried). Biometric vectors stripped (test_p1g_asset_privacy.py). | source_gallery.py:51-77; test_source_identity_pose.py |
| P1G-EXPLICIT-ASSET-LIFECYCLE | FAIL (carried, deferral needs owner acceptance) | No revoke, rebake, relink action, derived-cache removal or safe cancel routes. | app/api.py:2137-2249 |
| P1G-CACHE-AND-PORTABILITY | PASS_WITH_LIMITS | derived_cache_key covers model namespace and preprocess digest (earlier record). Media resolve now hash-checked. Limits: unhashed legacy references resolve unchecked; hash-then-open TOCTOU. | project_io.py:73-98 |
| P1G-PROJECT-AND-RELINK-TESTS | PASS_WITH_LIMITS | test_project_media_hash.py covers changed, lost, moved/relinked and legacy references. Hash before render now tested through resolve_media. | app/tests/test_project_media_hash.py |
| P1G-AUTHORIZED-ACTIVE-SELECTION | UNVERIFIED (carried) | Mapping tests pass; no authorized L3 archive load was run. | test_source_faceset_mapping.py:56, :130 |
| P1G.INDEPENDENT-REVIEW | UNVERIFIED (this ledger) | Receipt `docs/audits/2027-v5/evidence/checks/P1G.INDEPENDENT-REVIEW.json` not present; coordinator to file. | this file |

## Findings (carried, owner "P1G independent review", target P8G)

1. Unhashed legacy references and hash-then-open TOCTOU in resolve_media.
2. R3: source DTO id is an absolute local path (should-fix; breaks 17 batch-queue tests and saved queues if changed now).
3. R4: lifecycle actions (revoke, rebake, relink, cache removal, cancel) not implemented. Owner must accept the deferral.
4. Authorized active selection UNVERIFIED.

## Scope hashes

See the JSON `scope` field.
