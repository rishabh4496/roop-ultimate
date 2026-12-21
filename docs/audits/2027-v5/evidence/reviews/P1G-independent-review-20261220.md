# P1G independent review: asset management, review and offline portability

- Reviewer: `P1FGReviewer_20261220`
- Writer: `claude-p1g-writer`
- Branch: `feat/roop-ultimate-2027`
- Decision: **FAIL** (two must-fix, two should-fix)
- Machine-readable record: `P1G-independent-review-20261220.json` (same folder)

## Required command

`P1G.asset-tests`, cwd repo root (the worktree): **27 passed, exit 0.** The three gate files cover source mapping, provider identity and target-face serialization. They do not cover relink, hash-before-render, lifecycle or stale generation.

## Check verdicts

| Check ID | Verdict | One-line evidence | Supporting paths |
|---|---|---|---|
| P1G-PRIVATE-ASSET-DTO | **FAIL** | No vectors exposed, but pose is hardcoded 'Front', the id is an absolute local path, and there is no scoped token or enrollment authorisation. | `app/source_gallery.py:51-74, 58-62, 63, 117-120` |
| P1G-EXPLICIT-ASSET-LIFECYCLE | **FAIL** | Add, remove, move, clear, select and refresh routes exist. Revoke, rebake, relink, derived-cache removal and cancellation are not implemented. | `app/api.py:2137-2249` |
| P1G-CACHE-AND-PORTABILITY | PASS_WITH_LIMITS | The derived cache key covers archive hash, model namespace and preprocess, so a model swap changes the key. Relative-first portable references exist. Limits: no scope component, and no hash on project media. | `app/roop/faceset_manager.py:82-90`; `app/roop/project_io.py:47-80` |
| P1G-PROJECT-AND-RELINK-TESTS | **FAIL** | The gate files have no relink, missing-media, hash-before-render or stale-generation test. Only ungated `test_distributed_render.py:95-116` checks relative-before-stale-absolute. | `app/roop/project_io.py:70-80`; `app/roop/distributed_render.py:539,581,621`; `app/roop/nle_interchange.py:71,83`; `app/tests/test_source_faceset_mapping.py:173,196` |
| P1G-AUTHORIZED-ACTIVE-SELECTION | UNVERIFIED | Mapping parity passes (preview and render receive the same mapping). No authorised L3 archive-load test exists, and I did not run one. | `app/tests/test_source_faceset_mapping.py:56,130` |
| P1G.INDEPENDENT-REVIEW | UNVERIFIED | This review is the content. The receipt `evidence/checks/P1G.INDEPENDENT-REVIEW.json` does not exist, and the `checks/` directory is absent. | this file |

## Must-fix

**P1G-R1. Pose labels are fabricated.** Source pose is always `'Front'` (`app/source_gallery.py:63`). Target pose is always `'Front'` too (`app/api.py:2082` and `:3286`), and nothing overwrites it. The UI uses these labels for pose coverage, so the coverage figure is made up. The playbook requires an observed pose and quality distribution. Fix: derive pose from the stored estimate, or report `unknown`, and test that a non-frontal pose is not reported as `'Front'`.

**P1G-R2. No hash check before render on project media.** `resolve_media` (`app/roop/project_io.py:70-80`) returns a relative or absolute path with no existence or hash check. Render and interchange callers receive it unchecked (`distributed_render.py:539, 581, 621`; `nle_interchange.py:71, 83`). The playbook requires hash checks at open and before render. Faceset open is hashed (`faceset_manager.py:225`), but project media is not. Fix: store a content hash per media reference, verify it before render, and add a lost-media test.

## Should-fix

- **P1G-R3.** The source DTO `id` is an absolute local path (`source_gallery.py:58-62`). The playbook asks for an identity-local id. Low risk because the app is local-only, but it leaks the filesystem layout.
- **P1G-R4.** Lifecycle actions are not implemented: revoke, rebake, relink, derived-cache removal and cancellation. This is a scope gap, not a defect in working code.

## Not checked

- Image, video and CLI ingestion were not compared, as the playbook asks.
- The enrollment-authorisation flow was not found or traced.
- No authorised L3 archive load was run.
- No confirmed test that the derived-cache key changes on model swap.
- The v4 handoff folder was not updated (outside this review's scope).
