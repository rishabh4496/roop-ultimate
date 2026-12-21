# P7A — Consent, privacy, process limits and API trust

**Disposition: `PASS_WITH_LIMITS`**  
**Reverified:** 2026-12-21 against the current worktree.  
**Authoritative playbook SHA-256:** `95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b`

## Scope completed

- Added explicit project consent scope and operation checks across API, queue, live capture, preview, project render/export and headless paths. Revocation invalidates matching preview grants; preview image, sweep and error responses recheck authorization after processing. Stored `consent_attested` input is removed before worker dispatch.
- Added final input digest checks before project media loading and a second check after runtime initialization. Portable `.roop` project scope must match the durable checkpoint before consent is accepted and again after journal inspection. Journal inspection is non-persisting and happens after authorization; foreign project IDs in journal snapshots are ignored.
- Fixed headless `--resume <checkpoint-id>` dispatch to load the saved checkpoint by ID and preserve the `resume` operation through the worker boundary.
- Added application decode admission for project restore, uploads and preview/sweep reads, including animated WebP targets. Upload count and aggregate multipart body limits are enforced, and rejected Face Manager uploads are cleaned up. Default Origin handling rejects arbitrary matching Host/Origin pairs; share transport requires HTTPS or WSS, with loopback HTTP retained for local Pinokio use.

## Evidence

| Check | Result | Evidence |
|---|---:|---|
| Manifest P7A regression command | 35 passed, 0 failed, 0 skipped; 1 existing telemetry deprecation warning; pytest exit marker 0 | `evidence/logs/P7A-security-tests-final4-20261221.log` |
| Expanded backend threat cases | 147 passed, 0 failed, 1 skipped, 43 subtests passed; 4 existing deprecation warnings; pytest exit marker 0 | `evidence/logs/P7A-backend-threat-cases-final4-20261221.log` |
| Preview revocation and decode-limit cases | Covered in the expanded backend threat suite above; tests exercise diagnostic, no-source, solo, no-face sweep and processing-error responses, and reject over-limit targets before decode | `test_p7a_preview_consent.py`, `test_p7a_decode_limit_wiring.py` in the expanded suite |
| Changed Python modules and tests | `py_compile` passed | Command recorded in the session output; sources are listed in the worktree diff |
| Scoped whitespace check | `git diff --check` passed | Command recorded in the session output |
| Independent threat review | `PASS_WITH_LIMITS`; no high-severity default bypass found | `evidence/reviews/P7A-independent-review-20261221.json` |

The one skipped expanded test is `test_api_access.py`'s UI distribution readiness check (`react-ui/dist` is not built in this worktree). One earlier full-file attempt had a Windows `WinError 145` during temporary-directory cleanup in the autosave test; that test passed in isolation and the final expanded run, which included the full project I/O file, completed with zero failed tests. Its log contains the final pytest summary and `PYTEST_EXIT=0`; the surrounding PowerShell session lingered after the test runner returned and was interrupted afterward.

## Carried limits

- Local path-based digest verification and path-based decode are not an atomic file snapshot. A same-user concurrent file replacement in the narrow check-to-open interval remains a medium local TOCTOU risk; target follow-up: P8G.
- Revocation is checked after preview processing and before the response is returned. A response already past its final check may still be in flight when a concurrent revoke call completes; the API does not hold the consent lock across network transmission. No persistent preview authorization remains after revocation.
- A new portable project may create local checkpoint metadata before project-specific consent is granted. The portable project is not rewritten and no media is decoded on denial; retain as a low-severity state side effect for P8G review.
- OS-wide egress denial and OS-level decoder sandboxing were not available or demonstrated. Application-level size, duration, dimension and frame limits are not a process sandbox.
- Localhost origins remain trusted for local application access. Share-mode proxy deployment, Secure-cookie behavior and log/token handling were not validated through a real remote TLS proxy.
- Multi-file target additions can retain earlier accepted entries if a later item is rejected; source and Face Manager temporary-file cleanup still follows existing retention behavior. Successful source files remain referenced for project reload. No user files were deleted.
- The backend stores user attestation and scope; it cannot independently prove a subject’s identity, age or real-world consent. No real media, GPU, egress-denial or clean-host test was run.

These limits do not block P7A under the current lenient gate. P7B is the next stage; none of the listed limits should be described as proven absent.
