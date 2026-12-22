# P7A follow-up, 2026-12-23 - access, consent and privacy

**Disposition:** `PASS_WITH_LIMITS`. Branch `v5-p7a-trust`, base `a67e889`. The record of 2026-12-21 follows below unchanged; `P7A.json` and the ledger are not edited.

## Data flow

| From | To | What | Trust |
|---|---|---|---|
| Browser page | Loopback API (`127.0.0.1:8001`), REST and WebSocket | settings, selections, uploads, previews | untrusted until the Host and Origin checks pass |
| Request body | render worker and queue worker | the swap request | "_" keys dropped: project, consent operation and auto-tune are decided by the server |
| User-typed path | engine | media and facesets on this PC | the user's choice; UNC paths refused |
| Uploaded, project and archive files | decoders | media, `.fsz3d`, `.roop` | untrusted: size and member limits, no pickle on load |
| Engine | disk | projects and consent records (`app/projects`), outputs, logs, crash dumps, caches | local, git-ignored |
| Engine | network | nothing during a render | the update check (`git`) on the System screen, asset repair when run on purpose, share mode when chosen |

## Threat table

| # | Severity | Precondition | Fault and fix | Negative test (`test_p7a_trust.py`) | Residual |
|---|---|---|---|---|---|
| 1 | High | The user visits a hostile page while the app runs | DNS rebinding read settings, projects and output files. Only loopback Host names are answered now | `test_a_rebound_host_name_is_refused`, `test_a_rebound_web_socket_is_refused`, `test_a_host_with_a_user_part_is_refused` | A request with no Host, or two, is accepted; no browser sends either |
| 2 | Medium | A request from the UI's origin or a local program | It could set `_autotune` or `_consent_operation`, which hid a render from history or chose the consent operation | `test_a_browser_cannot_send_internal_render_fields` | - |
| 3 | Medium | Permission withdrawn | There was no button, and the live camera kept running. "Withdraw permission" on each project; it stops the render, queued jobs, previews, auto-tune and the live camera | `test_revoking_a_source_stops_the_live_camera`, `test_withdrawing_a_project_stops_the_camera_and_its_auto_tune`, `test_a_replay_is_refused_by_the_real_record_once_revoked`, `test_a_project_says_whether_it_still_has_permission`, browser test `history lists projects` | Files already made are not recalled. Removing or clearing sources is not a withdrawal and stops nothing |
| 4 | Medium | Auto-tune | Every run was refused, because the replay dropped the project its permission hangs on. It now runs under that permission, on the same bytes only | `test_a_replay_of_other_inputs_is_refused`, `test_auto_tune_needs_the_terms` | Not run on the GPU |
| 5 | Medium | A local request sets the optical-flow weights path | `torch.load` accepted any pickle; a calibration cache was read with pickles on. Both off | `test_no_model_or_cache_file_can_run_code_when_loaded` | - |
| 6 | Medium | `face_engine` started by hand, user visits a hostile page | It accepted posts from any site and any Host name. Refused now, in both of its server modes | `test_face_engine_refuses_*`, `test_ui_mode_proxies_the_api` | Bound to `0.0.0.0` it has no authentication at all |
| 7 | Low | Offline mode | Opening System still contacted GitHub through `git`, which the socket guard cannot see | `test_offline_mode_does_not_ask_github_for_updates` | Other native programs need an OS firewall rule |
| 8 | Low | A crash dump is shared | It carried folders and the user's name | `test_crash_dumps_carry_file_names_not_folders` | File names stay; the terminal and engine log show full paths |
| 9 | Low | Terms not accepted | An output could be re-exported and auto-tune started | `test_re_exporting_needs_the_terms`, `test_auto_tune_needs_the_terms` | Extras tools and faceset import and export do not ask (they swap nothing) |

## Open, for the owner

- `face_engine` bound to a network address has no token. The app never starts it. Refusing that bind, or giving it a token, changes how that separate product is used, so it was not done.
- **Decided 2026-12-23: no token anywhere.** The owner wants the app free to use with no password, first on the PC itself and then in share mode too. On the PC the gap stays as rated (Medium: another program or Windows account can use the API, including reading outputs) and is accepted, which also answers the reviewer's dissent below. **In share mode it is High and accepted by the owner:** anyone who can reach the shared address can use the app, change settings, delete its data and open outputs. Share mode is off by default. What still guards it needs no password: remote HTTPS only, the foreign-Origin refusal, share-mode path confinement, and the `Host` check, which now covers share mode (loopback names, IP addresses, this computer's name, `ROOP_ALLOWED_HOSTS`). The same change keeps the output name template inside the output folder; a saved setting could point a video anywhere. Tests: `test_api_access.py` (`ShareModeHasNoToken`), `test_p7a_trust.py`.
- The live camera asks a checkbox at each start and keeps no scoped consent record.
- One upload request may be 64 GiB; image pixel limits are those of the decoding libraries.
- Removing or clearing sources (not "revoke") does not stop a running live camera.

## Checks

| Check | Result |
|---|---|
| Full non-GPU backend suite | 10,215 passed, 2 failed (Windows temporary-folder cleanup in `test_aux_canary.py` and `test_project_io_nle.py`; both files pass alone, 101 passed) |
| `test_p7a_trust.py` | 28 passed |
| V2 lint, build, browser tests on the demo engine | lint and build clean; 172 browser tests passed, 0 failed |
| Real engine on the RTX 4070 | started on this code; its one project has no permission and shows no button |

**Quality lock:** `--check` names the files already listed in P6D plus `temporal_smoother.py` (the weights-only load, which changes no pixels). The lock was not rewritten.

## Reviews

Four Haiku agents that wrote none of this code audited routes, file handling and privacy, then attacked the fixes. The attack found the `user@localhost` Host and a user name left in a redacted path; both are fixed. A fifth then reviewed the table: it agreed on rows 1, 2 and 5-9, and found rows 3 and 4 tested more weakly than claimed (tests added). It dissents on one rating: the loopback token gap could be called High, which would fail this gate until the owner accepts it. It is rated Medium here.

## UNVERIFIED / NOT RUN

- Outbound traffic denied at the operating system.
- Share mode behind a real TLS proxy.
- A second person on this PC or network trying to get in.

The token removal (after the table above): full non-GPU suite 10,214 passed, 1 failed (Windows temporary-folder cleanup in `test_segment_parts.py`; 17 pass alone). The real engine serves `/` and `/v2/` with no token or cookie.

## Rollback

Revert the commit. Consent records and projects are unchanged.

---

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
