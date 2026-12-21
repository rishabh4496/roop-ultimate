## 2026-12-21 open blockers

### (A) Owner decisions

- P2 occlusion-weighted alignment cost (needs an occluder map before alignment; GPU cost, render change)
- P2 ownership receipt and contact hysteresis semantics ("observed" / "uncertain" definition)
- P3 `protected_compose` production wiring (no production caller; live composite takes no hard mask)
- P4 `decide_temporal_step` and `build_quality_event` emitters (no runtime caller)
- P6 review_events route, UI consumer and retention/privacy policy
- P6 export receipt producer (nothing builds the receipt `validate_export_receipt` expects)
- P6 queue lifecycle enforcement vs observe-only (the audit does not block today)
- P6 `repository_commit` install-state check (would force reinstall after every update)
- The flat 0.80 `restore_ultra` profile damping review
- `refund()` cap loosening
- Yaw index 0-vs-1 ambiguity
- Stereo roll is exact only for equal-shape pairs

### (B) Owner data / hardware

- STRICT_FREE or approved weights (registry has 0 STRICT_FREE)
- P1B pinned-artifact smoke
- P1F calibrated shots
- Clean-host install and update/rollback
- GPU soak and physical RTX 4070 / 3060 / multi-GPU runs
- Real-media A/B and real-clip runs
- Publisher trust (release key, trust store)
- Live e2e that needs a running backend
- `verify:atier` (needs root `node_modules`)
- macOS ffmpeg checksums (no published checksum)
- QUALITY_LOCK regeneration after the change set is committed (`track_permission.py` digest stale; see `P4C_QUALITY_LOCK_DRIFT.md`)

### (C) Untouched local leftovers

- Scratch files `G:\pinokio\tmp_*.txt` (outside the repo, not deleted)
- `.worktrees/base-check` checkout (ask before removing)
- Nothing committed or pushed in this session

## Earlier sessions (kept)

# Current checkpoint notice — 2026-12-21 10:35 UTC (PAUSED, 42/42 BOUND)

Read [PAUSED_CHECKPOINT_20261221_P8G_COMPLETE.md](PAUSED_CHECKPOINT_20261221_P8G_COMPLETE.md) and [LIVE_STATUS.md](LIVE_STATUS.md) first. They supersede every older blocker list in this file.

- **Stage gate status:** **42/42 accepted (`P0A–P8G`)**, `valid=true`, `0` errors, `166` warnings, `next_stage=null` (ledger SHA-256 `d383472cb2c957cddcec389e7b76d853d6240a6a781a7dd03832103c6825e05e`). P7D, P8A–P8G, post-review hardening, 18 exception-visibility fixes, CI gap fix, and `update_manifest.json` regeneration are complete.
- **Current open blockers (shipping remains `BLOCKED / UNVERIFIED`):**
  1. **Model rights / weights (`STRICT_FREE`):** `app/artifact_registry.json` (126 entries) has `0` `STRICT_FREE`, `8` undownloaded `CANDIDATE`, `103` `BLOCKED_UNKNOWN`, `15` `BLOCKED_INCOMPATIBLE`. Parent `app/models` holds only blocked/unlisted files (never copied). RTX 4070 runtime itself is ready (`torch 2.7.0+cu128`, ORT `1.23.2`, TRT `10.9.0.34`, driver `621.40`, ~`9.6 GB` free).
  2. **Offline root `npm ci`:** `%LOCALAPPDATA%\npm-cache` holds `62/157` root lockfile tarballs; `44` required packages are missing (`typescript@5.9.3`, `ws@8.21.3`, `express@4.22.3`, `multer@2.4.0`, `vite@8.3.0`). React V2 `typecheck`, `atier:check`, `verify:atier`, and `test:e2e` need network `npm ci`.
  3. **Physical / release qualification:** multi-OS/RTX 3060/4070 runs, 600-frame counterbalanced A/B, soak tests, live-media E2E, clean-host install/update, and production publisher trust are unverified.
  4. **Local non-blocking residual tests:** `test_phase_harness_contracts.py` (67 modules lacking `load_tests`), `test_stage_telemetry_and_busy.py` (`DeferredHash` vs P7A `finalize_inputs`), missing `kornia` (1 test), missing ONNX weights (9 tests), 4 P1A `BLOCKED_UNKNOWN` errors (`scrfd_10g_bnkps`), Windows symlink skips (`[WinError 1314]`), and un-rerun post-hardening full non-GPU suite.
- **Preserved worktree:** `904` dirty/untracked entries, `0` active subagents, `0` background tasks, no commits/pushes.

---

## Historical notice (superseded by PAUSED_CHECKPOINT_20261221_P8G_COMPLETE.md) — 2026-12-21 09:38 UTC

Read [PAUSED_CHECKPOINT_20261221_P7D.md](PAUSED_CHECKPOINT_20261221_P7D.md) first. It supersedes every older status in this file. Current ledger: valid=true, 0 errors, 146 warnings, 34/42 accepted, next P7D; P7C is bound PASS_WITH_LIMITS. P7D broad non-GPU suite: 178 failed, 9,579 passed, 140 skipped, 464 deselected, 2 xfailed, 4 errors, exit 1. The exact failure index is P7D_FAILURE_TRIAGE.md. Preserve the worktree and do not start P8 before P7D acceptance.

---

# Live blockers — 2026-12-21T07:17:00Z (historical; superseded by LIVE_STATUS.md)

> Current blocker and ledger status: [`LIVE_STATUS.md`](LIVE_STATUS.md), updated 2026-12-21 08:27 UTC.

## Live override — 2026-12-21T07:17:00Z

This list supersedes the older blocker list below. The root lenient playbook SHA is `95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b`; pinned stage manifest SHA is `ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39`.

- **Ledger invalid:** P0A–P6D, P7A and P7B have 33/42 receipt records and stored next stage P7C; P7B is `PASS_WITH_LIMITS`. Latest validator result after manifest regeneration is `valid=false`, 3 errors: `docs/development/CONTRIBUTING.md` and `update_manifest.json` lack receipt ownership, and computed P0A conflicts with stored P7C.
- **P7C is not bound:** the exact combined suite currently has 53 passed, 6 failed, 1 skipped. The six failures are in Windows local-origin clone setup (Git interprets the temp path as an SSH remote) before updater assertions. Test-harness repair is active; rerun the whole exact suite afterward.
- **P7C security/transaction review findings:** unsigned candidates can still be admitted as `SAFE`; update does not hold a runtime job-admission fence through activation; Pinokio post-update package mutations are not reverted when source rollback runs; staging root lacks symlink/outside-path confinement; the legacy `sync` CLI can bypass gated apply. These are not accepted as optional limits; close or explicitly redesign each before binding.
- **P7C evidence freshness:** SBOM suite previously passed 9 tests with declared-inventory-only scope. Generated-manifest checks passed before the latest safety edits and must rerun. No P7C receipt exists.
- **P7D incomplete:** CI/docs static review found no blocker, but required Python, integration, and React runs plus support matrix, readiness receipt, evidence and independent review are pending.
- The old full-suite log (9,559 passed, 52 failed, 4 errors) predates current edits and is not current evidence. No commit or push.

## Current blockers — P7C is not accepted

- **Updater bypass:** `update.js` previously called `update_manager.py sync`, which could stash tracked edits and fast-forward around manifest/health gates. The launcher now calls `apply`; verify the matching failure marker still stops all later dependency and UI-build steps.
- **Transaction recovery/rollback:** `.update-transaction.json` had no recovery reader, and unexpected exceptions after activation could return without rollback. These need idempotent recovery and regression coverage that never resets arbitrary dirty work.
- **Release-input inventory:** `SENSITIVE_FILES`/manifest generation must include `react-ui-v2/package.json`, `react-ui-v2/package-lock.json`, and `app/artifact_registry.json`; confirm the generated manifest and `--check` output.
- **SBOM scope:** current SBOM covers declared Python/npm inputs, not installed wheel closure, notices/licenses, binaries, or model inventory. Do not claim those inputs unless generator and tests actually cover them; record residuals truthfully.
- Required P7C tests and independent final review have not been completed in this checkpoint. P7C must remain unbound until current evidence exists.

## Closed P7B limits carried forward

- Output verify-to-stream path replacement race and stale-v1 transaction-recovery test gap carry to P8G.
- Real completed-job PNG/video signing and serving through API/UI remains unverified.
- The full non-GPU suite's historical 52 failures/4 errors predates current edits; it must be rerun before P7D/P8G release assurance. No release is qualified.

---

# Historical blockers — 2026-12-21T05:10:20Z (superseded)

## P7B — signed final-byte provenance and publication

- v2 helper is currently unused and uses HMAC; no Ed25519/JCS dependency is installed in the current environment. A bounded helper lane is working only on the v2 module, its tests, and requirement pins.
- Production v1 receipt writes occur before API post-processing. Outputs are marked complete and listed/served without checking final-byte receipts. The main orchestrator owns the integration and will add caller/consumer tests before binding.
- Existing P7B manifest anchors are stale and the pinned command alone misses v2 wiring. Preserve the manifest and record evidence honestly; any correction needs reviewed manifest/validator hash-chain handling.

### P7A resolved

P7A is accepted in the ledger as `PASS_WITH_LIMITS`; its current residual risks are recorded in `docs/audits/2027-v5/P7A.md` and its receipt. The previously reported P7A high blockers are superseded by the final tests and independent review.

---

# Live blockers — 2026-12-21T03:00:14Z

## P7A HIGH severity: revocation can race render dispatch

An independent review found that a project consent revocation can occur after the API authorization check and before `batch_process_regular` begins. The stop flag and `roop_globals.processing` state can then be reset/overwritten, allowing render work to continue after revocation. A synchronization fix and deterministic test are in progress. This is a verified core security issue, so P7A must remain unbound until the fix, tests, and re-review pass.

## P7A HIGH severity: project revoke leaves preview authorization active

Preview consent sessions use independent in-memory project IDs, so revoking the durable project consent neither invalidates already-issued preview tokens nor prevents a fresh ephemeral preview grant. The preview route, grid sweep, and preview upscale must be tied to the current durable project consent scope and fail after revoke. A deterministic cross-path test and fix are queued; P7A remains unbound.

## P7A MEDIUM: saved-project restore bypasses decode admission

`routes_projects._load_into_runtime` was updated to call source-image and target decode checks before extraction or frame refresh. Project load/resume tests passed 3/3 and independent call-graph review confirms headless render uses the same loader. The final combined P7A rerun is still pending; actual corrupt-video decoder isolation remains unverified.

## P7A MEDIUM: permissive local browser Origin set

Default loopback mode allows every `localhost`, loopback IP, and `*.localhost` origin without a per-launch token. Remote web origins are refused; local development-server origins remain a conditional local-process CSRF surface. Carry as a documented limit unless a safe dev-origin policy can be enforced without breaking same-origin production UI.

## Carry-forward limits (not yet final review sign-off)

- Local consent remains an operator self-attestation, not proof of real-world authorization. Revocation cannot retract already-rendered or already-exported frames.
- Remote sharing depends on a correctly configured same-host HTTPS reverse proxy; the app has no TLS listener. Proxy trust must remain loopback-only.
- Full OS-level egress denial, decoder process isolation, aggregate multipart body limit before framework parsing, and a real threaded revocation race are not yet verified.
- The final P7A review must re-evaluate the project restore path against media decode limits.

---

# Open findings — 2026-12-20T23:32:07Z (supersedes the 2026-12-20 list; old text kept below as history)

## UPDATE 2026-12-20T23:52:01Z — the 52 failures are now ATTRIBUTED (read this before the older text below)

Work stopped here at the owner's request. Nothing after this block was run. Evidence: `logs/final/ATTRIBUTION.md`, `fails-at-base-too.txt`, `caused-by-branch.txt`, `failing-files-BASE.log`.
Base check = clean detached checkout of the SAME commit (0a15811) at `.worktrees/base-check` (do not remove without asking the owner). "Passes at base" therefore means old tracked test + old code; many of these tests are uncommitted edits in the feature worktree.

Of 74 failing test IDs (the 41 failing files re-run alone): **30 fail at base too (pre-existing)**; **41 fail only in the feature worktree**; 3 are in test files that do not exist at base.
Four Haiku workers examined the attributable ones. **Fixed (uncommitted, NOT re-verified by me afterwards; the full suite was NOT re-run):**
1. `app/roop/face_util.py` ~290-300 (`_admit_buffalo_l_embedding_namespace`): admission loop now runs before the bundle-membership check. Fixes `test_p1b_admission_loaders.py` and `test_p1b_builtin_loader_admission.py` (each passed alone by node id). Adjacent file `test_p1b_faceanalysis_admitted_bundle.py` was NOT re-run.
2. `app/roop/procmgr_tracking.py` 1166-1168: literal `if dist <= 0.5:` restored (the helper `_embedding_update_allowed` is still used by the ada branch). Fixes `test_track_reid::GateRelationTest`. Worker says the file is LF, not CRLF: check.

**Remaining = OWNER DECISIONS, not mechanical fixes (nothing was changed for them):**
- **P2C fail-closed association vs old tests** (8 tests): `test_track_reid::NewcomerAbsorptionTest::test_stranger_does_not_join_the_targets_track`, `test_track_crossshot` x3, `test_track_stitch::...inherits_the_owners_source`, `test_selected_track_hold` x2. New behaviour: with no calibrated margin, same-shot alternatives abstain (`non-unique-alternative-abstained`) and `selected_routing` withholds (`REFUSED_MARGIN_UNCALIBRATED`). Decide: update the tests to the fail-closed contract, or revert P2C behaviour. Risk: with a single selected person, any other same-shot candidate within 0.75 now stops locking entirely (broad on real footage). Uncommitted edits already changed `test_track_crossshot.py` (renamed a class, removed `test_the_rescaled_floor_would_have_refused_the_kiss_track`) and `test_selected_track_hold.py`; review that they did not weaken coverage.
- **P1B strict-free admission** blocks `scrfd_10g_bnkps` and `retinaface_r50` (`BLOCKED_UNKNOWN` in `app/artifact_registry.json`): 23 setup errors in `face_engine/tests/test_pipeline.py` + 2 in `test_boosted.py`. Not fixable without loosening P1B; needs a rights decision. `kornia` is missing from the app venv (3 `test_boosted` tests fail at base too).
- **Stale tests vs intentional new behaviour:** `test_stage3_dfm_adapter::test_feed_is_bgr_nhwc` (dfm_swapper now rejects blobs outside [0,1]), `test_stage27...::test_target_faces_info_dimensions` (pose label "unknown" instead of "Front"), `test_nvof_pipeline` (expects `TemporalMaskSmoother(flow_tier=...)`; flow tiers live in `temporal_smart_skip.py`), `test_p1g_asset_privacy::...library_embedding_cache_invalidates...` (fixture lacks `embedding_space_id`, result is now a tuple).
- **WIP / unimplemented:** `test_source_portfolio` (`ProcessMgr._route_source` missing; `source_portfolio.py` untracked), `test_stereo_epipolar_disparity` (`compute_roll_angle`, `geometric_alignment` missing), `test_temporal_identity` (`TemporalIdentityStabilizer.from_env()` not in ProcessMgr).
- **Environment:** `buffalo_l` absent from the feature `app/models` (`test_recognition_pipeline`, `test_stage0_benchmark`).

Consequence: the full suite is still red and P7D/P8G still cannot bind (the binder refuses a FAIL gate; do not relabel it). P7A-P8F can be bound once their manifest suites are re-run.
Stray files from a worker, outside the repo and not deleted: `G:\pinokio\tmp_run1.txt tmp_run2.txt tmp_n1.txt tmp_n1b.txt tmp_n2.txt tmp_n2b.txt tmp_n3.txt`.


## 1. FULL SUITE RED — 52 failed, 4 errors (unattributed) — fix first

Run once after the last edit: `python -m pytest -m "not gpu" -q -p no:cacheprovider -rfE --ignore=face_engine/tests/test_angle_resilience.py --ignore=face_engine/tests/test_guardrails.py` → exit 1, **52 failed, 4 errors, 9559 passed, 132 skipped, 457 deselected, 2 xfailed**, 12:02.
Logs: `logs/final/full-suite-not-gpu.log`, `logs/final/failing-files.txt` (41 files), `logs/final/failing-files-isolated.log` (re-run of only those files: 54 failed, 23 errors, so they reproduce alone), `logs/final/failing-reasons.txt`.

- **Not attributed.** It is unknown which fail at base HEAD and which are caused by the uncommitted branch work (the branch has hundreds of uncommitted edits from earlier sessions; this session's own source edits to ProcessMgr.py were one variable rename). Do not claim either way. Method: Section 6 of `NEXT_AGENT_PROMPT.md` (separate clean worktree of HEAD, same failing list, compare).
- Seen so far: `test_exception_visibility::test_no_new_silent_broad_handlers` reports 9 silent broad handlers in `roop/ProcessMgr.py` (6 accepted) and 1 in `roop/track_permission.py` (0 accepted); the rest are track/identity/bench/admission/ort tests. The error group `face_engine/tests/test_pipeline.py`, `test_boosted.py` needs a GPU/model.
- **Collection errors already at base HEAD** (so not caused by this work): `face_engine/tests/test_angle_resilience.py` imports `AngleResilientSCRFD` and `face_engine/tests/test_guardrails.py` imports `DENSE_MAX_YAW_DEG`; neither name exists in any source file. They were ignored in the run, not edited. Memory note: tilted-face work was a stub since an older commit.
- Lenient rule: FAIL = failing test in newly changed core code. Until attribution, P7D and P8G stay unbound (the spec builder already marks them FAIL on this log).

## 2. Stages not bound

P7A-P8G (11 stages). Code exists; see `CURRENT_CHECKPOINT.md`. Stage logs predate the wiring edits to `app/api.py` (snapshot_seq, decode limits) and `distributed_render.py`; re-run them before binding.

## 3. UNVERIFIED / NOT_RUN everywhere (record, do not "fix")

No physical RTX 4070 / RTX 3060 Laptop / CPU-only / multi-GPU runs; no 600-frame counterbalanced A/B with null controls; no soak; no real-media/clip runs (P2C association, P4 temporal, P6D export); no clean-host install/update/rollback; no independent review seats; no rights/calibration corpus (default w600k artifact stays blocked); `npm run typecheck`, `atier:check`, `verify:atier` (TypeScript package not installed; installing is forbidden), `test:e2e`, `npm ci`; P8D/P8F GPU-marked suites (error at setup: no GPU/models); P8E perf-marked tests (skipped/deselected).

## 4. Known shortcuts / traps

- Manifest paths for P1D and P1F lack the `app/` prefix (pre-existing typo; real files are in `app/tests/`). `tools/audit_stages.py` passes `-k "not Endpoints"` with literal quotes, so `P0D.safe-path-tests` shows exit 4; run it by hand (13 passed).
- `P6A.project-tests` once failed with `WinError 145` (temp dir not empty) when run while other suites ran; alone it gives 52 passed. Do not run suites in parallel.
- A SENSITIVE_FILES change for the React package files was reverted: it made `update_manifest.json` stale (4 HEAD-manifest tests). Regenerate the manifest (`python tools/gen_update_manifest.py`) before re-adding.
- `react-ui-v2/src/engine/types.generated.ts` must be regenerated with `npm run types:export` whenever `app/settings.schema.json` changes (a readiness test compares them).
- `docs/audits/V5_READINESS_RECEIPT.md` (written mid-session) is older than `docs/audits/2027-v5/RELEASE_VERIFICATION.md`; trust the latter.
- Legacy `face_engine/pipeline/provenance.py:77` still falls back to the fixed string `offline_standard_profile:cuda:12gb` (not changed).
- Binding changes: `tools/bind_lenient.py` now also claims live changed files no other receipt owns into the stage's `changed_paths` (field `unowned_changes_claimed_at_bind`), which is how lenient mode avoids the hash-exact ownership trap for source files.

---

# Historical blockers (2026-12-20T22:10:41Z, superseded)

# Open findings at pause — 2026-12-20T22:10:41Z

Paths below are relative to `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`. The authoritative live state is in `CURRENT_CHECKPOINT.md`; older findings below are retained as history and must be rechecked before use.

## P2C — independent review decision FAIL

The review is `docs/audits/2027-v5/evidence/reviews/P2C-independent-review-20261220-final.{json,md}`.

1. **Single-person near-tie:** `selected_routing.py` accepted a strictly better candidate at margin 0.0 when the caller supplied no calibrated margin. The selected-route fix now withholds multiple eligible faces for one selected person and adds a 0.01 near-tie regression; focused file run passed 24 tests. This fix still needs the exact full P2C suite, refreshed matrices, and independent delta review.
2. **Durable track binding:** the reviewed snapshot used an uncalibrated nonzero `gate_margin` in live source-track binding. Later interrupted lanes edited durable association/prepass/tracker code and tests, but their final state and test outcomes are not verified. Do not claim theoretical tracker NIS as empirical calibration. Inspect the live diff before deciding whether the finding is resolved or safely disabled.
3. **Pixel ownership:** P2C separates identity from render permission and denies coasted/imputed/occluded/unknown observations, but partial-mask ownership and final pixel proof are carried to P2D. Do not use P2C matrices to claim a render succeeded.
4. **Rights/calibration:** no authorized subject-disjoint calibration corpus or current rights adjudication is present. The default w600k artifact remains blocked/incompatible. Do not invent a threshold or route through blocked weights.

The prior P2C manifest test run is baseline only: exact suite 199 passed / 5 skipped; expanded focused suite 489 passed / 5 skipped. Both exited 0 before later changes. The selected-route focused regression passed 24 tests, but that is not a full P2C run. Rerun the exact suite once after relevant edits settle, regenerate the synthetic matrices, and obtain one independent review of the final diff. The saved review decision is FAIL for its pre-fix snapshot; it must not be reused as if it reviewed later code.

The handoff playbook now requires capability-scoped, risk-based gates. It does not erase these findings or change the executable validator. Keep uncalibrated routes disabled/abstaining until a safe fallback is demonstrated; continue only work that is independent of that capability.

## Other open gates

- **P2D:** requires its own adverse-case matrices/checks, hard-protection evidence, ownership proof, independent review, and exact manifest suite. Earlier scene-cut reset tests do not accept P2D.
- **P3–P8:** all remain unaccepted and must be completed in manifest order.

---

# Historical blockers — 2026-12-20 19:05 UTC (pause handoff; superseded)

Paths are relative to the worktree `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`.

## 1. Immediate test regressions to fix first (from last edits before pause)

- **`P2C` (`app/roop/swap_identity.py:49`)** — `P2C-identity-tests-20261220T185911Z.log`: EXIT `1`, `2 failed, 183 passed, 5 skipped`:
  - `app/tests/test_swap_identity_isolation.py::TestValidate::test_rejects_non_finite_zero_and_non_numeric`
  - `app/tests/test_swap_identity_isolation.py::TestSourceCache::test_zero_embedding_no_longer_becomes_a_cached_zero_latent`
  - Root cause likely: wording changed from `"zero vector"` to `"zero or overflowing vector"`. Keep `"zero vector"` message for zero norm and a separate message for non-finite overflow.
- **`P3B` (`app/roop/ProcessMgr.py:7236,7316`)** — `P3B-compositor-tests-20261220T185911Z.log`: EXIT `1`, `1 failed, 187 passed`:
  - `app/tests/test_mouth_custody.py::SilentVideoFallbackTest::test_processmgr_decides_its_fallback_through_that_function`
  - Root cause likely: source-string check expecting `not _mouth_fallback` where it was replaced by `not _restore_mouth`.

## 2. Open findings from independent read-only reviews (`P2C`, `P2D`, `P3B`)

Fixes for the highest-impact items were applied before pause (see `CODE_CHANGES.md`), but **none of `P2C`, `P2D`, or `P3B` have been re-reviewed yet**:

- **`P2C` remaining open items:**
  - `P2C-04` (medium, partial): `swap_identity.py` norm overflow fixed; `RecognitionModelSpec` still lacks canonical `embedding_space_id` and `IdentityBank.match` takes no `model_name`.
  - `P2C-05` (medium): pin lifecycle/staleness (`identity_pins` not sanitized, `resolve_pin_tracks` ignores `person_id`/`track_id`, pinned tracks bypass vetoes unconditionally, line 2478 seeds `person_owner`).
  - `P2C-06` (medium): `ada_sum`/`ada_mean` updated outside `w600k` outlier gate; `bystanders_from_tracks` uses `emb_n` even when `embedding_key='ada_mean'`.
  - `P2C-08` (medium): fixed `1e5` sentinel instead of dummy slack rows/columns; Kalman updates lack SPD/Cholesky & Joseph-form covariance.
  - `P2C-09..12` (low): `target_selection` legacy upgrade, `swapper_contract` dim/namespace, `_bridgeable`/`check_discontinuity` fail-open, `_pinned_tracks` cleanup.
- **`P2D` remaining open items:**
  - `P2D-03` (HIGH): `TemporalOcclusionEngine` in `app/roop/procmgr_masking.py:1558` is write-only/dead (`observe()` never called, `_occlusion_decision` unread).
  - `P2D-05` (medium): `face_overlap.py:365` sets `claims[j]=None`, then `ProcessMgr.py:5465` falls back to `protect_frame_non_targets` with different IoU rule.
  - `P2D-06` (medium): `procmgr_masking.py:1752` zeroes `mask_occluder` unconditionally on `face_contact.unreliable(target_face)` when `Mask_RealityUX` ran.
  - `P2D-07` (medium): `occlusion_governor.py:349` returns `(None, [])` when `target_face` cannot be matched in `detected_faces`.
  - `P2D-09` (medium): `app/roop/mask_occlusion.py` does not exist in worktree (actual files: `occlusion_mask.py`, `temporal_occlusion.py`, `Mask_Occluder.py`, `occlusion_governor.py`).
  - `P2D-11..12` (low): `_restore_original_plate()` wipes earlier faces on multi-person frame error; `FlowHysteresisFuser` eviction/scaling/lock notes.
- **`P3B` remaining open items:**
  - `P3B-3..6` (low): `preserve_visible_teeth` outer-lip slice, silent non-finite return when `original_plate is None`, pre-existing passthrough handlers bypassing `_swallowed`, stale `_swallowed` line-number labels in `surface_relight.py`/`uv_baker.py`.

## 3. Environment gaps (not code bugs)

- **Worktree `app/models` lacks ONNX weights** (`G:\pinokio\api\roop-ultimate\app\models` has 8.1 GB, not copied into worktree):
  - `app/tests/test_bench.py`: 5 failures (`build_catalogue` / `_enhancer_model` return `None` when weights absent).
  - `app/tests/test_swap_batch_equivalence.py`: 4 errors (`hyperswap_1a_256.onnx` absent).
- **`react-ui-v2` missing `typescript` in `node_modules`:**
  - `npm run typecheck`, `npm run atier:check`, and `npm run verify:atier` fail on `Cannot find module 'typescript'`. (`lint`, `types:check`, `test:render-checks`, `build`, `verify:offline` all pass.) Do NOT install packages without owner approval.
- **Pre-existing full-suite env items** (see `TESTING.md` / `logs/full-suite-20261220-handoff-summary.txt`): `app/facesets/anushree.png` missing, `app/config.yaml` missing, `test_verify_ort` dual ORT install, `test_segment_heap`, GPU/perf/real-media suites.

## 4. Carried limits on accepted stages (`P0A–P2B`, all `PASS_WITH_LIMITS`)

- **`P2A` (`P2A.json`):** No authorized real-media 270°/mixed-roll/clip-edge baseline, sealed holdout, or live latency/VRAM numbers. Rescue budget defaults are proposed values. `P2A-R2-01..04, 06` carried forward (`P4C`/`P8G`).
- **`P2B` (`P2B.json`):** No production caller passes live occlusion `weights=`/`predicted=` (`ProcessMgr.py:5878` aligns before `process_mask` at `6400`); no authorized real partial/profile render. `P2B-01` (HIGH → `P4C`): `CANONICAL_FACE_3D_5[2,1]=-0.095` retains `-35.0°` frontal pitch bias vs ArcFace 5pt template (kept unchanged as archived `angle_maths.md:1530` constant pinned by `tests/test_angles.py`). `P2B-05` remainder, `P2B-07`, `P2B-10` carried → `P8G`. `engine3d` stays disabled (zero production imports verified).
- **`P1G` (`P1G.json`):** `P1G-NEW-1` & `P1G-NEW-2` were subsequently fixed in code (`app/api.py`, `app/safe_paths.py`, `app/source_gallery.py`) with regression assertions, but `P1G` receipt hashes still point to the accepted snapshot (lenient mode warns only). `P1G-NEW-4` (HTTP endpoint tests) and `P1G-R3` (`abspath` `source_id`) remain open.
- Earlier accepted stages `P0A–P1F`: see each `docs/audits/2027-v5/<ID>.json`.

## 5. Unproven / needs owner

- Restored stabiliser pipeline has unit tests only — **never run on a real render**.
- Any install, model download, `app\env` change, owner media access, commit, or push requires explicit owner approval.
- Hardware/media absent here (RTX 3060 / 6 GB, Linux, macOS, authorized real footage, soak runs) — record `UNVERIFIED` / `PASS_WITH_LIMITS` honestly, never fabricate measurements.
