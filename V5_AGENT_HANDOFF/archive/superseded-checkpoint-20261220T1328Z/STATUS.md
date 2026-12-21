# Current pause — 2026-12-20 13:28 UTC

The user paused orientation coding for an Antigravity or Codex switch. Current details live in ORIENTATION_RESTORE_RESUME.md and the two paste-ready prompt files.

- Feature worktree: G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027; branch feat/roop-ultimate-2027; HEAD 0a1581153bab653d8c7257df8d6b3fd2736d8c83; 412 dirty/untracked paths.
- Live validator: exit 0, valid=true, errors=[], next_stage=P1C; accepted P0A–P1B (6/42).
- Orientation supplemental baseline: exit 1, 14 failed, 238 passed, 1 warning. No feature-code edit was made after that baseline in the paused attempt.
- Current child-agent cap: five maximum; zero active at pause.
- No commit, push, install, download, full suite, real-media test, or GPU regression render.

This block is current. Older records below are historical and must not override it.

# Current status — paused for Claude Code

## P1C progress: uv 0.8.22 archives pinned (2026-12-20 12:12:31 UTC)

Owner approved downloading the uv archives ("Yes, download"). All six astral-sh/uv 0.8.22 release archives were downloaded to an isolated scratchpad dir (never executed). For each, the local SHA-256, the digest in the GitHub release API and the upstream `.sha256` sidecar file all agree:
- uv-x86_64-pc-windows-msvc.zip 20,716,936 B `5049375aa2a5162f132b2c1cb992e25d42d47d934cab8c174dbe6f60973dcc12`
- uv-aarch64-pc-windows-msvc.zip 19,319,047 B `dbb3a5bd06d20c9ab8bb9a79c7c4fb5832ca1c7ba5f231a020bc92e5a3c6dcf4`
- uv-x86_64-unknown-linux-gnu.tar.gz 21,291,955 B `741ff1f5742c5a4a25d2f829e8395355e43f7a5ae2ebc6368e9ae2df0efb69cf`
- uv-aarch64-unknown-linux-gnu.tar.gz 20,161,008 B `726b72a137fda33565143325f7d31c42cd30ff9ccdf067e00d124d37b4081cb2`
- uv-x86_64-apple-darwin.tar.gz 19,569,884 B `76638fdcfa91357858771551a1c88de1f7c3b270b33ab1866f8a0618d9e442d8`
- uv-aarch64-apple-darwin.tar.gz 18,194,566 B `3f61099e261e449527141dbf125629fab33ad696468c8c90cebbac40185a306c`

Code: portable/bootstrap.py (`UV_VERSION`, `UV_SHA256`, build_bundle verifies fresh and existing uv archives), portable/run.bat (certutil+findstr check via `:verify_uv`, before tar), portable/run.sh (sha256sum/shasum check `verify_uv`, per-platform digest). The batch hash check was exercised against the downloaded Windows zip with a good and a bad digest (exit 0 / exit 1); run.sh was NOT executed (no POSIX host here). Test: app/tests/test_p1c_offline_bootstrap.py 15 passed (checks the three files agree). Hashes now: bootstrap.py `bc5b566b6a7dc73d06a06050e39625407537db9eb2fa4d7ed6013fc29f62b2e5`, run.bat `befa190f19cbb5ee26e3fd750eebf2238bc640867e43c12e062314102bf2e3b3`, run.sh `b7ec9cdf3b4e72d0813329bea5f212ef8d686e276ebafcbe0d1ab782aca658bd`. Deferred rows added for run.bat/run.sh (owner P1C); the validator reports exit 0, valid, next_stage=P1C.

Still open for P1C: clean installs on 4070 / 3060 6 GB / CPU hosts, npm/pip online and offline-denied runs, offline bundle cold/second boot/interrupt/repair/upgrade/rollback, FFmpeg binary smoke (the run was blocked by the permission classifier), uv archives not unpacked or executed by me. On Windows git sees run.sh as mode 100644 (filesystem artifact); do not commit that mode change.

---

## P1C progress: FFmpeg archives pinned (2026-12-20 11:46:26 UTC)

Owner approved downloading the FFmpeg archives in chat ("Yes, download"). Downloaded into an isolated scratchpad dir (never executed; a smoke run of the Windows binary was blocked by the permission classifier and NOT retried):
- GyanD/codexffmpeg 8.1.2 `ffmpeg-8.1.2-essentials_build.zip`, 109,728,040 B, SHA-256 `db580001caa24ac104c8cb856cd113a87b0a443f7bdf47d8c12b1d740584a2ec` = the digest GitHub's release API publishes (independent match).
- BtbN autobuild-2026-12-19-13-21 `ffmpeg-n8.1.4-43-gfc652537fd-linux64-gpl-8.1.tar.xz`, 62,399,240 B, SHA-256 `7148feebc565bc7d50d7e20323a8246de80da9c17547f70e0d7061dc081ea883` = GitHub's published digest. BtbN prunes old autobuild tags: the pin can 404 later; re-pin, never float on `latest`.
- evermeet.cx `ffmpeg-8.1.2.zip` 26,037,786 B `e91df72a1ee7c26606f90dd2dd4dcccc6a75140ff9ea6fdd50faae828b82ba69` and `ffprobe-8.1.2.zip` 25,941,651 B `399b93f0b9862f69767afa343e90c2f48d7e7958cadbb6deb76a012d0e3b7ce3`: NO upstream checksum exists, so these are trust-on-first-download pins (server redirects to e.deolaha.ca:4242).
- Code: `portable/bootstrap.py` now has `FFMPEG_PINS` (url + SHA-256), `_expected_ffmpeg_sha256`, and verifies every built-in download/vendored archive without needing ROOP_FFMPEG_SHA256 (an override URL still needs its own digest offline). bootstrap.py SHA-256 `de86707ae7d68cdf3285738739514f69eaf5649470bf8af21969eed3f21b3acb`. Tests: app/tests/test_p1c_offline_bootstrap.py 14 passed (2 new).
- Ledger: deferred rows for bootstrap.py and the test refreshed; validator exit 0, valid, next_stage=P1C, ledger SHA-256 `75c0a32926702b5884bafc3b58e1548502ccb5354a5423cc38f849815c1200d2`. P1C is still NOT accepted: uv archive pins (portable/run.bat, run.sh, build_bundle uv 0.8.22), npm/pip clean installs on 4070/3060/CPU hosts and offline-bundle tests are not done.

---

## P1B ACCEPTED by the live validator; re-registered after the ponytail review fixes (2026-12-20 10:57:37 UTC)

Owner gave written approval in chat to edit the manifest/validator pin and to continue ("do whatever the edits you want to do ... unlock the blockers and gate verification").

- Live validator: `py -3.15 scripts/verification/validate_v5_stage_ledger.py docs/audits/2027-v5/stage-ledger.json --root .` exit 0, valid=true, errors=[], **next_stage=P1C**. Accepted prefix P0A-P1B = **6 of 42**. Log `V5_AGENT_HANDOFF/logs/ledger-validation-after-P1B.log` SHA-256 `8da224c9489f84b1cf3b66831ccd59e71f7b19ced2cf410bd142c6072bc32038`.
- Branch feat/roop-ultimate-2027, HEAD 0a1581153bab653d8c7257df8d6b3fd2736d8c83 (no commit made), 403 changed/untracked paths (was 392).
- Ledger SHA-256 `0babc05d7f1fbae214f5177ae279101d646c96804ecd68739e1e08bb253dac58`; manifest SHA-256 `ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39` (was 04339cf8...8222); validator SHA-256 `5783aeefeb9f3839cc9857240844d79342820a919665dd773cd88e1173245d8e` (only the MANIFEST_SHA256 pin on line 12 changed); P1B.json SHA-256 `710b891dddbbb62cf9114f687de7ea8e29972c6b94f01051477660930e581d1d`.
- Manifest amendment: added `<ID>.INDEPENDENT-REVIEW` (`evidence_kind: review`) contracts for the 26 stages that lacked one; repointed P1E and P1G test paths to app/tests/. Validator logic unchanged. Details and the backups of the originals: `AMENDMENT_manifest_review_contracts.md`, `backups-pre-manifest-edit/`. P0A-P1A reviews examined the OLD manifest (their receipts were re-bound, not re-reviewed).
- Code fixes made for P1B (all uncommitted): trt_quant source-ONNX binding is mandatory (source_path forwarded by FaceSwapInsightFace.py, stage3_trt_parity_gate.py); trt_session_builder admits before onnx.load; TensorRTFaceSwapper pins and re-hashes its derived graph before the engine; face_util aux-canary rebuild admits before InferenceSession; codeformer_w32.checked_path re-hashes the derived float32-w graph in Enhance_CodeFormer/Enhance_UltraMax before session creation. Tests added/migrated: test_p1b_diagnostic_cli_admission.py (+2), test_codeformer_w32.py (+1), synthetic-admission stand-ins in test_strict_trt_and_sweep.py, test_enhancer_ultramax.py, tests/test_trt_quant.py.
- Evidence (UTF-8 no BOM, COMMAND/CWD/EXIT header; the `20261220T1055Z` in the names is a label, not the clock time):
  - `docs/audits/2027-v5/evidence/logs/P1B-safe-acquisition-tests-final-20261220T1055Z.log` SHA-256 `669eabea6806ae37af3bd3ac0a3ce76f80570dd4b15dbd5c642f3c96ca1c18bc` exit 0, 121 passed, 1 skipped, 16 subtests.
  - `docs/audits/2027-v5/evidence/logs/P1B-compileall-final-20261220T1055Z.log` SHA-256 `2e2114cab68b30dfbeeacb518c64ccff18bad0050bf0bcad34374e6ceefb3b4b` exit 0.
  - `docs/audits/2027-v5/evidence/logs/P1B-supplemental-tests-final-20261220T1055Z.log` SHA-256 `cfff01546835fc9af9eef2fe7b1d24525fd8f22a469ad3bd7e0cd3d9388a6108` exit **1**: 63 P1B-adjacent files, 12 failed / 13 errors / 963 passed. Failing files (test_7_boost_fixes, test_bench, test_exception_visibility, test_fatal_cuda_abort, test_full_benchmark_e2e, test_pipeline_3stage_sync_and_fps, test_stage5b_restorer_chain, test_ultramax_stage4, tests/test_ultramax_e2e) are outside the fixed paths (missing rotation/pose/temporal helpers, hardware/config/threshold tests). Compared against HEAD: none is new.
  - Reviews (Haiku, effort high, read-only; reviewer != writer): `docs/audits/2027-v5/evidence/reviews/P1B-independent-review-final-20261220T1057Z.json` SHA-256 `3ce5fa524c84c90ccdfd3c82bbeb913401ec64e054fa3d988c95cefafe4c9141`, `.md` `4e3cdcd35a51d11265a99f6c0891402b64e9934ef12ca3dfeee17a470a749da4`. Decision PASS_WITH_LIMITS; history of earlier FAIL reviews recorded inside.
- Review fixes (ponytail must-fix 1, 2, 4): swapper derived-graph digest now checked AFTER the engine load, engine dropped and temp dir cleaned on failure; codeformer_w32 fallbacks logged via degrade.swallowed; new test test_aux_canary_rebuild_admits_the_model_before_any_session.
- Agents: 12 Haiku read-only sub-agents used in total this session (max 3 concurrently); 0 active now, cap 5.
- Carried to P1C (limitation text is in the P1B receipt): verify-to-open races, DFM .part admission, tool-only unadmitted loads (inference_optimizer.audit_model_onnx, optimized_processor.dynamic_batch_model_bytes, bench tools), aux_canary reference cannot admit the derived w32 graph (fails open), ModelSplash 100% display, requirements-ci.txt unpinned ranges, zero STRICT_FREE artifacts (P1B-PINNED-ARTIFACT-SMOKE UNVERIFIED).
- STILL BLOCKING later stages: P2A needs the rotation/pose chain (`_rescue_rotated`, `_rotated_pass`, `_unrotate_face_coords`, `solve_pose_5pt`, `CANONICAL_FACE_3D_5`, `TemporalMaskSmoother`, `roop.one_euro`, ...) which is absent from all tracked code and history; owner decision needed (restore from their fork vs reconstruct from angle_maths.md). Hardware/real-media stages (P8G etc.) cannot be verified without the owner's GPU runs and media.
- P1C is NOT started in code: its remaining gaps need (a) digest pins for the FFmpeg archives (portable/bootstrap.py FFMPEG_URLS; Linux entry is a floating `latest` URL; digests are only enforced when ROOP_FFMPEG_SHA256 is set) which need a download or the upstream checksum files to produce, (b) clean installs on a 4070, a 3060 6 GB and a CPU host, (c) network npm/pip resolution. Owner approval/hosts needed.
- NOT done: full playbook read (only P1B/P2A sections), PRECISION/CUDA policy files, full suite, GPU render, real media, P1C onward.

---

## P1B ACCEPTED by the live validator (2026-12-20 10:49:21 UTC)

Owner gave written approval in chat to edit the manifest/validator pin and to continue ("do whatever the edits you want to do ... unlock the blockers and gate verification").

- Live validator: `py -3.15 scripts/verification/validate_v5_stage_ledger.py docs/audits/2027-v5/stage-ledger.json --root .` exit 0, valid=true, errors=[], **next_stage=P1C**. Accepted prefix P0A-P1B = **6 of 42**. Log `V5_AGENT_HANDOFF/logs/ledger-validation-after-P1B.log` SHA-256 `8da224c9489f84b1cf3b66831ccd59e71f7b19ced2cf410bd142c6072bc32038`.
- Branch feat/roop-ultimate-2027, HEAD 0a1581153bab653d8c7257df8d6b3fd2736d8c83 (no commit made), 401 changed/untracked paths (was 392).
- Ledger SHA-256 `2028f68b1dff90149d587e3a1d74d0a4b2fae238566518add3291b0b8bffe89f`; manifest SHA-256 `ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39` (was 04339cf8...8222); validator SHA-256 `5783aeefeb9f3839cc9857240844d79342820a919665dd773cd88e1173245d8e` (only the MANIFEST_SHA256 pin on line 12 changed); P1B.json SHA-256 `941c93c7c0256e76b2e9570119f50abfc2731cd0c74ddef41989d289804d54d4`.
- Manifest amendment: added `<ID>.INDEPENDENT-REVIEW` (`evidence_kind: review`) contracts for the 26 stages that lacked one; repointed P1E and P1G test paths to app/tests/. Validator logic unchanged. Details and the backups of the originals: `AMENDMENT_manifest_review_contracts.md`, `backups-pre-manifest-edit/`. P0A-P1A reviews examined the OLD manifest (their receipts were re-bound, not re-reviewed).
- Code fixes made for P1B (all uncommitted): trt_quant source-ONNX binding is mandatory (source_path forwarded by FaceSwapInsightFace.py, stage3_trt_parity_gate.py); trt_session_builder admits before onnx.load; TensorRTFaceSwapper pins and re-hashes its derived graph before the engine; face_util aux-canary rebuild admits before InferenceSession; codeformer_w32.checked_path re-hashes the derived float32-w graph in Enhance_CodeFormer/Enhance_UltraMax before session creation. Tests added/migrated: test_p1b_diagnostic_cli_admission.py (+2), test_codeformer_w32.py (+1), synthetic-admission stand-ins in test_strict_trt_and_sweep.py, test_enhancer_ultramax.py, tests/test_trt_quant.py.
- Evidence (UTF-8 no BOM, COMMAND/CWD/EXIT header; the `20261220T1130Z` in the names is a label, not the clock time):
  - `docs/audits/2027-v5/evidence/logs/P1B-safe-acquisition-tests-final-20261220T1130Z.log` SHA-256 `b1d62d3a7d9d14a6124bdf2bd022e2c148ee70f4fd8a2a8c5dd78ef2375d7ce2` exit 0, 121 passed, 1 skipped, 16 subtests.
  - `docs/audits/2027-v5/evidence/logs/P1B-compileall-final-20261220T1130Z.log` SHA-256 `2e2114cab68b30dfbeeacb518c64ccff18bad0050bf0bcad34374e6ceefb3b4b` exit 0.
  - `docs/audits/2027-v5/evidence/logs/P1B-supplemental-tests-final-20261220T1130Z.log` SHA-256 `19eb9fdea916ab8f93b1c5e3786b57961cd28932a7403ae4e7245acdbdb6f3dc` exit **1**: 63 P1B-adjacent files, 12 failed / 13 errors / 963 passed. Failing files (test_7_boost_fixes, test_bench, test_exception_visibility, test_fatal_cuda_abort, test_full_benchmark_e2e, test_pipeline_3stage_sync_and_fps, test_stage5b_restorer_chain, test_ultramax_stage4, tests/test_ultramax_e2e) are outside the fixed paths (missing rotation/pose/temporal helpers, hardware/config/threshold tests). NOT compared against HEAD: UNVERIFIED as pre-existing.
  - Reviews (Haiku, effort high, read-only; reviewer != writer): `docs/audits/2027-v5/evidence/reviews/P1B-independent-review-final-20261220T1047Z.json` SHA-256 `300d926c593e493a24c34acaa43383ee736d460be86c09417d1079fe7e549436`, `.md` `6d157209e851db06063f8fcc5557ce82c9e78e1bbf760eb97bbe0f76cbbe89e1`. Decision PASS_WITH_LIMITS; history of earlier FAIL reviews recorded inside.
- Agents: 11 Haiku read-only sub-agents used in total this session (max 3 concurrently); 0 active now, cap 5.
- Carried to P1C (limitation text is in the P1B receipt): verify-to-open races, DFM .part admission, tool-only unadmitted loads (inference_optimizer.audit_model_onnx, optimized_processor.dynamic_batch_model_bytes, bench tools), aux_canary reference cannot admit the derived w32 graph (fails open), ModelSplash 100% display, requirements-ci.txt unpinned ranges, zero STRICT_FREE artifacts (P1B-PINNED-ARTIFACT-SMOKE UNVERIFIED).
- STILL BLOCKING later stages: P2A needs the rotation/pose chain (`_rescue_rotated`, `_rotated_pass`, `_unrotate_face_coords`, `solve_pose_5pt`, `CANONICAL_FACE_3D_5`, `TemporalMaskSmoother`, `roop.one_euro`, ...) which is absent from all tracked code and history; owner decision needed (restore from their fork vs reconstruct from angle_maths.md). Hardware/real-media stages (P8G etc.) cannot be verified without the owner's GPU runs and media.
- NOT done: full playbook read (only P1B/P2A sections), PRECISION/CUDA policy files, full suite, GPU render, real media, P1C onward.

---

## Claude Code resume update (2026-12-20 10:14:12 UTC)

- Re-verified live: branch feat/roop-ultimate-2027, HEAD 0a1581153bab653d8c7257df8d6b3fd2736d8c83, 392 changed/untracked paths (unchanged after my test runs), validator exit 0 / valid=true / errors=[] / next_stage=P1B. Ledger SHA-256 bc364087...8487 and manifest SHA-256 04339cf8...8222 match the checkpoint. Saved: `V5_AGENT_HANDOFF/logs/ledger-validation-claude-code-resume.log` (SHA-256 `8754f2979ff1cf7ae42615e162f7e504fdbfa86186ae36d7efba377e760588d1`).
- All 11 recorded log/receipt hashes (9 evidence logs, P1A.json, P1B.json) were recomputed and match.
- Review-contract blocker CONFIRMED: manifest has 158 `evidence_kind` entries, 26 stages (P1B,P1C,P1D,P1E,P1F,P1G,P2A,P2B,P2C,P2D,P3A,P3C,P4A,P4B,P4C,P5C,P5D,P6A,P6B,P7C,P7D,P8A,P8B,P8C,P8D,P8F) have no `review` contract; validator lines 1021-1027 still require one. Not changed (protected).
- Path blocker CONFIRMED: manifest lines 1200 (P1E) and 1371 (P1G) cite root `tests/` files that do not exist; the P1G files exist under app/tests/, the P1E file `tests/test_v5_faceset_migration.py` has no same-named counterpart (the implementation test is app/tests/test_p1e_migrate_facesets.py).
- P2A gate re-run: exit 2, collection ImportError, 0 tests run. Log `V5_AGENT_HANDOFF/logs/P2A-detection-combined-claude-code-resume.log`, SHA-256 `f4d79198e40a2fe859c086a7c13617e8ce5cf9f0b3487fac43991d48d3a62f43`. NEW ROOT CAUSE: `_rescue_rotated` (and `_rotated_pass`, `_unrotate_face_coords`) are absent from every tracked `.py` file at HEAD 0a15811, in `app/roop/face_util.py` at HEAD, and in the whole repository history (`git log --all -S"def _rescue_rotated"` returns only fc19c43, which added `angle_maths.md`, a prose excerpt that quotes an older face_util.py). Tests that need it: test_detection_interaction_improvements.py:57, test_alignment.py:315, test_7_boost_fixes.py:203, test_baseline_probe.py:427, test_rotated_pass.py. So the P2A collection failure is a pre-existing HEAD defect, not caused by the ROI work. Playbook P2A line 385 says `Do not invent code paths`; the function was NOT restored from the doc excerpt.
- Source edits this session: 0. Protected files (validator, manifest, default_config.yaml) untouched. Child agents: 0 of 5. No commit/push/install/download.
- NOT done: full playbook read (only P1B lines 275-299 and P2A 383-395), PRECISION/CUDA policy read, full ledger/manifest read, full suite, GPU render, real media.

---

Last updated UTC: **2026-12-20 10:08:10 UTC**.

## Live position

- Worktree: G:/pinokio/api/roop-ultimate/.worktrees/feat-roop-ultimate-2027
- Branch: feat/roop-ultimate-2027
- HEAD: 0a1581153bab653d8c7257df8d6b3fd2736d8c83
- Validator: **valid=true, errors=[], next_stage=P1B**, exit 0.
- Accepted stage prefix: **P0A, P0B, P0C, P0D, P1A — 5 of 42**. No later stage is accepted.
- Worktree has 392 changed or untracked paths; all are preserved. Ledger records 163 deferred paths.
- Swarm: 3 children used in disjoint P1C/P1E/P2A lanes, peak 3 active, **0 active now**. User cap is five.

## Latest implementation checkpoint

Focused work is implemented and tested, but remains unaccepted:

- P1D/P1G route hardening: guarded thumbnail sidecar publication, no-clobber faceset publication, rejection of unusable imports, and identity archive revision checks.
- P1C offline bootstrap: verifies listed wheel files before stamp-cache return, includes offline/bundle digest in deps stamp, and bounds archive extraction.
- P1E migrator: emits canonical V3 manifest and validates output using the production archive reader.
- P2A ROI derotation: tracker hints flow through ROI detection paths and non-square box/landmark inverse mapping is covered. The unregistered ROOP_ROI_DEROTATE environment toggle was removed; shipped behavior remains enabled.

## Current test evidence

- P1D archive suite: 101 passed, 3 subtests, exit 0.
- P1G asset privacy: 10 passed, 1 Windows symlink skip, exit 0. Identity route subset: 4 passed, 26 deselected.
- P1C offline bootstrap: 12 passed, 3 subtests, exit 0.
- P1E migration: 11 passed, 1 Windows junction/symlink skip, exit 0.
- P2A focused ROI: 15 passed, exit 0. Six independent checks: 69 passed, 11 subtests, exit 0.
- Required combined P2A command: **collection failure, pytest exit 2, zero tests run**; test_detection_interaction_improvements.py imports missing _rescue_rotated.
- Commands, outputs and SHA-256 hashes are in EVIDENCE_INDEX.md and the linked worktree logs.

## Current blockers

1. The strict validator expects an evidence_kind=review acceptance check, but the manifest omits it on 26 stages, P1B through P8F. The current validator passes because no P1B receipt has been accepted; this mismatch will matter when formal acceptance is attempted.
2. Manifest commands for P1E and P1G point to tests/ paths absent from the worktree root; corresponding files are under app/tests/.
3. P2A’s required combined command fails at test collection as described above.
4. The artifact registry currently has 126 records: 103 BLOCKED_UNKNOWN, 15 BLOCKED_INCOMPATIBLE, 8 CANDIDATE; acquisition URLs: 0; rights-evidence status UNVERIFIED: 126.
5. Full app suite, GPU regression render, real-media held-out validation and device qualification were not run in this checkpoint.

P1B.json is on disk but is not registered or accepted by the current ledger. Its prior PASS_WITH_LIMITS description in older handoff text is historical, not current acceptance evidence.


---
## Resume 2026-12-20 12:25 UTC: P1D-P1G candidate hardening (NOT accepted; validator still next_stage=P1C)

Live validator after these edits: exit 0, valid=true, errors=[], next_stage=P1C, accepted P0A-P1B (6 of 42). Log `logs/ledger-validation-after-P1D-P1G-fixes.log` SHA-256 `a4204622a128b87222b3b70ef197841f5f9ad3a9b6e5389c5db036050f9f5366`.
Branch feat/roop-ultimate-2027, HEAD 0a1581153bab653d8c7257df8d6b3fd2736d8c83 (nothing committed). Dirty/untracked paths: 409. Haiku agents used so far: 16 (4 read-only reviewers this resume), active 0, cap 5.

**Why P1D-P1G cannot be registered:** each depends (manifest `depends_on`) on P1C, and P1C needs mandatory commands (`npm ci` + build, `portable/run.bat --setup-only --offline`, `pip check`) that install packages / need clean hosts, which the run rules forbid here. `pip check` in the shared venv reports `hydra-core 1.3.8 has requirement omegaconf<2.4,>=2.2, but you have omegaconf 2.4.0` (venv untouched).

**Code changes (all uncommitted, deferred rows refreshed/added in the ledger):**
- P1C: `omegaconf==2.3.0` pinned in `install.js`, `update.js`, `portable/bootstrap.py` SAM2_PACKAGES, `app/requirements-ci.txt`, and the matching expectation in `app/tests/test_golden_clean_install.py` (fixes the hydra/omegaconf resolver conflict for NEW installs; existing venv not changed).
- P1D: V3 `.fsz3d` candidate is now refused by `faceset_manager.load_and_validate_faceset`/`describe_faceset` and `source_gallery._ingest_faceset` (was silently loaded as zero faces); V2 metadata JSON now rejects NaN/Infinity (`parse_constant`); `faceset_manager.derived_cache_key` binds archive digest + model namespace + model-file digest + preprocess (model change invalidates derived cache). Tests added in `test_faceset_v3_p1d.py`, `test_faceset_manager.py`.
- P1E: `--apply` takes an exclusive `.fsz3d_migration.lock` (O_EXCL; foreign lock never removed); backup copy failure removes the partial backup; publish-then-crash (state BACKED_UP + valid destination) is adopted as CONVERTED_2D on `--resume` instead of recorded SKIPPED. 3 tests added.
- P1F: `CapabilityRegistry.register_asset` no longer hard-codes `geometry_validated/uv_validated=True`; both now come from `analyze_topology`; `support` is read-only; `_qualified` now refuses assets with no recorded license/rights or non-metric `model_units`. 3 tests added.

**Evidence (UTF-8 logs under `V5_AGENT_HANDOFF/logs/`, `*-candidate-20261220.log`):**
- `P1C-install-tests`: exit 0; 91 passed, 3 skipped; SHA-256 `3b916f96bac0a3c5fa5f903d522af53f36ec5d26a5f590e33db9a3c83503cca1`
- `P1D-archive-tests`: exit 0; 144 passed, 2 skipped; SHA-256 `197543d1b11f214fb07830557a72eb34e2bdfd329ec45ee2519ea278dac2385c`
- `P1E-migration-tests`: exit 0; 15 passed; SHA-256 `5a6312052dcdf7c9f79b855ce6b0c53c56fa372689cf80612b2084a30607b135`
- `P1F-geometry-tests`: exit 0; 93 passed; SHA-256 `951e8773d6ff2717edb102d01559c7125d33ca115cd7aee83f8a410d94e8ded9`
- `P1G-asset-tests (supplemental incl. test_identity_lab + test_p1g_asset_privacy)`: exit 1; 6 failed, 61 passed, 1 skipped; the same 6 test_identity_lab pose-binning tests also fail on a clean HEAD checkout (verified); the manifest P1G command itself (3 files) passed 27/27 earlier; SHA-256 `252f2803d777c43b78f99f4c01fb3ce9b001e903d75b92ad4d50a7a08857ec05`

**Haiku read-only reviews (model output, not authority) and what remains:**
- P1D PASS_WITH_LIMITS: no V3 writer; manifest lacks preprocess digest/lineage/scope fields; SLERP absent; cancellation absent in streaming reads; V2 per-member hash is optional.
- P1E PASS_WITH_LIMITS: idempotence-key artifact/preprocess inputs are placeholder constants; `--dir` has no allowlist beyond required+realpath; no concurrency/no-drive test beyond lock; converter tool dry-run writes a temp file into the library dir and applies to all archives without `--names`.
- P1F initial FAIL (fabricated validation flags) -> fixed above; remaining: per-job immutable capability snapshot (registry still mutable), protected-pixel restoration untested on enabled path, no weighted proper-similarity/SVD math or test, Brown-Conrady single-application only partly tested.
- P1G PASS_WITH_LIMITS: MISSING scoped thumbnail tokens (inline base64), enrollment authorization field, revoke/rebake/export routes, relink, per-job snapshots/stale-generation refusal, portable `.roop` separation, cancellation; source DTO pose is hard-coded `Front`; library `dir` returns an absolute local path.
- P2A: still blocked, `_rescue_rotated`/`_rotated_pass`/`_unrotate_face_coords` and the pose/temporal chain are absent from HEAD (owner decision pending: supply from fork vs reconstruct).

**NOT_RUN / UNVERIFIED:** clean installs (4070, 3060 6GB, CPU-only), npm lint/build/offline verify, offline bundle cycle, FFmpeg binary smoke (denied), run.sh execution, any real-media/GPU run, owner-device migration (P1E-OWNER-MIGRATION-RECEIPT), full test suite.


---
## Update 2026-12-20 12:35 UTC
P2A command now passes (85 passed, exit 0): the rotation/pose chain was restored from angle_maths.md with V5 corrections. See WORK_LOG.md latest entry. Ledger still valid, next_stage=P1C; P1C-P2A not accepted. angle_maths.md note: it is verbatim archived code, not a prose excerpt.

## PAUSE 2026-12-20 12:50 UTC (Codex handoff)

PAUSED 2026-12-20 12:50 UTC for a Claude Code -> Codex switch. Orientation-code restoration from angle_maths.md is partly done.
- START HERE: `V5_AGENT_HANDOFF/ORIENTATION_RESTORE_RESUME.md` (exact stop point, 14-test worklist, archive line numbers). Paste-ready Codex prompt: `V5_AGENT_HANDOFF/CODEX_PROMPT.md`.
- Live validator: exit 0, valid=true, errors=[], next_stage=P1C; accepted prefix P0A-P1B (6 of 42). Log `logs/ledger-validation-at-orientation-pause-20261220.log` SHA-256 `d266d1d7f1c2f847306aad4448a2fa93f3895a07ca5d1484e22dfbf65dd060fa`. Ledger SHA-256 `2af8c932cf1a533d5f47ada25ced088d963524d5305637b1ec456937386d3843`; manifest SHA-256 `ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39`; P1B receipt SHA-256 `aed317fa5c7409122c499352431c48a4852ca0f3dbc73409a73468653d97cf5c` (re-bound after the face_util edits; limitation recorded in the receipt).
- Branch feat/roop-ultimate-2027, HEAD 0a1581153bab653d8c7257df8d6b3fd2736d8c83, nothing committed, 412 changed/untracked paths. Agents: 0 active, cap 5 (16 Haiku read-only reviewers used earlier in total).
- Tests: P2A manifest command exit 0, 85 passed, 11 subtests (log `P2A-detection-tests-after-orientation-20261220.log` SHA-256 `ccb6fd4a7d4e6e9d14bc9cfb9bbc6bb0a92873e58e62dc4fec1495a6f4de71f7`). Orientation supplemental set exit 1, 14 failed, 238 passed (log `P2A-orientation-supplemental-20261220.log` SHA-256 `c286782f099f0a8be83ce01722dda8324cafcc1e6d1bf8b0dec30de77c680f08`).
- Restored so far: face_util orientation helpers + 68-point latch + upright remeasure + prescan turns; roop/nonfrontal.py; FaceAnalyserProbe turn rescue; lazy 68-point wiring in ProcessMgr.initialize and api.py.
- STILL MISSING (the 14 failures): ProcessMgr helpers (_verify_worth_it, apply_rotation, rotation_action, ...), the process_face autorotate/verify call site, core.get_face_crop_from_frame and faceswap_tab use of face_rotation_action / rotation_improves_upright.
- CORRECTION: the roll-sign flip recorded earlier ("+roll = clockwise") was WRONG and was reverted; the repo convention is atan2(r1y, r2y), +roll = right eye above left (tests/facegeom.py).
- UNVERIFIED: real media / GPU runs, the default-on lazy 68-point model, latency/VRAM, full suite, P1C clean installs, FFmpeg binaries.
