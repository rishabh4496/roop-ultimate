# V5 stage matrix (generated — do not hand-edit)

Generated 2026-12-21 09:41 UTC by tools/make_stage_matrix.py.
Validator: exit 0, valid=True, next_stage=P7D, errors 0, warnings 146.
Accepted 34 of 42: P0A, P0B, P0C, P0D, P1A, P1B, P1C, P1D, P1E, P1F, P1G, P2A, P2B, P2C, P2D, P3A, P3B, P3C, P4A, P4B, P4C, P5A, P5B, P5C, P5D, P5E, P5F, P6A, P6B, P6C, P6D, P7A, P7B, P7C.
Last full suite: full-suite-P7D-not-gpu-20261221T0924Z.log: 178 failed, 9579 passed, 140 skipped, 464 deselected, 2 xfailed, 10 warnings, 4 errors in 697.42s (0:11:37)

A stage is accepted only when it is in the ledger AND the validator run is valid. Test counts below come from the full-suite log and are not stage acceptance.

| Stage | Status | Title | Depends on |
|---|---|---|---|
| P0A | ACCEPTED | Read-only complete repository and behavior audit | - |
| P0B | ACCEPTED | Baseline capture, conservative hygiene and cleanup | P0A |
| P0C | ACCEPTED | Frozen quality/evidence corpus, numerical oracles, stage ledger and independent review | P0A, P0B |
| P0D | ACCEPTED | Reproducible environment, integration contracts, test lanes and release discipline | P0A, P0B, P0C |
| P1A | ACCEPTED | Rights-first supply-chain inventory and Zero-Paid-Dependency policy | P0D |
| P1B | ACCEPTED | Content-addressed safe model and dependency acquisition (no secret keys or hidden downloads) | P1A |
| P1C | ACCEPTED | Reproducible GitHub-first installer, profile lock, offline bundle and lawful no-fee defaults | P1B |
| P1D | ACCEPTED | Versioned source archive and multi-view evidence, without identity-space corruption | P1C, P1A, P1B, P0C |
| P1E | ACCEPTED | Non-destructive local migration with audit and recovery | P1D |
| P1F | ACCEPTED | Geometry/UV research bridge: qualification first, not mandatory model installation | P1E, P1B, P1C |
| P1G | ACCEPTED | New asset management, review and offline portability handoff | P1F |
| P2A | ACCEPTED | Observation protocol, forensic detector baseline, and safe rotation / scale rescue | P1G |
| P2B | ACCEPTED | Visibility-qualified alignment and observed-versus-predicted facial geometry | P2A |
| P2C | ACCEPTED | Recognition namespaces, target lock, user intent and reacquisition | P2B |
| P2D | ACCEPTED | Multi-person, object occlusion, and certified pixel ownership | P2C |
| P3A | ACCEPTED | Swapper adapter contract and pose/appearance isolation across all actual models | P2D |
| P3B | ACCEPTED | Anti-halo, anti-double-edge and mouth/occluder-safe compositing | P3A |
| P3C | ACCEPTED | Qualified engine capability routing and optional cinema / 3D slots | P3B |
| P4A | ACCEPTED | Temporal fidelity, shot-aware resets and real target-motion preservation | P3C |
| P4B | ACCEPTED | New: Applied-source proof, manual review and failure-aware editorial controls | P4A |
| P4C | ACCEPTED | Frozen cross-pillar challenge matrix and evidence lock before acceleration | P4B |
| P5A | ACCEPTED | Canonical project/job/selection transactions, truthful state, reliable previews | P4C |
| P5B | ACCEPTED | Original offline shell, accessible docking, route completeness and visual foundation | P5A |
| P5C | ACCEPTED | All 12 structural workstations and deterministic style deck | P5B |
| P5D | ACCEPTED | Kinetic instrumentation, diagnostic sweep, two-step actions and safe motion governor | P5C |
| P5E | ACCEPTED | New essential workflow tools: Model Center, Render Observatory, recovery and review desk | P5D |
| P5F | ACCEPTED | Independent UI verification, numerical oracles and release handoff | P5E |
| P6A | ACCEPTED | Portable project schema, deterministic editor state and headless parity | P5F, P1D, P5A |
| P6B | ACCEPTED | Reliable queue, per-job lifecycle, partial results and recovery ownership | P6A |
| P6C | ACCEPTED | New studio review/QC workbench and private human correction workflow | P6B |
| P6D | ACCEPTED | Final media semantics before optimization: frame-exact export, audio, color, disclosed provenance | P6C |
| P7A | ACCEPTED | Consent scope, data privacy, process isolation and API trust | P6D |
| P7B | ACCEPTED | Verifiable synthetic-media disclosure and content binding | P7A |
| P7C | ACCEPTED | Transactional update, rollback, SBOM, release manifest and change detection | P7B |
| P7D | NEXT | Release-candidate assurance, CI, benchmark provenance and explicit support matrix | P7C |
| P8A | open | Hardware capability fingerprint, provider/precision admission, automatic install and pinned profiles | P7D |
| P8B | open | Unified byte-budget admission, CPU/GPU overlap and memory-safe resource planner | P8A |
| P8C | open | Terminal S1 and S2: lossless-in-decision prescan, active-range scheduling, bounded trajectory prepass | P8B |
| P8D | open | Terminal S3: device-resident minimum-copy swap/composite pipeline, parity-locked kernels | P8C |
| P8E | open | Sustained performance governor, bottleneck detection, automatic tuning without manual changes | P8D |
| P8F | open | Terminal S4: durable segment recovery, heterogeneous dispatch, frame-exact media and final verification | P8E |
| P8G | open | Final optimization integration, physical validation and release decision (last stage / no subsequent pillar) | P0A, P0B, P0C, P0D, P1A, P1B, P1C, P1D, P1E, P1F, P1G, P2A, P2B, P2C, P2D, P3A, P3B, P3C, P4A, P4B, P4C, P5A, P5B, P5C, P5D, P5E, P5F, P6A, P6B, P6C, P6D, P7A, P7B, P7C, P7D, P8A, P8B, P8C, P8D, P8E, P8F |

## P0A — Read-only complete repository and behavior audit

- Status: ACCEPTED (receipt docs/audits/2027-v5/P0A.json)
- Depends on: -
- Required tiers: L0, L1; conditional: L3, L4, L5
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:191-209 (P0A)
- Command `P0A.git-head` (cwd repo root, mandatory): `git rev-parse HEAD`
- Command `P0A.git-status` (cwd repo root, mandatory): `git status --short --branch`
- Command `P0A.git-files` (cwd repo root, mandatory): `git ls-files`
- Command `P0A.submodules` (cwd repo root): `git submodule status`
- Command `P0A.recent-log` (cwd repo root, mandatory): `git log -5 --oneline`
- Command `P0A.python-version` (cwd repo root, mandatory): `python --version`
- Command `P0A.node-version` (cwd repo root, mandatory): `node --version`
- Command `P0A.npm-version` (cwd repo root): `npm --version`
- Command `P0A.runtime-stage-grep` (cwd repo root, mandatory): `git grep -n "S1\|S2\|S3\|S4" -- app/roop app/tests`
- Command `P0A.launcher-grep` (cwd repo root, mandatory): `git grep -n "react-ui-v2\|start_react\|start_legacy" -- \'*.js\' \'*.py\' \'*.md\'`
- Command `P0A.gitlink-inventory` (cwd repo root): `git ls-files --stage`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P0A.REPO-INVENTORY — artifact — no
  - P0A.RUNTIME-ENTRYPOINTS — artifact — yes
  - P0A.API-MOCK-PARITY — artifact — no
  - P0A.GENERATED-SETTINGS-MANIFEST — artifact — no
  - P0A.INDEPENDENT-REVIEW — review — no
- Review records: P0A-independent-review-20261220.json, P0A-independent-review-current-20261219.json

## P0B — Baseline capture, conservative hygiene and cleanup

- Status: ACCEPTED (receipt docs/audits/2027-v5/P0B.json)
- Depends on: P0A
- Required tiers: L1, L2; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:211-215 (P0B)
- Command `P0B.cleanup-tests` (cwd app, mandatory): `pytest.exe tests/test_cleanup_script.py tests/test_ui_api_surface.py tests/test_api_schema_parity.py -q -rs`
- Command `P0B.cleanup-help` (cwd app, mandatory): `python ../scripts/cleanup.py --help`
- Command `P0B.pytest-markers` (cwd app, mandatory): `pytest.exe --markers`
- Command `P0B.app-collection` (cwd app): `pytest.exe --collect-only -q`
- Command `P0B.root-typecheck` (cwd repo root): `npm run typecheck`
- Command `P0B.v2-lint` (cwd repo root): `npm --prefix react-ui-v2 run lint`
- Command `P0B.v2-build` (cwd repo root): `npm --prefix react-ui-v2 run build`
- Command `P0B.v2-offline` (cwd repo root): `npm --prefix react-ui-v2 run verify:offline`
- Command `P0B.same-fixture-baseline` (cwd app): `python run.py --benchmark --benchmark-mode regression`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P0B.TRACKED-OWNERSHIP — artifact — no
  - P0B.CLEANUP-SAFETY — command — no
  - P0B.REGRESSION-TESTS — command — yes
  - P0B.LINK-PRIVILEGE-BOUNDARY — command — yes
  - P0B.INDEPENDENT-REVIEW — review — no
- Review records: P0B-independent-review-20261220.json, P0B-independent-review-current-20261220T003013Z.json

## P0C — Frozen quality/evidence corpus, numerical oracles, stage ledger and independent review

- Status: ACCEPTED (receipt docs/audits/2027-v5/P0C.json)
- Depends on: P0A, P0B
- Required tiers: L0, L1; conditional: L3, L4
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:216-220 (P0C)
- Command `P0C.reference-oracles` (cwd repo root, mandatory): `py -3.15 docs/audits/2027-v5/evidence/P0C-reference-runner.py ../../roop_ultimate_2027_master_upgrade_playbook_v5.md`
- Command `P0C.focused-tests` (cwd repo root, mandatory): `pytest.exe tests/test_v5_reference_math.py tests/test_v5_reference_ledger.py tests/test_v5_reference_license.py tests/test_v5_reference_quality.py tests/test_v5_reference_ui.py tests/test_v5_reference_performance.py tests/test_v5_stage_ledger.py tests/test_p0c_synthetic_corpus.py app/tests/test_p0c_quality_metrics.py -q`
  - Failing/erroring in last full suite: tests/test_v5_stage_ledger.py (5)
- Command `P0C.ledger-tests` (cwd repo root, mandatory): `pytest.exe tests/test_v5_stage_ledger.py -q`
  - Failing/erroring in last full suite: tests/test_v5_stage_ledger.py (5)
- Command `P0C.app-collect` (cwd app): `pytest.exe --collect-only -q`
- Command `P0C.markers` (cwd app, mandatory): `pytest.exe --markers`
- Command `P0C.prefix-validation` (cwd repo root, mandatory): `py -3.15 scripts/verification/validate_v5_stage_ledger.py docs/audits/2027-v5/stage-ledger.json --root .`
- Command `P0C.regression-benchmark` (cwd app): `python run.py --benchmark --benchmark-mode regression`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P0C.ORACLE-REFERENCE — command — no
  - P0C.QUALITY-METRICS — media — yes
  - P0C.LEDGER-TRUST — command — no
  - P0C.SYNTHETIC-CORPUS — artifact — no
  - P0C.RUNTIME-LIMITATIONS — artifact — yes
  - P0C.INDEPENDENT-REVIEW — review — no
- Review records: P0C-independent-review-current-20261220T012206Z.json, P0C-independent-review-lenient-gate-20261220.json, P0C-independent-review-validator-next-stage-20261220.json

## P0D — Reproducible environment, integration contracts, test lanes and release discipline

- Status: ACCEPTED (receipt docs/audits/2027-v5/P0D.json)
- Depends on: P0A, P0B, P0C
- Required tiers: L1, L2; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:222-225 (P0D)
- Command `P0D.capability-tests` (cwd repo root, mandatory): `pytest.exe app/tests/test_default_client_capability.py app/tests/test_capability_memo.py -q`
- Command `P0D.safe-path-tests` (cwd repo root, mandatory): `pytest.exe app/tests/test_safe_paths.py -k 'not Endpoints' -q`
  - Failing/erroring in last full suite: app/tests/test_safe_paths.py (2)
- Command `P0D.api-schema-tests` (cwd repo root, mandatory): `pytest.exe app/tests/test_api_schema_parity.py -q`
- Command `P0D.api-mock-parity` (cwd repo root, mandatory): `python scripts/verification/check_api_mock_parity.py`
- Command `P0D.settings-generated` (cwd repo root, mandatory): `python tools/gen_settings.py --check`
- Command `P0D.api-access-tests` (cwd repo root): `pytest.exe app/tests/test_api_access.py -q`
- Command `P0D.legacy-import-tests` (cwd repo root): `pytest.exe tests/test_core_import_surface.py -q`
- Command `P0D.root-typecheck` (cwd repo root): `npm run typecheck`
- Command `P0D.v2-lint` (cwd repo root): `npm --prefix react-ui-v2 run lint`
- Command `P0D.v2-build` (cwd repo root): `npm --prefix react-ui-v2 run build`
- Command `P0D.v2-offline` (cwd repo root): `npm --prefix react-ui-v2 run verify:offline`
- Command `P0D.clean-install` (cwd repo root): `npm ci --no-audit --no-fund`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P0D.API-SCHEMA — command — no
  - P0D.API-MOCK-PARITY — command — no
  - P0D.SETTINGS-GENERATOR — command — no
  - P0D.LIFECYCLE-CAPABILITY — command — yes
  - P0D.API-ACCESS — command — yes
  - P0D.LEGACY-IMPORT — command — yes
  - P0D.UI-BUILD — command — yes
  - P0D.INDEPENDENT-REVIEW — review — no
- Review records: P0D-independent-review-20261220.json, P0D-independent-review-current-20261220T015400Z.json

## P1A — Rights-first supply-chain inventory and Zero-Paid-Dependency policy

- Status: ACCEPTED (receipt docs/audits/2027-v5/P1A.json)
- Depends on: P0D
- Required tiers: -; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:229-273 (P1A)
- Command `P1A.model-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_model_integrity.py app/tests/test_model_registry_precision.py app/tests/test_new_swap_models.py tests/test_stage2_model_lifecycle.py -q`
- Command `P1A.loader-census` (cwd repo root, mandatory): `git grep -n -E "https?://|conditional_download|hf_hub_download|snapshot_download|torch\.hub|load_state_dict_from_url|from_pretrained|urlretrieve|trust_remote_code|requests\." -- app face_engine portable scripts tools install.js start*.js`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P1A-ARTIFACT-RECORDS — artifact — no
  - P1A-DEPENDENCY-CLOSURE — artifact — no
  - P1A-LOADER-CROSSWALK — artifact — no
  - P1A-STRICT-ADMISSION-NEGATIVES — artifact — no
  - P1A-RIGHTS-EVIDENCE-REVIEW — review — no
- Review records: P1A-independent-review-current-20261220T034500Z.json, P1A-independent-review-final-20261220T0615Z.json, P1A-independent-review-final-20261220T0618Z.json, P1A-independent-review-refresh-20261220T0630Z.json

## P1B — Content-addressed safe model and dependency acquisition (no secret keys or hidden downloads)

- Status: ACCEPTED (receipt docs/audits/2027-v5/P1B.json)
- Depends on: P1A
- Required tiers: -; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:275-299 (P1B)
- Command `P1B.safe-acquisition-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_model_integrity.py app/tests/test_offline_operation.py app/tests/test_new_swap_models.py app/tests/test_model_registry_precision.py tests/test_stage2_model_lifecycle.py -q`
- Command `P1B.compileall` (cwd repo root, mandatory): `python -m compileall -q app/roop face_engine`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P1B-ALL-LOADER-ADMISSION — artifact — no
  - P1B-VERIFIED-TRANSPORT — artifact — no
  - P1B-SAFE-MODEL-ADOPTION — artifact — no
  - P1B-OFFLINE-FAIL-CLOSED — command — yes
  - P1B-PINNED-ARTIFACT-SMOKE — artifact — yes
  - P1B.INDEPENDENT-REVIEW — review — no
- Review records: P1B-independent-review-20261220-current.json, P1B-independent-review-20261220-fixed.json, P1B-independent-review-20261220T0816Z.json, P1B-independent-review-delta2-20261220T1032Z.json, P1B-independent-review-final-20261220T1047Z.json, P1B-independent-review-final-20261220T1057Z.json

## P1C — Reproducible GitHub-first installer, profile lock, offline bundle and lawful no-fee defaults

- Status: ACCEPTED (receipt docs/audits/2027-v5/P1C.json)
- Depends on: P1B
- Required tiers: -; conditional: L3
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:301-329 (P1C)
- Command `P1C.install-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_install_state.py app/tests/test_golden_clean_install.py app/tests/test_fresh_install_tensorrt.py app/tests/test_standalone_install.py app/tests/test_model_integrity.py app/tests/test_offline_operation.py -q`
- Command `P1C.pip-check` (cwd repo root, mandatory): `python -m pip check`
- Command `P1C.v2-ci` (cwd react-ui-v2, mandatory): `npm ci && npm run lint && npm run build && npm run verify:offline`
- Command `P1C.portable-windows` (cwd repo root, mandatory): `portable/run.bat --setup-only --offline`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P1C-PROFILE-LOCK-SBOM — artifact — no
  - P1C-CLEAN-INSTALL — artifact — no
  - P1C-V2-BUILD-AND-LAUNCH — command — no
  - P1C-OFFLINE-BUNDLE-EGRESS — command — no
  - P1C-PLATFORM-QUALIFICATION — artifact — yes
  - P1C.INDEPENDENT-REVIEW — review — no
- Review records: P1C-independent-review-20261220-fixed.json, P1C-independent-review-20261220.json

## P1D — Versioned source archive and multi-view evidence, without identity-space corruption

- Status: ACCEPTED (receipt docs/audits/2027-v5/P1D.json)
- Depends on: P1C, P1A, P1B, P0C
- Required tiers: -; conditional: L3
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:331-336 (P1D)
- Command `P1D.archive-tests` (cwd app, mandatory): `python -m pytest tests/test_faceset_v2.py tests/test_faceset_manager.py tests/test_faceset_mean_format_neutral.py tests/test_faceset_names.py tests/test_build_faceset_v2.py tests/test_source_faceset_mapping.py -q`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P1D-V3-MANIFEST-INTEGRITY — artifact — no
  - P1D-LEGACY-READ-ONLY — artifact — no
  - P1D-NAMESPACE-REJECTION — artifact — no
  - P1D-ARCHIVE-ADVERSARIAL — artifact — no
  - P1D-AUTHORIZED-ACTIVE-LOAD — artifact — yes
  - P1D.INDEPENDENT-REVIEW — review — no
- Review records: P1D-independent-review-20261220-fixed.json, P1D-independent-review-20261220-ledger.json, P1D-independent-review-20261220.json

## P1E — Non-destructive local migration with audit and recovery

- Status: ACCEPTED (receipt docs/audits/2027-v5/P1E.json)
- Depends on: P1D
- Required tiers: -; conditional: L3
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:338-348 (P1E)
- Command `P1E.migration-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_p1e_migrate_facesets.py -q`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P1E-DRY-RUN-ALLOWLIST — artifact — no
  - P1E-BACKUP-ATOMIC-PUBLISH — artifact — no
  - P1E-RECOVERY-IDEMPOTENCY — artifact — no
  - P1E-2D-UNQUALIFIED-FALLBACK — artifact — no
  - P1E-OWNER-MIGRATION-RECEIPT — artifact — yes
  - P1E.INDEPENDENT-REVIEW — review — no
- Review records: P1E-independent-review-20261220-final.json, P1E-independent-review-20261220-fixed.json, P1E-independent-review-20261220-ledger.json, P1E-independent-review-20261220.json

## P1F — Geometry/UV research bridge: qualification first, not mandatory model installation

- Status: ACCEPTED (receipt docs/audits/2027-v5/P1F.json)
- Depends on: P1E, P1B, P1C
- Required tiers: L0, L2; conditional: L3, L4
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:350-355 (P1F)
- Command `P1F.geometry-tests` (cwd app, mandatory): `python -m pytest tests/test_engine3d_projection.py tests/test_3dmm_pose_solver.py tests/test_3dmm_rasterizer.py tests/test_3dmm_uv_baker.py tests/test_3dmm_surface_relight.py tests/test_3dmm_e2e_pipeline.py -q`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P1F-ASSET-RIGHTS-CALIBRATION — policy — no
  - P1F-MATH-REFERENCE — artifact — no
  - P1F-DISABLED-PATH-PARITY — command — no
  - P1F-HELDOUT-QUALIFICATION — artifact — yes
  - P1F.INDEPENDENT-REVIEW — review — no
- Review records: P1F-independent-review-20261220-ledger.json, P1F-independent-review-20261220.json

## P1G — New asset management, review and offline portability handoff

- Status: ACCEPTED (receipt docs/audits/2027-v5/P1G.json)
- Depends on: P1F
- Required tiers: -; conditional: L3
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:357-360 (P1G)
- Command `P1G.asset-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_source_faceset_mapping.py app/tests/test_project_provider_identity.py app/tests/test_project_target_faces_serialization.py -q`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P1G-PRIVATE-ASSET-DTO — artifact — no
  - P1G-EXPLICIT-ASSET-LIFECYCLE — artifact — no
  - P1G-CACHE-AND-PORTABILITY — artifact — no
  - P1G-PROJECT-AND-RELINK-TESTS — command — no
  - P1G-AUTHORIZED-ACTIVE-SELECTION — artifact — yes
  - P1G.INDEPENDENT-REVIEW — review — no
- Review records: P1G-independent-review-20261220-ledger.json, P1G-independent-review-20261220-lifecycle.json, P1G-independent-review-20261220.json

## P2A — Observation protocol, forensic detector baseline, and safe rotation / scale rescue

- Status: ACCEPTED (receipt docs/audits/2027-v5/P2A.json)
- Depends on: P1G
- Required tiers: -; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:383-395 (P2A)
- Command `P2A.detection-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_detection_interaction_improvements.py app/tests/test_detector_fixed_size.py app/tests/test_detector_failure_visibility.py app/tests/test_detector_resolution_options.py app/tests/test_stage8_border_and_roll_geometry.py app/tests/test_stage8_roi_derotation.py app/tests/test_nms.py -q`
  - Failing/erroring in last full suite: app/tests/test_detector_failure_visibility.py (1)
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P2A.OBSERVATION_BASELINE — artifact — no
  - P2A.ROTATION_COORDINATES — artifact — no
  - P2A.RESCUE_HOLDOUT — artifact — no
  - P2A.INDEPENDENT-REVIEW — review — no
- Review records: P2A-independent-review-20261220-final.json, P2A-independent-review-20261220.json

## P2B — Visibility-qualified alignment and observed-versus-predicted facial geometry

- Status: ACCEPTED (receipt docs/audits/2027-v5/P2B.json)
- Depends on: P2A
- Required tiers: -; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:396-407 (P2B)
- Command `P2B.alignment-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_head_pose.py app/tests/test_pose_canonicalization.py app/tests/test_pose_quality.py app/tests/test_pose_shape.py app/tests/test_stage3_single_resample_paste.py app/tests/test_nonfrontal_mask_path.py app/tests/test_face_pose_source.py app/tests/test_engine3d_projection.py -q`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P2B.VISIBLE_SUPPORT — artifact — no
  - P2B.CROP_CONSUMER — artifact — no
  - P2B.ALIGNMENT_QUALIFICATION — artifact — no
  - P2B.INDEPENDENT-REVIEW — review — no
- Review records: P2B-independent-review-20261220-final.json, P2B-independent-review-20261220.json

## P2C — Recognition namespaces, target lock, user intent and reacquisition

- Status: ACCEPTED (receipt docs/audits/2027-v5/P2C.json)
- Depends on: P2B
- Required tiers: -; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:408-420 (P2C)
- Command `P2C.identity-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_face_analyser_recognition.py app/tests/test_recognition_registry.py app/tests/test_recognition_engine.py app/tests/test_stage3_swapper_contract.py app/tests/test_identity_lock.py app/tests/test_identity_pins.py app/tests/test_multi_identity_assignment.py app/tests/test_stage1_swap_continuity.py app/tests/test_target_person_identity.py app/tests/test_swap_identity_isolation.py app/tests/test_temporal_faces_replay.py -q`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P2C.NAMESPACE_TENSOR — artifact — no
  - P2C.ASSOCIATION_NEGATIVES — artifact — no
  - P2C.SWAP_DECISION_MATRIX — artifact — no
  - P2C.INDEPENDENT-REVIEW — review — no
- Review records: P2C-independent-review-20261220-final.json

## P2D — Multi-person, object occlusion, and certified pixel ownership

- Status: ACCEPTED (receipt docs/audits/2027-v5/P2D.json)
- Depends on: P2C
- Required tiers: -; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:421-435 (P2D)
- Command `P2D.ownership-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_face_contact.py app/tests/test_face_overlap.py app/tests/test_mask_occlusion.py app/tests/test_occlusion_mask.py app/tests/test_mask_fusion.py app/tests/test_stage13_noface_passthrough.py app/tests/test_nonfrontal_mask_path.py app/tests/test_masking_pipeline.py -q`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P2D.CONTACT_MASK_ADVERSE — artifact — no
  - P2D.HARD_PROTECTION — artifact — no
  - P2D.OWNERSHIP_RECEIPT — artifact — no
  - P2D.INDEPENDENT-REVIEW — review — no
- Review records: none

## P3A — Swapper adapter contract and pose/appearance isolation across all actual models

- Status: ACCEPTED (receipt docs/audits/2027-v5/P3A.json)
- Depends on: P2D
- Required tiers: L0, L1; conditional: L3, L4
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:436-447 (P3A)
- Command `P3A.swapper-contract-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_swapper_abstraction.py app/tests/test_new_swap_models.py app/tests/test_swap_batch_equivalence.py app/tests/test_stage3_swapper_nan_replay.py app/tests/test_stage3_retry_skip.py app/tests/test_stage3_identity_strength.py app/tests/test_swap_identity_isolation.py app/tests/test_face_pose_source.py app/tests/test_stage3_profile_feather.py app/tests/test_identity_slerp_keyframes.py -q`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P3A.MODEL_CONTRACT_MATRIX — artifact — no
  - P3A.APPLIED_FACE_CONTRACT — artifact — no
  - P3A.ACTUAL_SOURCE_PROOF — artifact — no
  - P3A.INDEPENDENT-REVIEW — review — no
- Review records: none

## P3B — Anti-halo, anti-double-edge and mouth/occluder-safe compositing

- Status: ACCEPTED (receipt docs/audits/2027-v5/P3B.json)
- Depends on: P3A
- Required tiers: -; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:448-462 (P3B)
- Command `P3B.compositor-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_face_overlap.py app/tests/test_mask_engine_pair.py app/tests/test_mask_fusion.py app/tests/test_mask_occlusion.py app/tests/test_realswap_lip_colour.py app/tests/test_eye_mouth_passthrough.py app/tests/test_mouth_custody.py app/tests/test_mouth_custody_accounting.py app/tests/test_oral_cavity_landmarks.py app/tests/test_stage5_restore_regions.py app/tests/test_stage5_restore_order.py app/tests/test_stage3_single_resample_paste.py app/tests/test_3dmm_surface_relight.py app/tests/test_3dmm_guided_compositor.py -q`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P3B.PROTECTED_PIXEL_INVARIANT — artifact — no
  - P3B.EDGE_REFERENCE_REVIEW — review — no
  - P3B.PARTIAL_NONINFERIORITY — artifact — no
- Review records: none

## P3C — Qualified engine capability routing and optional cinema / 3D slots

- Status: ACCEPTED (receipt docs/audits/2027-v5/P3C.json)
- Depends on: P3B
- Required tiers: -; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:463-477 (P3C)
- Command `P3C.route-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_default_client_capability.py app/tests/test_capability_memo.py app/tests/test_model_integrity.py -q`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P3C.CAPABILITY_TRUTH — artifact — no
  - P3C.FALLBACK_ADVERSE — artifact — no
  - P3C.PROVIDER_ROUTE — browser — no
  - P3C.INDEPENDENT-REVIEW — review — no
- Review records: none

## P4A — Temporal fidelity, shot-aware resets and real target-motion preservation

- Status: ACCEPTED (receipt docs/audits/2027-v5/P4A.json)
- Depends on: P3C
- Required tiers: -; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:478-490 (P4A)
- Command `P4A.temporal-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_temporal_quality.py app/tests/test_temporal_tracker.py app/tests/test_temporal_smoother.py app/tests/test_temporal_smoother_wiring.py app/tests/test_temporal_expression.py app/tests/test_temporal_occlusion.py app/tests/test_temporal_compositing.py app/tests/test_temporal_color.py app/tests/test_flow_coast.py app/tests/test_flow_gapfill.py app/tests/test_mask_flow_warp.py app/tests/test_stage1_swap_continuity.py app/tests/test_dispatch_tracker_ordering.py -q`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P4A.PTS_GENERATION_RESETS — artifact — no
  - P4A.CONTIGUITY_PROTECTION — artifact — no
  - P4A.REAL_CLIP_POLICY — media — yes
  - P4A.INDEPENDENT-REVIEW — review — no
- Review records: none

## P4B — New: Applied-source proof, manual review and failure-aware editorial controls

- Status: ACCEPTED (receipt docs/audits/2027-v5/P4B.json)
- Depends on: P4A
- Required tiers: -; conditional: L4, L5
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:491-502 (P4B)
- Command `P4B.source-proof-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_swap_faces_detected_list.py app/tests/test_target_selection_contract.py app/tests/test_stage1_swap_continuity.py app/tests/test_swap_audit.py app/tests/test_swap_audit_distributions.py app/tests/test_swap_canary.py -q`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P4B.EVENT_CONSUMER — artifact — no
  - P4B.SELECTION_CLIP_MATRIX — media — yes
  - P4B.ARTIFACT_READBACK — artifact — no
  - P4B.INDEPENDENT-REVIEW — review — no
- Review records: none

## P4C — Frozen cross-pillar challenge matrix and evidence lock before acceleration

- Status: ACCEPTED (receipt docs/audits/2027-v5/P4C.json)
- Depends on: P4B
- Required tiers: -; conditional: L3, L4
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:503-730 (P4C)
- Command `P4C.p2-regression` (cwd repo root, mandatory): `python -m pytest -q app/tests/test_detection_interaction_improvements.py app/tests/test_stage8_border_and_roll_geometry.py app/tests/test_nms.py app/tests/test_face_contact.py app/tests/test_face_overlap.py app/tests/test_identity_lock.py app/tests/test_stage1_swap_continuity.py app/tests/test_recognition_engine.py app/tests/test_stage3_swapper_contract.py`
- Command `P4C.p3-regression` (cwd repo root, mandatory): `python -m pytest -q app/tests/test_nonfrontal_mask_path.py app/tests/test_mask_occlusion.py app/tests/test_mouth_custody.py app/tests/test_eye_mouth_passthrough.py app/tests/test_stage3_single_resample_paste.py app/tests/test_compositing_fallback_visibility.py app/tests/test_stage3_swapper_nan_replay.py app/tests/test_3dmm_surface_relight.py`
- Command `P4C.p4-regression` (cwd repo root, mandatory): `python -m pytest -q app/tests/test_temporal_quality.py app/tests/test_temporal_tracker.py app/tests/test_temporal_occlusion.py app/tests/test_temporal_compositing.py app/tests/test_flow_coast.py app/tests/test_target_person_identity.py app/tests/test_swap_identity_isolation.py app/tests/test_stage13_noface_passthrough.py`
- Command `P4C.full-tests` (cwd repo root, mandatory): `python -m pytest -q`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P4C.CHALLENGE_STRATA — artifact — no
  - P4C.P2_REGRESSION_BUNDLE — artifact — no
  - P4C.P3_P4_REGRESSION_BUNDLE — artifact — no
  - P4C.QUALITY_LOCK — media — no
  - P4C.INDEPENDENT-REVIEW — review — no
- Review records: none

## P5A — Canonical project/job/selection transactions, truthful state, reliable previews

- Status: ACCEPTED (receipt docs/audits/2027-v5/P5A.json)
- Depends on: P4C
- Required tiers: L0, L1; conditional: L2, L3, L4
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:731-744 (P5A)
- Command `P5A.render-e2e` (cwd react-ui-v2, mandatory): `npm run test:render-checks && npm run test:e2e`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P5A.contract-regressions — artifact — no
  - P5A.adversarial-state — artifact — no
  - P5A.live-preview-start — review — no
- Review records: none

## P5B — Original offline shell, accessible docking, route completeness and visual foundation

- Status: ACCEPTED (receipt docs/audits/2027-v5/P5B.json)
- Depends on: P5A
- Required tiers: -; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:745-757 (P5B)
- Command `P5B.capability-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_default_client_capability.py -q`
- Command `P5B.ui-e2e` (cwd react-ui-v2, mandatory): `npm run test:e2e`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P5B.route-capability — browser — no
  - P5B.cold-start-flow — artifact — no
  - P5B.offline-boundary — command — no
  - P5B.accessibility-review — review — no
- Review records: none

## P5C — All 12 structural workstations and deterministic style deck

- Status: ACCEPTED (receipt docs/audits/2027-v5/P5C.json)
- Depends on: P5B
- Required tiers: -; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:758-784 (P5C)
- Command `P5C.style-e2e` (cwd react-ui-v2, mandatory): `npm run test:e2e`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P5C.style-route-grid — browser — no
  - P5C.style-state-and-wrap — artifact — no
  - P5C.font-and-adapter-rights — policy — no
  - P5C.INDEPENDENT-REVIEW — review — no
- Review records: none

## P5D — Kinetic instrumentation, diagnostic sweep, two-step actions and safe motion governor

- Status: ACCEPTED (receipt docs/audits/2027-v5/P5D.json)
- Depends on: P5C
- Required tiers: -; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:785-798 (P5D)
- Command `P5D.geometry-e2e` (cwd react-ui-v2, mandatory): `npm run test:e2e`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P5D.geometry-oracle — artifact — no
  - P5D.action-and-motion-safety — artifact — no
  - P5D.governor-overhead — artifact — no
  - P5D.INDEPENDENT-REVIEW — review — no
- Review records: none

## P5E — New essential workflow tools: Model Center, Render Observatory, recovery and review desk

- Status: ACCEPTED (receipt docs/audits/2027-v5/P5E.json)
- Depends on: P5D
- Required tiers: -; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:799-822 (P5E)
- Command `P5E.capability-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_default_client_capability.py app/tests/test_model_integrity.py -q`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P5E.model-capability-join — artifact — no
  - P5E.truthful-terminal — artifact — no
  - P5E.recovery-review-workflow — review — no
- Review records: none

## P5F — Independent UI verification, numerical oracles and release handoff

- Status: ACCEPTED (receipt docs/audits/2027-v5/P5F.json)
- Depends on: P5E
- Required tiers: L0; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:823-935 (P5F)
- Command `P5F.react-gates` (cwd react-ui-v2, mandatory): `npm ci && npm run lint && npm run typecheck && npm run types:check && npm run atier:check && npm run verify:atier && npm run test:render-checks && npm run build && npm run verify:offline && npm run test:e2e`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P5F.repo-gates — artifact — no
  - P5F.ui-matrix — browser — no
  - P5F.live-cold-start — artifact — no
  - P5F.oracle-port — artifact — no
  - P5F.independent-handoff — review — no
- Review records: none

## P6A — Portable project schema, deterministic editor state and headless parity

- Status: ACCEPTED (receipt docs/audits/2027-v5/P6A.json)
- Depends on: P5F, P1D, P5A
- Required tiers: L2; conditional: L3
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:936-941 (P6A)
- Command `P6A.project-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_project_io_nle.py app/tests/test_project_checkpoint.py app/tests/test_project_provider_identity.py app/tests/test_project_target_faces_serialization.py app/tests/test_source_faceset_mapping.py app/tests/test_batch_isolation.py -q`
  - Failing/erroring in last full suite: app/tests/test_project_io_nle.py (7)
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P6A.project-contract-tests — command — no
  - P6A.migration-and-path-adversaries — artifact — no
  - P6A.headless-ui-parity — browser — no
  - P6A.INDEPENDENT-REVIEW — review — no
- Review records: none

## P6B — Reliable queue, per-job lifecycle, partial results and recovery ownership

- Status: ACCEPTED (receipt docs/audits/2027-v5/P6B.json)
- Depends on: P6A
- Required tiers: L2; conditional: L3
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:942-947 (P6B)
- Command `P6B.queue-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_queue.py app/tests/test_queue_segments.py app/tests/test_jobs_active.py app/tests/test_batch_matrix_queue.py app/tests/test_checkpoint_resilience.py app/tests/test_checkpoint_segment_commit.py app/tests/test_segment_custody.py app/tests/test_segment_concat_disk_full.py app/tests/test_segment_output.py -q`
  - Failing/erroring in last full suite: app/tests/test_queue.py (14), app/tests/test_queue_segments.py (5), app/tests/test_batch_matrix_queue.py (19), app/tests/test_segment_custody.py (6)
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P6B.queue-recovery-tests — command — no
  - P6B.commit-boundary-faults — artifact — no
  - P6B.live-resume-output — artifact — no
  - P6B.INDEPENDENT-REVIEW — review — no
- Review records: none

## P6C — New studio review/QC workbench and private human correction workflow

- Status: ACCEPTED (receipt docs/audits/2027-v5/P6C.json)
- Depends on: P6B
- Required tiers: -; conditional: L3, L4
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:948-953 (P6C)
- Command `P6C.review-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_ui_preview_pipeline.py app/tests/test_project_target_faces_serialization.py app/tests/test_api_schema_parity.py -q`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P6C.review-event-regressions — review — no
  - P6C.review-route-consumption — review — no
  - P6C.human-outcome-qc — artifact — no
- Review records: none

## P6D — Final media semantics before optimization: frame-exact export, audio, color, disclosed provenance

- Status: ACCEPTED (receipt docs/audits/2027-v5/P6D.json)
- Depends on: P6C
- Required tiers: -; conditional: L3, L4
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:954-971 (P6D)
- Command `P6D.media-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_segment_output.py app/tests/test_segment_parts.py app/tests/test_timeline_tracks.py app/tests/test_project_io_nle.py app/tests/test_checkpoint_segment_commit.py -q`
  - Failing/erroring in last full suite: app/tests/test_project_io_nle.py (7)
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P6D.media-provenance-tests — media — yes
  - P6D.final-file-verification — artifact — no
  - P6D.held-out-output-review — review — no
  - P6D.provenance-status — policy — no
- Review records: none

## P7A — Consent scope, data privacy, process isolation and API trust

- Status: ACCEPTED (receipt docs/audits/2027-v5/P7A.json)
- Depends on: P6D
- Required tiers: -; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:972-983 (P7A)
- Command `P7A.security-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_api_routes.py app/tests/test_ui_api_surface.py app/tests/test_offline_operation.py app/tests/test_ui_job_recovery.py -q`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P7A.security-regressions — artifact — no
  - P7A.backend-threat-cases — artifact — no
  - P7A.threat-review — review — no
- Review records: P7A-independent-review-20261221.json

## P7B — Verifiable synthetic-media disclosure and content binding

- Status: ACCEPTED (receipt docs/audits/2027-v5/P7B.json)
- Depends on: P7A
- Required tiers: -; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:984-995 (P7B)
- Command `P7B.provenance-tests` (cwd repo root, mandatory): `python -m pytest tests/test_stage22_nle_vfx_provenance.py app/tests/test_output_route_layout.py -q`
  - Failing/erroring in last full suite: tests/test_stage22_nle_vfx_provenance.py (2)
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P7B.provenance-regressions — policy — no
  - P7B.signed-final-bytes — artifact — no
  - P7B.independent-crypto-review — review — no
- Review records: P7B-independent-review-20261221.json

## P7C — Transactional update, rollback, SBOM, release manifest and change detection

- Status: ACCEPTED (receipt docs/audits/2027-v5/P7C.json)
- Depends on: P7B
- Required tiers: -; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:996-1004 (P7C)
- Command `P7C.update-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_update_manager.py app/tests/test_update_health.py app/tests/test_update_manifest_head.py app/tests/test_update_check_route.py -q`
  - Failing/erroring in last full suite: app/tests/test_update_manager.py (11), app/tests/test_update_manifest_head.py (4)
- Command `P7C.manifest-check` (cwd repo root, mandatory): `python tools/gen_update_manifest.py --check`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P7C.update-tests — command — no
  - P7C.clean-install-rollback — artifact — no
  - P7C.release-integrity — artifact — no
  - P7C.INDEPENDENT-REVIEW — review — no
- Review records: P7C-independent-review-20261221.json

## P7D — Release-candidate assurance, CI, benchmark provenance and explicit support matrix

- Status: not accepted
- Depends on: P7C
- Required tiers: -; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:1005-1151 (P7D)
- Command `P7D.python-tests` (cwd repo root, mandatory): `python -m pytest -m "not gpu" -q -p no:cacheprovider -rfE`
- Command `P7D.integration-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_backend_serves_ui_v2.py app/tests/test_ui2_integration.py app/tests/test_ui2_readiness_glue.py tests/test_ui_v2_api_contract.py app/tests/test_update_manager.py app/tests/test_update_health.py -q`
  - Failing/erroring in last full suite: app/tests/test_ui2_integration.py (1), tests/test_ui_v2_api_contract.py (4), app/tests/test_update_manager.py (11)
- Command `P7D.react-gates` (cwd react-ui-v2, mandatory): `npm ci && npm run lint && npm run typecheck && npm run types:check && npm run atier:check && npm run verify:atier && npm run build && npm run verify:offline && npm run test:render-checks && npm run test:e2e`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P7D.ci-python-backend — artifact — no
  - P7D.ci-ui — artifact — no
  - P7D.device-support-matrix — hardware — yes
  - P7D.readiness-receipt — artifact — no
  - P7D.INDEPENDENT-REVIEW — review — no
- Review records: none

## P8A — Hardware capability fingerprint, provider/precision admission, automatic install and pinned profiles

- Status: not accepted
- Depends on: P7D
- Required tiers: -; conditional: L3
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:1152-1183 (P8A)
- Command `P8A.portability-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_hardware_portability.py app/tests/test_hardware_signature_migration.py app/tests/test_gpu_preflight.py app/tests/test_gpu_identity.py app/tests/test_canonical_provider_decision.py app/tests/test_provider_matrix.py app/tests/test_provider_fallback_is_loud.py app/tests/test_no_unmanaged_gpu_sessions.py app/tests/test_stage2_precision_profiles.py -q`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P8A.portability-tests — command — no
  - P8A.provider-admission — artifact — no
  - P8A.profile-and-cache — artifact — no
  - P8A.INDEPENDENT-REVIEW — review — no
- Review records: none

## P8B — Unified byte-budget admission, CPU/GPU overlap and memory-safe resource planner

- Status: not accepted
- Depends on: P8A
- Required tiers: -; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:1184-1208 (P8B)
- Command `P8B.resource-tests` (cwd repo root, mandatory): `python -m pytest tests/test_stage11_vram_ram_management.py tests/test_stage15_runtime_scheduler.py app/tests/test_stage14_trt_vram_queues.py app/tests/test_hardware_streamer.py app/tests/test_gpu_stage_locks.py app/tests/test_gpu_recovery.py app/tests/test_performance_optimizations.py -q`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P8B.resource-tests — command — no
  - P8B.lease-fault-matrix — artifact — no
  - P8B.device-traces — hardware — yes
  - P8B.INDEPENDENT-REVIEW — review — no
- Review records: none

## P8C — Terminal S1 and S2: lossless-in-decision prescan, active-range scheduling, bounded trajectory prepass

- Status: not accepted
- Depends on: P8B
- Required tiers: -; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:1209-1227 (P8C)
- Command `P8C.prescan-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_prepass_interval_pipeline.py app/tests/test_prepass_stage11_policy.py app/tests/test_stage2_plan.py app/tests/test_stage2_range_tracking.py app/tests/test_stage_cache.py app/tests/test_stage1_swap_continuity.py app/tests/test_scene_cut_keyframe_stats.py app/tests/test_target_in_out_frames.py -q`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P8C.prescan-tests — command — no
  - P8C.frozen-coverage — artifact — no
  - P8C.stage-handoff — artifact — no
  - P8C.INDEPENDENT-REVIEW — review — no
- Review records: none

## P8D — Terminal S3: device-resident minimum-copy swap/composite pipeline, parity-locked kernels

- Status: not accepted
- Depends on: P8C
- Required tiers: -; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:1228-1248 (P8D)
- Command `P8D.pipeline-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_video_io_hw.py app/tests/test_video_stream_drain.py app/tests/test_frame_rate_and_early_close.py app/tests/test_stage3_single_resample_paste.py app/tests/test_stage3_fp32_islands.py app/tests/test_stage3_swapper_nan_replay.py app/tests/test_stage3_retry_skip.py app/tests/test_gpu_event_timer.py app/tests/test_gpu_recovery.py app/tests/test_enhance_common_gpu.py -q`
- Command `P8D.gpu-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_pipeline_3stage_sync_and_fps.py -m gpu -q`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P8D.pipeline-tests — command — no
  - P8D.gpu-residency — hardware — yes
  - P8D.output-parity — command — no
  - P8D.INDEPENDENT-REVIEW — review — no
- Review records: none

## P8E — Sustained performance governor, bottleneck detection, automatic tuning without manual changes

- Status: not accepted
- Depends on: P8D
- Required tiers: -; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:1249-1272 (P8E)
- Command `P8E.governor-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_benchmark_optimizer.py app/tests/test_full_benchmark_e2e.py app/tests/test_stage_profiler.py app/tests/test_pipeline_monitor.py app/tests/test_pipeline_status.py app/tests/test_stage_telemetry_and_busy.py app/tests/test_live_perf_settings.py -q`
  - Failing/erroring in last full suite: app/tests/test_full_benchmark_e2e.py (1), app/tests/test_stage_telemetry_and_busy.py (1)
- Command `P8E.performance-regression` (cwd repo root, mandatory): `python -m pytest tests/test_performance_regression.py -m perf -q`
- Command `P8E.regression-benchmark` (cwd repo root, mandatory): `python run.py --benchmark --benchmark-mode regression --benchmark-frames 600 --benchmark-threads 20`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P8E.governor-tests — command — no
  - P8E.counterbalanced-performance — artifact — no
  - P8E.pressure-soak-review — review — no
- Review records: none

## P8F — Terminal S4: durable segment recovery, heterogeneous dispatch, frame-exact media and final verification

- Status: not accepted
- Depends on: P8E
- Required tiers: -; conditional: -
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:1273-1295 (P8F)
- Command `P8F.writer-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_stage4_mux_fastpath.py app/tests/test_restore_audio_frame_count.py app/tests/test_ffmpeg_writer_colour.py app/tests/test_ffmpeg_writer_lifecycle.py app/tests/test_distributed_render.py app/tests/test_stage_cache.py app/tests/test_ui_job_recovery.py app/tests/test_frame_rate_and_early_close.py -q`
  - Failing/erroring in last full suite: app/tests/test_distributed_render.py (2)
- Command `P8F.gpu-tests` (cwd repo root, mandatory): `python -m pytest app/tests/test_pipeline_3stage_sync_and_fps.py -m gpu -q`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P8F.writer-media-tests — media — yes
  - P8F.crash-soak-recovery — artifact — no
  - P8F.final-artifact — artifact — no
  - P8F.INDEPENDENT-REVIEW — review — no
- Review records: none

## P8G — Final optimization integration, physical validation and release decision (last stage / no subsequent pillar)

- Status: not accepted
- Depends on: P0A, P0B, P0C, P0D, P1A, P1B, P1C, P1D, P1E, P1F, P1G, P2A, P2B, P2C, P2D, P3A, P3B, P3C, P4A, P4B, P4C, P5A, P5B, P5C, P5D, P5E, P5F, P6A, P6B, P6C, P6D, P7A, P7B, P7C, P7D, P8A, P8B, P8C, P8D, P8E, P8F
- Required tiers: -; conditional: L5
- Playbook: roop_ultimate_2027_master_upgrade_playbook_v5.md:1296-1319 (P8G)
- Command `P8G.full-suite` (cwd repo root, mandatory): `python -m pytest`
- Command `P8G.performance-regression` (cwd repo root, mandatory): `python -m pytest tests/test_performance_regression.py -m perf -q`
- Command `P8G.regression-benchmark` (cwd repo root, mandatory): `python run.py --benchmark --benchmark-mode regression --benchmark-frames 600 --benchmark-threads 20`
- Checks (id — evidence kind — may stay UNVERIFIED):
  - P8G.production-gates — artifact — no
  - P8G.physical-release-matrix — hardware — yes
  - P8G.release-bundle — artifact — no
  - P8G.independent-release-decision — review — no
- Review records: none
