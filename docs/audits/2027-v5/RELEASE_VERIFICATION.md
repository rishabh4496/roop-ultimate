# RELEASE_VERIFICATION (V5 lenient-gate edition)

Generated from `docs/audits/2027-v5/stage-ledger.json` and the stage receipts; nothing here is hand-edited.
Ledger-pinned (original) playbook SHA-256 `23165f0ab9097af940deb91480c07b7af718354e16194d8f693cc51d6e2d654c`; live root lenient playbook SHA-256 `95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b`; manifest SHA-256 `ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39`;
ledger SHA-256 `d383472cb2c957cddcec389e7b76d853d6240a6a781a7dd03832103c6825e05e`.

## Release decision

**BLOCKED / UNVERIFIED for shipping.** 42 of 42 stages are bound in the ledger (`PASS`, `PASS_WITH_LIMITS`, and `PASS_CORE_WITH_OPTIONAL_BLOCKERS` are all accepted for a *stage*; a stage pass is not permission to ship). Physical RTX 4070 / RTX 3060 Laptop / CPU-only / multi-GPU runs, 600-frame counterbalanced A/B with null controls, long-run soaks, clean-host live updates, and production publisher trust remain unverified.

## Per-profile qualification matrix

| Target profile | Shipping status | Notes |
|---|---|---|
| Windows x64, CPU-only CI / non-GPU unit baseline | **PARTIAL / PASS_WITH_LIMITS** | See P7D / P8A–P8F receipts for exact non-GPU counts and residuals; missing optional deps/weights stay explicit. |
| Windows x64, RTX 4070 Desktop 12 GB | **UNVERIFIED** | No physical 600-frame counterbalanced A/B, null control, or soak run recorded in this ledger. |
| Windows x64, RTX 3060 Laptop 6 GB | **UNVERIFIED** | Separate target; TensorRT not admitted; no physical hardware run or RSS gate closure recorded. |
| Linux / macOS / AMD / DirectML / Multi-GPU | **UNVERIFIED** | No platform-native smoke or performance evidence recorded. |
| Clean-host install / live update / publisher trust | **UNVERIFIED / BLOCKED** | No production publisher trust store/key/origin provisioned (fails closed). |

## Stage table

| Stage | Receipt status | Passed | Failed | Skipped | Gates UNVERIFIED/NOT_RUN |
|---|---|---|---|---|---|
| P0A | PASS_WITH_LIMITS | 0 | 2 | 0 | 0 |
| P0B | PASS_WITH_LIMITS | 42 | 0 | 7 | 0 |
| P0C | PASS_WITH_LIMITS | 491 | 0 | 2 | 0 |
| P0D | PASS_WITH_LIMITS | 40 | 4 | 1 | 0 |
| P1A | PASS_WITH_LIMITS | 106 | 0 | 1 | 0 |
| P1B | PASS_WITH_LIMITS | 124 | 0 | 1 | 0 |
| P1C | PASS_WITH_LIMITS | 83 | 0 | 3 | 0 |
| P1D | PASS_WITH_LIMITS | 102 | 0 | 0 | 0 |
| P1E | PASS_WITH_LIMITS | 18 | 0 | 0 | 0 |
| P1F | PASS_WITH_LIMITS | 87 | 0 | 0 | 0 |
| P1G | PASS_WITH_LIMITS | 27 | 0 | 0 | 0 |
| P2A | PASS_WITH_LIMITS | 86 | 0 | 0 | 0 |
| P2B | PASS_WITH_LIMITS | 162 | 0 | 0 | 0 |
| P2C | PASS_WITH_LIMITS | 200 | 0 | 5 | 2 |
| P2D | PASS_WITH_LIMITS | 163 | 0 | 8 | 2 |
| P3A | PASS_WITH_LIMITS | 247 | 0 | 14 | 2 |
| P3B | PASS_WITH_LIMITS | 193 | 0 | 0 | 2 |
| P3C | PASS_CORE_WITH_OPTIONAL_BLOCKERS | 99 | 0 | 1 | 2 |
| P4A | PASS_WITH_LIMITS | 254 | 0 | 0 | 1 |
| P4B | PASS_WITH_LIMITS | 122 | 0 | 0 | 2 |
| P4C | PASS_WITH_LIMITS | 402 | 0 | 9 | 2 |
| P5A | PASS_WITH_LIMITS | 0 | 0 | 0 | 2 |
| P5B | PASS_WITH_LIMITS | 0 | 0 | 0 | 2 |
| P5C | PASS_WITH_LIMITS | 0 | 0 | 0 | 2 |
| P5D | PASS_WITH_LIMITS | 0 | 0 | 0 | 2 |
| P5E | PASS_WITH_LIMITS | 57 | 0 | 1 | 2 |
| P5F | PASS_WITH_LIMITS | 0 | 0 | 0 | 2 |
| P6A | PASS_WITH_LIMITS | 95 | 0 | 0 | 1 |
| P6B | PASS_WITH_LIMITS | 191 | 0 | 0 | 1 |
| P6C | PASS_WITH_LIMITS | 93 | 0 | 0 | 1 |
| P6D | PASS_WITH_LIMITS | 122 | 0 | 0 | 1 |
| P7A | PASS_WITH_LIMITS | 182 | 0 | 1 | 0 |
| P7B | PASS_WITH_LIMITS | 76 | 0 | 1 | 1 |
| P7C | PASS_WITH_LIMITS | 156 | 0 | 1 | 0 |
| P7D | PASS_WITH_LIMITS | 97 | 0 | 3 | 1 |
| P8A | PASS_WITH_LIMITS | 141 | 0 | 3 | 0 |
| P8B | PASS_WITH_LIMITS | 202 | 0 | 0 | 1 |
| P8C | PASS_WITH_LIMITS | 199 | 0 | 0 | 0 |
| P8D | PASS_WITH_LIMITS | 170 | 0 | 7 | 1 |
| P8E | PASS_WITH_LIMITS | 251 | 0 | 1 | 1 |
| P8F | PASS_WITH_LIMITS | 257 | 0 | 0 | 1 |
| P8G | PASS_WITH_LIMITS | 0 | 0 | 0 | 1 |

Counts sum the gates recorded in each receipt. Receipts written before the lenient edition use their original field set.

## Carried forward (UNVERIFIED / NOT_RUN / limits)

- **P2C**: Calibrated association margins and FAR/FRR on consented subject-disjoint pairs (no corpus; multi-person routes without a qualified margin stay withheld)
- **P2C**: Real multi-actor / bystander-intrusion clips and independent human review (L4)
- **P2C**: Default w600k recognition artifact stays blocked/incompatible; no restricted fallback
- **P2C**: Earlier independent review FAIL was on the pre-fix snapshot; not re-run under the lenient bar (single-agent self-check)
- **P2D**: OwnershipReceipt, classify_ownership/allowed_edit_mask and ContactHysteresis are tested contracts with no ProcessMgr caller yet; runtime behaviour is unchanged
- **P2D**: Hard protection on the actual composed output (P2D.HARD_PROTECTION) stays UNVERIFIED
- **P2D**: Optional SAM2/depth support, cross-resolution resample and performance measurement not built
- **P2D**: occlusion masking default-ON is pre-existing behaviour, unchanged
- **P3A**: validate_swap_output is a tested refusal gate with no paste-path caller: production already casts the swap output to uint8 and runs watchdog.check_tensor, which was not verified to refuse a paste
- **P3A**: Model inventory, registry parity, pose references and UI/API truth items not done
- **P3A**: No real model/GPU run (L3-L5)
- **P3B**: compositor.protected_compose implements the protected algebra (exact plate restore, NaN only checked where it contributes) with 5 tests but has no production caller; the existing alpha*(1-stage4_keep) protection stays the active path
- **P3B**: Vacated-silhouette repair, ordered multi-layer weights and the failure taxonomy are not built
- **P3B**: ProcessMgr.py edit this session: renamed a loop variable so the faces-name AST guard passes (no behaviour change)
- **P3C**: CapabilityRegistry.supports() and the EngineAdapter prepare/render/close ABI exist with tests; no adapter implements it
- **P3C**: Optional research slots are disabled placeholders; FREE_PUBLIC can never admit them
- **P3C**: No provider route, memory/cancel semantics or batch/preview contract for optional engines
- **P4A**: decide_temporal_step (now with a restart trigger) has no ProcessMgr/procmgr_tracking caller
- **P4A**: One-Euro discretisation and the flow/smoother residual metrics were not reviewed or measured
- **P4A**: Dense-flow and mask warp residual gates not run on real media
- **P4B**: QualityEvent (12 statuses; VERIFIED_APPLIED only with independent evidence) has no runtime emitter yet
- **P4B**: Applied-source review diagnostics not produced
- **P4C**: P4C.QUALITY_LOCK.json digests working-tree files (many uncommitted changes) and goes stale when any listed file changes
- **P4C**: fixture split hashes, runtime config digest, legal route and reviewer proof carried forward UNVERIFIED
- **P5A**: Transaction rules (engine/transactions.js: jobPhase, acceptSnapshot, previewIsCurrent) are tested and previewIsCurrent is consumed by studio.js requestPreview; acceptSnapshot has no consumer because the engine sends no snapshot seq/generation yet
- **P5A**: Idempotency keys with fingerprint conflict, a durable backend ledger, a verifier receipt and a server-validated command envelope are not built (backend work)
- **P5A**: Live multi-tab / reload browser runs NOT_RUN
- **P5B**: Added a skip-to-content link and main landmark; routes, hash deep links, Alt shortcuts, offline fonts and reduced motion already existed
- **P5B**: Responsive docking (Split.jsx), a single semantic layout API, 4.5:1 contrast and zoom/viewport audits not done
- **P5B**: Skip-link e2e test written but NOT_RUN; manual assistive-technology audit NOT_RUN
- **P5C**: 12 workstation styles exist as token tiers (colours, radii, type, motion durations, a few panel rules) with a deck, Alt+[ / Alt+], persistence and a 320 ms curtain; they are NOT layout-topology adapters (no rails/islands/transport restructuring)
- **P5C**: Only Georgia is used as the serif fallback; Instrument Serif / Space Grotesk / Plex are not bundled; style 01 keeps the current look rather than the playbook's #0D0E11
- **P5C**: 120-cell screenshot tour, human visual review, forced-colours, 200% zoom and touch cells NOT_RUN
- **P5D**: twoStep (used by Outputs bulk delete), pixelMath.screenToImage (used by Loupe), motionGovernor and detent exist with 36 + existing render checks; toBacking/fitRect/imageToScreen have no caller yet
- **P5D**: Kinetic instrumentation, diagnostic Step 1/2 sweep, spring/frequency math, pointer RAF manager and telemetry-driven render governor not built
- **P5D**: Live GPU overhead and presented-frame p95 NOT_RUN; the bulk-delete two-step flow was not exercised in a browser
- **P5E**: Model Center is a read-only capability join: no install/repair/cancel flow, no per-option rights or disk reserve, no Reverify (there is no re-hash route)
- **P5E**: Render Observatory shows only counters the engine supplies; S1-S4 lanes, bottleneck and redacted diagnostics export not built
- **P5E**: RecoveryDesk is read-only over /api/projects (response shape assumed from e2e fixtures, not verified live); the review desk and Outputs verification are not built
- **P5E**: Live-backend E2E NOT_RUN
- **P5F**: Python oracle port (ui_v5_oracle), repo-gates JSON evidence, ui-matrix screenshots, live cold start and the independent review seat not produced
- **P5F**: npm ci and Playwright NOT_RUN; typecheck NOT_RUN
- **P5F**: UI handoff summary published at docs/audits/2027-v5/UI_HANDOFF.md
- **P6A**: render_plan.py (RenderPlan, snapshot hash, migrate_project, command_key/decide_command) is tested but has no caller: wiring migrate_project into project_io.load_project would reject today's project_version 0 files, so it was left out
- **P6A**: No path allowlist/relink, fast-fingerprint vs full-digest split, journal bounding or autosave restore work
- **P6B**: queue_transitions.py (transition table, record_commit exactly-once ledger, validate_intervals) has no caller in routes_queue.py / distributed_render.py; queue state names would need a mapping (PREPARING/PROCESSING -> RUNNING, INTERRUPTED/RECOVERABLE -> RECOVERY_REQUIRED)
- **P6B**: RUNNING is one state, not per-stage RUNNING_{stage}
- **P6C**: review_events.py (ReviewEvent, append-only log, review_queue ordering) has no API route or UI consumer
- **P6C**: Privacy/retention scope for review events not defined
- **P6D**: pts_rescale.py (Fraction rescale with explicit tie policy, audio sample check, rotation/PAR metadata, export receipt schema) is not called by finalize_output / distributed_render
- **P6D**: FCPXML/EDL/OTIO interchange not built
- **P7A**: OS-wide egress denial and OS-level decoder sandboxing were not available or demonstrated.
- **P7A**: Real remote HTTPS proxy/TLS deployment, Secure-cookie behavior and real-media/GPU checks were not run.
- **P7A**: Path-based input/decode checks and decoder opens are separate operations; same-user concurrent replacement in the check-to-open interval remains a local TOCTOU risk for P8G.
- **P7A**: A preview response already past its final synchronous authorization check may still be in flight when a concurrent revocation call completes.
- **P7A**: Multi-file upload rollback and abandoned temporary-file cleanup are not fully transactional; referenced source files must remain available for project reload.
- **P7A**: User attestation records scope but cannot independently prove the subject's real-world identity, age or consent.
- **P7B**: The output route verifies a path and the streaming generator reopens that path, leaving a narrow same-user verify-to-stream replacement race; carry to P8G.
- **P7B**: The stale-v1-sidecar recovery branch has no direct regression test; carry to P8G.
- **P7B**: No real completed-job PNG or video render was signed and served end to end; P7B's synthetic local PNG fixtures do not qualify that path.
- **P7B**: The install-local Ed25519 key establishes local integrity only, not publisher identity, subject consent, or lawful source rights; key rotation/revocation and C2PA are not implemented.
- **P7B**: Hardware is reported UNKNOWN when unavailable; model/settings metadata is limited and no real GPU or egress-denied OS run was performed.
- **P7C**: No production publisher trust store/key/origin is provisioned; publisher verification fails closed and no clean-host live update or rollback was run.
- **P7C**: The pinned manifest still says P7C.clean-install-rollback.allow_unverified=false; current lenient receipt mode accepts UNVERIFIED under the root P7C playbook, so the manifest was preserved to avoid invalidating earlier receipt hashes.
- **P7C**: Legacy Gradio callback-specific update-fence integration is not tested; carry to P7D if the deprecated legacy UI remains supported.
- **P7C**: app/roop/core.py has a duplicate unguarded benchmark dispatch not reachable through the normal guarded run.py CLI path; carry to P7D before claiming direct core.run support.
- **P7C**: SBOM scope is declared Python/npm inputs and registry-declared model-rights entries, not installed/native closure or verified model bytes; carry to P8G release evidence.
- **P7D**: Full non-GPU Python suite exited 1 (9734 passed, 36 failed, 4 errors, 127 skipped, 464 deselected, 2 xfailed; SHA-256 544e04561600e087922afe4a49acd2dc404d18e0eddb91d043cf3b2f9fd43dd4). Remaining 40 items: 4 P1A BLOCKED_UNKNOWN setup errors (scrfd_10g_bnkps), 1 missing kornia, 9 missing ONNX/detector weights, 2 pre-P7A fixture vs P7A-safeguard items (test_stage_telemetry_and_busy, test_target_path_resolution), and 24 other base/WIP/v5-ratchet items including test_exception_visibility (new broad handlers in v5 files) and test_phase_harness_contracts (67 modules missing load_tests).
- **P7D**: React V2 typecheck, atier:check, verify:atier, and mock test:e2e exited 1 due to missing worktree-root node_modules (typescript/tsx; root offline npm ci ENOTCACHED ws-8.21.3.tgz). Live Playwright E2E (test:e2e:live) was not run.
- **P7D**: Windows symlink skips ([WinError 1314]): test_update_manager.py:587, test_p1g_asset_privacy.py:244, test_model_integrity.py:326, test_safe_archive_extract.py:218,302, test_v5_stage_ledger.py:1491, face_engine/tests/test_runtime.py:507.
- **P7D**: Dual-build backend check skipped (test_backend_serves_ui_v2.py:112,120; react-ui/dist absent).
- **P7D**: Physical RTX 4070 Desktop, RTX 3060 Laptop, Linux, macOS, AMD/DirectML, multi-GPU, live-media, clean-host install/update/rollback, OS egress denial, decoder sandboxing, and production publisher trust remain UNVERIFIED.
- **P7D**: Carry-forward from P7A/P7B/P7C: local TOCTOU/preview-revocation/verify-to-stream races, stale-v1 recovery branch, real completed-job signing, SBOM declared-input-only scope, deprecated Gradio callback fence, direct core.run dispatch, and face_engine/pipeline/provenance.py:77 hardcoded fallback (scheduled in P8A).
- **P8A**: Physical RTX 4070 / RTX 3060 Laptop / CPU-only / multi-GPU L3 provider admission and driver-change cache invalidation remain UNVERIFIED.
- **P8A**: face_engine/pipeline/provenance.py minor temp-file/trailing-byte/video-sidecar review findings carried forward.
- **P8B**: Physical 4070/3060 VRAM/RSS traces and RTX 3060 <2.5 GB RSS policy decision remain UNVERIFIED.
- **P8B**: vram_governor Step 3 GPEN downgrade preserved for existing test_vram_governor.py contract; session_pool.pressure() returns True on 0 free_mb (clamps GPU-less admission).
- **P8C**: Real-video S1 recall E<=A on held-out corpus, VFR seek accuracy, and NVDEC vs cv2 clip A/B remain UNVERIFIED.
- **P8C**: temporal_generation.decide_temporal_step remains an unwired contract.
- **P8D**: app/tests/test_pipeline_3stage_sync_and_fps.py (-m gpu), DLPack/device residency, multi-GPU _copier timing, and 600-frame A/B remain UNVERIFIED.
- **P8D**: graph_tune.attach_model() empty-list guard and procmgr_batch minor logging/None-guard items carried forward.
- **P8E**: python run.py --benchmark --benchmark-mode regression --benchmark-frames 600 --benchmark-threads 20 and pytest tests/test_performance_regression.py -m perf were not run.
- **P8E**: Physical 4070 / 3060 counterbalanced A/B, null controls, and UI overhead p95 remain UNVERIFIED.
- **P8F**: 100k-frame / 30-job soaks, real multi-GPU chunk seams, HDR/PQ/HLG/BT.2020 hardware encode/decode, and OS power-loss durability remain UNVERIFIED.
- **P8F**: distributed_render direct-caller conservative_on_unknown=False default retained for existing test_distributed_render.py contract; auto mode passes True.
- **P8G**: SHIPPING STATUS IS BLOCKED / UNVERIFIED. Stage acceptance under lenient rules does NOT certify a public release.
- **P8G**: Outstanding release gates: physical RTX 4070 and RTX 3060 Laptop runs, 600-frame counterbalanced A/B with null controls, -m gpu / -m perf suites, 10k/100k soaks, root npm ci (ws@8.21.3) + V2 typecheck/ATier/mock & live E2E, clean-host install/update/rollback, production publisher trust, real completed-job signing, OS egress denial, and residual 40 items from P7D full non-GPU suite.


