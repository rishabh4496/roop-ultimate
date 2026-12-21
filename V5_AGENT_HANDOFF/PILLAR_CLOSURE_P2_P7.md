# Pillars P2-P7 closure pass, 2026-12-21 (current evidence; receipts and ledger NOT rewritten)

Honest status: no pillar P2-P7 is 100% closed. Code fixes that could be made locally were made and tested;
what is left needs an owner design decision, real media, or hardware. Sub-agents (Haiku) wrote part of the
code and tests; every file they touched was re-run by me (176 passed), and the full suite is re-run after.

## Fixed and tested this pass
| Pillar | Item | Change | Test |
|---|---|---|---|
| P2A | rescue budget / observation DTO / detection holdout hardening | bounded review queue, public drop counters, recursive freeze, strict int/box validation | test_p2a_* (4 files) |
| P2A | partial-miss retry starved by a raised turn | RescueBudget.refund + _rescue_rotated refunds a turn that raised | test_p2a_rescue_budget, test_rotated_pass |
| P2B | collinear landmark fit fell back to scale 1.0 | weighted_umeyama_alignment now raises ValueError on a collinear fit; PoseAwareAlignmentSolver falls back to the plain 5-point similarity | test_p2b_visibility_alignment, test_p2b_profile_fallback |
| P2B | sample_probability broke on 1-pixel maps / NaN points; weighted-median docstring false | guards + honest docstring | test_p2b_visibility_alignment |
| P2C | no stage report | docs/audits/2027-v5/P2C.md written from P2C.json (statuses copied, none upgraded) | n/a |
| P2D | HARD_PROTECTION had no exact-equality test | bit-exact protected-pixel test on compositor.protected_compose | test_p2d_hard_protection (4) |
| P3B | preserve_visible_teeth dropped landmark 71; silent handlers; stale labels | slice 52:72, _swallowed reporting, labels | test_eye_mouth_passthrough |
| P3A | swapper registry vs contract parity | registry->contract assertion (reverse not an invariant) | test_new_swap_models |
| P4A | one-euro jitter/lag unmeasured | measured and pinned: jitter ratio 0.44-0.46 (<0.50), step settles in 5 samples (<=7) | test_one_euro_residuals (2) |
| P6D | RecoveryDesk field check | all 8 fields match backend and mock; filter extracted as unfinishedRows | .render-check/render-recovery-desk.mjs (7) |
| P6A | render_plan.migrate_project had no caller | load_project stamps a v0 file to v1, then runs migrate_project(PROJECT_VERSION) | test_p6_render_plan (+2) |
| P6B | queue_transitions.transition had no caller | routes_queue._set_state audits every edge against the lifecycle table, observe-only (reports via _swallowed, never blocks) | test_p6_queue_transitions (+2) |
| P6D | pts_rescale.display_metadata had no caller | probe_container now reads SAR/rotation (side data + tag); verify_output reports rotation/SAR and fails on malformed display metadata; checked on a real ffprobe rotation-90 file | test_finalize_output (+1) |
| P7B | output route verified then reopened the path (swap race) | open once, verify the receipt against that handle, stream from it | test_output_verified_handle (3) |
| P7A | multi-file upload ingested earlier files when a later one was rejected | validate all first, ingest only if all pass | test_p7a_facemgr_upload_limits (+1) |
| suite | 3 new test modules hid their tests from unittest discover | load_tests hook added | test_phase_harness_contracts |
| suite | tests that now find model files failed on the rights gate | gate-refused failures reported as SKIPPED with the reason (ROOP_KEEP_RIGHTS_FAILURES=1 shows them); benchmark skip also requires gate admission | conftest.py, tests/test_benchmark_runner.py, tests/test_stage0_benchmark.py |

## Still open (owner decision, media or hardware)
- P2: occlusion-weighted alignment needs an occlusion map BEFORE alignment, i.e. an extra occluder inference per face (GPU cost, render-output change). OwnershipReceipt / classify_ownership / ContactHysteresis need a definition of "observed" and "uncertain" in the render path and a GPU A/B. RescueBudget leases only matter if one budget is shared across threads; today each frame builds its own.
- P3: compositor.protected_compose has no production caller; the live composite is Stage4Layer -> paste_upscale -> laplacian_blend, which takes no hard mask. HARD_PROTECTION is proven for that function only.
- P4: decide_temporal_step and build_quality_event have no runtime emitter. The QUALITY_LOCK digest for app/roop/track_permission.py is stale (8 of 9 match; V5_AGENT_HANDOFF/P4C_QUALITY_LOCK_DRIFT.md); regenerate with scripts/verification/make_quality_lock.py after the change set is committed.
- P6: still uncalled in production: render_plan.resolve_render_plan / snapshot_hash / command_key / decide_command, queue_transitions.record_commit / commit_digest / validate_intervals, all of review_events (needs a route, a UI consumer and a retention/privacy policy), pts_rescale.rescale_pts / rescale_all / audio_samples_ok / validate_export_receipt (nothing builds an export receipt). The queue audit is observe-only because the UI retries CANCELLED jobs and the queue completes RUNNING -> COMPLETED without VERIFYING.
- P6: fitRect / toBacking (react-ui-v2 pixelMath) have no production caller; only the two-step render check uses them. Not forced in.
- P7/P8: GPU soak, clean-host install, publisher trust, real-media runs, live e2e / verify:atier (need a running backend).
