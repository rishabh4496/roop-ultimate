# Prompt for the next AI agent (paste everything below the line)

Written 2026-12-21 by the previous agent when the owner paused the project. Every fact here was read from live files or logs in that session; verify before trusting (step 1).

---

You are continuing the ROOP Ultimate 2027 V5 upgrade. Do NOT restart it. Do NOT redo anything listed under "ALREADY DONE". Work evidence-first: every old note, receipt, hash or status is a claim to check against live files; never invent completion, GPU, live-media, clean-host or publisher-trust evidence.

## Workspace
- Product worktree (the ONLY place feature code goes): `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`, branch `feat/roop-ultimate-2027`, HEAD `0a1581153bab653d8c7257df8d6b3fd2736d8c83`.
- Handoff folder: `G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF` (this is NOT a git worktree; keep it current after every change).
- Python: `portable/runtime/venv/Scripts/python.exe` (3.10.18), always with `PYTHONPATH=C:\Users\rishr\AppData\Local\Temp\roop-v5-test-deps-p7b-rerun-20261221` (has pytest, av, kornia). Node: run `npm` from the worktree root or `react-ui-v2`.
- Everything is UNCOMMITTED (about 958 dirty/untracked entries). Do not commit, push, reset, clean, stash or delete without the owner's explicit yes.
- Playbook: `roop_ultimate_2027_master_upgrade_playbook_v5.md` (SHA-256 `95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b`). Rules: `AGENTS.md`, `PRECISION_POLICY.md`, `CUDA_EXECUTION_POLICY.md` (read before touching governed code). `AGENTS.md` rule: "A function nothing calls is not shipped."

## Step 1 - verify state (do not trust this prompt blindly)
1. `git -C <worktree> rev-parse HEAD` equals the SHA above; `git status --porcelain -uall | wc -l` is about 958.
2. Ledger: `py -3.15 scripts/verification/validate_v5_stage_ledger.py docs/audits/2027-v5/stage-ledger.json --root .` -> expect valid=true, 0 errors, ~296 warnings, next_stage=null (42/42 stages P0A-P8G are BOUND; do not rebind or rewrite receipts or the ledger; receipts are hash-bound history).
3. Manifest: `python tools/gen_update_manifest.py --check` and `--check-working-tree` -> exit 0.
4. Read, in order: `LIVE_STATUS.md`, `PAUSED_CHECKPOINT_20261221_CLOSURE.md`, `TESTING.md` (top section), `BLOCKERS.md` (top section), `CODE_CHANGES.md` (top section), then `PILLAR_CLOSURE_P0.md`, `PILLAR_CLOSURE_P1.md`, `PILLAR_CLOSURE_P2_P7.md`.

## Shipping status: BLOCKED / UNVERIFIED
All 42 receipts are bound but none is an unqualified PASS (41 PASS_WITH_LIMITS, 1 PASS_CORE_WITH_OPTIONAL_BLOCKERS). `app/artifact_registry.json` has 0 STRICT_FREE models. No GPU soak, real-media A/B, clean-host install or publisher-trust evidence exists. Do not claim otherwise.

## ALREADY DONE - do not redo (all tested; see CODE_CHANGES.md for files)
- P0: environment checks that failed only for missing tools now pass (collection 8,879 tests, 0 errors; root typecheck, v2 lint/build/verify:offline exit 0; mock e2e 91 passed). TrajectoryCache pose-NaN bug fixed.
- P1: strict-free rights gate unchanged; NEW opt-in local-only owner override `ROOP_OWNER_LOCAL_RIGHTS` (file `app/models/owner_local_rights.json`, 20 weights, exact sha256+size, logged, SBOM refuses while set). P1D archive digest/unzip fixes, P1E migrator report fixes (36/36 owner facesets verified on a temp copy), P1G route tests (13), P1C launcher/bootstrap fixes.
- P2: rescue budget refund + hardening, observation DTO, detection holdout, collinear-fit abstain + profile fallback, sample_probability guards, P2C.md report, hard-protection exact-equality test (on `protected_compose` only), contact-crop guard in `/api/target/auto_angles` (+ route test).
- P3: mouth-landmark slice fix, `_swallowed` reporting, stale labels, swapper registry->contract parity test.
- P4: one-euro jitter/lag test (jitter ratio 0.44-0.46, step settles in 5 samples). Quality-lock drift documented read-only (`P4C_QUALITY_LOCK_DRIFT.md`).
- P6: `migrate_project` wired into `load_project`; queue lifecycle audit (OBSERVE-ONLY) in `routes_queue._set_state`; `display_metadata` wired into `probe_container`/`verify_output` (checked on a real rotation-90 file); RecoveryDesk fields verified.
- P7: output route opens the file once and streams the verified handle; multi-file upload is all-or-nothing.
- V5 source routing in ProcessMgr (`_route_source`, far-eye damping, lateral skip 65 deg, `embedding_for_pose`, stereo roll equaliser, `TemporalIdentityStabilizer` default OFF).
- Test-suite repair: full non-GPU suite was green at r5 (9,777 passed, 0 failed). Gate-refused tests now report as SKIPPED with a reason.

## FIRST ACTION: settle the test suite (the project was paused here)
Run the full non-GPU suite ONCE, in the foreground, nothing else running:
`portable/runtime/venv/Scripts/python.exe -m pytest -m "not gpu" -q -p no:cacheprovider -rfE --continue-on-collection-errors --basetemp=C:/Users/rishr/AppData/Local/Temp/<unique-name> > V5_AGENT_HANDOFF/logs/<your-log>.log 2>&1` (use `-rfE` only; `-rs` hides failure ids; ~14 min).
- Last two attempts BOTH crashed (exit 139, Windows access violation). r7 died at ~12% in `app/tests/test_detect_cost.py::test_hybrid_wrapper_honours_aux` (a pure-AST test that passes alone). r8: died again, exit 139 (Windows access violation) at ~72%, inside an ast.walk in app/tests/test_swap_identity_isolation.py::recognition_references (a pure-AST helper). r7 crashed at ~12% in test_detect_cost.py. Different locations both times, both inside pure-Python ast code, no test failures logged before either: this looks like native memory corruption from an earlier test or library, not those tests. r6 (before the last edits) completed. UNTESTED hypotheses, in cheapest-first order: (1) my collection-time `_bundle_usable()` in tests/test_benchmark_runner.py and tests/test_stage0_benchmark.py hashes a model and imports roop.model_integrity at import; make it lazy or revert it and re-run; (2) the new real-ffmpeg test in app/tests/test_finalize_output.py; (3) newly present model files (hard links) making earlier tests load real ONNX sessions - bisect by running the first N test files with `pytest <files>`; (4) low free RAM (check Task Manager before the run). (see `TESTING.md`, `logs/final2/full-suite-not-gpu-r8.log`).
- If it crashes again, bisect which earlier test file corrupts native memory (leftover `swap_batcher` threads / ONNX sessions are suspects; model files are now present via hard links, which makes more tests load real models). Fix the cause or isolate it; do not delete or weaken tests.
- Then: validator + both manifest checks again.

## THEN, in this order (each needs its test)
1. GPU run on the RTX 4070 (~9.6 GB free; the owner's app may hold ~3 GB): `-m gpu -rfEs`, once with and once without `ROOP_OWNER_LOCAL_RIGHTS=<abs path>`. Record counts honestly; skips are not passes. Known: 3 cooperative-cancel tests fail on timing; `tests/test_pipeline_3stage_sync_and_fps.py` errors with "0 faces detected" unless the override is set.
2. Owner-decision items (ASK THE OWNER before coding; list in `BLOCKERS.md` group A): P2 occlusion-weighted alignment (extra occluder inference per face), ownership receipt/contact hysteresis semantics, `protected_compose` production wiring, `decide_temporal_step`/`build_quality_event` emitters, review_events route + retention policy, export-receipt producer, queue lifecycle enforcement, flat 0.80 restore_ultra damping, `RescueBudget.refund` cap loosening.
3. P6 modules still unwired in production (see `P6_WIRING_PLAN.md`): review_events (all), pts_rescale (`rescale_pts`, `audio_samples_ok`, `validate_export_receipt`), render_plan (`resolve_render_plan`, `command_key`, `decide_command`), queue_transitions (`record_commit`, `commit_digest`, `validate_intervals`). Wire only with a real caller and a test, or leave and report.
4. React live gates need a backend: `test:e2e:live`, `verify:atier` (not run).
5. Owner data/hardware (BLOCKERS.md group B): STRICT_FREE/approved weights, P1B pinned smoke, P1F calibrated shots, clean-host install, soak, publisher trust, QUALITY_LOCK regeneration AFTER the owner commits.

## Hard rules
- Never weaken or delete a test, consent, terms, rights-admission, provenance, rollback or path-confinement check. Never edit receipts/ledger hashes by hand. Do not edit `app/default_config.yaml`.
- Never commit/push/reset/clean/stash/delete the owner's files. Never touch the owner's real `app/facesets` library (use a temp copy). Owner face images stay local.
- Do not run two big test suites at once (host-timing tests flake); use a unique `--basetemp` per run; run pytest in the foreground.
- Many files are CRLF: detect line endings and patch bytes with Python; do not rewrite whole files.
- Sub-agents: at most two at a time (Haiku), disjoint files, read-only or test-scoped tasks; re-run what they report yourself.
- Stop only processes you started. The `server.py` instances, dashboard on port 8765 and node processes belong to the owner.
- Keep `V5_AGENT_HANDOFF` current after each change (LIVE_STATUS, WORK_LOG, TESTING, BLOCKERS, CODE_CHANGES) and end each report with what you skipped or did not check.

## Leftovers you may see
`G:\pinokio\tmp_*.txt` scratch files and `.worktrees/base-check` (a clean checkout used for attribution): not yours to delete without the owner's say.
