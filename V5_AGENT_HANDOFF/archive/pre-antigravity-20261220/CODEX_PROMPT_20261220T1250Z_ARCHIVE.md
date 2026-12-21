You are continuing the ROOP Ultimate V5 upgrade. A previous agent (Claude Code) paused mid-task and the owner switched to you. Be evidence-led: every note, hash, receipt and test result below is a CLAIM to verify against the live files. Never invent completion. Do not say "done" when only code or a focused test is complete.

PATHS (Windows, PowerShell)
- Feature worktree (ALL feature-code edits only here): G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027
- Expected branch: feat/roop-ultimate-2027. Expected HEAD: 0a1581153bab653d8c7257df8d6b3fd2736d8c83 (nothing is committed).
- Handoff folder (navigation + evidence logs): G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF
- Playbook (authoritative): G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF\roop_ultimate_2027_master_upgrade_playbook_v5.md
- Archive of removed code (verbatim CODE, not prose): G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027\angle_maths.md

STEP 1 - READ THE PLAYBOOK COMPLETELY AND CORRECTLY (before editing anything)
1. Verify the file first. It must have exactly 6007 lines and SHA-256 23165f0ab9097af940deb91480c07b7af718354e16194d8f693cc51d6e2d654c:
   (Get-FileHash -Algorithm SHA256 -LiteralPath 'G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF\roop_ultimate_2027_master_upgrade_playbook_v5.md').Hash
   @([System.IO.File]::ReadAllLines('G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF\roop_ultimate_2027_master_upgrade_playbook_v5.md')).Count
   If either differs, STOP and report the observed values. Never edit, reformat or "fix" the playbook.
2. It is UTF-8 and about 678 KB. Do NOT read it as one block and do NOT summarize from memory. Read it in consecutive chunks of at most 250 lines, using exact line ranges, from line 1 to the end, e.g.:
   [System.IO.File]::ReadLines($p) | Select-Object -Skip 0 -First 250     (then -Skip 250, -Skip 500, ...)
   Keep a list of the line ranges you read. Do not skip a range.
3. Authority: lines 1-2497 are V5 and are authoritative (pillars P0-P8, stages P0A..P8G, the V5 math appendix, the ledger validator reference). From line 2498 ("Historical reference appendix - V4") on, the text is a non-executable historical archive; use it only where V5 refers to it.
4. Math you must read exactly, never re-derive from memory: the P2A stage (lines 383-395; the rotation contract is item 4 at line 390); the embedded independent oracle V5_QUALITY_PY (starts at the marker on line 543, ends before line 707); the standalone V5 math appendix (lines 1483-2231, V5_MATH_PY marker at line 1533). Rotation contract summary to check against the playbook text: integer pixel-centre points use W-1 / H-1: 90 deg clockwise (x',y')=(H-1-y, x) with output dims (H,W); 180 deg (W-1-x, H-1-y); 270 deg (y, W-1-x) with dims (H,W); half-open pixel-edge boxes use W / H and map all four corners; effective per-axis resize sx=W'/W, centre mapping x'=(x+0.5)*sx-0.5. If your reading disagrees with the playbook text, the playbook wins; report the disagreement.
5. If a line of math in the repo contradicts the playbook, say so explicitly and show the line number. If the playbook itself looks mathematically wrong, you may reconstruct it, but write the reasoning and a test before changing code.

STEP 2 - READ THE LOCAL RULES
In the worktree read AGENTS.md, PRECISION_POLICY.md and CUDA_EXECUTION_POLICY.md (applicable parts), docs/audits/2027-v5/stage-ledger.json and docs/audits/2027-v5/evidence/v5-stage-manifest.json. Then in the handoff folder read, in this order: ORIENTATION_RESTORE_RESUME.md (this is WHERE TO START), AGENT_START.md, STATUS.md, CONTINUATION.md, BLOCKERS.md, EVIDENCE_INDEX.md, STAGE_MATRIX.md, SNAPSHOT.json, LEDGER_VALIDATION_CURRENT.json, UPDATE_PROTOCOL.md and the LAST entry of WORK_LOG.md.

SAFETY (hard rules)
- Preserve every dirty and untracked file. NEVER run git reset, git clean, git checkout --, git stash, delete files, or any destructive cleanup. Do not commit and do not push.
- Do not install packages, download models or files, access owner media, or modify the shared venv.
- Do not edit scripts/verification/validate_v5_stage_ledger.py, docs/audits/2027-v5/evidence/v5-stage-manifest.json or app/default_config.yaml without the owner's explicit written approval. (The owner already approved the manifest + validator-pin amendment recorded in V5_AGENT_HANDOFF\AMENDMENT_manifest_review_contracts.md. app/default_config.yaml has never been touched.)
- Do not weaken a test or gate to get green. A stage is accepted ONLY if the live validator accepts it. Never advance next_stage by hand.
- Never leave temporary files inside the worktree (the validator flags untracked files). Write scratch files and logs outside it.
- If you use sub-agents: optional, at most 5 active, read-only reviewers with disjoint scope, no recursion, and never let two agents edit V5_AGENT_HANDOFF at the same time. Their reports are model output, not proof.

PYTHON / TEST RULE (exact)
- Run pytest with the app venv python plus the guarded runner. The runner APPENDS the Python 3.10 site-packages to sys.path (never prepend, never use PYTHONPATH) and asserts NumPy 1.26.4:
  & 'G:\pinokio\api\roop-ultimate\app\env\Scripts\python.exe' 'G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF\tools\run_pytest.py' app/tests/test_detect_cost.py -q -p no:cacheprovider --tb=short
  (run from the worktree root; add more test files after the first one)
- Run the V5 ledger validator with Python 3.15, from the worktree root:
  py -3.15 scripts/verification/validate_v5_stage_ledger.py docs/audits/2027-v5/stage-ledger.json --root .
- Saved logs: UTF-8 WITHOUT BOM, first lines COMMAND:, CWD:, EXIT=<code>, then the output. Record pass/fail/skip counts and the SHA-256 of each saved log.

STEP 3 - VERIFY THE LIVE STATE (report observed values, do not "fix" a mismatch by discarding work)
From the worktree root run: git rev-parse HEAD ; git branch --show-current ; git status --short --untracked-files=all (count the lines) ; the validator command above.
At the pause the validator returned exit 0, valid=true, errors=[], next_stage=P1C, accepted prefix P0A-P1B (6 of 42 stages), 412 changed/untracked paths, ledger SHA-256 2af8c932cf1a533d5f47ada25ced088d963524d5305637b1ec456937386d3843, manifest SHA-256 ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39. If anything differs, report the observed values and continue from the live state.

STEP 4 - THE TASK: RESTORE THE REMAINING ORIENTATION CODE FROM angle_maths.md
Resume exactly where ORIENTATION_RESTORE_RESUME.md says (section "START HERE"). Already done and not to be redone: the face_util orientation helpers, the 68-point latch, _upright_remeasure, enrich wiring, prescan turns, nonfrontal.py, FaceAnalyserProbe rescue, ProcessMgr.initialize / api.py lazy 68-point wiring, and the P2A rotated-rescue chain. 14 tests still fail and they are the worklist: the ProcessMgr helpers (_verify_worth_it, _verify_before, _verify_after, _resolved_roll, apply_rotation, auto_unrotate_frame, _unrotate_points, _unrotated_bbox, _match_rotated_face, _unrotate_face_to_parent, rotation_action), the process_face autorotate/verify call site, core.get_face_crop_from_frame, and ui/tabs/faceswap_tab.py. Use the archive line numbers in the resume file (re-grep them; they are claims). Reconcile the archived code with HEAD's current V5 code rather than pasting blindly; do not invent code paths the archive does not contain.
Critical convention (earlier agent got this wrong and reverted it): solve_pose_5pt roll = atan2(r1y, r2y); +roll = right eye ABOVE left eye (counter-clockwise on screen), pinned by app/tests/facegeom.py and app/tests/test_alignment.py (TestPoseSolve). face_analyser.face_roll_degrees has the opposite sign. Do not change either.
Bounding boxes are half-open pixel-edge boxes (W/H, four corners); points are integer pixel centres (W-1/H-1) - use roop.observation_geometry.inverse_rotate_box and face_util._inverse_rotate_point_array, which already follow the playbook.

STEP 5 - AFTER EVERY CODE EDIT
- app/roop/face_util.py is pinned by the accepted P1B receipt: after editing it run, from the worktree root:
  py -3.15 G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF\tools\register_p1b.py G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027 docs/audits/2027-v5/evidence/reviews/P1B-independent-review-final-20261220T1057Z.json docs/audits/2027-v5/evidence/reviews/P1B-independent-review-final-20261220T1057Z.md
- Other edited deferred-owned files: py -3.15 ...\tools\refresh_deferred.py <absolute worktree> <paths...>. New rows for tracked files: tools\add_deferred.py <absolute worktree> <stage> <role> <reason> <paths...>. New UNTRACKED files: tools\add_deferred_untracked.py with the same arguments. Always use the ABSOLUTE worktree path.
- Re-run the validator; it must stay exit 0 and valid=true. If it does not, fix the ledger binding, never the validator.

STEP 6 - UPDATE THE HANDOFF AT EVERY STABLE CHECKPOINT
Update STATUS.md, CONTINUATION.md, BLOCKERS.md, EVIDENCE_INDEX.md, STAGE_MATRIX.md, SNAPSHOT.json, LEDGER_VALIDATION_CURRENT.json and APPEND to WORK_LOG.md (preserve history; append corrections, never delete). Record the 42 stage IDs, the live validator result, branch/HEAD, dirty-path count, active agent count and cap (5), verified log/receipt hashes, blockers, and everything skipped or unverified. Follow UPDATE_PROTOCOL.md. Parse SNAPSHOT.json and LEDGER_VALIDATION_CURRENT.json after writing them.

REPORTING
For each important claim give the exact file and line, the exact command and exit code, the test counts, and the SHA-256 of saved logs. Label evidence UNVERIFIED, SKIPPED or NOT_RUN where applicable. Known open risks you must not hide: default-on lazy 68-point model never run on real media or a real analyser pool; no GPU render, latency or VRAM numbers; P1C-P1G unaccepted (P2A cannot be registered until they are); roop.face_3d_recon is absent (test_face_pose_source collection error); 6 test_identity_lab.py pose-binning tests fail at a clean HEAD too. End your final report with one or two lines saying what you skipped or did not check and the remaining risk.
