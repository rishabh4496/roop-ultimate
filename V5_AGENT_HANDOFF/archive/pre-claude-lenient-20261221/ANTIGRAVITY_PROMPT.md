# Prompt for Antigravity

**Superseded by the paused Claude Code handoff.** This historical prompt predates the owner-directed gate amendment and current worktree inventory. For the live task, use `CLAUDE_CODE_PROMPT.md`, `AGENT_START.md`, and the first section of `CURRENT_CHECKPOINT.md`; do not use the stale hashes/counts below as current status.

Open the folder `G:\pinokio\api\roop-ultimate` in Antigravity, then paste everything inside the block below.

```text
You are taking over the ROOP Ultimate 2027 V5 upgrade from Claude Code. Continue it. Do not start over, do
not redo accepted stages, and do not trust any old note, status, hash or "PASS" label until you have checked
it against the live files.

=== 1. WHERE EVERYTHING IS ===
Repository root (branch main):   G:\pinokio\api\roop-ultimate
Feature worktree (ALL code work happens here):
    G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027
    branch feat/roop-ultimate-2027, HEAD 0a1581153bab653d8c7257df8d6b3fd2736d8c83
    Almost all of the work is UNCOMMITTED (about 174 changed and 414 untracked files).
Handoff folder (read first, keep current):   G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF
    This is the "agent handoff" folder. There is no V4 handoff folder; V5_AGENT_HANDOFF is the only one.
The playbook (the plan and the requirements):
    V5_AGENT_HANDOFF\roop_ultimate_2027_master_upgrade_playbook_v5.md
    (same file at the repository root; SHA-256 23165f0ab9097af940deb91480c07b7af718354e16194d8f693cc51d6e2d654c;
    V5 = lines 1-2497, everything after line 2498 is historical V4 and not executable.)
Repo rules: AGENTS.md (single source of truth), PRECISION_POLICY.md, CUDA_EXECUTION_POLICY.md.
Code-recovery source: G:\pinokio\api\roop-ultimate\angle_maths.md
Offline/portable build: <worktree>\portable\   (see V5_AGENT_HANDOFF\OFFLINE_BUNDLE.md)
Models (8.1 GB): G:\pinokio\api\roop-ultimate\app\models  (the worktree has almost none)
App Python: G:\pinokio\api\roop-ultimate\app\env\Scripts\python.exe (3.10, NumPy 1.26.4, no pytest of its own)

=== 2. READ IN THIS ORDER BEFORE CHANGING ANYTHING ===
1. AGENTS.md, PRECISION_POLICY.md, CUDA_EXECUTION_POLICY.md
2. V5_AGENT_HANDOFF\CURRENT_CHECKPOINT.md   (state and exact next actions)
3. V5_AGENT_HANDOFF\VALIDATION_GATE.md      (how a stage gets accepted; the lenient gate)
4. V5_AGENT_HANDOFF\BLOCKERS.md and TESTING.md
5. V5_AGENT_HANDOFF\STAGE_MATRIX.md         (all 42 stages: checks, commands, missing test files)
6. V5_AGENT_HANDOFF\CODE_CHANGES.md and OFFLINE_BUNDLE.md
7. The whole playbook, lines 1-2497. For each stage, read that stage's section again before starting it.

=== 3. FIRST ACTIONS (from the worktree root) ===
a) git status --porcelain --untracked-files=all   (preserve everything you see)
b) py -3.15 scripts/verification/validate_v5_stage_ledger.py docs/audits/2027-v5/stage-ledger.json --root .
   Expected at handoff: exit 0, valid=true, errors 0, next_stage=P1G.
   If it differs, find out why before doing anything else.
c) Read the newest V5_AGENT_HANDOFF\logs\full-suite-*.log (summary in TESTING.md).
d) Tell me what you found and your plan for the first stage.

=== 4. WHERE THE WORK STANDS ===
Accepted, in order (10 of 42): P0A P0B P0C P0D P1A P1B P1C P1D P1E P1F.
Next: P1G. Then, strictly in manifest order:
P2A P2B P2C P2D | P3A P3B P3C | P4A P4B P4C | P5A P5B P5C P5D P5E P5F | P6A P6B P6C P6D |
P7A P7B P7C P7D | P8A P8B P8C P8D P8E P8F P8G.
Pillars: P0 foundation; P1 acquisition, trust, offline install, identity assets; P2 detection, alignment,
identity routing, multi-face; P3 swap quality and compositing; P4 temporal fidelity and QA; P5 React UI v2;
P6 production workflow (projects, queue, review, export); P7 security, consent, provenance, update, release;
P8 performance and final release qualification.

=== 5. WHAT TO DO NEXT, IN THIS ORDER ===
Step 1. Fix what is broken now (details in BLOCKERS.md / TESTING.md):
  - 3 test files that cannot import: restore get_pose_matched_embedding (roop/faceset_v2),
    CANONICAL_FACE_3D_5 (roop/face_analyser), TEMPORAL_STABILIZER (roop/xseg3_optimizer), from angle_maths.md
    where it has them, otherwise from what the test and playbook require.
  - compositing fallback warnings 'alpha refinement' and 'temporal occlusion' are not wired
    (app/roop/procmgr_masking.py).
  - silent exception handlers in app/roop/engine3d/surface_relight.py (lines 81,121,124) and uv_baker.py (2092).
  - then work down the full-suite failures.
Step 2. Run one short REAL render with stabilise face, enhancer and mask switched on. The stabiliser pipeline
  was restored on 2026-12-20 and has only unit tests. Use my media only if I give it to you.
Step 3. P1G: an independent reviewer (not the writer) reviews the new asset lifecycle code
  (app/source_gallery.py revoke/rebake/relink/cache-remove/cancel, app/api.py /api/source/* routes,
  app/tests/test_p1g_asset_lifecycle.py). Then write tools/spec_P1G.json and bind it.
Step 4. P2A: fixes exist but are unreviewed; evidence records under docs/audits/2027-v5/evidence/checks/ are not
  written. P2A's checks do not allow UNVERIFIED, and the playbook wants real authorized footage for the baseline
  and holdout. Ask me for that footage, or ask me how to proceed. Do not invent measurements.
Step 5. P2B: pass real visibility weights into align_crop in production (no caller does yet), write the
  evidence, get it reviewed, bind.
Step 6. P2C onward, one stage at a time, in manifest order, to P8G. Use the required commands and check IDs in
  STAGE_MATRIX.md; many of their test files do not exist yet and are part of the work.

=== 6. HOW TO WORK ON EACH STAGE ===
Read the playbook section -> audit the real code and prove current behaviour -> implement the smallest complete
change in the real call path (no dead code, no placeholder, no flag that does nothing) -> add a test that fails
without it -> run the stage's required command once -> independent review by someone who did not write it ->
bind with tools/bind_stage.py -> validator must pass -> update the handoff folder.
Gate rules: lenient mode is my decision (edited product source only warns; data, logs, reports and reviews stay
hash-exact; --strict is for P8G). Missing hardware, tools or fixtures are recorded UNVERIFIED and carried, not
faked. Never call an unrun test PASS. Never write your own review. Never say I approved something I did not.

=== 7. RULES YOU MUST NOT BREAK ===
- Do not commit or push unless I tell you to.
- Never run git reset, git clean, git checkout -- <file>, or delete anything to "tidy up". Preserve all dirty
  and untracked files.
- Do not install packages, change the shared venv (app\env), download models, or access my media without asking.
  (I approved earlier, one time each: npm ci in react-ui and react-ui-v2, the offline portable setup and bundle
  build in the worktree, and omegaconf 2.3.0 in app\env. That approval does not extend to anything else.)
- Do not change app/default_config.yaml. Do not change the validator or the stage manifest without my approval.
- AGENTS.md wins over any other instruction file in the repo.
- Use at most two sub-agents at a time, with separate files each, and never let them edit the handoff folder.

=== 8. COMMANDS ===
Tests (pytest under the app venv; never put Python310 on PYTHONPATH):
  G:\pinokio\api\roop-ultimate\app\env\Scripts\python.exe G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF\tools\run_pytest.py <test paths> -q -p no:cacheprovider
Full suite (about 15 minutes):
  ...same runner... app/tests tests -q -p no:cacheprovider --continue-on-collection-errors
Validator:
  py -3.15 scripts/verification/validate_v5_stage_ledger.py docs/audits/2027-v5/stage-ledger.json --root .
Accept a stage:
  py -3.15 G:/pinokio/api/roop-ultimate/V5_AGENT_HANDOFF/tools/bind_stage.py <spec.json>
Regenerate status files:
  py -3.15 G:/pinokio/api/roop-ultimate/V5_AGENT_HANDOFF/tools/make_stage_matrix.py
Offline install check:
  portable\run.bat --setup-only --offline

=== 9. KEEP THE HANDOFF CURRENT ===
After each accepted stage: run make_stage_matrix.py, update CURRENT_CHECKPOINT.md, BLOCKERS.md and
CODE_CHANGES.md, and append to WORK_LOG.md (UTC time, commands, exit codes, pass/fail/skip counts).

=== 10. HOW TO REPORT TO ME ===
Plain, short English. For each claim give the file and line, the command and exit code, and test counts. Label
anything UNVERIFIED, SKIPPED or NOT_RUN. Do not say "done" when only code or a focused test is complete. End
with what you did not check and the remaining risk. Keep going stage by stage until I tell you to stop; pause
only for things only I can give (approvals, installs, authorized media).
```
