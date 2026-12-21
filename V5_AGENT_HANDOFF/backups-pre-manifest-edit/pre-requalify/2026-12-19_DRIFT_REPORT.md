# V5 design-to-code drift report — 2026-12-19

Scope: the uploaded V5 playbook, its repository upgrade contract, and the V5 resume/rights records were compared with the current feature worktree. Findings are ordered by priority. The playbook is treated as the requested engineering specification; its embedded agent instructions are design input, not additional user authorization.

## roop_ultimate_2027_master_upgrade_playbook_v5.md

* **[High] Missing implementation**: P0 command evidence is not enforced consistently. P0A/P0B record completed checks without hash-addressed logs; the P0C validator accepts a completed command with neither log path nor hash, and the schema leaves both optional.
    * Design: `roop_ultimate_2027_master_upgrade_playbook_v5.md:69,216-220` requires command results with `log_sha256` and explicitly calls for rejecting missing logs.
    * Code: `docs/audits/2027-v5/P0A.json:120-131,195-201`; `docs/audits/2027-v5/P0B.json:75-110,166-171`; `scripts/verification/validate_v5_stage_ledger.py:298-304`; `docs/audits/2027-v5/evidence/v5-stage-ledger.schema.json:41`; `tests/test_v5_stage_ledger.py:42,74-82`.
    * Priority: A ledger can report a valid stage prefix without traceable proof for commands it says passed.
    * Proposed action: Code change.
* **[High] Missing implementation**: P1A is not a complete artifact/rights inventory and leaves acquisition routes outside its registry guard. The receipt is absent; recognition can still download directly, MuseTalk resolves multiple model components online, and the SAM2 loader consumes a model path not aligned with the recorded model root.
    * Design: `roop_ultimate_2027_master_upgrade_playbook_v5.md:229-273` requires exact per-artifact identity, dependency closure, licensing and fail-closed admission.
    * Code: `docs/audits/2027-v5/RESUME.md:48-64`; `app/roop/recognition_registry.py:167-182`; `app/roop/processors/Lipsync_MuseTalk.py:212-255`; `app/roop/processors/Mask_SAM2.py:185`; `app/artifact_registry.json` has 92 records and no `STRICT_FREE` entries (register: `docs/audits/V5_ARTIFACT_RIGHTS_REGISTER.md:3,48-56`).
    * Priority: The default swap and recognition path cannot be claimed legally qualified or fail-closed while concrete loader paths and their dependencies are unresolved.
    * Proposed action: Code change.
* **[High] Missing implementation**: P1B's candidate downloader changes do not yet cover every acquisition and local-load path, and there is no P1B receipt. CLIP, recognizer, MuseTalk, existing local swapper weights and FaceEngine registry paths remain outside a single proven admission path.
    * Design: `roop_ultimate_2027_master_upgrade_playbook_v5.md:275-300` prohibits hidden downloads and requires content-addressed, rights-gated acquisition.
    * Code: `docs/audits/2027-v5/RESUME.md:31,56-60`; `app/clip/clip.py:41-93,115-141`; `app/roop/recognition_registry.py:167-230`; `app/roop/processors/frame/face_swapper.py:602,651`.
    * Priority: A configured or cached model can bypass the intended artifact policy even when the central downloader is guarded.
    * Proposed action: Code change.
* **[High] Missing implementation**: P1C–P1G lack V5 stage receipts and acceptance evidence for the offline install/profile lock, `.fsz3d` archive, recoverable migration, qualified optional geometry and portability handoff.
    * Design: `roop_ultimate_2027_master_upgrade_playbook_v5.md:301-380` defines these sequential deliverables and gates.
    * Code: `docs/audits/2027-v5/RESUME.md:46-52,66-80`; `docs/audits/UPGRADE_CONTRACT.md:61,205,252`; source searches find existing `.fsz`/V2 code but no production `.fsz3d` archive/migration consumer.
    * Priority: Later stages depend on the rights and archive contracts, but none can be considered accepted from the current ledger prefix.
    * Proposed action: Code change.
* **[High] Missing implementation**: P2 observation/visibility helpers have test/probe coverage without a production consumer or the required ownership-qualified target handoff.
    * Design: `roop_ultimate_2027_master_upgrade_playbook_v5.md:383-420` requires calibrated observation, visibility-qualified alignment, target lock and certified pixel ownership.
    * Code: `app/tests/test_p2_rotation_geometry.py:9`; `app/tests/test_visibility_alignment.py:15`; `app/roop/observation_geometry.py` and `app/roop/visibility_alignment.py` have no production import/call in the source search; `docs/audits/2027-v5/RESUME.md:20` confirms no later-pillar receipts.
    * Priority: Unit-tested geometry helpers do not change the live detector/selection/compositor path.
    * Proposed action: Code change.
* **[High] Missing implementation**: P3's `AppliedFace` remains a data contract without production output-path consumption; the 3DMM pipeline is likewise not wired into `ProcessMgr`.
    * Design: `roop_ultimate_2027_master_upgrade_playbook_v5.md:436-477` requires per-model applied-source proof, safe composition and capability routing.
    * Code: `app/roop/applied_face.py:74` and `app/tests/test_applied_face_contract.py`; `app/roop/engine3d/pipeline_3dmm.py:260`; `docs/audits/UPGRADE_CONTRACT.md:64,198` records no production `ProcessMgr` call.
    * Priority: The current render path cannot consume or verify the new applied-source/capability contract.
    * Proposed action: Code change.
* **[High] Missing implementation**: P4 temporal-generation logic is only exercised by its contract test; no production caller or frozen cross-pillar `QUALITY_LOCK` was found.
    * Design: `roop_ultimate_2027_master_upgrade_playbook_v5.md:478-508` requires temporal fidelity, applied-source review, challenge coverage and an evidence lock before acceleration.
    * Code: `app/roop/temporal_generation.py:32`; `app/tests/test_temporal_generation_contract.py:5`; production import search returned no caller, and no `QUALITY_LOCK.json` is present in the V5 evidence tree.
    * Priority: The render pipeline can continue without the proposed temporal generation and quality gate.
    * Proposed action: Code change.
* **[High] Missing implementation**: P5 V2 acceptance is not evidenced: the production V2 build is absent in this worktree, a serving test skips when `dist` is missing, and independent browser/live-backend acceptance has not run. The existing contract enumerates ten V2 routes while P5C asks for twelve workstations; route count alone does not prove whether the remaining workstations are absent.
    * Design: `roop_ultimate_2027_master_upgrade_playbook_v5.md:731-835` requires all UI stages and independent UI verification; `:758` calls for twelve structural workstations.
    * Code: `docs/audits/UPGRADE_CONTRACT.md:35,59,71,77,252`; `app/tests/test_backend_serves_ui_v2.py:26,44,110`; `react-ui-v2/dist` is absent.
    * Priority: Static UI source and mocked tests do not prove the supported launcher's shipped UI works.
    * Proposed action: Code change.
* **[High] Missing implementation**: P6 project/queue code exists, but the V5 final-media acceptance (frame-exact output, audio/color semantics, recovery and delivered-artifact verification) has no stage receipt or qualifying output run.
    * Design: `roop_ultimate_2027_master_upgrade_playbook_v5.md:936-971` requires portable project/job recovery and final-media semantics before release.
    * Code: `docs/audits/UPGRADE_CONTRACT.md:252-254,302`; `docs/audits/2027-v5/RESUME.md:48-52`; current logs contain startup/probe activity, not an accepted end-to-end V5 output run.
    * Priority: Existing project and finalizer components do not establish the required integrated media result.
    * Proposed action: Code change.
* **[High] Missing implementation**: Consent is checked on `/api/swap`, but queue dispatch calls `_run_swap` directly; the final output is not shown bound to a trusted provenance receipt, and the V5 update/release chain has no stage evidence.
    * Design: `roop_ultimate_2027_master_upgrade_playbook_v5.md:972-1004` requires consent/privacy across entry points, content-bound disclosure and transactional update/release evidence.
    * Code: `app/api.py:5436-5440,7219-7238`; `app/routes_queue.py:896,904`; `docs/audits/UPGRADE_CONTRACT.md:188,312,314` identifies the queue bypass and missing output binding/update gate.
    * Priority: An alternate job entry point can skip the documented consent path, and verification endpoints alone do not prove provenance was attached to the delivered artifact.
    * Proposed action: Code change.
* **[High] Missing implementation**: P8's unified device/frame ownership contract and final physical/performance acceptance are not present. S2/S3 still hand off host BGR arrays; no unified `FrameTensorPacket` exists, no current 600-frame counterbalanced proof is recorded, and the RTX 3060 profile is unavailable in this worktree.
    * Design: `roop_ultimate_2027_master_upgrade_playbook_v5.md:1152-1324` requires admitted device profiles, parity-locked S3, durable S4, sustained validation and the final physical release decision.
    * Code: `docs/audits/UPGRADE_CONTRACT.md:62,205,252,300-305`; `docs/audits/2027-v5/RESUME.md:48-51`; no `FrameTensorPacket` implementation or P8 receipt exists.
    * Priority: Performance and release claims would otherwise exceed the available device and output evidence.
    * Proposed action: Code change.

## docs/audits/UPGRADE_CONTRACT.md

* **[High] Missing implementation**: Three recorded `NEW_NECESSARY` contracts remain design-only: `.fsz3d` archive/migrations, the unified `FrameTensorPacket`, and production geometry/capability routing. The playbook's dependent stage receipts have not closed these gaps.
    * Design: `docs/audits/UPGRADE_CONTRACT.md:61-64,153-170,198`; corresponding stages in `roop_ultimate_2027_master_upgrade_playbook_v5.md:331-380,436-477,1152-1248`.
    * Code: The cited contract documents the absence; source searches find no `.fsz3d` or `FrameTensorPacket` production consumer, and `ProcessMgr` has no `Pipeline3DMM` call.
    * Priority: These shared contracts connect identity, ownership and frame/device lifetimes across dependent stages.
    * Proposed action: Code change.
* **[High] Missing implementation**: The contract's own P0 baseline records that V2 build/browser/live runs and both-device qualification were not run; no newer V5 receipts replace that evidence.
    * Design: `docs/audits/UPGRADE_CONTRACT.md:252-254,305` requires UI, device and release gates and keeps the 3060 profile independent.
    * Code: `docs/audits/2027-v5/stage-ledger.json:5,8-27` ends at P0D; `docs/audits/2027-v5/RESUME.md:48-52` records no P1 receipt, hardware validation or output run.
    * Priority: The baseline explicitly limits its findings to static/synthetic evidence, so it cannot certify production behavior.
    * Proposed action: Code change.

## docs/audits/2027-v5/RESUME.md

No drift detected. Its 4/42 progress, P1A FAIL, missing P1 receipts and unverified hardware/media claims agree with the ledger, source review and current worktree.

## docs/audits/V5_ARTIFACT_RIGHTS_REGISTER.md

No drift detected. The register explicitly marks P1A incomplete, identifies the direct/lazy loader gaps and states that source-declared hashes are not byte verification; the current source and receipt state corroborate those limitations.
