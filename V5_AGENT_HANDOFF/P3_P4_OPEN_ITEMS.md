# P3 / P4 open items vs current code

Sources: `docs/audits/2027-v5/P3A..P3C.json`, `P4A..P4C.json` (receipts; the `.md` reports named in the brief do not exist), `evidence/checks/P3B.*.json`, `P4C.QUALITY_LOCK.json`, `V5_AGENT_HANDOFF/BLOCKERS.md` §2–3, `CODE_CHANGES.md`. Checked against worktree `.worktrees/feat-roop-ultimate-2027`. Read-only; no tests run.

Classes: (a) already fixed/verified · (b) code fix needed · (c) needs owner data/hardware/models/reviewer · (d) policy decision.

| # | Stage | Open item (source) | Current-code evidence | Class | Fix / covering test |
|---|---|---|---|---|---|
| 1 | P3A | `real-swapper-models` UNVERIFIED: hyperswap/real swapper artifacts absent | BLOCKERS §3: worktree `app/models` has no ONNX weights; `test_swap_batch_equivalence.py` skips | (c) | Owner supplies weights in worktree or runs from main checkout (`G:\pinokio\api\roop-ultimate\app\models`, 8.1 GB) |
| 2 | P3A | `model-inventory-and-pose-references` UNVERIFIED (registry parity not done) | Not inspected in depth; no inventory check artifact in `evidence/checks/` | (b) | In `app/roop/swapper_contract.py`, assert each swapper in the registry has a contract entry; test in `app/tests/test_new_swap_models.py` |
| 3 | P3A | `MODEL_CONTRACT_MATRIX` and `APPLIED_FACE_CONTRACT` checks have no artifact | No `P3A.*.json` in `evidence/checks/` | (b) | Emit the two check JSONs from existing tests `test_p3_contracts_lenient.py`, `test_applied_face_contract.py` (both pass per receipt) |
| 4 | P3A | `ACTUAL_SOURCE_PROOF` and `INDEPENDENT-REVIEW` not produced | No check files | (c) | Needs real swapper run (row 1) and an independent reviewer |
| 5 | P3A | `validate_swap_output` has no paste-path caller | `applied_face.py:148` defined; no caller outside tests. CODE_CHANGES says not wired on purpose: accepts float only, production pastes uint8 | (d) | Decide: add a uint8 variant and wire it, or accept `watchdog.check_tensor` as the live guard and document it |
| 6 | P3A/P3B/P3C/P4A | No real GPU or model run (L3–L5) | TESTING.md; BLOCKERS §3 | (c) | GPU run on 4070/3060 with weights present |
| 7 | P3B | `protected_compose` has no production caller; `PROTECTED_PIXEL_INVARIANT` UNVERIFIED | `compositor.py:80` defined; `grep` finds no caller outside tests. Active protection is `stage4_keep` (`ProcessMgr.py:6675`, used at `:7364`) | (b) | In `ProcessMgr.py` near `:7364`, route the final composite through `compositor.protected_compose`; add a full-output fixture in `app/tests/test_p3b_protected_compose.py` |
| 8 | P3B | `EDGE_REFERENCE_REVIEW` UNVERIFIED | Check file exists; needs annotated double-edge fixture + reviewer | (c) | Owner supplies an approved calibration clip with annotated double-edge case; independent review |
| 9 | P3B | `PARTIAL_NONINFERIORITY` UNVERIFIED | Check file exists; only synthetic fixtures | (c) | Owner supplies authorized matched partial-profile and frontal fixtures; frozen thresholds |
| 10 | P3B | `paired-human-review` UNVERIFIED | Receipt gate | (c) | Authorized real-video paired review |
| 11 | P3B | Vacated-silhouette repair, ordered multi-layer weights, failure taxonomy not built | Receipt carried_forward | (d) | Build now or formally defer to P8G |
| 12 | P3B | BLOCKERS P3B-3..6 (low): `preserve_visible_teeth` outer-lip slice (`procmgr_masking.py:1942`); silent non-finite return when `original_plate is None`; passthrough handlers bypass `_swallowed`; stale labels `surface_relight.py:81/121/124` (actual call lines 83/125/130) and `uv_baker.py:2092` (actual 2094) | Confirmed present | (b) | Route the silent return through `roop.degrade.swallowed`; fix the stale labels; test in `app/tests/test_eye_mouth_passthrough.py` |
| 13 | P3B | BLOCKERS: `test_mouth_custody.py` expected `not _mouth_fallback` | Needles at `test_mouth_custody.py:155-158` match `ProcessMgr.py:7465,7517,7597`; P3B receipt 188 passed | (a) | None (receipt evidence, not re-run) |
| 14 | P3C | `optional-engine-adapters` UNVERIFIED: CanonSwap, 3DGS, DreamID-V have no adapters; license UNREVIEWED | `engine3d/capabilities.py` registers them as unavailable only | (d) | Keep disabled, or commission a license review (then (c)) |
| 15 | P3C | `bridge-runtime-gate` UNVERIFIED: `engine3d_bridge_enabled` read by nothing | Only `settings.py:1219` and `:1689`; no runtime reader. Default False, so no behaviour risk | (d) | Wire it to a real gate, or remove the flag |
| 16 | P3C | `CAPABILITY_TRUTH` and `FALLBACK_ADVERSE` checks have no artifact | No check files | (b) | Emit JSONs from `test_default_client_capability.py`, `test_capability_memo.py` (receipt 68 passed) |
| 17 | P3C | `PROVIDER_ROUTE` (browser) and `INDEPENDENT-REVIEW` not produced | No check files | (c) | Browser/live provider check and reviewer seat |
| 18 | P4A | `real-clips` UNVERIFIED: no authorized held-out clips (L4) | Receipt | (c) | Owner supplies authorized held-out clips |
| 19 | P4A | `decide_temporal_step` (restart trigger) has no ProcessMgr/tracking caller | `temporal_generation.py:32` defined; no runtime caller | (b) | Call it from the tracking loop behind a flag (GPU-bound frame loop, so no default-on change); test `app/tests/test_temporal_generation_contract.py` |
| 20 | P4A | One-Euro discretisation "not reviewed" | `one_euro.py:32-34`: `alpha = r/(r+1)`, `r = 2π·fc·Te`, the standard 1€ form | (a) | Verified by reading only |
| 21 | P4A | One-Euro residual metrics not reviewed or measured; dense-flow and mask-warp residual gates not run on real media | Receipt carried_forward | (b) metrics / (c) media | Metrics: add a unit test in `app/tests/test_one_euro*.py`. Real-media gates: owner clips |
| 22 | P4A | `PTS_GENERATION_RESETS`, `CONTIGUITY_PROTECTION`, `REAL_CLIP_POLICY`, `INDEPENDENT-REVIEW` checks | No check files; media + reviewer | (c) | Owner clips and reviewer |
| 23 | P4B | `source-proof-render` UNVERIFIED (no full-clip render, no ARTIFACT_READBACK) | Receipt | (c) | Full-clip GPU render with owner clip |
| 24 | P4B | `editorial-exceptions-and-ui` not built | `grep editorial app --include=*.py` returns nothing | (d) | Define the exception list and UI DTO, then build |
| 25 | P4B | `QualityEvent` has no runtime emitter | `quality_event.py:61` `build_quality_event` has no caller outside tests | (b) | Call it at the swap output path (the frame path that already stamps track permission, `ProcessMgr.py:3918`); never emit VERIFIED_APPLIED without evidence; test `app/tests/test_p4_quality_event.py` |
| 26 | P4B | Applied-source review diagnostics not produced | Depends on row 25 | (b) | Emit from `build_quality_event` once row 25 is wired |
| 27 | P4B | `EVENT_CONSUMER` check | Depends on row 25 | (b) | Consumer test after row 25 |
| 28 | P4B | `ARTIFACT_READBACK`, `SELECTION_CLIP_MATRIX`, `INDEPENDENT-REVIEW` | No check files | (c) | Owner clips, GPU, reviewer |
| 29 | P4C | `challenge-matrix` UNVERIFIED: strata matrix not generated | Receipt | (c) | Needs held-out L3/L4 data |
| 30 | P4C | `full-suite-and-review` UNVERIFIED | Full suite not run in this task (read-only brief). Reviewer seat absent | (c) | Run `python -m pytest -q` in chunks (agent may run it); independent reviewer |
| 31 | P4C | `QUALITY_LOCK` stale: `app/roop/track_permission.py` digest in lock is `cccee226…`, current is `9b0b8f0a…`. The other 8 contract digests match | `P4C.QUALITY_LOCK.json` vs `sha256sum` | (b) | After the change is committed, regenerate with `scripts/verification/make_quality_lock.py`; test `app/tests/test_make_quality_lock.py` |
| 32 | P4C | Carried: fixture split hashes, runtime config digest, L3/L4 held-out evidence, reviewer proof, rollback | Lock `carried_forward_unverified` | (c) | Owner data, config, reviewer |
| 33 | P4C | Carried: legal route | Lock `carried_forward_unverified` | (d) | Owner policy decision on the legal route |

## Counts (rows 1–33)

(a) already fixed/verified: 2 (rows 13, 20)
(b) code fix needed: 11 (rows 2, 3, 7, 12, 16, 19, 21 metrics part, 25, 26, 27, 31)
(c) owner data/hardware/models/reviewer: 14 (rows 1, 4, 6, 8, 9, 10, 17, 18, 22, 23, 28, 29, 30, 32)
(d) policy decision: 6 (rows 5, 11, 14, 15, 24, 33)

Total 33 rows. Row 21 is split: its metrics part is (b) and its real-media gates are (c).

## Three most important code fixes

1. **Row 7, `ProcessMgr.py` ~7364:** `protected_compose` has no caller, so the protected-pixel invariant is unenforced on the real output. Wire it into the final composite and add a full-output fixture.
2. **Rows 19 and 25, runtime wiring:** `decide_temporal_step` and `build_quality_event` have no runtime callers. Wire them behind a flag, and never emit VERIFIED_APPLIED without evidence.
3. **Row 31, P4C quality lock:** `track_permission.py` digest is stale. Regenerate the lock after the commit, or the lock is not a valid record.
