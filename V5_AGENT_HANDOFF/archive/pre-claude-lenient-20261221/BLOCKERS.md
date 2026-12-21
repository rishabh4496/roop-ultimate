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
