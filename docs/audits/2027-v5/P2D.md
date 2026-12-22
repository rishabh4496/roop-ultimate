# P2D - Multi-person, object occlusion and certified pixel ownership

**Disposition:** `PASS_WITH_LIMITS`. The hash-bound receipt (`P2D.json`, 2026-12-20) and the ledger are unchanged; this file records the
follow-up of 2026-12-22 (branch `v5-p2d-ownership`) and is not a new receipt. Contract for P3: `docs/PIXEL_OWNERSHIP.md`.

The 2026-12-20 receipt recorded `OwnershipReceipt` as tested but never called by a render. It is now built and enforced in
`ProcessMgr._composite_faces`.

| Defect | Fix | Test (`app/tests/test_p2d_production_ownership.py`) |
|---|---|---|
| The blend band crossed into an unselected face | the band ends at the boundary; the original pixels are restored after painting | `BystanderPixels` |
| The "bigger is nearer" guess gave a big swapped face skin only the small bystander covers | not applied against unpainted faces | `BystanderPixels` ("small beside big") |
| A selected face withheld at paint time counted as painted, so its neighbour painted into it | detected after painting, protected as uncertain | `WithheldActor`, `SilentlySkippedFace` |
| NaN or infinite mask pixels were swapped over | they keep the original | `UnreadableMaskPixels` |
| "First face" mode ignored every other face | same route as the other modes | `FirstFaceMode` |

Synthetic pair, 400x800, pixels only the unpainted face covers that the paste changed: bystander 30 before, 0 after; withheld face 613
before, 0 after (largest change was 252 of 255).

Gate `P2D.ownership-tests` (the 8 files of the manifest): 146 passed, 0 failed, 8 skipped (sample photo `t1.jpg` and BiSeNet absent).

Full non-GPU suite (25 parts, 6 at a time): 10 failures in 5 files this change does not touch (temporary-folder deletes and timing under load);
the same 5 files run alone: 182 passed, 1 skipped.

An independent read-only review found one more leak (a face skipped without being counted), fixed above, and noted that pixels inside
both outlines are decided by geometry, not proven. That is a documented limit.

**UNVERIFIED / NOT RUN:** real hands, microphones, glasses, hats, partial faces and multi-person clips; any GPU render, including the
regression benchmark; optional SAM2 ownership and depth models (not built); contact hysteresis in renders (not wired); mask IoU/Dice
(no ground truth).
