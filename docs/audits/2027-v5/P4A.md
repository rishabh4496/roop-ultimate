# P4A - Temporal fidelity, resets and target motion

**Disposition:** `PASS_WITH_LIMITS`. The hash-bound receipt (`P4A.json`, 2026-12-20) and the ledger are unchanged; this file records the
follow-up of 2026-12-22 (branch `v5-p4a-temporal`, on top of `v5-p3c-engine-routing`) and is not a new receipt.
Policy: `docs/TEMPORAL_POLICY.md`.

| Defect found in the running route | Before | After | Test (`app/tests/test_p4a_temporal_time.py`) |
|---|---|---|---|
| Two-way geometry smoothing started cold at both ends of a run (every cut, track start and track end) | face moving 1 px a frame: 2.9 px off beside a cut | 0.2 px, the detector noise used | `RunEnds` |
| Object with the colour of the skin arrives over the face | 20% of the swap left on it on its first frame, then 8% and 4% (mask strength 0.5) | none, except a rim of 1/64 of the crop width | `ArrivingObject` |
| Variable-rate clip smoothed as if evenly spaced; positions blended across a 0.5 s stall | 1.1 px either side of a 2.5 px move | history dropped at the stall | `FrameTimes`, `RenderReset` |
| Missed detections filled in by frame count, not time | wrong place on uneven frames | placed by time | `FrameTimes` |

The mask, gap-fill and render-loop fixes were taken out in turn; their tests then failed. The run-end check is off by
4.24 px on the old code and allows 0.05. The first two defects also affect constant-rate clips.

## Real render

RTX 4070, TensorRT, `hyperswap`, DFL XSeg, Restore Ultra, stabilizers on. 150 frames at 1080x1080 of a drawn face on a known path, so the
warp between frames is exact. No real person. Flicker is the change of the output minus the change of the input, in linear light, after
that warp. A repeated render gave the same numbers, so the differences are not noise.

| Clip | | Frames visibly swapped | Flicker, median | Flicker, 95th percentile |
|---|---|---|---|---|
| Uneven frame times, 0.5 s stall, skin-toned object | old | 130 | 0.01858 | 0.02846 |
| | new | 130 | 0.01792 (-3.6%) | 0.02645 (-7.1%) |
| 30 fps, steady 2 px pan, one cut (cut pair left out) | old | 150 | 0.01327 | 0.02470 |
| | new | 150 | 0.01238 (-6.7%) | 0.02356 (-4.6%) |

- At the stall: 0.0340 before, 0.0224 after. In the 20 missing frames of the first clip the object covers most of the face.
- Object pixels changed: 0.85% before, 0.81% after. XSeg rarely left the object in doubt here, so the render barely shows that defect.
- A version without the mirrored ends was measured first and was worse than the old code (median +1.4%), because each stall added two run ends.
- One single-frame dropout in the first clip, in both versions.

## Gate

P4A manifest, contract and new tests (17 files): 271 passed, 0 failed.

Full non-GPU suite on the final code (25 parts, 5 at a time): 9,909 passed, 3 failed (`test_faceset_v2`, `test_project_io_nle`,
`test_update_manager`) on Windows temporary-folder cleanup. Those files pass when run alone.

One independent read-only review found that a resumed render would have read the times of frames already done. Fixed, along with near-duplicate
timestamps and the mask smoothers outside the default path. Left as is: a stretch slower than 4 frames a second inside a faster clip is not smoothed.

## UNVERIFIED / NOT RUN

- No authorized real clip (L4): fast head turns, blinks, exposure changes, real hands. No human review. The 0.25 s stall limit is chosen, not calibrated.
- Mouth, eyelid and gaze motion were not measured. The drawn face has none.
- Protecting an object at once also shows a one-frame mistake of the mask engine at once. Its rate on real footage is unknown.
- `RealRenderPath` in `test_release_signoff_vfr_color_cancel.py` needs a real clip. With models present it stops on the old and new code: no face found
  in its reference frame.
