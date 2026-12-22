# P4C - Challenge matrix and quality lock

**Disposition:** `PASS_WITH_LIMITS`. The hash-bound receipt (`P4C.json`, 2026-12-20) and the ledger are unchanged; this file records the
follow-up of 2026-12-22 (branch `v5-p4c-quality-lock`, on top of `v5-p4b-applied-proof`) and is not a new receipt.
Lock: `QUALITY_LOCK.json`. Scene results: `evidence/checks/P4C.CHALLENGE-MATRIX.json`. How to use both: `docs/APPLIED_SOURCE.md`.

| Defect found by the scenes | Before | After | Test |
|---|---|---|---|
| Two people cross. When one comes out from behind the other their recognition crops overlap, and position alone chose the track | both painted with each other's source, 4 frames | none | `test_track_reid.py::CrossingFacesKeepTheirTracksTest` |
| A look-alike beside the one selected person took the source on any frame where they read closer | 11 of 90 frames (drawn faces) | never | `test_identity_confidence_track.py::ALookAlikeNeverTakesTheSourceOnOneCloserFrame`, `test_multi_identity_assignment.py` |
| A track piece reading 0.01 from A was joined to B's track at 0.85 after an unnoticed cut | wrong source, 60 frames (drawn faces) | not joined | `test_track_stitch.py` |
| A face that comes into view at a cut was missed after its first frames, because the next frames were planned around the people already tracked | 2 frames | none | `test_temporal_tracker.py` |
| Batch renders started with options were signed as `inswapper` whatever model ran | wrong name in the provenance | the real one | `test_render_path_names.py` |

Each test failed before its fix. The two drawn-face results are from before the owner asked for real photos only; they were not rendered again, so for
those two "after" rests on the unit tests.

## Scenes

`app/tests/acceptance_challenge_matrix.py`, RTX 4070, TensorRT, `hyperswap`, DFL XSeg, Restore Ultra, photos of two local facesets, each given
the other's face. 1280x720, judged from the decoded output. The hand is drawn.

| Scene | Faces to swap | Right source confirmed | Swapped, not confirmed | Missed | Wrong source |
|---|---|---|---|---|---|
| Front, half and profile views, two people | 240 | 240 | 0 | 0 | 0 |
| Fast full turn beside rolls of 0, 90, 180, 270 | 240 | 240 | 0 | 0 | 0 |
| Tiny, dark, blurred, half out of the frame, large | 210 | 194 | 16 | 0 | 0 |
| Head turned away for 30 frames, then back | 60 | 60 | 0 | 0 | 0 |
| Two people crossing | 167 | 167 | 0 | 0 | 0 |
| Beside a look-alike, one selected | 90 | 90 | 0 | 0 | 0 |
| A skin-coloured hand over mouth and cheek | 100 | 100 | 0 | 0 | 0 |
| Uneven frame times, a stall, places changed in a cut | 240 | 240 | 0 | 0 | 0 |

- **Hard failures: none in 8 clips.** Taking the 8 clips as independent, the 95% upper bound on the share that would fail is 31%.
  They show the same two people, so the real bound is wider.
- "Not confirmed" is a face cut in half by the frame edge: painted with the right source every time, but the recogniser could not name half a face.
- Nobody was painted while turned away or behind the board. No frame was lost, repeated or moved in time.
- The look-alike is a mirror image of the selected person. The two are nearly equal to the recogniser, so its frames are listed for review.
- Hand pixels inside the face area that changed: 0.6%, a thin rim. With the separate occluder model on: 4.5%, seen as a faint mark on one fingertip.
  It does not recognise the drawn hand, and the mask-size floor is only active with it (`docs/COMPOSITING_EDGES.md`). Hand and crossing were rendered
  both ways, with no missed or wrong face.
- Skin reads about 4 levels off in the output when the file's BT.709 tag is ignored, as OpenCV does. Read with the tag, the hand is within 0.3.

Selections, same photos, one 150-frame clip:

| Selected | Faces to swap | Right source | Wrong source | Unselected faces | Of those, identical before encoding |
|---|---|---|---|---|---|
| A only | 113 | 113 | 0 | 150 | 150 |
| B only | 150 | 150 | 0 | 150 | 150 |
| both | 263 | 263 | 0 | 0 | - |
| nobody | 0 | - | - | 300 | 300 |

Encoding alone changes an unselected face by at most 2.2 levels (mean), also when nobody is selected.

## Kept from the runs before the fixes

- Drawn faces: at a 270 degree roll 3 of 30 frames were swapped, tiny 0 of 30, half out of the frame 0 of 30, hand over the face 57 of 100. The same scenes
  with photos: all swapped. The drawn faces were at fault, not the detector, so nothing was tuned for them.
- Drawn talking face: 70 of 120 right, mouth movement kept (correlation 0.999), blink not kept (0.167). Photos do not move, so this has no real counterpart yet.

## Gate

| Group | Result |
|---|---|
| P2 (9 files) | 209 passed, 5 skipped, 0 failed |
| P3 (8 files) | 83 passed, 4 skipped, 0 failed |
| P4 (8 files) | 113 passed, 0 failed |
| Full non-GPU suite, 25 parts, 5 at a time | 9,943 passed, 2 failed (`test_vram_governor`, `test_update_lock`: Windows could not delete a temporary folder); both files pass when run alone |

Two independent read-only reviews (Haiku). The code review found no defect in the fixes. The review of the checking scripts found that they could have passed
a bad run. Fixed: a scene with most faces missed, repeated or dropped frames, a wrong frame count, a change after the swap step and frames outside the
named ranges now fail; the lock now needs every scene, rendered with exactly the locked code, and `--check` also covers the scene file and missing files.
All scenes were rendered again after that. The fix for faces missed after a cut was made after the code review, so nobody else has read it. Not changed: the hand and motion numbers are reported, not judged.

## Decision left to the owner

The active route uses models approved for this machine only. Which licensing path a public release would take is open.

## UNVERIFIED / NOT RUN

- Camera footage of people who agreed to it, and human review. The scenes move photos around; nobody turns, speaks or blinks in them.
- Real hands, glasses, facial hair, looking up or down.
- A sealed holdout. These scenes found the faults, so they are a calibration set.
- Other GPUs, providers and precisions; frame seek, retries, and a model or selection change during a job.
- The web render route: this copy has no accepted intended-use terms, and accepting them is the owner's decision.
- How often the new rules leave a real person unswapped on long real clips.
