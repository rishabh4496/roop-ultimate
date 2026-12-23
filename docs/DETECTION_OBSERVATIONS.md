# Detection observations: coordinates and rescue limits

Status 2026-12-22 (V5 P2A). Recall, precision, latency and VRAM on real 270 degree, mixed-roll and clip-edge footage are
**UNVERIFIED**: there is no labelled holdout, so no score calibration is published and no default was changed.

## Coordinates

Origin top-left, in the decoded frame. For a frame `W` x `H`:

| Item | Convention | 90 CW | 180 | 270 CW |
|---|---|---|---|---|
| Points (`kps`, landmarks) | pixel centres, `0..W-1` | `(H-1-y, x)` | `(W-1-x, H-1-y)` | `(y, W-1-x)` |
| Boxes | half-open pixel edges, `0..W` | all four corners with `W`, `H`, then the outer bounds | same | same |

Resizing by `s = W'/W`: box edges `x' = x*s`; points `x' = (x + 0.5)*s - 0.5`, which is what `cv2.resize` does.
Code: `app/roop/observation_geometry.py`, `face_util._scale_face_coords`. Tests: `app/tests/test_p2a_rotation_contract.py`.

A detector score is raw. It is not a probability that the face is a given person. `FaceObservation`
(`app/roop/observation_dto.py`) is the validated record of these rules; the render still uses InsightFace `Face` objects.

## Rescue limits

| Limit | Value | Where |
|---|---|---|
| Rotated passes per detector call | 3 | `RescueBudget(per_frame=3)` in `face_util._detect_faces` |
| Upscale, downscale, padded, lighting passes | at most 1 each, only after an empty first pass | same function |
| Full-frame retries in the tracking scan | back off to every 8th frame after 2 futile ones | `RescueBackoff`, `ROOP_PREPASS_RESCUE_EVERY` |
| Concurrent detector work | the detection pool size | `procmgr_tracking.py` |
| Per job, per-rescue lease | not limited (`RescueBudget` supports both; proposed values need a holdout) | - |

These are proposed values, not measured ones. Fix them before any holdout is read.

## `needs_review`

Stage 2 of the job report: `null` = the scan did not run, `{}` = every scanned frame had enough faces, otherwise
`{reason: {frames, ranges}}` with 1-based source frame ranges. It needs a known number of selected people, and covers only frames
the detector looked at (not frames carried by the tracker, nor renders without the tracking scan).
