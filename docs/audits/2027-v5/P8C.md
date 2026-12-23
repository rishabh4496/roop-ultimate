# P8C — The search for faces before a render misses none it can see, and stale answers are not reused

**Status: `PASS_WITH_LIMITS`** (branch `v5-p8c-prescan`, 2026-12-23). `P8C.json` is the 2026-12-21 receipt of the earlier pass and is unchanged; this page describes the code now.

Stage 1 (S1) finds the parts of a video that can hold a face; the rest is copied. Stage 2 (S2) follows every face in those parts, and the swap trusts it.

## What was wrong

| Finding | Severity | Fix |
|---|---|---|
| S1 looked at every 6th to 12th frame. A face shown for less than that, or first shown just before a cut, was left out: 41 of 120 such frames with NVDEC, 30 with cv2 | high | also looks at frames unlike both neighbouring samples, and at the last frame of each shot |
| cv2 only noticed cuts between two samples and could skip a whole short shot | high | both decoders share one sampler that compares every frame |
| When one frame of a part could not be read, S2 went on with the next part and reported the gap as "scanned, nobody there": its faces went out unswapped | high | S2 stops there; later frames are detected during the swap |
| Looking for one person, a clear face whose identity could not be measured counted as somebody else | medium | the frame stays in the render |
| On a trimmed clip with uneven frame times, cv2 started one frame late (13 of 32 positions) and reported the right one. S1, S2, S3 and SAM2 were affected | medium | such files are positioned by decoding (`range_seek.exact_capture`) |
| A resumed render that repeats S2 had lost the scene cuts | low | stored with the S1 result, in absolute frames |
| Each render read the whole file twice for keyframes that only smart-skip uses (off by default), numbered from the start of the file instead of the trim | low | only with smart-skip, numbered from the trim |
| NVDEC waited for all GPU work, the detectors' too, before each read | low | waits for its own work only |

## How it works now

- **Sampled:** every S-th frame (0.2 s, at most 12), the first and last frame of each shot, the last frame of the window,
  and any frame whose 64x36 brightness picture differs by more than 8 of 255 in some cell from both samples around it.
  This repeats until every unsampled frame matches a neighbour.
- **Stops asking:** a shot with a positive sample is active from its first frame to its last.
- **Unsure means active:** a read or detector error, a short decode or embeddings of another model keep the whole video
  active. That result is named `fail_safe_full` and is never stored.
- **Stored results** are keyed as before on source digest, trim, people, settings, models, provider, precision and app
  version. Records of another version are refused.
- **Counted apart** in the job report for S1: frames decoded, frames sampled, extra samples, detector passes. A result
  taken from a checkpoint has its own state, `restored`, and no counts.

## Checks

| Check | Result |
|---|---|
| Packet's eight test files plus the scan, seek, decoder and telemetry tests | 279 passed, 0 failed, 1 skipped (82 GPU tests left out) |
| Full non-GPU backend suite | 10,331 passed, 4 failed. One was real: the UI's sample of the job report lacked the new S1 counts; regenerated, passes. The other three (Windows folder cleanup, a time limit, a receipt check) fail only with five parts running at once and pass alone |
| P4C challenge scenes, two real people, final code | 8 of 8 clean: 1,347 of 1,347 visible selected faces swapped, none with the wrong source, no unselected face changed. In 16 frames of the half-out-of-frame scene too little showed to confirm the source, as in P4C |
| Independent review (one Haiku agent, not the author) | 2 of 10 findings fixed, the rest answered below |

**RTX 4070, briefly shown faces.** 3,200 frames in 64 shots; 52 show one real person for 1 to 5 frames, upright or turned,
near or far, on still and panning pictures. Old and new code in one run (`app/tests/acceptance_stage1_recall.py`).

| Search | Missed before | Missed now | Time before | Time now |
|---|---|---|---|---|
| Any face, NVDEC | 41 of 120 | 0 | 10.5 s | 22.8 s |
| Any face, cv2 | 30 | 0 | 16.8 s | 25.8 s |
| One person, NVDEC | 42 | 0 | 11.2 s | 25.3 s |
| One person, cv2 | 31 | 0 | 16.9 s | 27.3 s |

No range left the window. Of the 12 shots without a face, 9 to 12 were still skipped.

**RTX 4070, does skipping change who is swapped?** The same clips rendered with every frame searched and with S1 on, NVDEC
and cv2 (`app/tests/acceptance_stage1_decisions.py`).

| Clip | Frames swapped with every frame searched | Missing with S1 | Identical pixels |
|---|---|---|---|
| Brief faces, 500 frames | 10 | 0 | 9 of 10 |
| Turned away and back | 60 | 0 | all |
| Two people crossing | 90 | 0 | all |
| Uneven frame times with a cut, 120 frames (before the two review fixes) | 120 | 0 | all |

**Review findings not changed.** Records without scene cuts come from older versions, which are refused. Walking instead of
seeking is what makes uneven clips exact. SAM2 stores masks by frame, so an unread frame has no mask instead of a wrong
answer. The rest are the cost and the brightness limit below, a note that a capture must be new when it is wrapped (all
are), and remarks on tests.

## Limits

- **Slower on moving footage without faces:** up to every frame is searched, about 2.3 times the old time on the clip
  above, which was built to be hard. Still pictures cost about one extra look per appearance.
- A face that differs from its background by less than 8 of 255 in brightness, in every cell, can still be missed when it
  shows for less than the sampling step.
- "Can see" means the detector accepts the face. A brief face that S1 keeps can still be refused by S2 or the swap: in the
  brief-faces clip 7 of 17 were, with S1 and without it.
- `UNVERIFIED`: real footage (the clips move photographs of real people), RTX 3060, HDR sources, long videos, and a
  file that is really damaged (tested with a simulated decoder).
- The P4C quality lock has named changed files since P6D. Its scenes were run again here; the lock itself is not rewritten.

## Rollback

Revert the commit. Stored S1 results of the other version are refused by themselves.
