# P6C - Review workbench and repair of one range

**Disposition:** `PASS_WITH_LIMITS`. `P6C.json` and the ledger are unchanged; this file records the follow-up of 2026-12-23 (branch `v5-p6c-review`, base `c7bf934`)
and is not a new receipt. How it works, what is stored and the limits are in `docs/REVIEW_WORKFLOW.md`.

## What was there, and what was missing

`review_events.py` had rules for a review list, but no render wrote to it and no screen read it. Now every finished video leaves a saved review, Outputs opens it, and an
answered item can be repaired. A repair goes through the normal queue and passes every identity, visibility, protection, terms and permission check.

## Faults found and fixed

- **A split render never finished:** each slice was reported as failed, because its file was looked for in the wrong folder.
- **A queued job shared its settings object with the program.** It now has a copy, so a later change cannot reach it.
- **After an engine restart every repair would have been refused** ("load the clip first"), because clip ids are given out anew. The clip's content decides now. Found by using the page on the real engine.
- **Stop while a repaired file was being joined did not stop it** (independent review). Nothing is published now.
- **The review panel disappeared while anything rendered,** and lost the place.
- **On a phone, the top bar was wider than the screen during a render.**

## Independent review

One Haiku reviewer that wrote none of this code, by reading only. Fixed: the Stop fault above (test added), a gap in which another job could join a start that was confirmed for one, a file
without frame times ending in a server error, and a failed read of the face list shown as "no face". Not changed:

- "Left alone although they may belong" counts unanswered items. That is its definition; the text says "may".
- Frames are sent as pictures to the local page. They are not stored.
- An error text can contain a local path, as elsewhere in the queue.
- A file edited in place with the same size and time is taken as unchanged.
- Slices of a split render are not listed in the history, and neither is the joined file.

## Checks

Windows 11, Python 3.10.18, RTX 4070.

| Check | Result |
|---|---|
| Full non-GPU backend suite | 10,141 passed, 6 failed (below) |
| Review tests on the final code | 30 passed |
| Queue, checkpoint and runtime-lease tests, rerun after the review fixes | 707 passed, 2 failed (below) |
| Preview pipeline, target faces, API schema parity | pass |
| V2 lint, build, module checks, generated types; route parity | pass |
| V2 browser tests on the demo engine | 172 passed, 0 failed |

The six: two were new tests written to fail on the code before the fix; one said the new tests were hidden from `unittest`, fixed; three failed with WinError 145 on removing a temporary
folder and passed on a rerun. The two: the new Stop test looked too early, fixed; `test_stale_receipt_recovers...` fails in about 2 of 100 runs, also without this change's code involved. That one is a
real fault in receipt recovery and is taken up in P6D.

**Real faces, real engine.** The head-turn scene of two local facesets was rendered on the GPU (120 frames, hevc). Its review listed both swaps. Then, on frames 60-69:

| Repair | Replaced | Outside the range | Inside |
|---|---|---|---|
| Rendered again | 51-100 | 70 of 70 identical | 50 of 50 identical to the first render, as it should be with the same settings |
| Original back | 51-100 | 70 of 70 identical | frames 60-69 differ from the clip only by compression |

The second kind was also done through the page on the real engine: answer, question, queue, a new signed file. The old file was not touched.

**Owed by P6B:** the real render with P6B's code gave 120 of 120 frames identical to P6A's. `face_engine/tests`: 130 passed, 5 skipped, 1 failed (`xseg_3.onnx`, known since before P5F).

**Quality lock:** `core.py`, `procmgr_batch.py`, `segment_writer.py` and `finalize_output.py` differ from the lock. The last one is two lines of P6B (it forgets a merged file once it is verified), which P6B.md did not list. `core.py` now notes which file a render wrote; `segment_writer.py` can start a part at a
given frame. The render above confirms the picture. The lock was not rewritten.

## UNVERIFIED / NOT RUN

- A new swap started from the page. It needs the permission question, which only the user can answer. The same path was run with a pretend render, and the splice with a real one.
- Real video of people who agreed, and an independent person judging the answers and repairs (L4).
- A repair of a long video. Checking it decodes the whole file.
- `test_pipeline_3stage_sync_and_fps.py` (GPU): its reference clip gives no face; not caused by, or shown to be unrelated to, this change.

## Rollback

Revert the commit. Saved reviews in `app/reviews/` are then unused and can be deleted; repaired videos are ordinary files.
