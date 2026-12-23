# P8G — Final checks and release decision

**Status: `PASS_WITH_LIMITS`. Public release: `BLOCKED`** (branch `v5-p8g-release`, 2026-12-23). The full report is [RELEASE_VERIFICATION.md](RELEASE_VERIFICATION.md). `P8G.json` is the 2026-12-21 receipt of the earlier pass and is unchanged.

## What was wrong

| Finding | Severity | Fix |
|---|---|---|
| **A render on a PC without a usable GPU could wait for ever after tracking.** The reader gave its end marker one second to fit into a full queue and then dropped it. Finding faces on the processor takes seconds per frame | high | it waits for room, like a frame does, until the render is stopped |
| **The end of a render closed the file 15 seconds after the last picture,** although a slow encoder still held some or the user had paused. The final check would have refused the file, so the render was lost | high | it waits as long as pictures keep arriving; 15 seconds now means 15 without a single one. A pause does not count |
| A video that was never written did not fail a job whose other videos were fine | medium | the job fails and names the video |
| `run.py --project` returned success after a stop | medium | it returns 1 |
| A frame without a result would have hung the render | low | it stops with the frame's number. An unknown picture filter, the one way found in the code, is refused by name |
| The Live page did not say that every face in view is swapped | low | it says so |
| Two checks of one output at the same instant, while its lost receipt was being restored, could report "verifier unavailable" (Windows) | low | it tries again for up to a second |
| The rule that a signed job record replaces an old v1 receipt had no test (left over from P7B) | low | test added |

Each code fix has a test that failed first. The Live page line was checked by reading and by the page's own checks.

## Measured

See section 4 of the report: speed neutral against P7D, picture unchanged, 10,000 frames without a miss, 20 frames on the processor.

## Checks

| Check | Result |
|---|---|
| Full non-GPU suite | 10,433 passed, 0 failed, 75 skipped, 2 expected failures, 361 GPU tests not run |
| Light suite, as GitHub runs it | 4,171 passed, 0 failed, 1,346 skipped, 220 GPU tests not run. It first failed on GitHub: a P8F test file could not load there. Only the import in that file changed |
| Challenge scenes | 8 of 8 clean: every selected face that could be seen was swapped, none with the wrong source, no unselected face changed. In 16 frames of the half-out-of-frame scene too little showed to confirm the source, as in P4C |
| V2 browser tests, mock engine | 172 passed, 0 failed, in three groups |
| Settings through the real app | 60 of 60 round trips; settings file unchanged |
| Quality lock | renewed: the scenes above were rendered with exactly the locked files, [P8G.CHALLENGE-MATRIX.json](evidence/checks/P8G.CHALLENGE-MATRIX.json). `make_quality_lock.py --check` passes. It had not matched since P6D |

An earlier full run of this stage had 3 failures of 10,429 passed. One was the receipt fault above. One was a test that counted on a quiet PC to tell a fast from a slow render process; its margins are wider now. One was the known Windows temporary-folder clean-up error.

## Not verified

Section 2 of the report lists what a release still needs. Also:

- The review did not trace repair, segment re-render, batch and preview from end to end.
- The slow-encoder and pause fix was tested with a stand-in encoder, not with a slow disk or codec.
- The processor-only run is 20 frames at 720p, on a PC whose graphics card was hidden from it.

## Undo

Revert the commit.
