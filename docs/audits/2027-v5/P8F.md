# P8F — One video on several GPUs, and jobs that really failed

**Status: `PASS_WITH_LIMITS`** (branch `v5-p8f-finalize`, 2026-12-23). `P8F.json` is the 2026-12-21 receipt of the earlier pass and is unchanged; this page describes the code now.

Crash recovery of a normal render, frame-exact export and the check of the finished file were done in P6B and P6D. This stage covers what they left.

## What was wrong

| Finding | Severity | Fix |
|---|---|---|
| **Rendering one video in chunks could not finish at all.** Every chunk was refused twice: it had no permission record of its own (needed since P7A), and the update lock allows one render process. The tests replaced the render process with a stand-in, so they passed | high | a chunk gets a permission made from its project's, no wider, and borrows the main process's lock |
| **A job in which the GPU failed on every picture ended as finished**, with the original as its result | high | it ends as failed. Photo copies are removed; a video is kept to look at. A few failed pictures get a line in the job log |
| The documented command could not sign its result: it did not find `face_engine` | high | the command adds the repository root itself |
| A crash or Ctrl+C lost all finished chunks | medium | `journal.json` lists them with their SHA-256; the same command goes on from there |
| A chunk that failed ended the job; one that hung blocked it for ever | medium | one more try, on another GPU if there is one; 30 minutes without a new line of output counts as hung |
| The joined file was not decoded, checked or signed, and could replace an existing file | medium | same final check, label and receipt as any render; an existing name is refused |
| Every chunk was stored twice | low | the second copy is gone |

The full table of what happens after a crash is in [`JOB_LIFECYCLE.md`](../../JOB_LIFECYCLE.md).

## Also fixed

A job shorter than one tick of the Windows clock crashed after its video was finished, while its speed was worked out.

## Measured

RTX 4070, `hyperswap`, two real people, 150 frames, two chunks of 75 with 12 extra frames on each side. "Score" is P8E's: each frame by its worst 32-pixel block, in dB.

| Check | Result |
|---|---|
| Whole render, twice | identical |
| Split against whole | 150 of 150 frames; lowest frame 37.7, median 40.7. Unswapped faces score 16.7 |
| Jump at the cut, face area | 1.01 times the whole render's |
| Jump at the cut, background | **1.82 against 0.89** (of 255), 10th largest of 149 steps in the clip. Without fine grain: 0.59 against 0.46. The second chunk starts with a key frame, which the whole render does not have there |
| Main process killed in the middle of chunk 2 | its render processes were gone 3 seconds later |
| Same command again | chunk 1 reused, chunk 2 rendered, final file **byte for byte the same** as without the kill |
| Time | whole 117 to 119 s, split on the same single GPU 154 s: splitting only pays with more than one GPU |

The first restart failed: a leftover folder of the killed chunk could not be deleted. Fixed, with a test, before the run in the table.

In these renders the permission step was replaced, because only the owner can give permission. That step is covered by unit tests.

## Checks

| Check | Result |
|---|---|
| Full non-GPU backend suite, which includes the packet's tests | 10,421 passed, 75 skipped, 2 expected failures, 3 failed. Two are a Windows temporary-folder clean-up error and pass alone. The third was a real, rare fault, found by a new test: a job that ended within one tick of the clock divided by zero. Fixed; every test file that touches the changed module then passed again |
| Packet's GPU test, real face as source | 11 passed, 1 skipped, 3 expected failures |
| P4C challenge scenes, two real people | 8 of 8 clean: every visible selected face swapped, none with the wrong source, no unselected face changed. In 16 frames of the half-out-of-frame scene too little showed to confirm the source, as in P4C |
| Independent review (one Haiku agent, not the author) | 8 findings: 3 fixed (copies of failed photos, a test that only read source text, clean-up hiding the first error), 1 partly right and fixed (Ctrl+C with several GPUs could start a chunk again), 4 answered below |

## Review findings not changed

- **"A chunk that failed on every frame is still accepted", and "the frame-folder route has no check".** Not so: both routes end in the same check, and the job runner turns a refused result into an error, so the chunk's process fails.
- **A chunk's permission names the slice, not the whole video.** The slice is cut from the approved file, whose hash is checked first.
- **"Every picture" counts the pictures that reached the swapper.** Intended: frames without work cannot fail.

## Not verified

- **More than one GPU.** This PC has one. Choosing between GPUs, retrying on another and slow GPUs are tested with stand-in render processes.
- The command from start to end with a real project and its permission.
- A 100,000-frame render. 30 small jobs in a row pass in a test.
- HDR sources and clips with uneven frame times in a split render. Uneven frame times are refused.
- A power cut. Killing the process was tested, on Windows only.

## Undo

Revert the commit. Chunk folders of unfinished split renders can be deleted.
