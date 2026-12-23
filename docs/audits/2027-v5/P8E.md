# P8E — Keeping a render steady, and only keeping settings that were proven

**Status: `PASS_WITH_LIMITS`** (branch `v5-p8e-governor`, 2026-12-23). `P8E.json` is the 2026-12-21 receipt of the earlier pass and is unchanged; this page describes the code now.

## What was wrong

| Finding | Severity | Fix |
|---|---|---|
| **A CUDA render could finish as a success with no face swapped.** The app asks once whether CUDA can run a model with its faster convolution planning. That test ran with TensorRT first in line, so TensorRT answered and the answer was saved as CUDA's. The next CUDA render failed on all 150 frames, wrote the original video and reported 297 swaps | high | the test runs on CUDA alone; answers saved by the old test are ignored |
| Auto-tune would have called that render fast: it looked only at speed and swap count | high | a render with a failed frame, or whose finished file did not pass its checks, is not a measurement |
| Auto-tune kept a setting after comparing fewer than 600 frames on a short clip, and never looked at the picture | high | 600 frames or nothing changes, and the finished videos must match (below) |
| Auto-tune assumed the engine it asked for was the one that ran | medium | the engine is read back from the loaded swapper; unknown counts as not measured |
| Under memory pressure the number of frames in flight went up and down: 200 changes in 600 seconds in a replay | medium | the new rule below: 12 or fewer, and at most 3 in the last 300 seconds |
| Auto-tune crashed when no GPU engine could run | medium | it refuses and says why |
| Values tuned on one graphics card stayed after moving to another, and the screen named the new card as the one they came from | medium | they go back to what they were, unless changed since; the result records its own device |
| Testing the engine already in use rebuilt it (13 minutes), and a rebuilt engine draws slightly differently | medium | the running engine setup is reused |
| A lost graphics-memory reading counted as "enough memory" if ordinary memory had caused the slowdown | low | any lost reading holds |
| "What is the bottleneck" was answered from one reading | low | averaged over 10 seconds; no reading stays "unknown" |

## The memory rule

- Memory short: one step down at once, then at most one step every 2 seconds.
- Memory clear for 10 seconds: one step up.
- A step up that brings the shortage back within a minute doubles the next wait, up to 10 minutes. A step that holds resets it.
- Only how many frames are worked on at once, and after that the swap batch, change. Model, size, masks and stabiliser blocks do not.

## "The same picture"

Each frame is scored by its worst 32-pixel block, because a wrong face is a few per cent of a frame. The score of a video is its 5th percentile, in dB. A setting must reach 35 dB, or match the current setting as closely as that setting matches itself.

| Compared (RTX 4070, `hyperswap` + Restore Ultra, two real people, 150 frames unless said) | Score |
|---|---|
| Same engine, rendered again straight after, TensorRT or CUDA | 99 (identical) |
| CUDA again after TensorRT had run in between, 600 frames | 41.6 |
| TensorRT engine against a rebuilt TensorRT engine | 37.4 |
| CUDA against TensorRT | 36.9; 35.9 over 600 frames |
| Faces not swapped at all | 15.2 |

The margin between two honest engines and the limit is about 1 dB. If another model lands below it, Auto-tune keeps the current setting, which is the safe side.

## Measured

| Check | Result |
|---|---|
| CUDA after the fix, 150 frames, twice | 0 failed frames, 297 faces swapped, both videos identical |
| Speed of those renders, frame processing and file finishing together | TensorRT 4.6 fps, CUDA 2.4 fps |
| Real Auto-tune run | 600 frames, order A-B-B-A, CUDA as the current setting: TensorRT 6.0 fps against 2.6, noise 6.5%, 1,186 faces swapped in all four, picture 35.9 dB. **Accepted.** 18 minutes with screening. It ran the shipped code from the measuring step down; the web page, applying and saving were left out |

## Checks

| Check | Result |
|---|---|
| Full non-GPU backend suite, which includes the packet's tests | 10,369 passed, 75 skipped, 8 failed. Four were tests this change had outdated and one was a missing hook in the two new test files: fixed. The other three are a Windows temporary-folder clean-up error and two deadline tests that missed their time on a busy PC. All eight pass when their files run alone on the final code |
| P4C challenge scenes, two real people, final code | 8 of 8 clean: every visible selected face swapped, none with the wrong source, no unselected face changed. In 16 frames of the half-out-of-frame scene too little showed to confirm the source, as in P4C |
| V2 lint, typecheck, generated types, build, offline check, and the browser test of the Tuning screen | all pass |
| Independent review (one Haiku agent, not the author) | 8 findings: 3 fixed (lost reading, missed reading, rejected file), 1 message corrected, 4 answered below |

## Review findings not changed

- **The reported engine could be an old one.** Checked with real renders: switching engine the way Auto-tune does loads the swapper again, and the report followed each time.
- **Confirmation videos stay until the run ends.** At most eight clips of 600 frames. A killed app leaves them in `output/_autotune`.
- **Old answers of the CUDA test stay on disk.** A few bytes each, never read.
- **A clock that runs backwards would raise.** It is the system's monotonic clock, read under a lock.

## Not verified

- A 3060, any other card, and AMD or DirectML. Auto-tune compares CUDA and TensorRT only.
- Swap batches: on this route the app processed faces one at a time whatever the setting, so Auto-tune correctly reports larger batches as "not as labelled" and never picks them here.
- The packet's `--benchmark-mode regression` and `-m perf` commands. They use stock pictures and footage of other people and there is no baseline for this PC. The Auto-tune run above took their place.
- Real memory pressure for hours, and what the open web page costs a render.
- **Auto-tune does not start by itself.** It needs a clip of yours and minutes to hours of GPU time, so it stays a button. Without it the app uses the safe settings P8A picks for the device.
- A render in which every frame failed still ends as "finished" in the queue, with a warning in the log. Auto-tune no longer trusts it; the queue is P8F's work.

## Undo

Revert the commit. Auto-tune's own changes have a Revert button.
