# P8D — The swap stage: fewer trips to the GPU, the same pixels, and no invented frames

**Status: `PASS_WITH_LIMITS`** (branch `v5-p8d-render`, 2026-12-23). `P8D.json` is the 2026-12-21 receipt of the earlier pass and is unchanged; this page describes the code now.

## What was wrong

| Finding | Severity | Fix |
|---|---|---|
| Pictures and extracted frames: after a fatal GPU error the job went on and saved every remaining original as a result | high | the job stops with the error, as on the video routes |
| Same route: out of GPU memory meant no retry, no count, and a saved picture that the failed attempt may have painted into | high | one retry alone; if that fails, the original is read from disk again, saved and counted as failed |
| A decode cut off inside a frame repeated the frame before it, which also passed the frame-count check | medium | the partial frame is dropped, so the count check fails the render |
| The texture stabiliser sent about 9 MB per face to the GPU and brought 3 MB back for one weighted average | low | averaged in place on the CPU, same bits. `hf_flow_vram: on` still uses the GPU |
| Every decoded frame was copied once only to serve that repeat; bound swapper results and flow fields were copied twice | low | copies removed |
| The detailed profile's transfer columns were never filled, and its GPU timer was detached right after it was attached | low | both work; the timer is detached when the job's report is done |

## Where a render spends its time

RTX 4070, two real people, 720p, `hyperswap` + Restore Ultra + XSeg, 20 threads, 600 frames, 1.9 faces per frame.

- **The GPU sets the pace** (up to 93% busy in one-second samples). Per frame the workers' time goes to restoring, detection, stabilising, swapping, blending and masks, in that order.
- **No model runs twice for the same face.** The detector ran 1,143 times for 600 frames. The extra runs look again where a selected face is missing, check finished swaps, and are Stage 1's samples.
- **Bytes moved per frame, by stage:** detection 10.0 MB up and 1.7 MB down, swap 1.5 and 2.0, restore 1.5 and 1.5, swap checks 1.7 and 0.4, masks 1.6 and 0.5, outside any stage 0.3 and 0.1 (150 frames).

## Measured

| Check | Result |
|---|---|
| Texture average, 512 px, three frames | 1 thread 3.4 → 2.7 ms; 10 threads 17.5 → 11.6 ms; every float identical |
| Old and new average, 600 frames each, old-old-new-new-old in one process | the new renders and two of the three old ones identical in all 600 frames. One old run differed from the other old ones (53.5 dB), so that is this PC's noise |
| Speed of those renders, Stage 3 | old 12.3, 11.0, 12.2 fps; new 12.3, 12.3 fps: **no measurable difference** |

## Measured and left alone

- **The copy each worker keeps of the original frame.** The swap never wrote into its input in 1,224 calls, so the copy could go. It costs 0.7 ms of about 540 ms per frame at 720p. It is also what gets written if a rarely used path does paint in place, so it stays.
- **Bigger batches, a second GPU stream, moving blending to the GPU, more hardware decoding.** Earlier measurements in `CUDA_EXECUTION_POLICY.md` already rejected these for this pipeline, and nothing here contradicts them.

## Checks

| Check | Result |
|---|---|
| Packet's tests plus the files this touches | 298 passed, 2 skipped, 0 failed |
| Packet's GPU test, `test_pipeline_3stage_sync_and_fps.py -m gpu` | 11 passed, 1 skipped (this route never batches swaps across frames), 3 expected failures already marked in the file, 0 failed. As shipped it stops in setup here: it needs the owner approval file (`ROOP_OWNER_LOCAL_RIGHTS`) and an old-format source faceset. It ran with both supplied from outside, the test unchanged |
| Full non-GPU backend suite | 10,345 passed, 2 failed on Windows temporary-folder clean-up (WinError 145); both files pass alone |
| P4C challenge scenes, two real people, final code | 8 of 8 clean: every visible selected face swapped, none with the wrong source, no unselected face changed. In 16 frames of the half-out-of-frame scene too little showed to confirm the source, as in P4C |
| Independent review (one Haiku agent, not the author) | 1 of 10 findings fixed (the timer outlived its job), the rest answered below |

## Review findings not changed

- **Running out of ordinary memory on a picture now saves the original** instead of ending the batch. The video routes already do this, and it is counted as failed.
- **Pressing Stop at the exact moment a picture starts** can release one pause reservation too many. Older than this change; the job is ending then.
- **A frame waiting on Pause holds up another worker's memory retry** until Resume or Stop. Same on every route.
- **The average assumes three colour channels and float32 masks.** Its only caller passes exactly that; anything else is caught and the face is left unsmoothed.
- **"Same bits as the GPU version"** was checked against the old code before it was replaced; the test in the suite compares today's two paths.

## Not verified

- Any other GPU, a CPU-only PC, 4K footage, and hardware frames kept on the GPU from decode to encode.
- A real out-of-memory or fatal error on the card: both are injected in tests.
- The byte counts leave out some copies, such as the other enhancers', so they are a lower bound.
- The P4C quality lock names changed files, as it has since P6D. Its scenes were run again here; the lock itself is not rewritten.

## Undo

Revert the commit. `hf_flow_vram: on` alone brings back the GPU average.
