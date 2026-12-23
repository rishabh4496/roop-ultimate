# P6D - Frame-exact export, sound, colour and the signed receipt

**Disposition:** `PASS_WITH_LIMITS`. `P6D.json` and the ledger are unchanged; this file records the follow-up of 2026-12-23 (branch `v5-p6d-export`, base `77bfbde`)
and is not a new receipt. What a finished video promises, how it is checked and the receipt's fields are in `docs/EXPORT_CONTRACT.md`.

## What was there, and what was missing

`pts_rescale.py` had exact rounding and a receipt format, but no export used the format. The final check counted frames from the header, which MKV and WebM do not have, and it threw the decoder's own count away. Now the
decode counts frames, times and sound, the result is signed with the file, and "Check this file" shows it.

## Faults found and fixed

Each was reproduced first. 25 of the first 28 new tests fail on the base commit.

| Fault | Measured before | Now |
|---|---|---|
| A clip cut without re-encoding: hidden frames were counted | real GPU render failed: 89 frames encoded, 120 expected | 89 of 89, with sound |
| Picture starts after the sound | published with the lip-sync 100 ms off | 0 ms |
| Sound starts after the picture | finished render refused | within 1 ms |
| Range that starts before the sound does | sound 1 s early | in place |
| Range without any sound | finished render refused | finished without sound, and it says so |
| Camera files (.ts) whose sound and picture start apart | published with the sound up to 179 ms off | within 1 ms |
| Windows Media sound | trimmed: 43 ms off; whole: refused | within 1 ms |
| Uneven frame times in MKV | up to 67 ms off, count not checked | within 1 ms |
| Upscaling a clip with uneven frame times | up to 14.4 ms off | same times |
| Failed sound step after an upscale | the finished video was replaced by a silent one | the finished video stays |
| Upscaling or interpolating HDR | 8-bit ordinary video | refused, with the reason |
| Place of filming | copied into every output | removed |
| Cut-off image | signed | refused |
| Receipt recovery | failed in 2-3 of 100 runs (a temporary folder was still busy) | 0 of 1,356 |
| `face_engine` check of the manifest inside a video | "valid", without looking at the content | not verified |

## Independent review

One Haiku reviewer that wrote none of this code, by reading only. Confirmed by a test and fixed: a sound shift together with a late picture was refused; the Extras sound tool still copied the place of filming; my change made uneven
clips worse in AVI. Also fixed: an ffprobe process that was not waited for. While checking these, one more: late sound that has to be encoded again was refused. Not changed: a failed upscale is thrown away. Keeping it is what replaced
good videos with silent ones.

## Checks

Windows 11, Python 3.10.18, RTX 4070, FFmpeg 2026-05-13.

| Check | Result |
|---|---|
| Full non-GPU backend suite | 10,190 passed, 2 failed (Windows temporary-folder cleanup in `test_aux_canary.py` and `test_update_manager.py`; both files pass alone, 132 passed, 1 skipped) |
| P6D tests (`test_p6d_export.py`) | 45 collected, all passed in the full run |
| V2 lint, build, browser tests on the demo engine | lint and build clean; 172 browser tests passed, 0 failed |
| 20 lossless cuts (H.264 with and without B-frames, NTSC, HEVC) | app, FFmpeg and OpenCV agree on all 20 |
| Head-turn scene of two local facesets, real GPU render | 120 of 120 frames identical to P6B's |
| The same scene cut without re-encoding | failed on the base commit, 89 of 89 frames now |

Limited-range black, white, grey and two colours decode to the playbook's M09 numbers within 1 code value. M08's rounding, ties and collisions are in `test_p6_pts_rescale.py`; HDR curves in `test_hdr_color.py`.

**Quality lock:** `--check` names `core.py`, `procmgr_batch.py`, `vfr_timing.py`, `segment_writer.py`, `finalize_output.py`, `util_ffmpeg.py` and `provenance_v2.py`: the changes since P4C, this stage's included. The head-turn render above is unchanged. The lock was not rewritten.

## UNVERIFIED / NOT RUN

- Real phone clips. The files here were made with FFmpeg to have the same properties.
- Watching the results: a person judging lip-sync and colour on a screen (L4).
- A swap started from the page. It needs the permission question, which only the user can answer.
- How far the codec changes pixels outside the swap, per render.
- AI upscaling and RIFE with their real models; their last step was tested with prepared pictures.
- C2PA, and HDR output beyond what `docs/HDR_PIPELINE.md` covers.

## Rollback

Revert the commit. Finished videos and receipts stay valid; `settings.export` is then only extra data in them.
