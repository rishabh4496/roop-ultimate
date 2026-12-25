# Tracking upgrade: verification report (stage 6 of 6)

2026-12-25.

**Result: all four hard scenes pass, but stage 6 is NOT declared complete.** Two of its conditions are not met:

1. **Speed of the tracking step.** 45 frames per second were asked for on mixed footage. With masks and face points it reaches about 13 on the test clip and
   9 to 12 on three real clips (section 4).
2. **"Zero failures".** Some tests still fail. No failure was added by this stage; section 7 names each with its cause.

What does pass: no flicker, no missing swap and nobody mixed up in the four scenes, the angles inside their limits, the swap step no slower than before (about
5 % faster), memory inside its budget, everything offline. **A whole job with many hard frames takes about 20 s longer than before (72 instead of 51 s, 80
instead of 60 s)**, because the masks and points are new work.

The licences of the three new models are clean, but one question about their training data is for the owner to decide before a release (section 2).

## 1. What was verified, and on what

| | |
|---|---|
| Code | branch `feat/tracking-stage6`, on top of stages 0 to 5B (pull requests 14, 15, 16, 18, 19; none merged when this was written) |
| Computer | Windows 11 Pro build 26300, Intel i9-14900K, 32 GB RAM, NVIDIA RTX 4070 12282 MiB, driver 621.40 |
| Python side | Python 3.10.20, torch 2.7.0 with CUDA 12.8, onnxruntime-gpu 1.23.2, TensorRT 10.9.0.34, sam2 1.1.0, tapnet 0.1.0, einops 0.8.1, scipy 1.15.3, OpenCV 4.11.0.86 (headless), NumPy 1.26.4, insightface 0.7.3, PyNvVideoCodec 2.2.4 |
| Other | ffmpeg 2026-05-13 full build, Node 26.13.0 |
| Settings | `default_config.yaml` as a fresh installation gets it. No setting changed |

Not verified: an RTX 3060 (none here), Linux, and the merged app. The tracking runs from the branch; the installed app is still on `main`.

## 2. Offline and licences

`app/tests/test_license_audit.py` checks every package in `requirements.txt`, every file in `model_manifest.json` and what `NOTICE.md` says about them.

The three models this upgrade adds:

| Model file | Bytes | SHA-256 | Licence of the weights |
|---|---:|---|---|
| `sam2.1_hiera_tiny.pt` | 156,008,466 | `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69` | Apache-2.0 |
| `tapnextpp_512.ckpt` | 2,532,283,010 | `6cd0e793fdcface3063d63f8ed3819bcf74c2c0468fe1fef85acee4de2f3609f` | Apache-2.0 |
| `neuflow_mixed.onnx` | 42,202,229 | `7a07929423133f9267e33aec322873ef1dfcb17224020f30c794e569d353624d` | Apache-2.0 |

All three match. The brief calls the last one `neuflow_v2_mixed.onnx`; the file in the manifest is `neuflow_mixed.onnx`.

**For the owner to decide before a release:** the licences of the code and of the weights allow commercial use, but some of the *training data* does not.
TAPNext++ was trained partly on PointOdyssey (CC BY-NC-SA) and the "mixed" NeuFlow weights partly on KITTI (CC BY-NC-SA). `NOTICE.md` says so.
Whether that reaches the weights is not settled anywhere. The owner approved these three models for this computer only. `inswapper_128`, which was there before, also runs
only because of such a personal approval and cannot be shipped.

`offline_guard.py` refuses every connection that does not stay on this computer. With it on (`ROOP_OFFLINE=1`), five clips
were tracked, swapped and written completely; nothing asked for the network.
`app/tests/test_standalone_install.py` and `app/tests/test_license_audit.py` pass.

## 3. The four hard scenes

`app/tests/test_tracking_stress_suite.py`, default settings, 1280x720, real clips moved by a known path. **22 of 22 tests pass.**
It needs two local clips (`ROOP_STRESS_SOLO`, `ROOP_STRESS_PAIR`); without them the four renders are skipped and only the scoring is tested.

| | A: whip-pan and blur | B: hand and banana | C: two people cross | D: cut, exit, return | limit |
|---|---:|---:|---:|---:|---|
| Frames | 120 | 150 (90 covered) | 170 | 170 | |
| Frames without the swap | 0 | 0 | 0 | 0 | 0 |
| Flicker frames | 0 | 0 | 0 | 0 | 0 |
| Frames below full strength | 0 | 0 | 0 | 8: 4 fading out, 4 fading in | 0 in A, B, C |
| Tilt, largest error per step | 1.87° | 1.11° | 0.57° | 3.10° ¹ | 2.0° in A |
| Turn, largest error per step | 1.94° | 2.07° ¹ | 0.40° | 2.34° ¹ | 2.0° in A |
| Tilt, largest error | 1.61° | 1.22° | 0.57° | 0.54° | 4.0° in A, 1.8° in B while covered |
| Turn, largest error on hard frames | 1.53° | 10.45° ¹ | 1.09° | | 4.0° in A |
| Snap back after the blur | 0.28° | | | | 2.0° |
| Changes of person | 0 | 0 | 0 | 1 ² | 0 in A, B, C |
| Other person: frames swapped, pixels changed | | | 0, 0 | | 0, 0 |
| Soft edge of the other person that changed, at most | | | 3.4 % | | reported |
| Swap back after the return | | | | 1 frame before both eyes are in the picture, full after 4 | at most 1 frame late |
| Pixels of the covering object changed | | 0.12 % | | | 1 % |

¹ Reported, not a pass criterion. **B's turn is up to 10° off while the mouth, nose and chin are covered**: from two eyes and a forehead alone the turn cannot be
told better. The brief asks for the alignment of the upper face; that is the tilt (roll, the line through the eyes). Turn is yaw.
² After the cut the person gets a new track number and the same source face again. That is how a clean reset looks.

What had to be decided to measure this, and differs from the wording of the brief:

- Each head is swapped with its own face, so that the true picture is known. That tests place, angle, fading, order and cover, **not** likeness. Likeness is section 5.
- Scene A's head turns by about 1.5° per frame because the clip does. Scene C reaches 0.40 to 0.55 overlap of the face boxes.
- **The rule for "painted" was changed during this stage:** during a fade a frame counts as swapped when the swap is at least half as strong as the fade level allows.
  Before, a correct fade counted as a missing swap. In return A, B and C must not contain any fade at all.
- Three expectations about giving a source face to a track were changed in `test_track_assignment.py`, `test_track_crossshot.py` and `test_track_reid.py`:
  two tracks that are never seen together no longer compete for the same photo.

**Before and after, the same four scenes, scored the same way.** "Before" is `main` without any stage of this upgrade (the code `tracking_stage0_baseline.json` was measured with):

| | Before | Stage 6 |
|---|---:|---:|
| **A**: flicker frames | 1 | **0** |
| A: tilt / turn, largest error on hard frames | 13.0° / 10.9° | **1.6° / 1.5°** |
| A: tilt / turn, largest error per step | 4.3° / 7.4° | **1.9° / 1.9°** |
| **B**: flicker frames | 0 | 0 |
| B: tilt, largest error | 2.7° | **1.2°** |
| B: turn, largest error while covered | **8.9°** | 10.4° (worse) |
| B: pixels of the covering object changed | 2.3 % | **0.1 %** |
| **C**: frames without the swap | 51 of 170 | **0** |
| C: tilt / turn, largest error | 14.0° / 25.4° | **0.6° / 1.1°** |
| C: other person: frames swapped, pixels changed, soft edge changed | 1, 33 051, 55 % | **0, 0, 3 %** |
| **D**: leaving and coming back | switches off and on in one frame | **4 frames each** |
| D: tilt / turn, largest error per step | 8.0° / 14.9° | **3.1° / 2.3°** |
| Changes of person, A / B / C / D | 0 / 0 / 0 / 1 | 0 / 0 / 0 / 1 |

The number in D is the new track number after the cut, before and after.

## 4. Speed and memory

300 frames, 1080p, default settings, the same job twice in one process, two processes each, RTX 4070. "Before" is `main` without any
tracking stage, measured on the same day from its own checkout: `tracking_stage0_baseline.json` has no numbers for the swap and none for 1080p.

| | Before | Stage 6 | Limit | |
|---|---:|---:|---|---|
| Swap (Stage 3) | 16.1 to 16.9 fps | 17.1 to 17.4 fps | at most 3 % slower | **pass**, 5 % faster |
| Face tracking alone (Stage 2) | 71.8 to 75.7 fps | 67.4 to 69.1 fps | 45 fps | pass |
| **Stage 2 with masks and face points, 2 of 3 frames hard** | no such step | **about 13 fps** | 45 fps | **MISSED** |
| Whole job, two processes | 51 / 60 s | 72 / 80 s | | 20 s longer (a third) |
| Card memory, peak (1.5 GB of it in use before the job) | 7.8 GB | 7.8 GB | 7.5 GB for the app | pass: 6.3 GB |
| Growth from job to job | 0 to 12 MB | 8 to 12 MB | no leak | pass |
| Out of memory | 0 | 0 | 0 | pass |

The memory of the card is read 20 times a second for all programs together. The regression benchmark in section 7 is another clip without hard frames: that is why it is faster and peaks lower.

The same on three real 1080p clips of 300 frames with fast movement or two people close together. Peak memory 7.8 to 7.9 GB, as above:

| Clip | Tracking alone | with masks and face points | Swap | Faces on hard frames |
|---|---:|---:|---:|---:|
| 1 | 42 to 45 fps | 12 fps | 21 to 22 fps | 166 |
| 2 | 35 to 38 fps | 9 to 10 fps | 16 to 17 fps | 246 |
| 3 | 26 to 27 fps | 10 to 11 fps | 16 to 17 fps | 56 |

**The 45 fps are missed as soon as a clip has hard stretches.** A clip without any skips the point tracker and keeps the speed of the tracking alone. On clips 2 and 3 that alone is below 45 fps already.
TAPNext++ needs 52 ms for every frame of a hard stretch: 320 pixels, followed forwards and backwards. What was tried:

| | Result |
|---|---|
| Read only the network from the 2.5 GB file, check the file once | kept: 2.5 s less per video |
| Do not follow points again that are already placed | 1.3 ms of 52, not worth its code |
| 2, 4 or 8 frames at once | 50 to 62 ms per frame, points move by up to 3.9 pixels: rejected |
| 256 instead of 320 pixels | follows a tilting head only half (17° off at worst): rejected |

One direction instead of two would halve the time and still not reach 45 fps. The owner chose both directions for quality.
An RTX 3060 could not be measured here.

**The tracking pass alone** on the drawn scenes of stage 0 (`bench_tracking_baseline.py`, 960x540, without points and masks):

| | Stage 0 | Stage 6 |
|---|---:|---:|
| Speed | 64.9 fps | 62.9 fps |
| Memory added | 1758 MB | 1864 MB |
| Motion blur: false faces / changes of person | 85 / 14 | **0 / 0** |
| Covered lower face: all counts | 0 | 0 |
| Crossing: dropouts / flicker / changes / swaps of person | 9 / 4 / 2 / 1 | 9 / 4 / 2 / 1 |

This small test does not improve the crossing, because SAM 2 repairs it only in a later step. Scene C shows the finished result.

## 5. Swaps with two local facesets

Five clips. Likeness is the cosine to the faceset (w600k).

| Clip | Likeness, average / lowest | Seen in the pictures |
|---|---:|---|
| Expressions | 0.69 / 0.67 | mouth follows |
| Wide open mouth | 0.65 / 0.60 | mouth follows |
| Full turn of the head | 0.73 from the front | no face on the back of the head; comes back in a five-frame fade |
| Hand and banana over a turning head | 0.39 / 0.25 | half the face is covered; cover stays on top |
| Drawn grey head | 0.64 | wrinkles of the chin are taken for an object; the swap model draws dark smudges at the temples and cheeks |

Limits of the swap model, not of the tracking: closed, squeezed or half-closed eyes come out open, strong grimaces milder, brown eyes on a blue-eyed person come
out grey-brown, and part of the direction of the look is lost.

## 6. The enhancers

Every enhancer in the menu was read, tested and rendered with a faceset. Repaired: see `CHANGELOG.md`, 2026-12-25. The largest fault: **seven of them painted the
iris in a colour of their own.** Now the plain swap gives the colour. Measured in the finished video (the two colour values a and b of LAB, scale 0 to 255, left and right iris; the plain swap is 11.9/4.8 and 9.5/0.3): all eleven are within 1. Brightness was looked at in the pictures only.

| Enhancer | ms per face | Likeness | Flicker added | Moves the face by at most | Remaining weakness |
|---|---:|---:|---:|---:|---|
| Restore Ultra (default) | 32 | 0.691 | 0.60 | 1.3 px | smooths freckles and fine hair |
| GPEN 256 | 6 | 0.687 | 0.53 | 1.7 px | softest skin; keeps the swap's spotty highlights in the pupils |
| GPEN 256 Pro | 9 | 0.687 | 0.56 | 1.4 px | sharpens faults of the swap too |
| DMDNet | 43 | 0.678 | 0.62 | 2.0 px | dark specks, a line beside the nose |
| GPEN Realistic | 19 | 0.677 | 0.64 | 2.7 px | dark rims round the iris, single hairs become a line |
| GPEN | 23 | 0.677 | 0.64 | 2.7 px | the same |
| GPEN Ultimate | 31 | 0.676 | 0.69 | 2.3 px | the same, a little stronger |
| UltraMax | 33 | 0.667 | 0.60 | 1.7 px | slightly gritty skin |
| Restoreformer++ | 22 | 0.644 | 0.75 | 2.5 px | invents specks and hairs under the eyes that flicker slightly |
| GFPGAN | 32 | 0.641 | 0.67 | 2.2 px | hair on the cheek melts into ribbons |
| Codeformer | 27 | 0.600 | 0.77 | 2.1 px | looks natural, but furthest from the faceset |

Without any: 0.698. No enhancer turns the head by more than 0.9° on average or flashes. **GPEN and GPEN Realistic now give the same picture**, because the
colour was the only difference; GPEN Realistic is the faster way to it.

## 7. Tests

On the final code, on this computer:

| Check | Result |
|---|---|
| Backend, everything that needs no graphics card (`app/tests`, `tests`, `face_engine/tests`) | 11,108 passed, 2 failed, 86 skipped, 2 expected failures |
| Backend, graphics card (`app/tests`, `tests`) | 336 passed, 3 failed, 22 errors, 31 skipped, 7 expected failures. 14 of the passes need two local facesets and were run separately with them |
| `face_engine` tests on the graphics card | 17 failed, 6 errors, as before: the packages `av` and `kornia` are not installed here |
| Stress suite (section 3) | 22 passed |
| Regression benchmark (300 frames 1080p, one person, no hard frames) | passed: 300 of 300 frames swapped, 10.9 frames per second from start to end, 5.5 GB peak |
| `react-ui`: lint, build, offline check | passed |
| `react-ui-v2`: lint, types, A-tier, build, offline check, render checks | passed |
| `react-ui-v2`: browser tests (Playwright) | 173 passed |
| Settings, API parity between server and interface, Python compile | passed |

What still fails, and why:

- `test_the_built_interpreter_runs_on_the_segment_heap` (one of the two without a graphics card): fails the same way on `main`.
- `test_aux_canary.py::CachedPass::test_disabled_or_unspecified_is_unknown`: Windows could not delete a temporary folder once while four test runs were busy. The file (81 tests)
  then passed five times in a row, and this stage does not touch it.
- Three tests in `test_samurai_sentry.py`: the single frame described in section 8. The commit before stage 6 fails them too with the same photos.
- 22 errors in `tests/test_occlusion_interaction.py`: the model file `hififace_unofficial_256.onnx` is not on this computer.
- The `face_engine` tests above.

A test found a mistake of this stage itself: reading videos with exact colours had also smoothed them, so hard colour edges blurred a little. It is repaired
(`EXACT_COLOURS_IN`); the limit in the test is unchanged. The same test led to an older fault: full-range videos lost up to 0.85 of 255 levels of colour. After both repairs the
four scenes, the colour test and the backend tests without a graphics card ran again, and the scenes gave the same numbers. The five clips of section 5 were rendered again and differ by about
1 of 255 levels on average. The regression benchmark ran between the two repairs; the second one does not touch its clip. The speed in section 4, the likeness in section 5, the measurements in section 6, the offline run and the other tests on the graphics card are from just before.

## 8. Known and open

- **Stage 2 speed with hard stretches** (section 4). This is why stage 6 is not declared complete.
- **One frame of a mask reaching too far.** Two heads overlapping by 75 %, with one of 13 photo pairs: on the single frame of the deepest overlap the front head's mask includes
  the chin of the one behind (box overlap with the own head 0.84, with the other 0.89), and three tests in `test_samurai_sentry.py` count that as a change of person.
  The commit before stage 6 does the same. The next frame is right again; the 12 other pairs are clean on every frame.
- The video decoder of the graphics card crashed once during a long run of tests and never again in five repeats. The cause is unknown.
- Animated head: a thin dark line under one eye for two frames.
- The brief asks for `flake8` and `mypy`. The project's CI runs neither; its own checks were run instead: compile, settings and API parity, and the interface checks in section 7.
- The tracking is not in the installed app until the pull requests are merged.
