# React UI v2 release checklist

Windows 11, RTX 4070 12 GB, 2026-12-14. Scope: the FastAPI backend, the production React UI v2 bundle and the Pinokio launcher. Starting points: the [readiness audit](REACT_UI_V2_READINESS_AUDIT.md) and [pipeline state](PIPELINE_STATE.md).

## Sign-off

**Not signed off yet.** One required gate is open: the full pytest suite has not exited 0. Every other gate below exits 0. To close it, run `app/env/Scripts/python.exe -m pytest` from the repository root on a machine with the app stopped (about 45 minutes).

The A-tier harness exits 0 whatever it measures. Three of its quality targets are not met (see below), and there is a visible defect at near-full profile. None of them comes from the UI v2 work, and the Stage 7 render shows them too.

## Gates

All commands run from the repository root unless a directory is named.

| Gate | Command | Result |
|---|---|---|
| Standalone install and checkout integration | `app/env/Scripts/python.exe -m pytest -q app/tests/test_standalone_install.py app/tests/test_ui2_integration.py` | Exit 0. The integration test reads tracked files only: no untracked backup folder, no git tag. |
| Config, History, Batch and diagnostics contract | `app/env/Scripts/python.exe -m pytest -q tests/test_ui_v2_api_contract.py` | Exit 0, 7 passed. |
| v2 static checks | in `react-ui-v2`: `npx --no-install tsc --noEmit`, `npm run lint`, `npm run types:check`, `npm run atier:check` | Exit 0. |
| v2 production build | in `react-ui-v2`: `npm run build` | Exit 0, no missing-asset warning. Largest chunk 496.82 kB. |
| Offline asset audit | in `react-ui-v2`: `npm run verify:offline` | Exit 0: 198 files, 33 of them from `dist/`, no external URL. Planted `.js`, `.css` and `.html` URLs each produced exit 1. |
| v2 render checks | in `react-ui-v2`: `npm run test:render-checks` | Exit 0. |
| v2 browser suite (mock backend) | in `react-ui-v2`: `npm run test:e2e` | Exit 0, 89 passed. |
| Legacy React client | in `react-ui`: `lint`, `lint:unreachable`, `lint:api-timeouts`, `build`, `verify:offline`, every `test:*` check script | Exit 0. Its build still warns about a chunk over 500 kB. |
| Legacy browser suite | in `react-ui`: `npm run test:e2e` | Exit 0, 376 passed, 38 skipped. It ran before the History backend change and the mock-server fix; the legacy client's source did not change afterwards. |
| Mock server typecheck, API parity, generated files | `npm run typecheck`, `scripts/verification/check_api_mock_parity.py`, `tools/gen_settings.py --check`, `tools/gen_update_manifest.py --check` | Exit 0. |
| Launcher scripts | load every root `*.js` and check that `pinokio.js` menu entries exist | No failure. |
| Full pytest | `app/env/Scripts/python.exe -m pytest` | **Open.** First run: exit 1, 8775 passed, 39 skipped, 11 xfailed, 1 failed (the timing budget listed under Open, which passes alone). Second run, after the distributed render fix: stopped at 53% by the system for low memory, no failure up to then. |
| Test files covering changes made after the first full run | standalone install, UI integration, API contract, distributed render, stage report, readiness glue, audit regressions | Exit 0, 107 passed, 5 skipped. |
| Ten screens on the real app | started with `pterm start start.js`; in `react-ui-v2`: `npm run test:e2e:live -- live-smoke.spec.js` | Exit 0. All ten hash screens: no console error, uncaught exception, failed or external request, or HTTP status of 400 or above. `/ws/telemetry` sent JSON. |
| Real-engine flow | in `react-ui-v2`: `npm run test:e2e:live -- live.spec.js` | Exit 0: preview, In/Out, Start/Pause/Resume/Stop, a 30-frame render, History and the batch queue. The test outputs and History entry were removed afterwards. |
| Live diagnostics | `app/tests/acceptance_stage6_diagnostics.py` with `ROOP_API_BASE` set to the running backend | Exit 0. Diagnostics change no pixel (max difference 0). |
| Render regression | `app/run.py --benchmark --benchmark-mode regression --benchmark-threads 20` (from `app`) | PASS: 300/300 changed, face SSIM 1.0, PSNR 100 dB against the baseline. |
| A-tier render and scorecard | `scripts/verify_a_tier_swap.py --video <media>/single/s7.mp4 --source app/facesets/akansha.fsz --frames 600 --threads 20` | Exit 0 on the second run. See below. |

## Found and fixed during verification

- **History could override later settings in the legacy client.** Runs recorded the request's names (`enhancer`, `face_distance`, `upscale`, `clip_text`, `autorotate`). The legacy client merges a run back into its settings, and the parameter sweep reads those names from its payload. History now stores each value under its setting name.
- **History stopped restoring a clip's markers and swap pairs after a restart.** A clip gets a new media id each time it is loaded. The file name now decides once the recorded id is no longer in the media bin.
- **A distributed render could fail after every chunk had rendered.** `ffprobe` exited 0 with its JSON cut off before the closing brace, on the first A-tier run. The cause is unknown and 900 repeated probes did not reproduce it. The probe now asks once more, logs what it received, and raises with that text if the second answer is also unreadable.
- **The A-tier harness could crash on a small face at the frame edge** (four values returned where five are unpacked).
- **The mock server could die on a reset WebSocket upgrade**, which would fail every later browser test.

## A-tier measurements

`s7.mp4`, 600 frames, live config (HyperSwap, GPEN 256, RealityUX, RetinaFace R50, TensorRT).

| Metric | Today | Stage 7 report | Target | Result |
|---|---|---|---|---|
| Single-frame dropouts | 8 | 3 | 0 | **Not met** |
| Temporal flicker ratio | 1.4469x | 1.4378x | <= 1.15x | **Not met** |
| Face-to-neck ΔE | 9.852 | 9.844 | < 4.0 | **Not met** (the source footage itself measures 10.278) |
| Boundary seam excess | 0.534 | 0.761 | <= 2.5 | Met |
| Extreme-pose survival, 35-75° | 100% (142/142) | 100% | >= 90% | Met |
| NaN or black frames | 0 | 0 | 0 | Met |
| Peak card VRAM | 6.8 GB | 7.73 GB | < 10.5 GB | Met |
| Three-chunk join | 0 spikes, 0 track resets | not run on this clip | 0 | Met |

The dropout counts are not comparable as printed. Scoring the saved Stage 7 render and today's render with the same code gives 6 and 8. All of those frames are at 79-92° yaw, where the pixel change from the source is 3.8 to 4.1 against the scorer's cut-off of 4.0, and the two renders look the same there. The pipeline's own audit swapped 524 of 524 detected faces.

## Open

- **Ghost features at near-full profile.** At about 95° yaw (frame 524 of `s7.mp4`) a second nose and mouth are painted on the cheek. The Stage 7 render has the same class of artifact. The pose gate stops at 75°, so no check catches it.
- **RTX 3060** hardware validation has not been run.
- **A distributed render records its internal chunks in History.** Each chunk appears as `chunk_NNNNN_source.mp4`, and with the 200-entry cap they push out real runs. The A-tier harness triggers it too; the entries from this verification were removed.
- **A full-suite timing budget is tight.** `face_engine` `test_everything_around_the_network_fits_its_budget[3840]` measured 16.97 ms against 16.0 ms in one full run and passed three times alone. The threshold was not changed.
- **A test ceiling was raised during this work:** the legacy Face Swap keyboard budget is 251 tab stops (was 203). The legacy controls stay keyboard-reachable.

## Upload to output, 2026-12-15

Each case was uploaded through React UI v2 and rendered on the running app; the output file was then checked. Passing: trimmed range with audio (0 ms offset), phone clip with a rotation tag, EXIF-rotated photo, still image, 481x361 4:4:4, 10-bit and 4:2:2 H.264, 5120x2880, variable frame rate, MOV with PCM audio, AV1/Opus WebM, non-English filename, 2160x4096, and a two-job queue. Three defects were fixed on the way (see the [changelog](CHANGELOG.md)). After the fixes: 85 test files touching the changed modules, 1480 passed, 6 skipped. The full suite has not been run on this tree.

Still open:

- The Studio preview of a rotated phone clip is shown on its side. The output is correct.
- A non-English filename is reduced to underscores (`_ _ _ _.mp4`).
- With `identity_confidence_threshold: 0.7`, hard frames are left unswapped: 48 of 90 on the WebM case, 0 with the threshold off.
- On a sideways, closed-eye face the swap painted the eyes open.
