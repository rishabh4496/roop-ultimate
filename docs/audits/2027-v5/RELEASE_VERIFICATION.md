# Release verification — V5, stages P0A to P8G

**Recorded:** 2026-12-23, branch `v5-p8g-release`, on top of `v5-p8f-finalize` (`89ac68c`). The code described is the commit that contains this page.

**Stage: `PASS_WITH_LIMITS`. Public release: `BLOCKED`.** A finished stage is not permission to ship. Nothing here is merged to `main`.

This replaces the generated report of 2026-12-21 (git history). `P8G.json` is that pass's receipt and is unchanged.

## 1. Decision per configuration

| Configuration | Decision | Why |
|---|---|---|
| This PC: Windows 11, RTX 4070 12 GB, the 20 model files the owner approved | `PASS_WITH_LIMITS` | rendered and measured below. No camera footage, no judgement by a person |
| Same PC, processor only | `PASS_WITH_LIMITS` | works after a fix in this stage, at about 12 seconds per frame. 20 frames only |
| RTX 3060 Laptop 6 GB | `UNVERIFIED` | never run |
| Desktop 3060 12 GB, 3070, newer cards | `UNVERIFIED` | never run |
| AMD, DirectML, macOS, Linux with a GPU | `UNVERIFIED` | never run |
| More than one GPU | `UNVERIFIED` | this PC has one. P8F tested the logic with stand-ins and two chunks on one card |
| Clean-machine install, offline install, live update | `UNVERIFIED` | needs a clean machine. Update refuses anyway until a publisher key exists |
| Public release with free models | `BLOCKED` | no swapper and recognition pair has rights that allow it: 0 of 126 registry entries are `STRICT_FREE` |
| Optional cinema and 3D engines | `NOT_APPLICABLE` | disabled. None is installed and no licence was reviewed |

## 2. Before a public release

1. A swap model and its recognition model with rights that allow distribution, or an owner's decision to ship without them.
2. A publisher key and trust store ([RELEASE_SIGNING.md](../../RELEASE_SIGNING.md)), then one live update and rollback.
3. An install on a clean machine.
4. Camera footage of people who agreed to it, judged by a person.
5. The live browser tests and one render started from the page. Both need the owner's own permission step.
6. A run on each card that is to be named as supported.

## 3. What was run for this stage

| Check | Result |
|---|---|
| Full non-GPU suite, `pytest -m "not gpu" -rfE`, 30 parts, five at a time | 10,433 passed, 0 failed, 75 skipped, 2 expected failures, 361 GPU tests not run |
| P4C challenge scenes on the final code, RTX 4070, two real people | 8 of 8 clean: every selected face that could be seen was swapped, none with the wrong source, no unselected face changed. In 16 frames of the half-out-of-frame scene too little showed to confirm the source, as in P4C |
| Playbook reference programs | 6 of 6, 105 tests passed. They prove formulas, not the app. Log SHA-256 `100440579f9d…` |
| `face_engine/tests -m "not gpu"` | 130 passed, 5 skipped, 173 GPU tests not run, 1 failed: `xseg_3.onnx` is refused because its rights are not admitted (known since P7D) |
| `compileall app face_engine` | exit 0 |
| V2 `lint`, `typecheck`, `types:check`, `atier:check`, `build`, `verify:offline`, `test:render-checks` | all exit 0; 414 render checks |
| V2 `test:e2e`, mock engine | 172 passed, 0 failed, in three groups |
| Settings through the real app (`verify:atier`) | 60 of 60 round trips; settings file unchanged |
| V2 `test:e2e:live` | **not run**: needs the owner's permission step |
| `--benchmark-mode regression`, `pytest -m perf` | **not run**: they use stock footage of other people and have no baseline for this PC. Section 4 takes their place |
| Quality lock | renewed: the scenes above were rendered with exactly the locked files, [P8G.CHALLENGE-MATRIX.json](evidence/checks/P8G.CHALLENGE-MATRIX.json). `make_quality_lock.py --check` passes. It had not matched since P6D |
| `validate_v5_stage_ledger.py` | **fails**, as since P7D (452 errors): it describes the 2026-12-21 tree. Old receipts were not rewritten to make it pass |
| Independent review (one Haiku agent, not the author) | 8 findings, section 6 |

## 4. RTX 4070, measured

1280x720, two real people, `hyperswap` with Restore Ultra on TensorRT, 20 threads, stabiliser chunk fixed at 512 MB. "Old" is P7D (`6d2712f`), "new" is P8F.

**Speed: neutral.** 600 frames per run, order old-new-new-old, then new-old-old-new:

| | Run 1 | Run 2 | Run 3 | Run 4 | Mean |
|---|---|---|---|---|---|
| Old, swap-stage fps | 5.91 (first run of the day) | 6.86 | 6.80 | 6.95 | 6.63 |
| New, swap-stage fps | 6.87 | 7.16 | 5.90 | 6.60 | 6.63 |

Runs of the same code differ by up to 21%, so nothing smaller could be seen. P8's changes are kept because they fix faults, not for speed.

**Picture: unchanged.** Each frame is scored by its worst 32-pixel block, in dB.

| Pair | Identical frames | Lowest frame |
|---|---|---|
| Old and new, 60 frames | 60 of 60 | identical |
| Old and new, 600 frames, four pairs | 213 to 455 | 40.7 |
| Same code twice (control) | 214 and 408 | 40.8 |

**Long render: 10,000 frames**

| | |
|---|---|
| Frames written, failed | 10,000, 0 |
| Visible faces changed | 18,995 of 18,995, checked in the finished video, not taken from the log |
| Faces fully covered by an object | 1,005, all left alone |
| Memory, main process | highest 12.4 GiB; 6.7 to 7.0 GiB over the last 7 minutes of swapping, no growth |
| GPU memory, whole card | highest 9.1 GiB |
| Same 600 frames before and after it | 6.80 and 6.66 fps; the pictures differ as much as two runs of the same code |

**Processor only: 20 frames,** 0 failed, 0.08 fps, highest memory 2.9 GiB. Before the fix in section 6 this render never ended.

### Stages S1 to S4 of the long render

| Stage | Time | Facts |
|---|---|---|
| S1 probe | under 1 s | every frame of the clip holds a face, so nothing was skipped. Recall of the face search was measured in P8C |
| S2 tracking | 6 min 1 s | 10,000 of 10,000 frames; 2 people, both matched; 134 cuts; 1,940 full searches and 8,060 around the known face, 268 of which fell back to a full one; 0 gaps filled |
| S3 swap | 13 min 53 s, 12.0 fps | 10,000 frames written; 8 workers. Restoring the face is the largest cost (31%). 94.9% of faces stabilised |
| S4 finish | 16 s | first part committed after 3,600 frames; joined, sound added, fully decoded and checked |

The clip repeats 600 frames, so this shows endurance, not variety. A 100,000-frame render was not run.

## 5. All stages

Every stage ended `PASS_WITH_LIMITS`, except P3C: `PASS_CORE_WITH_OPTIONAL_BLOCKERS`. P2D to P8F were worked through again on 2026-12-22 and 23, and their pages describe that code. P0A to P2C and P3A stand as recorded on 2026-12-21.

| Stage | Subject | Largest open point |
|---|---|---|
| [P0A](P0A.md) | Inventory | describes the tree of that day |
| [P0B](P0B.md) | Baseline and cleanup | describes the tree of that day |
| [P0C](P0C.md) | Evidence rules, formulas, ledger | the ledger no longer matches |
| [P0D](P0D.md) | Environment and test lanes | clean machine |
| [P1A](P1A.md) | Model rights | **no rights-clean swap pair: blocks release** |
| [P1B](P1B.md) | Safe downloads | no free production model exists to download |
| [P1C](P1C.md) | Installer | clean machine; no hash-locked dependency closure |
| [P1D](P1D.md) | Face set archives | two open robustness notes on crash and missing digests |
| [P1E](P1E.md) | Migration | owner's library not migrated by it |
| [P1F](P1F.md) | 3D research bridge | off; synthetic geometry only |
| [P1G](P1G.md) | Asset management | no loading test in the running app |
| [P2A](P2A.md) | Finding faces | rescue limits not calibrated |
| [P2B](P2B.md) | Alignment | real profile footage |
| [P2C](P2C.md) | Who is who | margins not calibrated, so unclear matches stay unswapped |
| [P2D](P2D.md) | Overlaps and objects | real hands and glasses |
| P3A (`P3A.json`) | Swap contract | realswap's second network is not installed |
| [P3B](P3B.md) | Edges and mouth | judgement by a person |
| [P3C](P3C.md) | Optional engines | none exists; all disabled |
| [P4A](P4A.md) | Motion and cuts | mouth, eyelid and gaze motion |
| [P4B](P4B.md) | Proof of the source | camera footage |
| [P4C](P4C.md) | Challenge scenes, quality lock | scenes move photos; no sealed holdout |
| [P5A](P5A.md) | Page state | two tabs on the real engine |
| [P5B](P5B.md) | Shell and access | screen reader, touch |
| [P5C](P5C.md) | Twelve styles | review by a person |
| [P5D](P5D.md) | Motion | cost during a render not measured |
| [P5E](P5E.md) | Models, observatory, recovery | installing models from the page is not offered |
| [P5F](P5F.md) | UI check | render started from the page |
| [P6A](P6A.md) | Project file | page and command line side by side |
| [P6B](P6B.md) | Jobs and recovery | power cut |
| [P6C](P6C.md) | Review and repair | swap started from the page |
| [P6D](P6D.md) | Export, sound, colour | real phone clips; watching the result |
| [P7A](P7A.md) | Access and privacy | no token, by the owner's decision |
| [P7B](P7B.md) | Signed receipts | proves this install signed it, nothing more |
| [P7C](P7C.md) | Updates | no publisher key, so Update refuses |
| [P7D](../V5_READINESS_RECEIPT.md) | Readiness | section 2 |
| [P8A](P8A.md) | Device check | other cards |
| [P8B](P8B.md) | Memory gate | real out-of-memory event |
| [P8C](P8C.md) | Face search | slower on face-free footage with much movement |
| [P8D](P8D.md) | Swap stage | other cards, 4K |
| [P8E](P8E.md) | Governor, Auto-tune | hours of real memory pressure |
| [P8F](P8F.md) | Several GPUs, failed jobs | more than one GPU |
| [P8G](P8G.md) | This stage | section 2 |

Required gates from the readiness receipt: 6 of 10 covered (the 4070 A/B is new). Open: live browser, 3060, clean install, live update.

## 6. Faults found and fixed in this stage

| Fault | Found by |
|---|---|
| A render on a PC without a usable GPU could wait for ever after tracking: the reader dropped its end marker when the queue stayed full for a second | the processor-only render |
| The end of a render closed the file 15 seconds after the last picture, even if a slow encoder or a pause still held some. The final check would have refused the file | reading the same pattern elsewhere |
| A video that was never written did not fail a job whose other videos were fine | review |
| `run.py --project` returned success after a stop | review |
| A frame without a result would have hung the render. No setting in the app was found that causes it | review |
| Two checks of one output at the same instant could report "verifier unavailable" while its lost receipt was being restored (Windows) | the full suite |
| The Live page did not say that every face in view is swapped | review |

Review findings not changed: files made by upscaling or interpolation **are** checked again before they replace the first one; the limit on tuning changes is a measured result with a test, not a missing setting; "selected" with nobody picked means everyone only in the frozen Gradio page and benchmarks; the retry without the enhancer is opt-in and marked on the job.

The review did not trace repair, segment re-render, batch and preview from end to end.

## 7. Security

The threat table of the [readiness receipt](../V5_READINESS_RECEIPT.md) still holds. Changes since: each chunk of a split render has a permission no wider than its project's (P8F). Open by decision: no token, on the PC or in share mode, so anyone who reaches the address can use the app. The live camera asks at each start and keeps no permission record.

## 8. Source, locks and models

| File | SHA-256 |
|---|---|
| `package-lock.json` | `369588e1e0a8f08fdb976b4393fd282a2e5bf99fd20daf7c96b8b1b65735a0dd` |
| `react-ui-v2/package-lock.json` | `0c048994afc04cee72b2d4504d2529cef1b9d86ebe81dba8a8dff4e0b35a962e` |
| `react-ui/package-lock.json` | `b4c0ca82d1fad70fdb39209ff84c8f949671ec0bc7c2739db60f8f43ca9ab87d` |
| `app/requirements.txt` | `ef3f23a97ad1d7e953d1f7665df8a42ebe2f333839db52c20c70fe79c11a8606` |
| `app/artifact_registry.json` | `03fd576008d9c530da93185a9caab735673f8e264c120968740dc7abfff1ca17` |
| `docs/audits/V5_ARTIFACT_RIGHTS_REGISTER.md` | `b3c37c826f94b516d5e6efa617c11b5f3d3170820d1227ba71110d621ba0bdf3` |

Machine, driver and package versions: [P7D-support-matrix.md](P7D-support-matrix.md). Exact files of the active route and their hashes: `QUALITY_LOCK.json`, `challenge.models`. The approvals cover this PC and are not a licence to distribute. No model was downloaded or admitted in V5.

**Fallbacks.** TensorRT, then CUDA, then the processor. P8A picks by a real test on the machine; the job report names the engine that ran.

## 9. Release notes

See [CHANGELOG.md](../../CHANGELOG.md), 2026-12-22 and 2026-12-23.

## 10. Rollback

The branches are stacked. To undo a stage, go back to the tip of the one before it; nothing needs a force push.

| Stage | Branch | Tip |
|---|---|---|
| P2D | `v5-p2d-ownership` | `c5f14bf` |
| P3B | `v5-p3b-compositing` | `f1d8637` |
| P3C | `v5-p3c-engine-routing` | `36ec02f` |
| P4A | `v5-p4a-temporal` | `7559b7c` |
| P4B | `v5-p4b-applied-proof` | `927c537` |
| P4C | `v5-p4c-quality-lock` | `3e18df3` |
| P5A | `v5-p5a-state` | `e657645` |
| P5B | `v5-p5b-shell` | `4c44b04` |
| P5C | `v5-p5c-styles` | `6152f57` |
| P5D | `v5-p5d-motion` | `c840072` |
| P5E | `v5-p5e-workflow` | `6a55827` |
| P5F | `v5-p5f-ui-verify` | `30a5cd2` |
| P6A | `v5-p6a-project` | `9eec8a7` |
| P6B | `v5-p6b-jobs` | `c7bf934` |
| P6C | `v5-p6c-review` | `77bfbde` |
| P6D | `v5-p6d-export` | `a67e889` |
| P7A | `v5-p7a-trust` | `bdc2ba4` |
| P7B | `v5-p7b-disclosure` | `ccfb1f6` |
| P7C | `v5-p7c-update` | `129cc64` |
| P7D | `v5-p7d-readiness` | `6d2712f` |
| P8A | `v5-p8a-hardware` | `8cd66b3` |
| P8B | `v5-p8b-admission` | `35588aa` |
| P8C | `v5-p8c-prescan` | `923f864` |
| P8D | `v5-p8d-render` | `11e6061` |
| P8E | `v5-p8e-governor` | `fdab8c2` |
| P8F | `v5-p8f-finalize` | `89ac68c` |

Project files, face sets and settings need no conversion back. Unfinished renders begun on newer code should be finished before going back.
