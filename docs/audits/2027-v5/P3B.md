# P3B - Protected pixels, anti-halo and mouth or object safe compositing

**Disposition:** `PASS_WITH_LIMITS`. The hash-bound receipt (`P3B.json`, 2026-12-20) and the ledger are unchanged; this file records the
follow-up of 2026-12-22 (branch `v5-p3b-compositing`, on top of `v5-p2d-ownership`) and is not a new receipt.
Rules, failure types and exceptions: `docs/COMPOSITING_EDGES.md`.

The earlier receipt left `protected-pixel-invariant-on-composed-output` UNVERIFIED. It is now tested on the output of the real
`ProcessMgr.process_face`, with stub models and every later edit switched on in turn.

| Defect | Measured before | After | Test (`app/tests/test_p3b_production_compositing.py`) |
|---|---|---|---|
| Object in front of the face rebuilt from the swap crop (all mask engines on the older path) | 100% of its pixels changed, mean 8.5, max 52 levels (256 px crop, 700 px face) | 0 changed | `HiddenObject` |
| Mouth, eye and inner-mouth restores recoloured a hand | up to 22, 30 and 57 levels | 0 changed | `HiddenObject`, `EditSupportMap` |
| Mask-size floor turned a hidden face back into a swap | 51,054 of 53,112 hidden pixels | only with the occluder in the chain, which closes them again | `LandmarkFloor` |
| Restore edges mixed in sRGB and truncated | equal pictures came back darker | equal pictures unchanged | `RestoreEdges` |
| Masks made from the frontalized crop, pasted unfrontalized (found by the review) | wrong position | same crop | `HiddenObject` |

Each fix was switched off in turn; its test then failed.

**A separate defect found on the way:** `core.batch_process` read two names only its caller had, so every render failed at its last step on
`origin/main` and the V5 branches. Fixed, with `app/tests/test_render_path_names.py`.

## Real render

RTX 4070, TensorRT, `--benchmark-mode regression`, 150 frames at 1080x1080 of a drawn face with a textured bar crossing it. No real person.
Old code (plus only the crash fix) against new:

- PASS: 103 of 150 frames swapped in both, 3.91 and 3.95 fps, face SSIM 0.983 mean and 0.972 lowest. 150 frames are too few for a speed claim.
- Bar over the face (12 frames): difference from the input 11.4 before, 5.9 after. 5.9 is also the level where nothing touches the bar, so
  it is video compression.
- Setup: `inswapper`, DFL XSeg, Restore Ultra, occlusion masking off, because the app refused `face_occluder.onnx` and
  `hyperswap_1a_256.onnx`.

**Model check changed afterwards, on the owner's request:** `conditional_download` rejected a model missing from `app/model_manifest.json`
before it read the owner's local approval file. It now reads that file first. Path, size and SHA256 must still match
(`app/tests/test_owner_local_rights.py`). Same clip again with `hyperswap`, DFL XSeg, the occluder and Restore Ultra:

- The render completes. 103 of 150 frames swapped, 4.67 fps (old compositing 4.68).
- The benchmark counts 77 of 103 frames as "changed", against 92 with the old compositing. Its threshold is on the whole face box, and the
  difference is the bar: 11.1 before and 6.6 after where it covers the face. Face area that lost its swap: 0.00%.

Paste time alone, one thread, 4K frame, before and after: 94.5 and 98 ms for a 700 px face, 570 and 596 ms for a 1400 px face.

## Gate

`P3B.compositor-tests` (14 files) with the P2D, P3B and render-path tests: 233 passed, 0 failed, 0 skipped.

Full non-GPU suite (24 parts, 5 at a time): 9,855 passed, 7 failed in 4 files this change does not touch (temporary-folder deletes and
timing under load). Those 4 files run alone: 134 passed. After the model check change: 9,859 passed, 4 failed in 3
files for the same two reasons; run alone they pass.

One independent read-only review: confirmed the matrices, the in-place order, NaN and multi-face handling. Its two reachable findings
(frontalized masks, a stale floor record) are fixed.

## UNVERIFIED / NOT RUN

- Real hands, microphones, glasses, hair and turned heads, and any paired human review. The drawn clip is not a substitute.
- Whether the occluder ever marks an open mouth as hidden. If it does, lip-sync would be held back there.
- Rim movement over time, high-frequency detail and mask IoU/Dice (no reference clip).
- Not built: vacated silhouette repair, ordered multi-layer weights, on-demand diagnostic overlays beyond the existing preview ones.
  `compositor.protected_compose` still has no production caller. `surface_relight` stays off.
