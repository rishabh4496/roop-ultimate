# Profile ghost audit: why the original nose, eyes and lip line show through on turned faces

Date: 2026-12-06. Branch `stage7-speed-measurements` at `754e56c`. Nothing in `app/` was changed by this audit.

## The symptom

On a face turned past roughly 45 degrees, the swapped result shows the **target's own** nose bridge,
nose tip, far-eye lashes and lip border on the silhouette side. The two noses and two lip lines
read together as a "hallucinated" double feature. Frontal faces do not show it.

## Summary

Two measured causes explain it:

1. **Still frames (C1-C4).** Every matte is drawn from the target's face shape, but the face inside
   it is the source's. At yaw 60-75 a median 27% of the nose and mouth and 44% of the far eye is
   still the original plate (0% frontally). The swap's nose and lips are clipped back to the
   target's outline, and the target's protruding features stay where the swap has no face.
2. **Over time (C5).** The enhancer stabiliser treats rotation in place as no motion and blends an
   already-composited crop. At |yaw| 75+, a third of each output face is the face from three frames
   earlier, which shows as a second nose edge and smeared lips.

The fix is one deep module that owns the face matte (F1), plus a rotation-aware stabiliser (F2a).

## How it was measured

Live config throughout (`app/config.yaml`, `sync_config=True`): hyperswap 256, mask engine
RealityUX, Face Occluder appended after it, Restore Ultra, TensorRT mixed precision,
`face_mask_blend 25`, `enable_xseg_occlusion true`, `stabilize_enhancer 1 @ strength 1`,
`stabilize_mask 1 @ 0.5`, `stabilize_hf_texture 1`, `temporal_smart_skip true`,
`oral_cavity_restore true`, `swap_model_mask_strength 0`.

| Harness (scratch, not committed) | What it does |
|---|---|
| `yawscan.py` | Every 15th frame of clips s1-s11 and d1 (548 faces), yaw from `solve_pose_jaw_5pt` |
| `stagedump.py` | Hooks `ProcessMgr.process_face`, `process_mask`, `paste_upscale`. Saves per face: plate crop, raw swap, enhanced crop, every mask processor's matte, the paste alpha (a constant-255 paste with grain match off), the final frame. Splits the face into zones from the 106 landmarks (nose, mouth, near eye, far eye, inner rim, outer rim) and reports, per zone, the share of the **original plate** that survives in the output, and which stage kept it |
| `stagedump.py` silhouette mode | Segments the plate face and the swap face separately and compares the two outlines: **region B** = swap face where the plate has none, **region A** = plate face where the swap has none |
| `temporal.py` + 3 lossless renders | s7 frames 0-400 (a full turn), stabilisers on / enhancer stabiliser off / all off |

Clip s10 (an inverted mannequin) and s9 f220/f300 (wrong/degenerate detections) are outliers and
are excluded from medians; all figures below are medians, not means.

## Causes, ranked by evidence

### C1 (dominant, measured). Every matte is cut to the **target's** face shape, but the pixels inside it are the **source's** face

The swap model draws the source person's profile: a different nose length and bridge, lips, chin.
Every stage that decides *where* the swap is allowed to show measures the **target**:

- `Mask_RealityUX` runs XSeg on the aligned **original** crop (`app/roop/processors/Mask_RealityUX.py`)
  and treats it as authoritative; BiSeNet only subtracts classes from it.
- The XSeg "occlusion" hardening (`enable_xseg_occlusion`, `max(combined, blur(erode(xseg>0.40)))`) is
  on the same original-crop XSeg.
- The Face Occluder, appended after RealityUX, segments the **original** crop again.
- `paste_upscale` (`app/roop/procmgr_masking.py:629`) cuts with an ellipse intersected with the
  **target's** 106-landmark hull (`landmark_hull`, `procmgr_masking.py:430`).
- The only matte drawn from the swap itself, hyperswap's own mask, is discarded at the live
  `swap_model_mask_strength: 0` (`ProcessMgr.py:7244-7253`).

At yaw >= 55 degrees the nose, lips and chin **are** the silhouette, so a target-shaped matte
truncates the source's features to the target's outline and leaves the target's own outline
in place.

Original plate share kept in the final output, live config (median per zone):

| \|yaw\| | n | nose | mouth | far eye | near eye |
|---|---|---|---|---|---|
| 0-20 | 8 | 0.00 | 0.00 | 0.00 | 0.00 |
| 20-45 | 7 | 0.00 | 0.03 | 0.12 | 0.00 |
| 45-60 | 10 | 0.11 | 0.13 | 0.28 | 0.00 |
| 60-75 | 10 | 0.27 | 0.27 | 0.44 | 0.00 |
| 75+ | 9 | 0.41 | 0.41 | 0.53 | 0.02 |

Who keeps it (nose, median): RealityUX 0.08 / 0.24 / 0.37 at 45-60 / 60-75 / 75+; the occluder
0.03 / 0.23 / 0.31 (overlapping RealityUX, not additive); paste alpha 0.04 / 0.10 / 0.12.

Turning off the Face Occluder **and** the XSeg occlusion threshold together moved the leak by
about 0.01. RealityUX's XSeg alone already traces the target's outline; the two extra stages are
redundant, not causal.

Silhouette comparison: region B (swap face outside the target outline) is 1-5% of the face on
typical frames below 60 degrees and grows with yaw (32% on s7 f100, yaw 89). **85-97% of region B
is overwritten with the plate**, i.e. the swapped nose tip and lips are clipped back to the target's
outline. Hyperswap's own mask has IoU 0.90-0.97 with the target XSeg on typical profiles (0.83 on
s7 f100), so it does not carry the source's outline either; it follows its input.

Seen directly on s7 f60, s7 f100, s6 f610 (the swap's larger, rounder nose cut to the plate's
nose; the plate's lip contour left on the edge) and s4 f0.

### C2 (measured as a share, cause of the soft double edge). The paste feather crosses the features at profile

`face_mask_blend 25` (twice the calibrated 12) sets the feather as `mask_size*25/200` px plus
erosion of a quarter of that (`blur_area`, `procmgr_masking.py:1037`). Frontally the feather lies on
cheek skin. At profile the nose and lips lie on the silhouette, so the ramp runs **across** them:
paste alpha alone keeps 0.09 / 0.15 / 0.19 of the plate at the mouth at 45-60 / 60-75 / 75+ (0
frontal). This is what turns a hard truncation (C1) into a translucent second lip line.
The `blend12` / `blend0` stagedump arms were not run, so the reduction from 25 -> 12 is not measured.

### C3 (measured). The far eye sits beside the nose bridge, inside the leak band

Far-eye plate share 0.28 / 0.44 / 0.53 by bucket; the near eye stays 0. The far eye is the
nearest feature to the silhouette and RealityUX keeps the plate's lashes/brow there.
`damp_far_eye` exists but only runs for pose-routed faces (`ProcessMgr.py`, enhancer block 6583-6762).

### C4 (measured). Region A: the target's protruding features survive outside the swap's face

Region A (target face where the swap has no face) is ~2% of the face frontally and 7-11% at 60+.
Hyperswap passes its input through outside its own face, so in region A the "swap" pixels are the
plate. Final-vs-plate difference there is 7-15 levels against 11-22 for swap-vs-plate: the target's
longer nose tip or fuller lip stays, standing proud of the swapped profile. This is the "previous
nose border" when the target's nose is the bigger one; C1 is the case when the source's is.

### C5 (dominant temporal cause, measured). EnhancerStabilizer is blind to head turn and blends a composited crop

`EnhancerStabilizer` (`app/roop/one_euro.py:534`): its motion term is the translation of the kps
centroid only, so a head rotating in place reads as "still" and gets the heaviest smoothing
(strength 1 -> base cutoff 0.02, alpha floor 0.15). It blends the crop **after** masking, which
already holds plate pixels, so earlier frames' nose, lip line and silhouette are carried forward.

On the s7 turn (400 frames, lossless), against an all-stabilisers-off render:

| s7 frames | n | enhancer stab. on: mean \|on-off\| | share of the t-3 face | enhancer stab. off: mean \|on-off\| | share of the t-3 face |
|---|---|---|---|---|---|
| \|yaw\| 0-30 | 77 | 2.80 | 0.02 | 1.67 | 0.007 |
| \|yaw\| 30-60 | 68 | 2.90 | 0.05 | 1.53 | 0.008 |
| \|yaw\| 60-75 | 48 | 4.32 | 0.12 | 1.59 | 0.008 |
| \|yaw\| 75+ | 104 | 8.17 | **0.33** | 1.77 | 0.012 |
| yaw rate < 0.5 deg/frame | 68 | 7.52 | **0.30** | 1.71 | 0.012 |
| yaw rate 0.5-1.5 | 159 | 4.67 | 0.14 | 1.67 | 0.009 |
| yaw rate 1.5-3 | 68 | 3.18 | 0.05 | 1.63 | 0.007 |

(mean over the 106-landmark hull, 8-bit levels; "share of the t-3 face" = least-squares weight of
`off[t-3] - off[t]` in `arm[t] - off[t]`.) A third of the profile frame is the face from three frames
earlier. The worst case is the slow end of a turn into full profile: the centroid barely moves, so
the filter sits at its floor and drags the whole turn's history along. The montage
`PROFILE_GHOST_TEMPORAL_2026-12-06.jpg` (plate / all off / enhancer stabiliser on / enhancer stabiliser off)
shows it at t232-236 and t398: a second, offset nose edge in front of the profile and smeared lips,
absent with the enhancer stabiliser off.

### C6, C7 (measured, negligible). MaskStabilizer and the HF texture stabiliser

With the enhancer stabiliser off but the mask (0.5) and HF texture (0.2) stabilisers on, the output
differs from all-off by 1.5-1.8 levels with a t-3 share of 0.007-0.012 at every yaw and yaw rate:
at the noise floor. `MaskStabilizer` shares the yaw-blind motion term, so it is a latent risk at
higher strength, but at the live 0.5 it is not a cause.

### C8 (code risk, not active on the measured clip). Smart-skip ignores the nose

`temporal_smart_skip.py` decides "static" from kps 0,1,3,4 (eyes and mouth corners), excluding the
nose (index 2) - the one keypoint that moves most in a pure yaw. A reused frame gets the previous
**composited** patch warped by flow. On the s7 render `smart_skip_roi_reused` stayed 0.0%, so it
did not contribute there; on slow turns with a static mouth/eyes it could.

### C9 (unverified). Oral-cavity restore has no yaw gate

`app/roop/oral_cavity.py` (`reconstruct_inner_mouth_geometry`, called at `ProcessMgr.py:3714` and `ProcessMgr.py:7476`)
pastes the plate's mouth interior when its clamped/blurry detector fires and never reads pose.
On a profile that region straddles the lip border. `post_paste_px` was 0 on every frame dumped
(no open-mouth profile in the set), so this is a risk, not an observed cause.

### C10 (seen, not quantified). The paste footprint clips the back cheek/jaw

Thin region-A strips along the back jaw (s6 f610, s4 f0) suggest the crop ellipse/hull leaves the
target's jawline at profile. Not measured.

### Not causes

- Glasses frames kept on s5 frontal: intended (`glasses_frame_protect`).
- Streaks in the "enhanced" montage panels: the audit warp's `BORDER_REPLICATE`, not the pipeline.

## Design diagnosis

Ownership of a pixel - "is this the swap, or the plate?" - is decided by **six modules**, none of
which knows about the others:

| Module | Its idea of the face | Input it segments |
|---|---|---|
| `Mask_RealityUX` | XSeg minus BiSeNet classes, plus glasses, plus XSeg>0.4 | original crop |
| Face Occluder | occlusion model | original crop |
| `paste_upscale` | ellipse ∩ 106-landmark hull, feather, optional model mask | target landmarks |
| mouth/eye restores | landmark polygons | target landmarks |
| `oral_cavity` | clamped-lip detector | swap crop, pastes plate |
| `EnhancerStabilizer` / `MaskStabilizer` | none: blend whatever arrives | composited crop |

Each is **shallow** for this concern: the caller (`ProcessMgr.process_face`, 5582 onward) has to
know the order (swap -> enhance -> mask_realityux -> mask_occluder -> paste), that each mask
processor composites through `_composite_mask` (`procmgr_masking.py:1744`), so the effective swap
weight is `alpha_paste * Π(1 - m_k)`, and that stabilisers run on the result. Fixing the silhouette
in one module does nothing, because every other module re-cuts it to the target's shape.
**Locality is zero**: the bug lives in the interaction, which is why it survived 25+ stages of
per-module work. The deletion test is telling: delete the occluder and the leak moves by 0.01,
because the same target-shaped decision is made three more times.

## Fix plan

### F1. One deep module owns the face matte: `app/roop/face_matte.py` (flat; never `roop/core/`)

Interface (the whole of it):

```python
build_matte(plate_crop, swap_crop, *, pose, settings, prev=None) -> FaceMatte
# FaceMatte.alpha : HxW float32, swap weight, composited exactly once
# FaceMatte.fill  : HxW BGR or None, background for region A (target face the swap no longer covers)
# FaceMatte.state : opaque, passed back as prev= next frame
```

Behind it:

1. **Two segmenter adapters at one seam**: target face = XSeg(plate_crop); swap face =
   XSeg(swap_crop) (or hyperswap's own mask when present). Two real adapters, so a real seam.
2. **Silhouette reconciliation**: swap ownership = target ∪ swap face, restricted to a band
   around the silhouette (so it cannot grow into hair or the background far from the face).
   Occluders (hands, hair strands, other faces, glasses frames) are subtracted from **both**,
   using the occlusion classes only - never the face outline itself.
3. **Region A fill**: target-face pixels outside the swap face get a background estimate
   (inpaint from the surrounding plate background, band-limited) instead of the plate face.
4. **Feather inward only**, width limited by distance to the nearest landmark feature, so the
   ramp never crosses nose, lips or far eye (C2).
5. **Pose-aware weights**: the existing `damp_far_eye` behaviour for every face, not just pose-routed
   ones (C3).

Callers then do: swap -> enhance -> `build_matte` -> composite once -> paste. RealityUX and the
occluder become adapters behind the module; the occluder's silhouette contribution goes away (it
is redundant, measured). `_composite_mask` per processor and the model-mask multiply inside
`paste_upscale` are deleted.

Test surface = the interface: synthetic plate/swap pairs with known, different silhouettes
(longer swap nose, shorter swap nose, hand over mouth, glasses) assert region B is owned by the
swap, region A gets `fill`, occluders stay plate. Plus `stagedump.py`'s zone leak as a real-footage gate.

### F2. Make the enhancer stabiliser see rotation, then stabilise inputs, not the composite (C5, C6)

**F2a - BUILT 2026-12-06 (uncommitted), see "F2a result" below.** The plan here was a keypoint
motion term (per-landmark displacement including the nose, plus yaw rate). Measurement rejected
it: at full profile the 5 keypoints' shape change per frame (median 0.005 of face size) equals
frontal jitter, and the yaw solve saturates near 90 degrees, so neither can see the turn. What
the stabiliser actually mixed up was **misregistered crops**: at |yaw| 75+ the aligned crop drifts
1.4 px a frame (0.6 px frontal) while the centroid stays still.

**F2b (after F1):** move matte smoothing inside `face_matte` (it receives `prev`) and point the
enhancer stabiliser at the **pre-mask** enhanced crop, so it never blends plate pixels.

### F3. Smart-skip includes the nose (C8)

Add kps index 2 to the displacement test in `temporal_smart_skip.py`, and a yaw-delta test. One line
plus a threshold; cheap, independent of F1.

### F4. Yaw-gate oral-cavity restore (C9)

Fade `reconstruct_inner_mouth_geometry` to 0 between |yaw| 35 and 55. Independent of F1.

### F5. `face_mask_blend` back to 12 (C2) - owner decision

25 is twice the calibrated value. This is a config change, not code; F1's inward feather makes it
less important, but it should be measured on its own first (`stagedump.py sel.csv live,blend12,blend0`).

### F6. Measure the footprint (C10) before building anything for it

Compare the crop ellipse ∩ hull with the target XSeg at 60+; build only if the jaw strip is real.

### Order and gates

| Step | Fixes | Depends on | Gate to ship |
|---|---|---|---|
| F2a (built) | C5 (temporal "previous nose") | none | t-3 share at \|yaw\| 75+ <= 0.02 (was 0.33; built: 0.098, NOT met - see below); frontal flicker not worse (met) |
| F3, F4 | C8, C9 | none | unit tests; no change on frontal clips |
| F5 measurement | C2 | none | mouth zone leak at 60+ drops; frontal seam not worse |
| F1 | C1, C2, C3, C4 | none | nose/mouth plate share at 60+ <= 0.05 (now 0.27-0.41); region B kept-as-plate <= 10% (now 85-97%); frontal zones unchanged; no new halo at hair/occluder edges; 600-frame counterbalanced A/B for fps |
| F2b | C5, C6 at the root | F1 (matte state lives there) | t-3 share at or below the all-off arm at every yaw |
| F6 | C10 | F1 | measured first |

F2a is the cheapest single change with the largest measured effect on what the user sees moving;
F1 is the structural fix for the still-frame ghost and the only one that gives locality.

## Limits of this audit

- One source identity (harjot) and one temporal clip (s7, a CG character). The still-frame zones
  cover 12 clips but only 44 non-outlier faces.
- The three s7 renders ran once each, in one order; they are used for image differences, not speed.
  The fps figures in their logs are not a measurement.
- `blend12` / `blend0` / `modelmask` / `xsegonly` arms were not run; C2's and F5's size is unmeasured.
- C9 and C10 are code-reading and visual findings, not numbers.
- Smart-skip reused 0.0% of s7 frames, so C8 had no chance to show up there.

## F2a result (built 2026-12-06, uncommitted)

`app/roop/one_euro.py` `EnhancerStabilizer` gained two terms; `MaskStabilizer` is unchanged (its
own `apply`; measured negligible above).

1. **Crop-space motion.** Sub-pixel phase correlation between consecutive *input* crops (grey,
   256 px). Above 0.3 crop px the cutoff rises by 0.4 per px (`shift_floor_px`, `shift_beta`). On a
   shimmer-only frame pair it reads 0.02 px. On a real 1.5 px shift it reads 1.63.
2. **Per-region structure release.** Current crop vs stored history at 64 px, Gaussian sigma 1.5.
   Where the coarse difference exceeds 1% of full scale, the blend factor rises toward 1 over a further 2%,
   per region (`release_floor`, `release_knee`). A frame where nothing crosses it is blended with
   the scalar alpha bit-for-bit as before.

End-of-run line (printed beside the other smoother summaries):
`[Stabilize] enhancer stabiliser: N blends, crop motion backed off X (%), structure released on Y (%)`.
s7: backed off on 91% of blends, s3 (held profile) 78%, s1 69%.

Rejected on the way, all measured:

| Tried | Why it was dropped |
|---|---|
| Keypoint shape/yaw motion term | blind at full profile (shape change = frontal jitter, yaw saturates) |
| Release alone | s7 75+ share 0.334 -> 0.296 only; the smear is sub-threshold misregistration, not coarse structure |
| Global-shift warp of the history | lined up the hair, moved the face further off (paler, softer nose at t228) |
| DIS dense-flow warp | ~15 px of garbage flow on flat noisy skin; missed a clean 1.5 px strand shift |

s7 turn, 400 frames, lossless; mean over the face hull vs the all-stabilisers-off render:

| \|yaw\| | old: \|on-off\| | old: t-3 share | new: \|on-off\| | new: t-3 share | shift_beta 1.0: t-3 share |
|---|---|---|---|---|---|
| 0-30 | 2.80 | 0.020 | 2.17 | 0.014 | 0.011 |
| 30-60 | 2.90 | 0.045 | 2.33 | 0.029 | 0.023 |
| 60-75 | 4.32 | 0.123 | 2.87 | 0.053 | 0.037 |
| 75+ | 8.17 | **0.334** | 3.29 | **0.098** | 0.069 |

Temporal flicker on frames where the plate is still (mean \|hp(f_t) - hp(f_t-1)\| in the face box,
hp = image minus Gaussian sigma 2):

| Clip | all off | old filter | new filter | shift_beta 1.0 |
|---|---|---|---|---|
| s1 frontal, 42 still pairs | 2.105 | 1.810 | 1.813 | - |
| s3 held 65 deg profile, 186 | 1.704 | 1.403 | 1.445 | 1.449 |
| s7 turn, 298 | 6.300 | 4.561 | 5.387 | 5.608 |

Frontal flicker reduction is kept in full (s1) and 86% on a held profile (s3). On s7 half of the
old "reduction" was the smear itself. Visually (t228, t234, t396): hair as crisp as all-off,
nose and lip edges sharp, the speckle patches beside the forehead gone. The 0.02 gate is not met:
0.098 remains at 75+, and `shift_beta 1.0` buys only 0.069 for +4% s7 flicker, so the default
stays 0.4. The rest would need the history to follow the face (F2b) rather than back off.

Cost: +2.1 ms per face per frame single-threaded (5.6 vs 3.5 ms per `apply` on a 512 crop),
inside the parallel stabiliser workers. Speed was not A/B'd (needs the 600-frame
counterbalanced run). Tests: `app/tests/test_enhancer_stab_release.py` (6), plus 267 existing
stabiliser tests unchanged and passing. Full suite not run.
