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

**BUILT 2026-12-06 in a narrower form (uncommitted), see "F1 result" below.** The existing
mask engines stay; `face_matte` corrects their masks and the paste matte at one seam.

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

**F2a - BUILT 2026-12-06 (d051596), see "F2a result" below.** The plan here was a keypoint
motion term (per-landmark displacement including the nose, plus yaw rate). Measurement rejected
it: at full profile the 5 keypoints' shape change per frame (median 0.005 of face size) equals
frontal jitter, and the yaw solve saturates near 90 degrees, so neither can see the turn. What
the stabiliser actually mixed up was **misregistered crops**: at |yaw| 75+ the aligned crop drifts
1.4 px a frame (0.6 px frontal) while the centroid stays still.

**F2b (after F1):** move matte smoothing inside `face_matte` (it receives `prev`) and point the
enhancer stabiliser at the **pre-mask** enhanced crop, so it never blends plate pixels.
**Both halves BUILT: `MatteSmoother` (3da6972) and the pre-mask enhancer stabiliser
(2026-12-07, on by default); see "F2b result".**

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
| F1 (built, narrower) | C1, C2, C3; not C4 | none | nose/mouth plate share at 60+ <= 0.05 (inside the two faces: met, 0.016-0.037; whole zone incl. background: 0.20-0.30); region B kept-as-plate <= 10% (NOT met: 0.44-0.51); frontal zones unchanged (met, bit-identical below 25 deg); no new halo at occluder edges (met on the synthetic occluder; glasses needed the parser guard); 600-frame counterbalanced A/B for fps (not run) |
| F2b (built) | C5, C6 at the root; F1's added flicker | F1 (matte state lives there) | t-3 share at or below the all-off arm at every yaw (75+: 0.094 -> 0.031; all-off is 0 by definition, so not met in the letter); F1 adds no flicker on a held profile (NOT met: s3 +4-5%, and the stabiliser order does not change it) |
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

## F2a result (built 2026-12-06, committed d051596)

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

## F1 result (built 2026-12-06, uncommitted)

### What was built

`app/roop/face_matte.py`, one call per face:

```python
matte = build_matte(plate_crop, swap_crop, yaw_deg=..., segment=..., target_keep=...,
                    landmarks_crop=..., protect=...)
keep  = matte.keep(keep)        # every mask engine's "keep original" mask, before compositing
paste_upscale(..., extend=matte.extend)
```

`segment` is the seam: the mask engine's own XSeg in production (`segment_face` on
`Mask_RealityUX` and `Mask_XSeg`), a threshold in the tests. RealityUX hands over the XSeg of
the plate it already computed (`last_face_keep`) and BiSeNet's glasses/hair/hat map
(`last_face_protect`), so the only new inference is one XSeg on the swap crop.

- **Yaw gate.** Identity below |yaw| 25, ramping to full strength at 45. Frontal output is
  bit-identical (0-20 bucket unchanged to the last digit).
- **Region B and the target's rim.** Outside the target's solid core (its outer 3 px included,
  where XSeg's soft edge kept 30-50% plate) and within 6% of the crop of its silhouette, the
  swap's own face probability decides. Holes in the target mask (enclosed occluders) are never
  reclaimed. Parser glasses/hair/hat are never reclaimed. Anything a mask keeps more than 0.3
  above the target's XSeg (glasses frame, restored mouth, an occluder XSeg missed) stays kept.
- **Paste.** `extend` (region B, the owned rim, and the target's nose/mouth/eye cores) is
  unioned into the paste matte after its feather, before the neighbour trims, so the feather no
  longer runs across the features.
- **Region A fill: built, OFF** (`ROOP_FACE_MATTE_FILL=1`). On real profiles it painted a
  background strip over the jaw (s6 f610: what is behind a jaw is neck) and grey blobs under the
  lower lip (s7 f100), and the composite-weight metric cannot see region A at all. So C4 is not
  fixed. The pale ring at the lower lip on s5/s7 is in both arms.
- Off switch: `ROOP_FACE_MATTE=0`. End-of-run line: `[FaceMatte] N turned faces: ...`.

### Measured

`stagedump.py`, 44 non-outlier faces, live config, same frames, module off vs on. Medians.
"Face only" counts zone pixels inside either face silhouette; the whole zone also counts
background beyond both faces, where keeping the plate is correct.

| \|yaw\| | n | nose, face only | mouth, face only | far eye, face only | nose, whole zone | region B kept as plate |
|---|---|---|---|---|---|---|
| 0-20 | 8 | 0.000 -> 0.000 | 0.001 -> 0.001 | 0.003 -> 0.003 | 0.000 -> 0.000 | 0.88 -> 0.88 |
| 20-45 | 7 | 0.003 -> 0.003 | 0.021 -> 0.020 | 0.042 -> 0.041 | 0.003 -> 0.003 | 0.86 -> 0.80 |
| 45-60 | 10 | 0.060 -> 0.013 | 0.072 -> 0.013 | 0.089 -> 0.066 | 0.112 -> 0.061 | 0.96 -> 0.49 |
| 60-75 | 9 | 0.114 -> 0.024 | 0.083 -> 0.016 | 0.161 -> 0.065 | 0.254 -> 0.199 | 0.94 -> 0.51 |
| 75+ | 8 | 0.178 -> 0.025 | 0.132 -> 0.037 | 0.213 -> 0.041 | 0.390 -> 0.259 | 0.97 -> 0.44 |

Paste alpha's own share of the face-only nose fell from 0.054 to 0.003 at 75+.

`PROFILE_GHOST_F1_2026-12-06.jpg`: rows s5 f180, s7 f100, s6 f610; columns plate / module off /
module on. s5: the dark second nose edge is gone and the glasses are intact. s7, s6: small
change. The pale lower-lip ring (s5, s7) is the same in both arms.

Region B kept-as-plate is NOT at the 10% gate. The harness's region B is unbounded; the module
only claims B within 6% of the crop (10% claimed it to 0.13, but the wider band and the lack of
the parser guard faded a glasses lens on s5 f180). What remains lies beyond the 6% band (on
s7 f100, visibly the swap's jaw below the target's) or under the parser's hair/glasses classes;
the split between the two was not measured.

Rejected on the way, all measured on the same frames:

| Variant | Result |
|---|---|
| region B only, feathered inward, thin strips opened away | face-only nose 0.095 at 75+; a 1-3 px strip got ~40% ownership |
| release every reason a mask kept the plate | faded the glasses frame on s5 f180 |
| 10% band, no parser guard | B kept 0.13, but swapped the front of the glasses lens on s5 f180 |
| region A background fill on | jaw streak (s6 f610), lip blobs (s7 f100) |

Occluder (`tests/occlusion_ground_truth.py`, s7 f96-115, full profile, ellipse across the
profile): skin-toned and textured occluders, module on vs off, identical: worst overpaint
0.47% / 0.20% of the occluder, protection median 55% / 47%, same frames failing in both arms.

Temporal, lossless renders, enhancer + mask stabilisers on, flicker on still-plate frames
(`flicker.py`), single runs:

| Clip | off | on |
|---|---|---|
| s3 held profile, 186 still pairs | 1.434 | 1.519 (+6%) |
| s7 turn, 298 still pairs | 5.387 | 5.434 (+1%) |

The ownership edge is decided per frame from two XSeg passes and jitters on a held profile: the
enhancer stabiliser's structure release fired on 52% of s3 blends with the module on, 38%
off. The matte has no temporal state; that is F2b's job (matte state inside `face_matte`).

Cost: one XSeg on the swap crop per turned face, plus 2.7 ms CPU for `build_matte` and 0.6 ms
per mask engine for `keep` on a 512 mask. The render logs read 7.4 vs 7.3 fps (s3) and 11.8 vs
11.9 (s7): single runs, not the 600-frame counterbalanced A/B.

Tests: `app/tests/test_face_matte.py` (14). The 336 mask/paste/matte/stabiliser tests pass.
Full suite not run on this change.

### Still open

- C4 (target's protruding feature under the swap, the lower-lip ring): needs a fill that knows
  what is behind the face; background inpaint is wrong at the jaw.
- Matte flicker on held profiles: smoothed by F2b, not closed (see below).
- The 600-frame counterbalanced fps A/B.

## F2b result: matte smoothing (built 2026-12-06, uncommitted)

`MatteSmoother` in `app/roop/face_matte.py` keeps, per track, the previous frame's ownership
(`own_swap`) and paste extension (`extend`). It warps them into this frame's crop through the two
frames' alignment matrices (frame -> crop, so the profile crop's ~1.4 px/frame wobble is
registered away rather than averaged in), then blends `alpha * now + (1 - alpha) * previous`.
Only consecutive frames of one track blend; a gap, a face dropping below the yaw gate, or a
scene cut starts over. It is built like the other stabilisers: one instance per stabilisation
block (`_tls.matte` in `_process_block`), reset on scene cuts, and active only when a stabiliser
is on. Switches: `ROOP_FACE_MATTE_SMOOTH=0` turns it off; `ROOP_FACE_MATTE_SMOOTH_ALPHA`
(default 0.3). The `[FaceMatte]` line counts "ownership smoothed over time on N".

Flicker on still-plate frames (`flicker.py`), lossless single runs. A repeat of the module-off s3
render measures the run-to-run noise.

| Arm | s3 held profile (186 pairs) | enhancer stabiliser release, s3 | s7 turn (298 pairs) |
|---|---|---|---|
| module off | 1.434, repeat 1.443 | 37.9%, repeat 38.7% | 5.387 |
| F1, no smoothing | 1.519 | 51.8% | 5.434 |
| F2b alpha 0.5 | 1.507 | 46.5% | 5.416 |
| F2b alpha 0.2 | 1.496 | 38.7% | - |
| F2b alpha 0.3 + target XSeg also smoothed | 1.502 | 39.7% | 5.405 |
| **F2b alpha 0.3 (shipped)** | 1.502 | 40.1% | - (the 0.3 + target-smoothing arm: 5.405) |

- Smoothing brings the enhancer stabiliser's release rate back to the module-off level, which was
  the measured symptom of the jittering edge. It closes about a quarter of the s3 flicker gap
  (+0.085 to about +0.06) and over half of s7's (+0.047 to +0.018).
- The rest is real: about 6x the run-to-run noise. Splitting the face box into pixels that differ
  from the module-off render and pixels that don't (`flicker_split.py`, threshold 6 levels,
  dilated 5 px), about half of the s3 excess falls on pixels the matte visibly changed and half on
  pixels within 6 levels of the module-off render (+0.03; the repeated off render: +0.001).
  The working explanation, not proven: region B now shows generated swap pixels, which shimmer
  frame to frame, where the plate (static on these frames) showed before, and swap skin there is
  often within 6 levels of the plate skin, so the split cannot separate the two.
- Rejected: smoothing the target XSeg that `keep()`'s extras rule reads against the
  already-stabilised mask (the suspect for the low-amplitude part). No change, so it was taken out.
- The other half, the enhancer stabiliser on the pre-mask crop, is below.

Tests: `app/tests/test_face_matte.py` now 17 (3 for the smoother: crop wobble registered away,
a jittering edge steadied to under half its raw frame-to-frame change, gaps/tracks/inactive
frames start over). 322 mask/paste/matte/stabiliser tests pass.

Full suite (F1 + F2b together): one failure was this change's (a silent broad `except` in
`build_matte`, now reported through `degrade.swallowed`). The rest fail at d051596 too (8) or
only in the full run's order (38, passing in isolation on both trees). The single-process run
hung at 86% in `face_engine` `test_cuda_streams` after the suite itself had filled 11.9 GB of
GPU memory; the last 225 tests were run in a fresh process.

### Second half: the enhancer stabiliser blends the pre-mask crop (2026-12-07)

`ProcessMgr.process_face` now runs the enhancer stabiliser (`_stabilize_enhanced`) at the first
mask processor: after the stateless raw cache has taken its copy, before any mask composites
the plate in. Before, it ran after the processor loop, on the composite, so its history held
plate pixels wherever a mask kept them. The post-loop call stays as a fallback, for a pipeline
with no mask processor or one whose enhancer runs after the mask. A flag keeps a face from
being blended twice. `ROOP_ENH_STAB_PREMASK=0` restores the old order.

s7 turn, 400 frames, lossless, stabilisers on (F1 + matte smoothing in both arms), against a
fresh all-stabilisers-off render of the same code (`temporal.py`, face hull):

| \|yaw\| | old order: \|on-off\| | old: t-3 share | new order: \|on-off\| | new: t-3 share |
|---|---|---|---|---|
| 0-30 | 2.17 | 0.014 | 1.81 | 0.008 |
| 30-60 | 2.35 | 0.030 | 1.74 | 0.013 |
| 60-75 | 2.86 | 0.053 | 1.92 | 0.021 |
| 75+ | 3.22 | **0.094** | 2.16 | **0.031** |

The share of the face from three frames earlier falls about 3x at every yaw.
`PROFILE_GHOST_F2B_2026-12-07.jpg` (all-off / old / new, nose and lips): at t236, |yaw| 88,
the old order shows a soft second contour from the eye down the nose bridge to a softer tip.
The new order is close to all-off. Frontal t300 looks the same in all three.

The cost is flicker on the turn. Still-plate frames (`flicker.py`), split at 35% of the face
box height (`flickregion.py`):

| s7, 298 still pairs | face box | top 35% (hair, forehead) | rest (face) |
|---|---|---|---|
| the plate itself | - | 9.79 | 2.63 |
| all stabilisers off | 6.314 | 11.12 | 3.74 |
| old order | **5.405** | **9.45** | **3.24** |
| new order | 5.926 | 10.68 | 3.38 |

Most of the difference is in the hair. There the old order went BELOW the plate's own flicker
(9.45 vs 9.79): it was averaging earlier frames of the original video into the output wherever
the paste covered hair. The same averaging is what carried old plate structure forward as the
ghost. On the face the new order keeps about 70% of the old reduction (3.74 -> 3.38 vs 3.24).

s3 (held profile, 186 still pairs): the order makes no difference, with the matte off (1.434 /
1.438) or on (1.502 / 1.494). So F1's added flicker on held profiles does not come from the
stabiliser order either.

Seen, not caused by this change: yellow-green speckles on the cheek at t236 in all three arms,
all-off included.

Decision (owner, 2026-12-07): the pre-mask order is the default. It removes the ghost the
audit is about; most of the flicker it gives up was old plate frames averaged into the hair.

Tests: `app/tests/test_enh_stab_premask.py` (5): the call sits after the raw-cache publish
and before the first composite, the post-loop call is only a fallback, the switch exists, and
the helper declines without touching the crop. 154 stabiliser/wiring/mask-reuse/matte tests
pass. Full suite, single process, with this change in the tree: 8,152 passed; the 8 failures
are the ones already failing at d051596.
