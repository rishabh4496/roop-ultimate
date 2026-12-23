# Compositing edges: what causes them and what guards them

Status 2026-12-22 (V5 P3B). Code: `paste_upscale`, `EditSupport` and `_recover_undersized_mask` in `app/roop/procmgr_masking.py`.
Tests: `app/tests/test_p3b_production_compositing.py`, which runs the real `ProcessMgr.process_face` with stub models.

## The rule

1. **Paste.** A pixel the masks fully hide, or where the face matte is 0, is copied from the destination after every blend. It is
   never rebuilt from the swap crop. The destination is the decoded frame plus any face already pasted.
2. **Later edits** (mouth, eyes, iris, creases, teeth, inner mouth, lip-sync and its jaw movement) multiply their mask by
   `EditSupport.crop()`: this face's ownership times what the object masks left visible. Outside the swap crop it is 0.
3. **Other people** are restored last by `OwnershipReceipt` (`docs/PIXEL_OWNERSHIP.md`).

`object_keep` holds object masks and brushed exclusions. It leaves out `mask_realityux` and `mask_faceparser` on the older path, because
those also keep eyes or mouth by choice, and that must not switch off lip-sync or an eye restore.

## Failure types

| What you see | Cause | State |
|---|---|---|
| Soft, smeared outline round a hand or microphone | older mask path rebuilt the object from the 256 or 512 px crop | fixed |
| Colour patch on a hand over the mouth or eye | later edits ignored the object masks | fixed |
| Swap painted on a hand that covers most of the face | the landmark floor treated a small mask as a model failure | fixed: the floor needs the occluder in the chain |
| Dark rim round a restored mouth, eye or teeth | sRGB mixing and truncation | fixed: `linear_blend` |
| Masks shifted when frontalization is on | masks were made from the frontalized crop | fixed |
| Edge on a neighbour's face | blend band crossed the ownership line | fixed in P2D |
| Double jaw, nose or cheek line on a turned head | target larger than the swapped face | **not built**, see below |
| Moving rim | mask changes from frame to frame | existing stabilisers; not measured here |
| Ringing | restorer or sharpening | not measured here |

**Vacated silhouette repair is not built.** It needs a measured double edge on an approved clip and a qualified source silhouette, and
neither exists. `compositor.protected_compose` implements that algebra and is tested, but no render calls it.

## Exceptions

- **Jaw reshape** (off by default) bends the whole lower face, objects included. The masks mark everything outside the face as hidden,
  so applying them would stop the jaw from widening at all.
- **Partly hidden pixels** (the soft edge of an object) are still a mix.
- **Face scale:** the object stays in place, but the soft edge next to it comes from the scaled crop.
- **Forced inner-mouth mode** still sharpens and darkens the real mouth interior. Not changed here.
- With occlusion masking switched off, a strongly tilted head can again get a mask that is too small.
