# Pixel ownership: the contract for P3

Status 2026-12-22 (V5 P2D). Code: `app/roop/ownership_receipt.py`, `app/roop/face_overlap.py`, `ProcessMgr._composite_faces`.
Tests: `app/tests/test_p2d_production_ownership.py`. Everything here was tested on synthetic frames only; real hands, objects and
multi-person clips are **UNVERIFIED**.

`TrackPermission` (`docs/TRACK_PERMISSION.md`) says whether a face may be painted. This says which pixels may not be touched.

## `OwnershipReceipt`

`_composite_faces` leaves one receipt per face it did **not** paint in `ProcessMgr._tls.ownership_receipts`.

| Value | Meaning |
|---|---|
| tuple of receipts | the unpainted faces of the frame this worker just processed |
| `()` | no unpainted face was known, or nothing was swapped |
| `None` | the frame was swapped by a rotated retry; the masks were applied, but in the turned frame's coordinates |

| Field | Meaning |
|---|---|
| `frame_id`, `generation` | the frame number and run the permissions use |
| `track_id` | `None` when no track was assigned; unique only within one worker's block |
| `origin`, `frame_shape`, `hard_mask` | read-only boolean mask, its (x, y) place in the decoded frame, and that frame's (height, width). `full_mask()` expands it |
| `protected_sha256` | hash of place, frame size and mask |
| `reasons` | `not_selected` (protected) or `withheld` (selected, but nothing visible allowed painting, so uncertain) |

Protected and uncertain are both hard: `hard_mask` is true for either.

**Expected output:** at the end of `_composite_faces`, every `hard_mask` pixel equals the decoded frame exactly. Later stages (full-frame
effects, upscaling, encoding) are not covered. P3 must repeat the check before encoding with `restore_protected(receipt, image, plate,
frame_id=..., generation=...)`, passing the frame it is about to encode. It raises on another frame, run or size. The call inside
`_composite_faces` cannot catch a mismatch, because it uses its own receipt.

A pixel outside every receipt is **not** thereby allowed. Receipts cover unpainted faces, not background, objects or excluded anatomy.

## Who owns a contested pixel

- Only inside an unpainted face's outline: that face.
- Inside both outlines: whichever face the pixel lies deeper in, relative to that face's size. A tie goes to the unpainted face.
  This is geometry, not proof of who is in front, so part of a bystander's outline can still be painted when the two overlap.
- The "bigger is nearer" bias applies only between two painted faces. It is a guess, so it never takes pixels from an unpainted one.
- The blend band lies wholly on the painted face's side, so the final restore cuts no seam. The exception is a face withheld at
  paint time: its neighbour was already blended as if it would be painted, so an edge can show there.
- A second detection box on a painted face protects nothing.

## People in front

A SAM 2 mask holds the pixels of a person that can be seen. So where the mask of somebody who is not swapped lies on a swapped face, that
person is in front there. `foreground_cutout.mark` leaves the shape on the swapped face's record (`_front_cutout`), and `keep_in_front` puts
the decoded frame back there at the end of `_composite_faces`, over whatever the occluder, XSeg and parser masks left. The person's pixels are
exact; the 3 pixels around them are blended.

**Who is in front is decided once per contact, over the whole shot** (`face_contact.front_order`, setting `contact_zorder_solver`):

1. Who owns the pixels where the two face boxes meet, from the SAM 2 masks.
2. If that is close to even: whose tracked points disappear at the contact. That person is behind.
3. If that is not clear either: the last clear answer holds. A contact that is never clear goes to the bigger face, which is a guess.

A majority over 5 frames removes single wrong answers. With an order, two swapped faces are painted back to front, and the front one's shape is
cut out of the one behind with the same 3-pixel edge. Without SAM 2 masks there is no order and the depth rule above stays in charge.

## Hands and objects

They are masked per face, not by receipts. In the Stage 4 composite, a pixel whose every contributing mask sample is zero equals the
original exactly (tested through `paste_upscale`). A NaN or infinite value from a mask engine means "keep the original".

## Known limits

- Unselected faces scored below 0.65 (or the detector threshold, if higher) are not protected in the matching modes. This is older
  behaviour, kept because no measurement supports changing it.
- "First face" mode knows about other faces only when the tracking scan ran.
- If the occluder step cannot be added to a run, the render prints a warning and continues without it. SAM2 has no mask for frames it did not track, and
  then masks nothing itself.
- `face_contact.ContactHysteresis` is tested but not used by renders, and nothing sets the `_is_interacting` flag that four places
  read. Turning either on changes how touching faces look, and needs real clips.
- No depth model is used. Cheek to cheek the pixels are close to a tie, and then the order rests on points, history or size.
- One contact can change its order, but only as a whole face: somebody whose chin is in front and whose hair is behind gets one answer.
- `ROOP_FACE_DEMARCATE=0` turns ownership off, receipts included.

## Cost

Median of 60 calls, synthetic 600 px faces, `_composite_faces` without the swap itself:

| Frame | Before | After |
|---|---|---|
| 1080p, bystander touching | 5.6 ms | 6.1 ms |
| 1080p, bystander far away | 0.1 ms | 0.2 ms |
| 2160p, bystander touching | 22.7 ms | 25.0 ms |
| 2160p, bystander far away | 0.1 ms | 0.4 ms |

A frame with one face costs nothing extra. No GPU render was run.
