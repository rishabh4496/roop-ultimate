# Track permission and status: the contract for P2D and P3

Status 2026-12-22 (V5 P2C). Code: `app/roop/track_permission.py`. Tests: `app/tests/test_track_permission.py`.
Association margins, FAR/FRR and real multi-person clips are **UNVERIFIED**: there is no consented calibration set.

Four separate questions, never answered by one another:

| Question | Answered by |
|---|---|
| Whose face is painted in (source) | the loaded faceset, `source_index` |
| Whom the user allowed to be edited (target) | the selected people and pins |
| Which observation is which person over time | track association, `track_id` |
| May this face be painted in this frame | `TrackPermission.allows_render` |

## `TrackPermission` (frozen, scalars only)

`run_generation`, `frame_index`, `track_id`, `source_index`, `visibility_state`, `namespace_id`, `refusal_reason`.
Stills (previews, image batches, rotated retries) get a frame number of their own per call. `track_id` is unique only within
one worker's block: do not join records from different blocks on it.
It holds no embedding, mask or image. Read it with `get_track_permission(face)`; never build one to widen access.

- `allows_identity(...)`: exact run, frame and source, a known recognition space, and no refusal.
- `allows_render(...)`: the above, and `visible`, or `partial` with a mask from this frame. `coasted`, `imputed`, `occluded`
  and `unknown` never paint. A gap-filled face paints only after the mask has measured it as visible, or if
  SAM 2 or the point tracker measured at least 15% of it on this frame (`_swap_presence`) and the mask said nothing else.
- `namespace_id` is the SHA-256 of the recogniser's weights and preprocessing. If it changes after the record
  is stamped, the face is refused (`identity_namespace_changed`).
- `mask_available` says a mask exists, not that it is good. Mask ownership and quality are P2D's to add.

## `TrackStatus` (reports only)

| Status | Meaning |
|---|---|
| `VISIBLE_VERIFIED` / `PARTIAL_VERIFIED` | seen in this frame and matched to an allowed source |
| `VISIBLE_UNCERTAIN` | seen, but not matched (includes bystanders), or visibility unknown |
| `OCCLUDED` | hidden, or only a predicted or gap-filled position |
| `LOST` | not observed; counted once, when the track disappears |
| `REACQUIRING` | seen again after `OCCLUDED` or `LOST`, not yet matched |

Status never permits painting. It is kept per worker and forgotten on a new run, a detected shot cut or a backwards seek. Workers that take
every Nth frame see only those frames, so their `LOST` and `REACQUIRING` counts are approximate.

## Contested matches

With no calibrated margin, a face that fits two selected people, or a person who fits two faces, is not swapped. A match with no
rival binds on the identity threshold alone. Rivals count even if their track is bound to someone else. The tracking scan applies its own rule: it binds only an assignment with no
alternative of the same size. Two tracks that are never seen together (at most 15 % of the shorter one) are no rivals there when one is certainly that person (Re-ID gate, 0.5 by default, scaled down where AdaFace compares the faces):
a second certain one is the same person coming back, a doubtful one gets nothing.

## Counts

Matched (planned) and painted (committed) are different numbers. `ProcessMgr.total_withheld` counts faces
withheld at the final permission check plus swaps the outcome check undid; `faces_swapped` in the Stage 3 report excludes
both. The swap audit lists them separately.
