# P4B - Applied-source proof and the review list

**Disposition:** `PASS_WITH_LIMITS`. The hash-bound receipt (`P4B.json`, 2026-12-20) and the ledger are unchanged; this file records the
follow-up of 2026-12-22 (branch `v5-p4b-applied-proof`, on top of `v5-p4a-temporal`) and is not a new receipt.
Contract: `docs/APPLIED_SOURCE.md`.

| Defect found in the running route | Before | After | Test |
|---|---|---|---|
| One of two people selected: a face the scan had tied to the other person was served first and took the selected person's source | 5 of 150 frames: B painted with A's source, A skipped | none | `test_identity_confidence_track.py::AnUnselectedPersonsTrackNeverTakesTheSelectedSource` |
| A skipped face in a tracked render was always stamped `no_source_assignment` | a missed person looked like a stranger | the real reason | same class |
| A swap whose mask kept every original pixel counted as swapped | swapped | `OCCLUSION` | `test_p4b_face_ledger.py::WhatWasPainted` |
| `QualityEvent` was defined, never produced by a render | no per-face record | one entry per face and frame, a review list, two read-only endpoints | `test_p4b_face_ledger.py` |

Each fix was taken out in turn; its test then failed.

## Rendered proof

`app/tests/acceptance_applied_source.py`, RTX 4070, TensorRT, `hyperswap`, DFL XSeg, Restore Ultra. One continuous 150-frame 1280x720 clip of drawn
people: a stranger crosses, a board hides A for 15 frames, B rolls to 90 degrees, A leaves through the frame edge. Judged from the decoded output by
known position, pixels and the recogniser. "Right source" means the recogniser puts the face nearer the chosen source than the other source or the person.

| Selection | Eligible faces | Right source | Wrong source | Unselected faces | Of those, identical before encoding | App record disagrees |
|---|---|---|---|---|---|---|
| A only | 113 | 113 | 0 | 190 | 190 | 0 |
| B only | 150 | 150 | 0 | 190 | 190 | 0 |
| both | 263 | 263 | 0 | 40 | 40 | 0 |
| both, sources exchanged | 263 | 263 | 0 | 40 | 40 | 0 |
| nobody | 0 | - | - | 340 | 340 | 0 |

- 150 frames out in every run. Encoding alone changes an unselected face by at most 2.1 levels (mean), also when nobody is selected.
- The review list named two ranges for A, frames 31-45 (behind the board) and 143-147 (leaving the frame), and nothing for B.

What the earlier runs showed, kept because it limits the claim:

- **Painted is not the same as changed into the source.** With the first drawn `source_1`, the swapper was given the right source for A on every call
  and returned A almost unchanged (0.034 from A, 0.48 from the source). The app said `APPLIED_UNVERIFIED`, correctly; the check said PASS and was made strict.
  `source_1` was then replaced by one the network does transfer (84 of 106 drawn sources tried transfer to both people). The table is for that pair.
- One frame of A was misread because the check looked at the whole frame while B lay sideways. The pixels were the same as in a run read correctly.
  The check now reads each person alone.
- The first version of the list named 134 of 150 frames for B only. A face skipped because the source was in use is now listed only if it fits the person
  at least as well as the face that got it.

## Gate

P4B manifest, contract and new tests (11 files): 150 passed, 0 failed.

Full non-GPU suite on the final code (25 parts, 5 at a time): 9,925 passed, 2 failed (`test_aux_canary`, `test_queue_consent_attestation`). Both
files pass when run alone. The rendered proof ran before the last edit, which only moved the end-of-render function out of its class; a unit test calls it.

One independent read-only review (Haiku) reported eight points. Fixed: a swap undone by an excluded zone still counted as applied; a memory retry was not
recorded although it is what gets written; a face refused in the single-face path had no entry; a visible face without permission was given the wrong
status; a non-finite box could raise. A chosen source painted on nobody now shows in `frames_by_source`. Not changed: the clip's file name is in the list,
as in the rest of the local job log.

## UNVERIFIED / NOT RUN

- No consented real footage (L4) and no human review. Drawn faces prove who got which source and what stayed untouched, not how a real face looks.
- The HTTP render route: this copy has no accepted intended-use terms, and accepting them is the owner's decision. The renders used the batch pipeline
  the route calls.
- `acceptance_selected_face_swap.py` and `integration_selected_face_regression.py`: they need photos or facesets of real people.
- Mixed rotations beyond the 90 degree roll, 270 degrees, profile, open mouth, and loss and return of a person on real motion.
- A track that changes person midway is now left alone while only one of the two is selected. How often that happens on real footage is unknown.
- Frame-file and distributed renders leave no record. The list has no screen yet (P5), and trying a range again means a new job.
