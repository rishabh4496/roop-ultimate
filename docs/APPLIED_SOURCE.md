# What was swapped, and what proves it

Three different claims, never mixed:

| Claim | Where it comes from | Word used |
|---|---|---|
| A swap was decided for this face | swap audit (console totals) | `swapped (...)`; unchanged |
| Pixels of this face changed in the finished frame | read back from the composite, per face and frame | `APPLIED_UNVERIFIED` |
| The chosen source is visible on the right person in the output file | a separate check of the decoded file | `VERIFIED_APPLIED`; the render never says this |

## The record (`app/roop/face_ledger.py`)

One entry per detected face per frame of a video render: track number, source number, status, reason, box, share of the box that changed, and
original pixels put back. It holds no image, embedding, name or path, lives in memory, and is replaced by the next render.

| Status | Meaning |
|---|---|
| `APPLIED_UNVERIFIED` | pixels changed |
| `NO_TARGET` | nobody selected, or a second detection of a face being swapped |
| `AMBIGUOUS_ID` | the identity was not settled; also any skipped face whose track was swapped elsewhere in the clip |
| `OCCLUSION` | hidden, predicted only, or the mask kept every original pixel |
| `NO_VISIBLE_FACE` | nothing detected |
| `INVALID_OUTPUT` | the swap was discarded, or the frame failed or was dropped |
| `RESOURCE_LIMIT` | out of GPU memory, original written |
| `STALE_GENERATION` | a permission from another frame or run, or an earlier frame repeated |
| `UNQUALIFIED_ALIGNMENT`, `UNQUALIFIED_MODEL` | geometry without a track; recogniser not identified |

- An unknown reason becomes `AMBIGUOUS_ID`, so it is listed for review and not passed off as a stranger.
- A warm-up pass is never recorded. After a memory retry the retry's entry counts, because that is the frame that is written.
- Two people seen side by side whom the scan could not tell apart: over the whole clip one of them fits the selected person better, and the other
  is never swapped, not even on a frame where they read closer. If the two fit almost equally well (less than 0.15 apart), the skipped one is listed.
- A swap undone by an excluded zone is `NO_TARGET`, not a miss.
- Certainties in a `QualityEvent` are empty: the render does not measure them, and detector confidence is not a stand-in.

## The review list

- `GET /api/quality/exceptions`: per video, every frame counted once (`swapped`, `needs_review`, `nobody_selected`, `no_face`, `not_recorded`) and
  the frame ranges, 1-based, where a face was or may have been wrongly left alone. `frames_by_source` counts the frames each source was painted
  on; a chosen source missing there was painted on nobody.
- A face skipped because the person's source was already in use is listed only if it fits that person at least as well as the face that got it.
- `GET /api/quality/events?video=0&frame=N`: the events of one frame.
- The same ranges go to the job log as `NOT SWAPPED (...)`.

These two answers are read-only. The saved reviews (`docs/REVIEW_WORKFLOW.md`) can be answered and repaired. Neither can force a swap: a range rendered again passes every gate again.

## Checking the output file

`app/tests/acceptance_applied_source.py` renders drawn people through the batch pipeline for A only, B only, both, both with sources exchanged, and
nobody. It judges the decoded file from known positions, pixels and the recogniser, then compares the app's own record with that.

`--facesets A.fsz3d B.fsz3d` puts the people of two local facesets in the scene and gives each the other's face. Use it only for people who agreed to
that. The clips and sheets stay in the `--out` folder; never commit them.

`app/tests/acceptance_challenge_matrix.py` does the same for hard scenes (rolls, profile, tiny, dark, blurred, cut by the frame edge, turned away,
crossing, look-alike, a hand over the face, uneven frame times with a cut).

Two more check the search for faces that runs before a render (Stage 1), with the same two facesets:
`acceptance_stage1_recall.py` counts the frames with a briefly shown face that the search leaves out, and
`acceptance_stage1_decisions.py` renders with and without the search and lists frames swapped only without it. Both should
find none.

## The quality lock

`docs/audits/2027-v5/QUALITY_LOCK.json` holds the digests of the files that decide which faces are swapped and with which pixels, and the scene
results they gave. `python scripts/verification/make_quality_lock.py --check` exits 1 and names each file that changed since. A change to one of
them, a speed-up included, goes back through the P2-P4 tests and the scenes before a new lock is written. A lock whose scenes failed, are incomplete
or were rendered with other code is `UNVERIFIED`. Nothing runs the check automatically.

## Not covered

- Renders through frame files (`keep_frames`, per-frame masks) and distributed workers leave no record; the endpoint returns an empty list.
- After a resume only the frames of the resumed run are recorded.
- If a neighbour is painted across a face's box, that counts as change in it.
- Outputs shows the list, and `docs/REVIEW_WORKFLOW.md` describes how to answer it and repair a range.
