# Reviewing a render and repairing one range

Outputs > Review > "Go through". It shows what one finished video left open, frame by frame from the two real files, and keeps what a person decides.

## What is on the list

`core.py` tells the face ledger which file it wrote, and `api._run_swap` stores a record once that file is verified and signed (`routes_review.record`). Items are ranges of clip frames.

| Reason code | From (`roop/face_ledger.py`) |
|---|---|
| `target_ambiguity` | the app was unsure who it is, or a person swapped elsewhere was taken for a stranger here |
| `protected_occlusion` | the face was covered, or the mask kept every original pixel |
| `observation_uncertainty` | the face was guessed, not seen; or the frame was rendered before a restart and nothing is known |
| `track_reset` | its permission belonged to another frame or run |
| `missed_eligible_frame` | not detected between two swapped frames, or skipped for memory |
| `candidate_reference_diff` | the swap was discarded; for `qc` items: every span that was swapped, so a person can confirm it |
| `export_failure` | the finished file did not pass its check |

Events follow `roop/review_events.py`: numbered, append-only, an answer is a new event. The last answer counts, "Undo" is one too (`reopened`).

## Answers and repairs

| Item | Answer | What can be done |
|---|---|---|
| Left alone | Right to leave alone (`abstain`) | nothing |
| Left alone | Should be swapped (`approved_selection`) | render the range again with the Studio's current people, sources and settings |
| Swapped | Swap is right (`approved_selection`) | render the range again |
| Swapped | Should not be swapped (`original`) | put the original frames back, for every face in them |

Nothing is repaired without an answer. A new render passes every identity, visibility and protection check again; there is no "force". It needs the permission question, for that one job.
Putting originals back needs no permission question, because nobody's face is placed on anyone.

Every answer and repair names the revision it was made on; an older one is refused (409). A repair is also refused when the finished file or the clip changed, or another clip is open.

## How a range is put back (`roop/range_repair.py`)

1. The range is widened to the keyframes of the finished file, because only there can it be cut without encoding.
2. A swap is rendered with 240 frames before and after, so tracking and smoothing have their run-up. Those frames are thrown away. The writer starts a new part at both ends of the range.
   For originals, the frames between the range and the keyframes are taken from the finished file and encoded once more.
3. The old and new pieces are joined by copying. Frame times, sound, tags and rotation come from the finished file.
4. The new file is decoded completely. It is published only if every frame outside is the old one, every frame inside is the new one, and times and sound are unchanged.
5. It is signed and gets a review of its own, which keeps the answers outside the range. The repaired file is `<name>_repaired.mp4`; the old one is never changed.

A queued repair has its own copy of the settings; later answers or Studio changes do not reach it. It cannot be edited or copied in Batch.

## Counts

All are faces times frames, and only faces the render saw can be counted. A share is empty when there is nothing to divide by.

- **Coverage:** confirmed right / (swapped - marked wrong + left alone and not judged right).
- **Abstention, eligible:** left alone / the same total. **Ineligible:** rightly left alone / (not chosen + judged right to leave alone + marked wrong).
- **False additions:** what a person marked "should not be swapped". The app does not guess this.

## What is stored, and for how long

`app/reviews/<id>.json` and `<id>.faces.json` (face boxes): local, ignored by git, the last 50 videos. No picture, embedding or person's name. Frames are read from the files when shown and
are not cached on disk. "Export" leaves out names and folders. "Delete review" (or `POST /api/reviews/delete` with `{"all": true}`) removes the records and leaves the videos.

Routes: `GET /api/reviews[?id=]`, `/frame`, `/faces`, `/export`; `POST /api/reviews/resolve`, `/plan`, `/repair`, `/delete`.

## Limits

- One range per repair, and each makes a new file. Checking it decodes the whole video, which takes a while for a long one.
- With few keyframes the replaced range is much longer than the one asked for. The question says how long.
- Not repairable: slices of a split render (render the slice again), files upscaled or given more frames after the swap, GIF/WebP/MKV, and originals into a LUT-graded video.
- A stopped render, one made through frame files, and one by distributed workers has no review.
- A range rendered again decides who is who from its own frames, not from the whole clip.
- The per-pixel mask is not kept. "Changes" shows the pixels that differ between the two files, which includes compression.
