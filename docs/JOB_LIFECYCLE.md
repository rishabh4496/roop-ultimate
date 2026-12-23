# Job lifecycle and recovery

How a queued render moves from added to finished, and what happens to its finished parts when it stops. Code: `app/routes_queue.py` (states),
`app/roop/segment_writer.py` (parts), `app/project_checkpoint.py` (project record). The project file is described in `PROJECT_FORMAT.md`.

## States

| State | Meaning | Packet P6B name |
|---|---|---|
| `QUEUED` | waiting; the request was checked and written to `queue.json` before the page got its answer | SUBMITTED, VALIDATING, QUEUED |
| `PREPARING`, `PROCESSING` | running; the actual stage (S1 to S4) is in `/api/progress` | RUNNING |
| `PAUSE_REQUESTED`, `PAUSED` | paused only once the open part is closed on disk | same |
| `CANCEL_REQUESTED`, `CANCELLED` | the render stops at its next frame boundary | same |
| `VERIFYING` | rendered; the finished file is looked for | same |
| `COMPLETED` | the file was verified, decoded, signed and is on disk | same |
| `FAILED`, `INTERRUPTED` | ended with an error, or was stopped | FAILED, RECOVERY_REQUIRED |
| `RECOVERABLE` | the app closed during it, or it cannot be resumed as it is; the reason is in `error` | RECOVERY_REQUIRED |

- One render at a time, held by one lock across the queue, the Start button and the updater.
- A job that cannot be resumed is tried once per queue start. The rest of the queue goes on.
- A report that arrives after a job was cancelled or ended does not change it.
- `/api/queue` answers carry `generation` (one engine run) and `seq` (rising). A page drops an answer with a lower `seq` of the same generation.
- After a restart nothing starts by itself. A running job is `RECOVERABLE`, a job being cancelled is `CANCELLED`.

## Attempts

A retry keeps the job and its settings and gets a new `attempt_id`; what the earlier attempts ended with is in `attempts` (the last 10). Changing the media, faces, range or
settings, copying a job, or running a finished one again makes a new project, so nothing rendered before is mixed in.
"Auto fallback" (retry without the restorer) deletes the parts made with it and starts over.

## Finished parts

A render is written in parts of about two minutes. A part counts only when, in this order: the encoder closed cleanly, the file was flushed to disk, its hash was taken, and it was
added to the part list `<clip>__temp.mp4.<render>.resume.json`. `<render>` comes from the render plan, so two jobs on one clip never share parts. Each entry has its first frame, frame count, size and hash.

On the next start the list is read from the first part on. A part is used if it begins where the one before it ended and its hash and frame count match. The first
one that does not match, and everything after it, is rendered again. The project record is then corrected to what was found.

| The program dies | What is on disk | Next start |
|---|---|---|
| while a part is written, or before it is listed | the listed parts | renders that part again |
| after the list, before the project record | list ahead of the record | uses the list |
| while the parts are merged | all parts | merges again, renders nothing |
| after the merge, before the old parts are gone | merged video, listed as one part | deletes the leftovers, goes on to the sound |
| before the final file is verified | the same | goes on to the sound |

The merge goes to a temporary name, its frames are counted, and only then does it replace the target. A file rename and the project record are two separate writes. They are
not one transaction; the table is how a crash between them is settled.

Frames are numbered in decode order from the clip's first frame. The plan contains the clip's hash, so with variable frame rate a number still means one timestamp.

**One writer per output.** `.<clip>__temp.mp4.lock` is locked while parts are written or merged, also between two copies of the app. The system releases it when a program dies.

**Keep, retry or delete.** An unfinished project keeps its parts. Resume continues them. "Delete finished parts" in Projects (`POST /api/projects/{id}/discard`) removes them
and nothing else: a file whose hash is not the recorded one is left alone. It is refused while that project renders.

## One video on several GPUs

`python -m roop.distributed_render` cuts the clip into chunks and starts one render process per chunk. `journal.json` in the chunk folder lists the finished ones, with
their SHA-256.

| What happens | Result |
|---|---|
| The program dies, or Ctrl+C | its render processes end with it; the listed chunks stay |
| It dies before a chunk is listed, or the disk is full at that moment | that chunk is rendered again |
| A listed chunk is missing or its bytes changed | only that chunk is rendered again |
| The project, a file it uses, `config.yaml` or the app version changed | refused; nothing is deleted |
| The folder holds something else | refused; nothing is deleted |
| A chunk fails, or prints nothing new for 30 minutes | one more try, on another GPU if there is one; then the job stops and keeps the rest |
| A chunk is refused | no second try |

Every try writes its own file, so a late one cannot replace a finished one. The main process holds the render lock, and each chunk borrows it. A chunk's permission is made
from its project's: same people and faces, same end date, rendering only. It is checked again before each chunk.

A GPU takes the next chunk unless another one, at the speed measured in this render, would finish it sooner.

## Limits

- `record_commit` and `validate_intervals` in `queue_transitions.py` have no caller. The part list does their job, and split renders use `segment_commit.py`.
- A part that fails its check is deleted, not kept aside.
- The final step corrects timestamps and rotation in the merged video itself. A crash after that, on a variable-rate or rotated clip, renders the clip again.
- The lock ends with the merge. A second copy of the app could take the same merged name while the first one adds the sound.
- Parts left by a job that was edited or removed stay until you delete them from its project or empty the folder.
