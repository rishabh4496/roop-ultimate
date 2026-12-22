# P6B - Queue, job lifecycle and recovery

**Disposition:** `PASS_WITH_LIMITS`. `P6B.json` and the ledger are unchanged; this file records the follow-up of 2026-12-22 (branch `v5-p6b-jobs`, base `9eec8a7`)
and is not a new receipt. States, attempts and the crash table are in `docs/JOB_LIFECYCLE.md`.

## Faults found and fixed

- **A stopped or crashed render often refused to resume,** because its own project record no longer matched the parts on disk.
- **A crash during or after the merge lost the whole render.** The merged video is now listed as the one finished part until the final file is verified.
- **Two jobs on one clip overwrote each other's parts,** and two writers could open one output. Parts now carry their render's name, and an output has one writer.
- **A part with the wrong number of frames was accepted.**
- **One job that could not resume kept the queue retrying it for ever.** It is tried once per start.
- **An edited or copied job shared the old job's project.** Retries had no identity of their own.
- **A job was reported finished without a file on disk; a late report could revive a cancelled job; a Stop could be undone by the last part.**
- **A damaged `queue.json`, or one bad job in it, lost every job.** The file is kept aside and the readable jobs load. A job that cannot be saved is refused.

New: "Delete finished parts" in Projects, `VERIFYING` and `CANCEL_REQUESTED`, and `generation` + `seq` on queue answers.

## Independent review

One Haiku reviewer that wrote none of this code, by reading only. Fixed, the first two with tests: deleting parts could remove a newer render's file of the same name (the hash must now
match); a cancel in the last moment was accepted and ignored (now refused); an untagged clean-up could match a clip whose name ends in `.segN`. Not changed: parts of an edited job stay
on disk (listed as a limit); running a fallback job again discards its restorer-free parts (deliberate: the settings differ). Its concern that a good file could be missed by its
modification time was not reproduced or tested. It found no lock-order problem and no path that keeps the output lock.

## Checks

Windows 11, Python 3.10.18. The full suite ran once; three review fixes landed while it was running, and the files they touch were rerun afterwards.

| Check | Result |
|---|---|
| New tests on the old code | 25 failed, 6 passed; 4 more were added during the work |
| Full non-GPU backend suite | 10,112 passed, 5 failed (below) |
| Queue, checkpoint, segment, update-lock and P6B tests on the final code | 311 passed, 0 failed |
| V2 build, lint, module checks, generated types; route parity | pass |

The five: two were caused by this stage and are fixed (a late cancel still marked the job; the update-lock test's pretend render makes no file). `test_graph_tune.py` and `test_project_io_nle.py`
passed on a rerun. `test_aux_canary.py` failed again with WinError 145 on removing a temporary folder and passed on the next rerun.

**Quality lock:** `core.py`, `procmgr_batch.py` and `segment_writer.py` differ from the lock. The edits concern how parts are listed, merged and resumed. This was NOT confirmed with a real
render in this stage. The lock was not rewritten.

## UNVERIFIED / NOT RUN

- A real render on the GPU with this code, a live stop and resume, and a real power loss. Crashes were made by killing the writing program at seven points.
- The V2 browser tests after the Projects and Batch changes, including the new assertions for "Delete finished parts". Build, lint and the module checks passed.
- `face_engine/tests`.

## Rollback

Revert the commit. Parts written by this version are not found by the previous one, so finish or delete unfinished renders first.
