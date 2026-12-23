# P6A - Project file, render plan and headless parity

**Disposition:** `PASS_WITH_LIMITS`. The receipt (`P6A.json`) and the ledger are unchanged; this file records the follow-up of
2026-12-22 (branch `v5-p6a-project`, base `30a5cd2`) and is not a new receipt. The format itself is `docs/PROJECT_FORMAT.md`.

The `.roop` file, its journal, atomic saves and autosave existed and were extended. There is no second format. `render_plan.py` existed with no caller; it is now
the plan every project render is bound to.

## Faults found and fixed

- **Finished parts of one render could end up in another.** Parts left by a stopped or crashed render were matched on a signature made for time estimates, which
  holds neither the source face nor the person mapping, zones or audio. Reproduced: 50 frames made with face A were kept in a job for face B. An ordinary
  Start empties the output folder first by default; queued jobs and "Keep my files" do not. Parts are now kept only for the same render plan.
- **`run.py --project FILE --render` ignored edits to the file.** If the project had been rendered before, its old saved settings and range were used. It now renders
  the file, and refuses to resume a project that changed, naming what changed.
- **A `.roop` from another computer brought its finished-part list along,** and a moved clip kept its old path.
- **Autosave could overwrite a newer save or an edit made by hand.** It now stops and leaves the file.
- **A hand edit could be undone** by an equally new journal entry. The file wins a tie.
- **A damaged project file could not be opened** although its journal held a good copy. A save after a torn journal line was lost to recovery.
- **The journal grew without limit,** and the whole clip was hashed again at every autosave.
- **Timeline export assumed 30 fps, 1920 x 1080 and sound.** It now reads the clip, writes 23.976, 29.97 and 59.94 exactly, and names edits it cannot carry.
- **A missing or damaged project ended in a traceback.** It is now a message and exit code 2.

New: `--relink FILE` for moved media (identical content only), and the plan hash in the log, the project file and `/api/projects`.

## Independent review

One Haiku reviewer that wrote none of this code. Reproduced by it and fixed, each with a test that failed first: a LUT file changed under the same name kept the plan; autosave
overwrote a hand edit; a torn journal line swallowed the next save. By reading, also fixed: a choice removed from the file came back from the saved record. Not changed: a resume on
another provider is refused (deliberate: parts from two providers must not be mixed); a non-finite number refuses the render (required by the packet); timecode is labelled non-drop-frame.
Its concern that settings missing from the request escape the plan was measured: the page sends every setting. A hand-made API request may not. It found no lock-order problem.

## Checks

Windows 11, Python 3.10.18, RTX 4070.

| Check | Result |
|---|---|
| New tests on the old code | 37 failed, 4 passed; 6 more were added during the work |
| Packet's project tests, plan, consent and journal tests | 0 failed |
| Full non-GPU backend suite | 10,080 passed, 1 failed: WinError 145 on removing a temporary folder (`test_aux_canary.py`, passes alone) |
| `face_engine/tests`, not GPU | 130 passed, 5 skipped, 1 failed: the `xseg_3.onnx` case already recorded in `P5F.md` |
| `run.py` itself: moved file, wrong file, damaged project, missing `--project` | exit 0, 2, 2, 2, each with a message |
| Head-turn scene through the batch renderer, TensorRT | 120 of 120 frames, no hard failure, bit-identical to a render made for P4C |

The render check calls the batch renderer directly, so it shows that pixels are unchanged, not that a project was bound to its plan. That is covered by tests only.

**Quality lock:** `make_quality_lock.py --check` now reports `core.py` and `procmgr_batch.py`. The first gained the `--relink` option, the second the rule for keeping finished parts.
Neither changes how a pixel is made, which the bit-identical render supports. The lock was not rewritten; that belongs to the next P2-P4 gate.

## UNVERIFIED / NOT RUN

- A real render from a `.roop` file or from the page, and their two plan hashes side by side. Both need the user's own statement of permission.
- A crash and resume of a real GPU render.
- The exported timelines in an editor. They were checked as text.

## Limits

- Keyframes and ramps under `automation` are saved and hashed, but no renderer reads them: the page turns them into per-piece settings first.
- Projects begun before this change resume by the old rule.
- Two programs saving in the same instant are not serialised. Relinking has no button in the page.
- The signed record of an output does not carry the plan hash.

## Rollback

Revert the commit. Files saved by this version still open in the previous one: the version number is the same and the added keys are ignored.
