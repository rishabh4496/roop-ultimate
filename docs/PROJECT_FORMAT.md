# The `.roop` project file and the render plan

One JSON file that reopens a render on this or another installation. Written by `app/roop/project_io.py` beside every render's
checkpoint, with a `.journal` of earlier saves next to it. It names media, it does not contain it.

**It is private.** It holds face vectors, small face pictures and the full paths of your files. Do not publish one.

## Contents (`project_version` 1)

| Key | Holds |
|---|---|
| `format`, `project_version`, `id`, `name` | `roop-session`, `1`, the project |
| `revision` | goes up by one with every save |
| `media` | sources, target and audio: relative path, full path, name, SHA-256 |
| `face_bank` | captured faces, the person-to-source mapping, names, the Studio's selection |
| `settings` | the request the render was started with |
| `timeline`, `automation` | range, cuts, markers; keyframes, ramps, scene overrides, curves |
| `render` | output folder, container, codec, quality |
| `checkpoint`, `plan` | finished parts, and the plan they were made for |
| `requires` | optional. Features a reader must have. One it does not know refuses the file |

Unknown keys are kept on load and on `save_project`. The autosave of a running render writes the file from its checkpoint, so it does not
keep them. A newer `project_version` is refused; older ones go through `render_plan.MIGRATIONS`. Version 0 differs only by the missing number.

## The render plan

`project_checkpoint.render_plan(record)` is the only resolver. A render started in the page and `run.py --project FILE --render` both end in
such a record, so equal hashes mean the same picture was asked for. The hash is printed at the start (`[Project] plan ...`), stored in the
record and the file, and returned as `plan_hash` by `/api/projects`.

- **In the hash:** settings, content of sources, target, audio and LUT file, person mapping and captured faces, range and automation, provider and
  precision, container, codec and quality, and the approved digest of every model file the settings select.
- **Not in it:** revision, request ids, markers, scene cuts, thumbnails, folders, theme, thread and memory settings.

A digest that is still being computed gives no plan: a plan is made on the render thread, after the inputs were hashed.

**Finished parts belong to one plan.** A stopped or crashed render leaves its finished parts beside the output, and the next render of that clip
continues from them. They are now kept only for the same plan. A project that changed after part of it was rendered is refused on resume, with
what changed; "render" starts it over. A project begun before plans existed resumes as it did.

## Saving

- A save goes to a temporary file, is flushed, and then replaces the old one.
- `save_project(..., base_revision=n)` refuses with `StaleProjectError` when the file is no longer at `n`. The autosave compares
  the file's content instead, so it also stops for an edit made by hand, which leaves `revision` alone.
- The journal keeps the last 5 to 10 saves, each with its digest. A damaged project file is read from the last undamaged one.
- When file and journal are equally new, the file wins, so an edit by hand stays.
- Two programs saving in the same instant are not serialised.

## Media that moved

The relative path is tried first, then the full one; a file counts only if its SHA-256 is the saved one. A reference without a digest (old
files) is not followed out of the project folder to a file that is not the one it names. Tell a project where a file went with:

```
python run.py --project FILE --relink NEW_PATH
```

Only identical content is accepted, whatever its name. Repeat `--relink` for more files. There is no button for this in the page yet.

## Command line (from `app/`)

| Command | Does |
|---|---|
| `run.py --project FILE --render [--output PATH]` | renders what the file says, also after an edit |
| `run.py --resume ID` | continues an interrupted job or project |
| `run.py --project FILE --export-fcpxml OUT` / `--export-edl OUT` `[--scene-detect]` | cut list for an editor |
| `run.py --project FILE --relink PATH` | see above |

Rendering and exporting need the accepted terms and the project's own permission (`--consent-attested` states it). Exit code 2 is a refusal, with the reason.

## Timeline export

Rate, size, length and sound come from the clip itself; 23.976, 29.97 and 59.94 are written as exact fractions of 1001. If the rate cannot be read there is no
export. Timecode is non-drop-frame and labelled so. Curves, keyframes, ramps, mask parameters and scene overrides have no place in a cut list: the
command names the ones it left out. The exports were checked as text, not opened in an editor.
