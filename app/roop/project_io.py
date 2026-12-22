"""Portable ``.roop`` project persistence for desktop and headless workflows.

The runtime checkpoint remains the fast recovery record used by the renderer.  A
``.roop`` file is the user-facing, portable session document: it keeps media
references, face-bank data, automation, timeline metadata, and render settings
in one compact JSON file, while a sibling ``.journal`` stores append-only
crash-recovery snapshots.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping

from roop.degrade import swallowed
from roop.model_integrity import sha256_file
from roop.render_plan import PROJECT_VERSION, migrate_project

PROJECT_FORMAT = "roop-session"
AUTOSAVE_SECONDS = 120.0
JOURNAL_SNAPSHOTS = 5            # kept when the journal is trimmed; it is trimmed at twice this
SUPPORTED_REQUIREMENTS = frozenset()   # features a file may list under "requires"; an unknown one refuses the file
_AUDIO_KEYS = ("override_audio_path", "lipsync_audio_path")
_CONTEXT_KEYS = ("face_mapping", "target_face_names", "selected_target_face_index", "selected_target_person_id",
                 "selected_reference_face_id", "target_selected_source_id")
_SAVE_LOCK = threading.RLock()   # shortcut: one process; two programs saving at the same instant are not serialised


class StaleProjectError(ValueError):
    """The project file was saved by someone else since the caller read it."""


def _json_default(value: Any):
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=_json_default)


def _atomic_write(path: str, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    _replace_text(destination, json.dumps(value, ensure_ascii=False, indent=2, default=_json_default) + "\n")


def _replace_text(destination: Path, text: str) -> None:
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        for delay in (0.02, 0.05, 0.1, 0.2, 0.4, None):      # Windows: a virus scanner may hold the file for a moment
            try:
                os.replace(str(temporary), str(destination))
                break
            except PermissionError:
                if delay is None:
                    raise
                time.sleep(delay)
    finally:
        temporary.unlink(missing_ok=True)


def _relative_path(path: str, project_path: str) -> str:
    try:
        return os.path.relpath(os.path.abspath(path), os.path.dirname(os.path.abspath(project_path)))
    except (TypeError, ValueError):
        return str(path)


class MediaMismatchError(ValueError):
    """A referenced media file is missing or no longer matches the content hash saved with the project."""


def media_reference(path: str, project_path: str, *, kind: str = "media", asset_id: str | None = None,
                    sha256: str | None = None) -> dict:
    """`sha256` is a digest the caller already has ("" = not known yet); None reads the file."""
    absolute = os.path.abspath(os.path.expanduser(str(path)))
    reference = {
        "id": asset_id or uuid.uuid4().hex[:12],
        "kind": kind,
        "absolute_path": absolute,
        "relative_path": _relative_path(absolute, project_path),
        "name": os.path.basename(absolute),
    }
    if sha256 is None and os.path.isfile(absolute):
        sha256 = sha256_file(absolute)
    if sha256:
        reference["sha256"] = sha256
    return reference


def resolve_media(reference: Mapping[str, Any], project_path: str) -> str:
    """Resolve a portable media reference, preferring a valid relative path.

    A reference saved with a content hash resolves only to a file whose bytes still match it, so a lost or
    replaced clip stops the render instead of being read silently. A reference without a hash (older projects)
    may not leave the project folder by its relative path for a file that is not the one it names: after the
    project moved, that path can lead to somebody else's clip.
    """
    relative = str(reference.get("relative_path") or "")
    absolute = os.path.abspath(os.path.expanduser(str(reference.get("absolute_path") or "")))
    candidates = [os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(project_path)), relative))] if relative else []
    candidates.append(absolute)
    digest = reference.get("sha256")
    if not digest:
        if relative and os.path.exists(candidates[0]):
            folder = os.path.dirname(os.path.abspath(project_path))
            inside = os.path.normcase(candidates[0]).startswith(os.path.normcase(folder.rstrip(os.sep) + os.sep))
            if inside or os.path.normcase(candidates[0]) == os.path.normcase(absolute):
                return candidates[0]
            if not os.path.exists(absolute):
                raise MediaMismatchError(f"media '{reference.get('name') or os.path.basename(absolute)}' is missing; "
                                         "point the project at it again")
        return absolute
    for candidate in candidates:
        if os.path.isfile(candidate) and sha256_file(candidate).lower() == str(digest).lower():
            return candidate
    name = reference.get("name") or os.path.basename(absolute)
    raise MediaMismatchError(f"media '{name}' is missing or no longer matches the content hash saved with the project")


def _asset_from_checkpoint(item: Mapping[str, Any], project_path: str, kind: str) -> dict:
    path = item.get("path") or item.get("absolute_path") or ""
    asset = dict(item)
    if path:
        # The digest the render was approved with. Reading the clip again here cost seconds on the request
        # thread and at every autosave, and would have blessed a file that was replaced meanwhile.
        known = "" if item.get("sha256_pending") else item.get("sha256")
        asset.update(media_reference(path, project_path, kind=kind, sha256=known,
                                     asset_id=item.get("id") or item.get("source_id")))
        if not asset.get("sha256"):
            asset.pop("sha256", None)
        asset.pop("sha256_pending", None)
    return asset


def _audio_references(payload: Mapping[str, Any], project_path: str) -> dict:
    return {key: media_reference(payload[key], project_path, kind="audio")
            for key in _AUDIO_KEYS if payload.get(key) and os.path.isfile(str(payload[key]))}


def _with_ultramax_defaults(settings: Mapping[str, Any] | None) -> dict:
    from roop import render_policy
    data = copy.deepcopy(dict(settings or {}))
    defaults = render_policy.ultramax_realism_settings(data)
    for k, v in defaults.items():
        if k not in data or data[k] is None:
            data[k] = v
    return data


def _json_list(value):
    """A tool list as the swap payload carries it (a list, or its JSON text)."""
    if isinstance(value, str):
        try:
            value = json.loads(value or "[]")
        except ValueError:
            return []
    return copy.deepcopy(value) if isinstance(value, list) else []


def clip_tool_state(payload: Mapping[str, Any], automation: Mapping[str, Any],
                    timeline: Mapping[str, Any]) -> dict:
    """What the Studio holds per clip: zones, pins, scene overrides, curves, markers, audio choice."""
    payload = payload or {}
    carried = payload.get("clip_timeline") if isinstance(payload.get("clip_timeline"), Mapping) else {}
    audio = {key: payload.get(key) for key in
             ("override_audio_path", "audio_offset_ms", "mouth_custody_mode", "lipsync_audio_path")
             if payload.get(key) is not None}
    return {
        "roto": _json_list(payload.get("roto_polygons")),
        "pins": _json_list(payload.get("identity_pins")),
        "overrides": copy.deepcopy((automation or {}).get("scene_overrides") or carried.get("overrides") or []),
        "curves": copy.deepcopy((automation or {}).get("curves") or carried.get("curves") or {}),
        "markers": list((timeline or {}).get("markers") or carried.get("markers") or []),
        "audio": audio,
    }


def from_checkpoint(record: Mapping[str, Any], project_path: str, *, name: str | None = None) -> dict:
    """Convert the runtime checkpoint into a portable user-facing project."""
    inputs = record.get("inputs") or {}
    context = inputs.get("target_context") or {}
    sources = [_asset_from_checkpoint(item, project_path, "source") for item in inputs.get("sources") or []]
    target = inputs.get("target") or {}
    target_asset = _asset_from_checkpoint(target, project_path, "target")
    payload = _with_ultramax_defaults((record.get("settings") or {}).get("payload") or {})
    timeline = {
        "frame_start": int(inputs.get("frame_start", 0) or 0),
        "frame_end": int(inputs.get("frame_end", 0) or 0),
        "fps": payload.get("fps") or payload.get("frame_rate") or None,
        "scene_cuts": list((record.get("timeline") or {}).get("scene_cuts") or []),
        "markers": list((record.get("timeline") or {}).get("markers") or []),
        "face_segments": list((record.get("timeline") or {}).get("face_segments") or []),
    }
    automation = record.get("automation") or {}
    tools = clip_tool_state(payload, automation, record.get("timeline") or {})
    timeline["roto_polygons"] = tools["roto"]
    timeline["audio"] = tools["audio"]
    mask_parameters = automation.get("mask_parameters") or []
    if not isinstance(mask_parameters, (dict, list)):
        mask_parameters = [mask_parameters]
    return {
        "format": PROJECT_FORMAT,
        "project_version": PROJECT_VERSION,
        "id": str(record.get("id") or uuid.uuid4().hex[:16]),
        "name": name or record.get("name") or target_asset.get("name") or "Untitled Roop Project",
        "created_at": float(record.get("created_at") or time.time()),
        "updated_at": float(record.get("updated_at") or time.time()),
        "media": {"sources": sources, "target": target_asset, "audio": _audio_references(payload, project_path)},
        "face_bank": {
            "embeddings": list(inputs.get("target_faces") or []),
            "clusters": list(context.get("clusters") or []),
            "target_to_source": context.get("target_person_source_mapping") or context.get("face_mapping") or {},
            "target_person_names": context.get("target_person_names") or {},
            "target_person_ids": list(context.get("target_person_ids") or []),
            "target_reference_face_ids": list(context.get("target_reference_face_ids") or []),
            "selection": {key: copy.deepcopy(context[key]) for key in _CONTEXT_KEYS if key in context},
        },
        "automation": {
            "keyframes": list(automation.get("keyframes") or []),
            "in_out": {"in": timeline["frame_start"], "out": timeline["frame_end"]},
            "fidelity_ramps": list(automation.get("fidelity_ramps") or []),
            "mask_parameters": copy.deepcopy(mask_parameters),
            "scene_overrides": tools["overrides"],
            "curves": tools["curves"],
            "identity_pins": tools["pins"],
            "identity_blend": copy.deepcopy(payload.get("identity_blend")),
        },
        "timeline": timeline,
        "settings": payload,
        "render": copy.deepcopy(record.get("output") or {}),
        "checkpoint": copy.deepcopy(record.get("checkpoint") or {}),
        "plan": copy.deepcopy(record.get("plan") or {}),
        "runtime": copy.deepcopy(record.get("runtime") or {}),
        "source_checkpoint": str(record.get("id") or ""),
    }


def _same_path(one: Any, two: Any) -> bool:
    return os.path.normcase(os.path.abspath(str(one))) == os.path.normcase(os.path.abspath(str(two)))


def _references(document: Mapping[str, Any]) -> list[dict]:
    media = document.get("media") or {}
    return [*(media.get("sources") or []), media.get("target") or {}, *(media.get("audio") or {}).values()]


def relink_media(path: str, files: list[str]) -> list[str]:
    """Point the project at `files` where their bytes are the saved ones. Returns the names relinked.

    Refuses a file that is none of the project's media: the content, never the name, decides."""
    document = load_project(path)
    settings, names = document.get("settings") or {}, []
    for file in files:
        digest = sha256_file(file).lower()
        matches = [ref for ref in _references(document) if str(ref.get("sha256") or "").lower() == digest]
        if not matches:
            raise MediaMismatchError(f"'{os.path.basename(file)}' is not a file this project was saved with")
        for ref in matches:
            names.append(str(ref.get("name") or ""))
            for key in _AUDIO_KEYS:
                if settings.get(key) and _same_path(settings[key], ref.get("absolute_path")):
                    settings[key] = os.path.abspath(file)
            ref.update(media_reference(file, path, kind=ref.get("kind") or "media", asset_id=ref.get("id"),
                                       sha256=ref["sha256"]), name=ref.get("name") or os.path.basename(file))
            if "path" in ref:
                ref["path"] = ref["absolute_path"]
    save_project(path, document, base_revision=document.get("revision"))
    return names


def to_checkpoint_payload(document: Mapping[str, Any], project_path: str) -> dict:
    """Return the settings/input subset needed by the existing runtime loader."""
    media = document.get("media") or {}
    target = dict(media.get("target") or {})
    target_path = resolve_media(target, project_path)
    target["path"] = target_path
    sources = []
    for source in media.get("sources") or []:
        item = dict(source)
        item["path"] = resolve_media(item, project_path)
        sources.append(item)
    settings = _with_ultramax_defaults(document.get("settings") or {})
    for key, reference in (media.get("audio") or {}).items():
        # A path typed into the settings since then wins over the saved reference.
        if key in _AUDIO_KEYS and settings.get(key) and _same_path(settings[key], reference.get("absolute_path")):
            settings[key] = resolve_media(reference, project_path)
    return {
        "id": document.get("id"),
        "name": document.get("name"),
        "settings": settings,
        "sources": sources,
        "target": target,
        "frame_start": int((document.get("timeline") or {}).get("frame_start", 0) or 0),
        "frame_end": int((document.get("timeline") or {}).get("frame_end", 0) or 0),
        "render": copy.deepcopy(document.get("render") or {}),
        "checkpoint": copy.deepcopy(document.get("checkpoint") or {}),
    }


def _revision(document: Any) -> int:
    value = document.get("revision") if isinstance(document, Mapping) else None
    return value if type(value) is int and value > 0 else 0


def _content(path: str) -> str:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except FileNotFoundError:
        return ""


def _revision_on_disk(path: str) -> int:
    try:
        with open(path, encoding="utf-8") as fh:
            return _revision(json.load(fh))
    except (OSError, ValueError):
        return 0                               # no file yet, or a damaged one that this save replaces


def save_project(path: str, document: Mapping[str, Any], *, journal: bool = True,
                 base_revision: int | None = None) -> dict:
    """Write the next revision. With `base_revision`, refuse if the file is no longer at that revision."""
    value = copy.deepcopy(dict(document))
    value["settings"] = _with_ultramax_defaults(value.get("settings") or {})
    value["format"] = PROJECT_FORMAT
    value["project_version"] = PROJECT_VERSION
    with _SAVE_LOCK:
        current = _revision_on_disk(path)
        if base_revision is not None and base_revision != current:
            raise StaleProjectError(f"the project file is at revision {current}, not {base_revision}: "
                                    "it was saved elsewhere since it was read")
        value["revision"] = current + 1
        value["updated_at"] = time.time()
        _atomic_write(path, value)
        if journal:
            append_journal(path, {"op": "snapshot", "updated_at": value["updated_at"], "project": value})
    return value


def _check_format(value: Any) -> dict:
    if not isinstance(value, dict) or value.get("format") != PROJECT_FORMAT:
        raise ValueError("not a .roop session file")
    try:
        version = int(value.get("project_version", 0))
    except (TypeError, ValueError):
        raise ValueError("invalid .roop project version") from None
    if version > PROJECT_VERSION:
        raise ValueError("project file was created by a newer application")
    requires = value.get("requires") or []
    unknown = sorted(set(map(str, requires)) - SUPPORTED_REQUIREMENTS) if isinstance(requires, list) else ["requires"]
    if unknown:
        raise ValueError("this project needs features this version does not have: " + ", ".join(unknown))
    return value


def load_project(path: str, *, recover: bool = True) -> dict:
    """Read a project. A damaged file is read from its last good journal snapshot, and only `recover` writes."""
    with open(path, "rb") as fh:
        raw = fh.read()
    try:
        value = json.loads(raw.decode("utf-8"))
    except ValueError:
        value = next(reversed(list(_snapshots(path))), None)
        if value is None:
            raise ValueError("the .roop file is damaged and its journal has no good snapshot") from None
        swallowed("project_io.load_project", ValueError("damaged project file"), "restored the last journal snapshot")
        if recover:
            _atomic_write(path, value)
    value = _check_format(value)
    if recover:
        value = _check_format(recover_project(path, value))
    if int(value.get("project_version", 0)) == 0:
        # A v0 file differs from v1 only by the missing stamp; stamp it so the migration path accepts it.
        value["project_version"] = 1
    value = migrate_project(value, PROJECT_VERSION)
    value["settings"] = _with_ultramax_defaults(value.get("settings") or {})
    return value


def journal_path(path: str) -> str:
    return str(Path(path).with_suffix(Path(path).suffix + ".journal"))


def append_journal(path: str, event: Mapping[str, Any]) -> None:
    destination = Path(journal_path(path))
    destination.parent.mkdir(parents=True, exist_ok=True)
    event = dict(event)
    if "project" in event:
        event["sha256"] = _digest(json.loads(_dump(event["project"])))
    with _SAVE_LOCK:
        text = destination.read_text(encoding="utf-8", errors="replace") if destination.is_file() else ""
        lines, torn = text.splitlines(), bool(text) and not text.endswith("\n")     # a crash mid-line
        if len(lines) >= 2 * JOURNAL_SNAPSHOTS:
            _replace_text(destination, "\n".join([*lines[1 - JOURNAL_SNAPSHOTS:], _dump(event)]) + "\n")
            return
        with destination.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write("\n" + _dump(event) + "\n" if torn else _dump(event) + "\n")
            fh.flush()
            os.fsync(fh.fileno())


def _digest(project: Any) -> str:
    return hashlib.sha256(_dump(project).encode("utf-8")).hexdigest()


def _snapshots(path: str):
    """The readable, undamaged snapshots of the journal, oldest first."""
    try:
        lines = Path(journal_path(path)).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return
    for line in lines:
        try:
            event = json.loads(line)
            project = event["project"]
            if (event.get("op") != "snapshot" or project.get("format") != PROJECT_FORMAT
                    or int(project.get("project_version", 0)) > PROJECT_VERSION
                    or event.get("sha256", _digest(project)) != _digest(project)):
                continue
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        project.setdefault("updated_at", event.get("updated_at"))
        yield {**project, "updated_at": event.get("updated_at") or project["updated_at"]}


def recover_project(path: str, document: Mapping[str, Any] | None = None, *, persist: bool = True) -> dict:
    """The newest of the document and its journal. A tie is the document: it may have been edited by hand."""
    current = copy.deepcopy(dict(document or load_project(path, recover=False)))

    def _stamp(value: Mapping[str, Any]) -> float:
        try:
            return float(value.get("updated_at") or 0)
        except (TypeError, ValueError, OverflowError):
            return 0.0

    def _newer(one: Mapping[str, Any], two: Mapping[str, Any]) -> bool:
        if _revision(one) and _revision(two):              # a clock can go back, a revision cannot
            return _revision(one) > _revision(two)
        return _stamp(one) > _stamp(two)

    latest = current
    for candidate in _snapshots(path):
        if candidate.get("id") == current.get("id") and _newer(candidate, latest):
            latest = candidate
    if latest is not current and persist:
        _atomic_write(path, latest)
    return latest


class AutosaveController:
    """Periodic autosave with a final synchronous snapshot on stop. Stops short of a file someone else saved since."""
    def __init__(self, path: str, supplier: Callable[[], Mapping[str, Any]], interval: float = AUTOSAVE_SECONDS):
        self.path = path
        self.supplier = supplier
        self.interval = max(1.0, float(interval))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_error: str = ""
        self._saved = _content(path)

    def start(self) -> "AutosaveController":
        if self._thread and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="roop-project-autosave", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self.save_now()
            except Exception as exc:  # autosave must not kill the render worker
                self.last_error = str(exc)
                # Keep the render alive, but make the degraded persistence path
                # visible to the shared fallback diagnostics.
                swallowed("project_io.autosave", exc, "periodic save failed")

    def save_now(self) -> dict:
        with _SAVE_LOCK:
            if _content(self.path) != self._saved:        # not the revision: an edit by hand leaves that alone
                raise StaleProjectError("the project file was changed since the last autosave; it was left as it is")
            value = save_project(self.path, self.supplier())
            self._saved = _content(self.path)
        self.last_error = ""
        return value

    def stop(self, *, save: bool = True) -> None:
        self._stop.set()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=min(5.0, self.interval + 1.0))
        if save:
            self.save_now()


__all__ = [
    "PROJECT_FORMAT", "PROJECT_VERSION", "AUTOSAVE_SECONDS", "JOURNAL_SNAPSHOTS", "AutosaveController",
    "StaleProjectError", "relink_media",
    "append_journal", "from_checkpoint", "journal_path", "load_project", "media_reference",
    "recover_project", "resolve_media", "save_project", "to_checkpoint_payload",
]
