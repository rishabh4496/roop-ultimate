"""Headless execution for portable ``.roop`` sessions."""

from __future__ import annotations

import copy
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import project_checkpoint
from roop import nle_interchange, project_io
from roop.degrade import swallowed as _swallowed


def _safe_id(document: dict, project_path: str) -> str:
    raw = str(document.get("id") or Path(project_path).stem)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._")
    return safe or "roop_project"


def _checkpoint_from_project(document: dict, project_path: str, cfg: Any) -> dict:
    """Build the existing runtime checkpoint shape from a standalone .roop file."""
    inputs = project_io.to_checkpoint_payload(document, project_path)
    source_items = []
    for item in inputs["sources"]:
        path = item.get("path") or ""
        if not os.path.isfile(path):
            raise FileNotFoundError(f"source media is missing: {path}")
        identity = project_checkpoint.file_identity(path)
        identity.update({k: item[k] for k in ("id", "source_id") if k in item})
        source_items.append(identity)
    target_path = inputs["target"].get("path") or ""
    if not os.path.isfile(target_path):
        raise FileNotFoundError(f"target media is missing: {target_path}")
    target = project_checkpoint.file_identity(target_path)
    target.update({k: inputs["target"][k] for k in ("id", "target_media_id") if k in inputs["target"]})
    face_bank = document.get("face_bank") or {}
    context = {
        "face_mapping": copy.deepcopy(face_bank.get("target_to_source") or {}),
        **copy.deepcopy(face_bank.get("selection") or {}),
        "target_media_id": target.get("target_media_id"),
        "target_person_source_mapping": copy.deepcopy(face_bank.get("target_to_source") or {}),
        "target_person_names": copy.deepcopy(face_bank.get("target_person_names") or {}),
        "clusters": copy.deepcopy(face_bank.get("clusters") or []),
        "target_person_ids": copy.deepcopy(face_bank.get("target_person_ids") or []),
        "target_reference_face_ids": copy.deepcopy(face_bank.get("target_reference_face_ids") or []),
    }
    output = copy.deepcopy(document.get("render") or {})
    output.setdefault("directory", os.path.dirname(os.path.abspath(project_path)))
    payload = copy.deepcopy(inputs.get("settings") or {})
    project_id = _safe_id(document, project_path)
    record = {
        "schema_version": project_checkpoint.PROJECT_SCHEMA_VERSION,
        "id": project_id,
        "job_id": None,
        "name": document.get("name") or Path(project_path).stem,
        "state": "PROCESSING",
        "created_at": document.get("created_at", time.time()),
        "updated_at": time.time(),
        "application": {"compatibility": dict(project_checkpoint.COMPATIBILITY), "version": "headless"},
        "inputs": {
            "sources": source_items,
            "target": target,
            "frame_start": inputs["frame_start"],
            "frame_end": inputs["frame_end"],
            "target_faces": copy.deepcopy(face_bank.get("embeddings") or []),
            "target_context": context,
        },
        "settings": {"payload": payload, "fingerprint": project_checkpoint.fingerprint(payload)},
        "runtime": project_checkpoint.runtime_identity(payload, cfg),
        "output": output,
        "checkpoint": {"sequence": 0, "safe_frame": inputs["frame_start"], "next_frame": inputs["frame_start"], "segments": []},
        "partial_output": {"files": [], "integrity": "unknown"},
        "error": "",
    }
    record["timeline"] = copy.deepcopy(document.get("timeline") or {})
    record["automation"] = copy.deepcopy(document.get("automation") or {})
    # The file's progress counts only for the picture it was made for: an edited file starts over.
    plan = document.get("plan") or {}
    if (document.get("checkpoint") or {}).get("segments") and plan.get("hash") == project_checkpoint.render_plan(record).plan_hash:
        record.update(checkpoint=copy.deepcopy(document["checkpoint"]), plan=copy.deepcopy(plan))
    return record


def _follow_moved_files(record: dict, candidate: dict) -> dict:
    """Take the paths the project file resolves to, where the content is the one the record approved."""
    ours, theirs = record.get("inputs") or {}, candidate["inputs"]
    pairs = [*zip(ours.get("sources") or [], theirs["sources"]), (ours.get("target") or {}, theirs["target"])]
    moved = [(old, new) for old, new in pairs
             if old.get("sha256") and old["sha256"] == new["sha256"] and old.get("path") != new["path"]]
    for old, new in moved:
        old.update({key: new[key] for key in ("path", "name", "size", "mtime_ns")})
    if moved:
        project_checkpoint.save(record)
    return record


def _use_project_file(record: dict, candidate: dict, document: dict, operation: str) -> tuple[dict, list[str]]:
    """Render what the file says. Returns the record to use, and what stops a resume.

    The saved checkpoint used to win whenever its id existed, so an edited file rendered its old settings."""
    context = candidate["inputs"]["target_context"]
    if "selection" not in (document.get("face_bank") or {}):          # written before the file carried it
        context = {**((record.get("inputs") or {}).get("target_context") or {}), **context}
    asked = {**candidate, "runtime": record.get("runtime") or candidate["runtime"],
             "inputs": {**candidate["inputs"], "target_context": context}}     # bind_plan compares the machine
    changed = project_checkpoint.plan_changes(project_checkpoint.render_plan(record),
                                              project_checkpoint.render_plan(asked))
    if not changed or operation == "resume":
        return record, changed
    asked.update(consent_records=copy.deepcopy(record.get("consent_records") or []), runtime=candidate["runtime"])
    if (record.get("checkpoint") or {}).get("segments"):
        print(f"[Project] {', '.join(changed)} changed since the last run: rendering from the start.", flush=True)
    return project_checkpoint.save(asked), []


def _ensure_checkpoint(document: dict, project_path: str, cfg: Any) -> dict:
    project_id = _safe_id(document, project_path)
    try:
        record = project_checkpoint.load(project_id)
        return record
    except (OSError, ValueError, KeyError):
        record = _checkpoint_from_project(document, project_path, cfg)
        project_checkpoint.save(record)
        return record


def _apply_output_override(record: dict, output: str | None) -> None:
    if not output:
        return
    requested = os.path.abspath(os.path.expanduser(output))
    suffix = os.path.splitext(requested)[1]
    is_file = bool(suffix) and not os.path.isdir(requested)
    directory = os.path.dirname(requested) if is_file else requested
    os.makedirs(directory, exist_ok=True)
    saved_output = record.setdefault("output", {})
    saved_output["directory"] = directory
    if is_file:
        saved_output["filename"] = os.path.basename(requested)
    else:
        saved_output.pop("filename", None)
    project_checkpoint.save(record)


def core_argv_for_resume(argv: list[str], project_path: str) -> list[str]:
    """Replace run.py's resume selector with the project flags core reparses."""
    forwarded = [argv[0]]
    skip_resume_value = False
    for argument in argv[1:]:
        if skip_resume_value:
            skip_resume_value = False
        elif argument == "--resume":
            skip_resume_value = True
        elif not argument.startswith("--resume="):
            forwarded.append(argument)
    return forwarded + ["--project", project_path, "--render", "--resume-project"]


def _finalize_project_inputs(record: dict) -> tuple[dict | None, list[str]]:
    try:
        changed = project_checkpoint.finalize_inputs(record["id"])
        if changed:
            return None, changed
        return project_checkpoint.load(record["id"]), []
    except Exception as exc:
        _swallowed("roop/project_render.py:_finalize_project_inputs", exc, "returning unverified inputs error", strict=False)
        return None, [f"project inputs could not be verified: {exc}"]


def _same_consent_scope(api: Any, record: dict, candidate: dict) -> bool:
    if record.get("id") != candidate.get("id"):
        return False
    stored, stored_error = api._project_consent_scopes(record)
    proposed, proposed_error = api._project_consent_scopes(candidate)
    def key(scopes):
        return sorted((item["subject_id"], item["target_id"],
                       tuple(sorted(item["source_mapping"].items())), item["input_sha256"])
                      for item in scopes)
    return not stored_error and not proposed_error and key(stored) == key(proposed)


def _authorized(document: dict, project_path: str, cfg: Any, operation: str,
                consent_attested: bool) -> tuple[dict, dict]:
    """(stored record, what the file asks for) of a project that may do `operation`; PermissionError otherwise."""
    import api
    if api._terms_refusal() is not None:
        raise PermissionError(f"accept the current intended-use terms before a project {operation}")
    record = _ensure_checkpoint(document, project_path, cfg)
    candidate = _checkpoint_from_project(document, project_path, cfg)
    record, changed = _finalize_project_inputs(_follow_moved_files(record, candidate))
    if changed:
        raise PermissionError("project inputs changed or could not be verified: "
                              + "; ".join(changed))
    if not _same_consent_scope(api, record, candidate):
        raise PermissionError("portable project inputs do not match the authorized project scope")
    allowed, reason = api._authorize_project_consent(
        record["id"], {"consent_attested": True} if consent_attested else {}, operation)
    if not allowed:
        raise PermissionError("project-specific authorization required: " + reason)
    return record, candidate


def authorize_split(document: dict, project_path: str, cfg: Any, *, consent_attested: bool = False) -> tuple[dict, str]:
    """(record, digest of everything that decides the picture) of a project about to be rendered in chunks."""
    import api
    record, candidate = _authorized(document, project_path, cfg, "render", consent_attested)
    plan = project_checkpoint.render_plan(candidate).plan_hash
    return record, project_checkpoint.fingerprint({"plan": plan, "app": api._get_git_version()})


def authorize_chunk(parent: dict, chunk_path: str, cfg: Any) -> None:
    """Give one chunk its project's permission: the same people and faces, no later end date, only to render."""
    import api
    from datetime import datetime, timezone
    from roop import consent_record
    allowed, reason = api._authorize_project_consent(parent["id"], {}, "render")      # withdrawn or expired since?
    if not allowed:
        raise PermissionError("project-specific authorization required: " + reason)
    stored = project_checkpoint.load(parent["id"])
    chunk = _checkpoint_from_project(project_io.load_project(chunk_path, recover=False), chunk_path, cfg)
    ours, problem = api._project_consent_scopes(stored)
    theirs, chunk_problem = api._project_consent_scopes(chunk)

    def who(scopes):
        return sorted((s["subject_id"], s["target_id"], tuple(sorted(s["source_mapping"].items()))) for s in scopes)

    def faces(record):
        return sorted((s.get("source_id") or "", s["sha256"]) for s in record["inputs"]["sources"])
    if problem or chunk_problem or who(ours) != who(theirs) or faces(stored) != faces(chunk):
        raise PermissionError("a chunk does not match the people and faces its project may use")
    now = datetime.now(timezone.utc).isoformat()
    for approved, scope in zip(sorted(ours, key=lambda s: s["subject_id"]), sorted(theirs, key=lambda s: s["subject_id"])):
        until = next(r["expires_at"] for r in reversed(stored["consent_records"]) if consent_record.check_job_start(
            r, project_id=stored["id"], target_id=approved["target_id"], subject_id=approved["subject_id"],
            source_mapping=approved["source_mapping"], operation="render", terms_version=api._intended_use.terms_version(),
            input_sha256=approved["input_sha256"], now=now)[0])
        chunk.setdefault("consent_records", []).append(consent_record.create_record(
            project_id=chunk["id"], subject_id=scope["subject_id"], target_ids=[scope["target_id"]],
            source_mapping=scope["source_mapping"], input_sha256=scope["input_sha256"], operations=["render"],
            terms_version=api._intended_use.terms_version(), granted_at=now, expires_at=until))
    project_checkpoint.save(chunk)


def export_project(project_path: str, *, fcpxml: str | None = None, edl: str | None = None,
                   detect_cuts: bool = False, cfg: Any = None,
                   consent_attested: bool = False) -> list[str]:
    import api
    document = project_io.load_project(project_path, recover=False)
    if cfg is None:
        from settings import Settings
        cfg = Settings("config.yaml")
    record, candidate = _authorized(document, project_path, cfg, "export", consent_attested)
    document = project_io.recover_project(project_path, document, persist=False)
    candidate = _checkpoint_from_project(document, project_path, cfg)
    if not _same_consent_scope(api, record, candidate):
        raise PermissionError("recovered project inputs do not match the authorized project scope")
    record, changed = _finalize_project_inputs(record)
    if changed:
        raise PermissionError("project inputs changed or could not be verified: "
                              + "; ".join(changed))
    target = project_io.resolve_media((document.get("media") or {}).get("target") or {}, project_path)
    cuts = None
    if detect_cuts:
        cuts = nle_interchange.detect_scene_cuts(target)
        document.setdefault("timeline", {})["scene_cuts"] = cuts
        document = project_io.save_project(project_path, document, base_revision=document.get("revision") or 0)
    document = nle_interchange.with_media_facts(document, target)
    lost = nle_interchange.not_carried(document)
    if lost:
        print("[Project] not in the exported timeline: " + ", ".join(lost), file=sys.stderr)
    generated = []
    if fcpxml:
        generated.append(nle_interchange.export_fcpxml(document, project_path, fcpxml, scene_cuts=cuts))
    if edl:
        generated.extend(nle_interchange.export_resolve_edl(document, project_path, edl, scene_cuts=cuts))
    return generated


def _render_project_with_lease(project_path: str, *, output: str | None = None, cfg: Any = None,
                               consent_attested: bool = False, operation: str = "render",
                               runtime_lease=None) -> int:
    """Load a project into the normal API renderer and wait for completion."""
    # Refuse before project recovery, model runtime initialization, or output
    # globals change. The HTTP worker keeps its own gate as a second boundary.
    import api
    refused = api._terms_refusal()
    if refused is not None:
        print("project render refused: accept the current intended-use terms before rendering",
              file=sys.stderr)
        return 2

    saved_resume = operation == "resume" and not os.path.isfile(project_path)
    if saved_resume:
        try:
            record = project_checkpoint.load(project_path)
        except Exception as exc:
            print(f"project resume refused: could not load checkpoint: {exc}", file=sys.stderr)
            return 2
        document = None
    else:
        document = project_io.load_project(project_path, recover=False)
        record = None
    if cfg is None:
        from settings import Settings
        cfg = Settings("config.yaml")
    if not saved_resume:
        record = _ensure_checkpoint(document, project_path, cfg)
        candidate = _checkpoint_from_project(document, project_path, cfg)
        record = _follow_moved_files(record, candidate)
    else:
        candidate = record
    record, changed = _finalize_project_inputs(record)
    if changed:
        print("project render refused: project inputs changed or could not be verified: "
              + "; ".join(changed), file=sys.stderr)
        return 2
    if not saved_resume and not _same_consent_scope(api, record, candidate):
        print("project render refused: portable project inputs do not match the authorized project scope",
              file=sys.stderr)
        return 2
    allowed, reason = api._authorize_project_consent(
        record["id"], {"consent_attested": True} if consent_attested else {}, operation)
    if not allowed:
        print(f"project {operation} refused: project-specific authorization required: " + reason,
              file=sys.stderr)
        return 2

    if not saved_resume:
        document = project_io.recover_project(project_path, document, persist=False)
        candidate = _checkpoint_from_project(document, project_path, cfg)
        if not _same_consent_scope(api, record, candidate):
            print("project render refused: recovered inputs do not match the authorized project scope",
                  file=sys.stderr)
            return 2
        record, changed = _use_project_file(record, candidate, document, operation)
        if changed:
            print(f"project resume refused: {', '.join(changed)} changed since the finished part was rendered; "
                  "use --render to start over", file=sys.stderr)
            return 2
        record, changed = _finalize_project_inputs(record)
        if changed:
            print("project render refused: project inputs changed or could not be verified: "
                  + "; ".join(changed), file=sys.stderr)
            return 2

    checkpoint_data = record.get("checkpoint") or {}
    segments = list(checkpoint_data.get("segments") or [])
    output_directory = (record.get("output") or {}).get("directory") or project_checkpoint.PROJECTS_DIR
    from roop.journal import verify_and_recover_segments
    verified, _, discarded = verify_and_recover_segments(
        output_directory, segments, discard_truncated_tail=True)
    if discarded:
        checkpoint_data["segments"] = verified
        record["checkpoint"] = checkpoint_data
        project_checkpoint.save(record)
        print(f"[Resume] Verified with ffprobe: discarded {len(discarded)} truncated tail file(s).",
              flush=True)
    _apply_output_override(record, output)

    # Core has completed provider admission before this function is called.
    # Reuse the exact project loader and worker used by the React Resume button.
    import routes_projects
    import roop.globals as globals_
    from roop.startup_state_machine import (
        StartupPhase, execute_model_runtime_init, get_startup_state_machine)

    # `roop.globals.execution_providers` is set by this phase, which ui/main.py runs
    # for the UI backend and a headless render never reaches. Without it the module
    # default (CUDA, fp32) stays in force: measured 2026-10-04, the swapper ran on
    # CUDA, Restore Ultra's graph then failed on every frame ("cuDNN frontend ...
    # /encoder/downsample/conv_3"), each failure wrote the ORIGINAL frame, and the
    # render still ended "Done" at an impressive fps.
    get_startup_state_machine().execute_phase(
        StartupPhase.MODEL_RUNTIME_INIT, execute_model_runtime_init, cfg)

    record, changed = _finalize_project_inputs(record)
    if changed:
        print("project render refused: project inputs changed or could not be verified: "
              + "; ".join(changed), file=sys.stderr)
        return 2
    allowed, reason = api._authorize_project_consent(record["id"], {}, operation)
    if not allowed:
        print(f"project {operation} refused: project-specific authorization required: " + reason,
              file=sys.stderr)
        return 2

    routes_projects._load_into_runtime(record)
    output_directory = (record.get("output") or {}).get("directory")
    globals_.output_path = output_directory or globals_.output_path
    globals_._project_output_file = (record.get("output") or {}).get("filename") or None
    payload = dict((record.get("settings") or {}).get("payload") or {})
    payload.pop("consent_attested", None)
    payload["_consent_operation"] = operation
    response = api._start_existing_project(
        record["id"], payload, output_directory=output_directory,
        runtime_lease=runtime_lease)
    if not isinstance(response, dict) or response.get("status") != "started":
        print(f"[Project] could not start render: {response}", file=sys.stderr)
        return 2

    while api._progress.get("processing"):
        progress = float(api._progress.get("progress", 0.0) or 0.0) * 100.0
        desc = str(api._progress.get("desc") or "")
        print(f"[Project] {progress:6.2f}% {desc}", flush=True)
        time.sleep(2.0)
    if api._progress.get("error"):
        print(f"[Project] render failed: {api._progress['error']}", file=sys.stderr)
        return 1
    if (getattr(api, "_stop_requested", None) or {}).get("flag"):
        print("[Project] stopped before the render was finished", file=sys.stderr)
        return 1
    return 0


def render_project(project_path: str, *, output: str | None = None, cfg: Any = None,
                   consent_attested: bool = False, operation: str = "render") -> int:
    """Fence project recovery/runtime initialization through worker completion."""
    from update_lock import render_lease
    try:
        runtime_lease = render_lease()
    except Exception as exc:
        print(f"project render refused: updater state could not be verified: {exc}", file=sys.stderr)
        return 2
    if runtime_lease is None:
        print("project render refused: update transaction is active or awaiting recovery",
              file=sys.stderr)
        return 2
    try:
        return _render_project_with_lease(
            project_path, output=output, cfg=cfg, consent_attested=consent_attested,
            operation=operation, runtime_lease=runtime_lease)
    finally:
        # The worker may already have released this same lease on completion;
        # ActivityLease.release() is idempotent and also cleans up refusals.
        runtime_lease.release()


def run_project_cli(args: Any, cfg: Any) -> int:
    """`--project`: a missing, damaged or changed file is a message and exit code 2, not a traceback."""
    try:
        return _run_project_cli(args, cfg)
    except (OSError, ValueError) as exc:
        print(f"project refused: {exc}", file=sys.stderr)
        return 2


def _run_project_cli(args: Any, cfg: Any) -> int:
    resume_project = bool(getattr(args, "resume_project", False))
    project_path = str(args.project) if resume_project else os.path.abspath(
        os.path.expanduser(str(args.project)))
    if resume_project:
        try:
            project_path = str(project_checkpoint.load(project_path)["id"])
        except Exception as exc:
            print(f"project resume refused: could not load checkpoint: {exc}", file=sys.stderr)
            return 2
    elif not os.path.isfile(project_path):
        print(f"project file not found: {project_path}", file=sys.stderr)
        return 2
    if getattr(args, "relink", None):
        for name in project_io.relink_media(project_path, args.relink):
            print(f"[Project] found {name}")
    if getattr(args, "export_fcpxml", None) or getattr(args, "export_edl", None) or getattr(args, "scene_detect", False):
        try:
            generated = export_project(
                project_path, fcpxml=args.export_fcpxml, edl=args.export_edl,
                detect_cuts=args.scene_detect, cfg=cfg,
                consent_attested=getattr(args, "consent_attested", False))
        except PermissionError as exc:
            print(f"project export refused: {exc}", file=sys.stderr)
            return 2
        for path in generated:
            print(path)
        if not getattr(args, "render", False):
            return 0
    if getattr(args, "render", False):
        return render_project(project_path, output=args.output, cfg=cfg,
                              consent_attested=getattr(args, "consent_attested", False),
                              operation=("resume" if resume_project else "render"))
    return 0


__all__ = ["core_argv_for_resume", "export_project", "render_project", "run_project_cli"]
