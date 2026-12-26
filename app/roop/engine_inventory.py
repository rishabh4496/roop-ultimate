"""Which models this machine can run, and why not. Reads names, paths and sizes; loads nothing."""
from __future__ import annotations

import os
from typing import Any, Mapping

_FILE_KEYS = ("file", "converter_file", "recognizer_file", "id_adapter_file")
_MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, "models"))


def required_files(key: str, table: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Every model file `key` loads, its second network included."""
    spec = table[key]
    files = [spec[k] for k in _FILE_KEYS if spec.get(k)]
    if spec.get("secondary"):
        files += required_files(spec["secondary"], table)
    return list(dict.fromkeys(files))


def _file_state(name: str, records: Mapping[str, Mapping[str, Any]],
                approvals: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    from roop import artifact_registry

    path, relative = os.path.join(_MODELS_DIR, name), os.path.normcase(f"app/models/{name}")
    record = next((r for r in records.values() if os.path.normcase(r.get("path") or "") == relative), {})
    owner = approvals.get(relative)
    rights = ("STRICT_FREE" if artifact_registry.is_admitted_path(path)
              else "OWNER_LOCAL" if owner else record.get("disposition", "UNREGISTERED"))
    approved = rights in ("STRICT_FREE", "OWNER_LOCAL")
    size = owner["size"] if rights == "OWNER_LOCAL" else record.get("expected_size_bytes")
    if not os.path.isfile(path):
        state = "missing"
    elif not approved:
        state = "blocked"
    elif os.path.getsize(path) != size:
        state = "corrupt"
    else:
        state = "ready"
    return {"file": name, "state": state, "rights": rights,
            "sha256": owner["sha256"] if rights == "OWNER_LOCAL" else record.get("sha256")}


_REASONS = {"missing": "not installed", "blocked": "rights not approved", "corrupt": "wrong file size"}


# The files each choice in /api/meta loads, by the setting that selects it. No files = nothing to check.
# A RETIRED one left the menu; it stays here so that a saved project with it is still told what is missing.
RETIRED = {"GPEN 1024", "GPEN 2048"}
_GPEN, _XSEG, _PARSER = "GPEN-BFR-512.onnx", "xseg.onnx", "resnet18.onnx"
_SAM2 = "sam2.1_hiera_{}.pt"
CHOICES: dict[str, dict[str, tuple[str, ...]]] = {
    "selected_enhancer": {
        "None": (), "Codeformer": ("CodeFormer/CodeFormerv0.1.onnx",), "Codeformer (fp16)": ("CodeFormer/codeformer.fp16.onnx",),
        "DMDNet": ("DMDNet.pth", "buffalo_l/2d106det.onnx"), "GFPGAN": ("GFPGANv1.4.onnx",), "GPEN 256": ("gpen_bfr_256.onnx",),
        "GPEN 256 Pro": ("gpen_bfr_256.onnx",), "GPEN Realistic": (_GPEN,), "GPEN": (_GPEN,), "GPEN 1024": ("gpen_bfr_1024.onnx",),
        "GPEN 2048": ("gpen_bfr_2048.onnx",), "GPEN Ultimate": (_GPEN,), "Restoreformer++": ("restoreformer_plus_plus.onnx",),
        "Restore Ultra": ("restoreformer_plus_plus.onnx",), "UltraMax": ("CodeFormer/codeformer.fp16.onnx",),
        "VQFR v2": ("VQFRv2.onnx",),
    },
    "mask_engine": {
        "None": (), "DFL XSeg": (_XSEG,), "Face Parser (BiSeNet)": (_PARSER,),
        "RealityUX": (_XSEG, _PARSER), "Face Occluder": ("face_occluder.onnx",), "Face Occluder v3 (XSeg-3)": ("xseg_3.onnx",),
        "Segment Anything (MobileSAM)": ("mobilesam_encoder.onnx", "mobilesam_decoder.onnx"),
        "Segment Anything (FastSAM)": ("fastsam_s.onnx",),
    },
    "detector_engine": {
        "scrfd": ("buffalo_l/det_10g.onnx",), "yoloface": ("yoloface_8n.onnx",), "retinaface": ("retinaface_10g.onnx",),
        "retinaface_r50": ("retinaface_r50.onnx",), "retinaface_r50_gpu": ("retinaface_r50.onnx",),
        "yunet": ("face_detection_yunet_2023mar.onnx",),
    },
    "recognizer": {"default": ("buffalo_l/w600k_r50.onnx",), "adaface": ("adaface_ir101.onnx",)},
    "sam2_model_size": {size: (_SAM2.format(size),) for size in ("tiny", "small", "base_plus", "large")},
}
# Choices that cannot load whatever is on disk, with why.
UNLOADABLE = {"mask_engine": {"Clip2Seg": "its CLIP ViT-B/16 network has no approved file"}}
# Choices this list cannot answer for, with why. Never shown as ready.
UNCHECKED = {
    "selected_enhancer": {
        "Adaptive": "picks among the installed restorers, face by face",
        "KEEP (sidecar)": "runs as a separate program; without it faces are left unrestored",
        "OSDFace (sidecar)": "runs as a separate program; without it faces are left unrestored",
        "Tile Diffusion Synthesizer": "loads its own network; not checked here",
    },
    "mask_engine": {"Segment Anything 2 (tracked)": "depends on the SAM 2 size and an extra package"},
    "lipsync_model": {"wav2lip": "checked when a lip-sync render starts", "musetalk": "checked when a lip-sync render starts"},
}


def swap_engines(table: Mapping[str, Mapping[str, Any]] | None = None) -> list[dict[str, Any]]:
    """One entry per swap engine. "ready" = every file is installed and approved; the loader still hashes them."""
    if table is None:
        from roop.processors.FaceSwapInsightFace import SWAP_MODELS as table
    return _entries({key: required_files(key, table) for key in table})


def families() -> dict[str, list[dict[str, Any]]]:
    """The same entries for every other model choice, keyed by its setting; "unknown" = this list cannot tell."""
    known: dict[str, dict[str, Any]] = {}
    out = {setting: _entries({name: files for name, files in table.items() if name not in RETIRED}, known)
           for setting, table in CHOICES.items()}
    for state, table in (("unavailable", UNLOADABLE), ("unknown", UNCHECKED)):
        for setting, reasons in table.items():
            out.setdefault(setting, []).extend(
                {"name": name, "state": state, "reason": reason, "files": []} for name, reason in reasons.items())
    return out


def blocked_choices(settings: Mapping[str, Any]) -> list[dict[str, str]]:
    """The models `settings` selects that cannot run here: {setting, name, reason}."""
    entries = {"swap_model": swap_engines(), **families()}
    entries["mask_engine_2"] = entries["mask_engine"]
    return [{"setting": setting, "name": e["name"], "reason": e["reason"]}
            for setting, rows in entries.items() if setting != "sam2_model_size"
            for e in rows if e["state"] == "unavailable" and e["name"] == str(settings.get(setting) or "")]


def chosen_files(settings: Mapping[str, Any]) -> dict[str, str | None]:
    """The approved digest of every model file `settings` selects; None = not approved, so it cannot load."""
    rows = {"swap_model": swap_engines(), **families()}
    rows["mask_engine_2"] = rows["mask_engine"]
    return {f["file"]: f["sha256"] for setting, entries in rows.items()
            for e in entries if e["name"] == str(settings.get(setting) or "") for f in e["files"]}


def _entries(table: Mapping[str, Any], known: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    from roop import artifact_registry
    try:
        records = artifact_registry.load_registry()
    except artifact_registry.RegistryError:
        records = {}                                   # nothing is approved without it
    # Read directly: owner_local_entry_for_path() would log each file as "in use".
    approvals = {os.path.normcase(e["path"]): e for e in artifact_registry._owner_local_entries().values()}
    known = {} if known is None else known
    engines = []
    for key, names in table.items():
        files = []
        for name in names:
            if name not in known:
                known[name] = _file_state(name, records, approvals)
            files.append(known[name])
        bad = [f for f in files if f["state"] != "ready"]
        engines.append({"name": key, "state": "unavailable" if bad else "ready",
                        "reason": "; ".join(f"{f['file']}: {_REASONS[f['state']]}" for f in bad), "files": files})
    return engines


def inventory() -> dict[str, Any]:
    """The read-only document behind GET /api/models/engines."""
    import roop.globals
    from roop.engine3d.capabilities import CapabilityRegistry, bridge_capability
    from roop.model_lifecycle import get_model_lifecycle_records

    bridge = bridge_capability(bool(getattr(getattr(roop.globals, "CFG", None), "engine3d_bridge_enabled", False)))
    return {
        "contract": "roop-engine-inventory", "version": 1,
        "swap_engines": swap_engines(),
        "families": families(),
        # Every load since the app started, with the provider it really got. Not "loaded now".
        "load_history": [{"model": r.model, "provider": r.provider, "precision": r.precision}
                         for r in get_model_lifecycle_records() if r.model.startswith("faceswap:")],
        "optional_engines": [{"name": s.name, "media_kind": s.media_kind, "state": s.status,
                              "license_status": s.license_status, "reason": s.reason}
                             for s in CapabilityRegistry().slots.values()],
        "geometry_bridge": {"requested": bridge.requested, "active": bridge.active,
                            "engine": bridge.engine, "reason": bridge.reason},
    }
