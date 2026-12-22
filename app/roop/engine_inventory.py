"""Which swap engines this machine can run, and why not. Reads names, paths and sizes; loads nothing."""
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


def swap_engines(table: Mapping[str, Mapping[str, Any]] | None = None) -> list[dict[str, Any]]:
    """One entry per swap engine. "ready" = every file is installed and approved; the loader still hashes them."""
    if table is None:
        from roop.processors.FaceSwapInsightFace import SWAP_MODELS as table
    from roop import artifact_registry
    try:
        records = artifact_registry.load_registry()
    except artifact_registry.RegistryError:
        records = {}                                   # nothing is approved without it
    # Read directly: owner_local_entry_for_path() would log each file as "in use".
    approvals = {os.path.normcase(e["path"]): e for e in artifact_registry._owner_local_entries().values()}
    known: dict[str, dict[str, Any]] = {}
    engines = []
    for key in table:
        files = []
        for name in required_files(key, table):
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
        # Every load since the app started, with the provider it really got. Not "loaded now".
        "load_history": [{"model": r.model, "provider": r.provider, "precision": r.precision}
                         for r in get_model_lifecycle_records() if r.model.startswith("faceswap:")],
        "optional_engines": [{"name": s.name, "media_kind": s.media_kind, "state": s.status,
                              "license_status": s.license_status, "reason": s.reason}
                             for s in CapabilityRegistry().slots.values()],
        "geometry_bridge": {"requested": bridge.requested, "active": bridge.active,
                            "engine": bridge.engine, "reason": bridge.reason},
    }
