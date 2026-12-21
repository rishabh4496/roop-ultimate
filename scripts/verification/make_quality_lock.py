#!/usr/bin/env python3
"""Write P4C.QUALITY_LOCK.json: SHA-256 digests of the P1-P4 contract files (stdlib only)."""
import hashlib
import json
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = REPO_ROOT / "docs/audits/2027-v5/evidence/checks/P4C.QUALITY_LOCK.json"
CONTRACT_FILES = (
    "app/roop/applied_face.py",
    "app/roop/quality_event.py",
    "app/roop/temporal_generation.py",
    "app/roop/track_permission.py",
    "app/roop/ownership_receipt.py",
    "app/roop/swapper_contract.py",
    "app/roop/face_overlap.py",
    "app/roop/face_contact.py",
    "app/roop/compositor.py",
)
# Evidence the lock cannot compute itself; recorded so the lock never implies it was verified.
CARRIED_FORWARD = (
    "fixture_split_hashes",
    "runtime_config_sha256",
    "legal_route",
    "L3_L4_held_out_evidence",
    "reviewer_proof",
    "rollback",
)


def _sha256(path: Path) -> str:
    # shortcut: whole-file read, fine for these small contract modules; stream if a large file is added
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _base_sha(repo_root: Path) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True,
                             text=True, check=True, timeout=30)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "UNKNOWN"


def build_lock(repo_root: Path) -> dict:
    digests = {}
    for rel in CONTRACT_FILES:
        path = repo_root / rel
        digests[rel] = _sha256(path) if path.is_file() else "missing"
    missing = sorted(rel for rel, digest in digests.items() if digest == "missing")
    status = "PASS_WITH_LIMITS" if not missing else "UNVERIFIED"
    return {
        "id": "P4C.QUALITY_LOCK",
        "status": status,
        "base_sha": _base_sha(repo_root),
        "changed_paths": [],
        "contract_sha256": digests,
        "missing_files": missing,
        "gates": [],
        "carried_forward_unverified": list(CARRIED_FORWARD),
    }


def main() -> None:
    lock = build_lock(REPO_ROOT)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT_PATH} status={lock['status']} missing={len(lock['missing_files'])}")


if __name__ == "__main__":
    main()
