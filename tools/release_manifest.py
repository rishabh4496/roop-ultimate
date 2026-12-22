"""Build, sign and verify the record of one tagged release.

    app/env/Scripts/python.exe tools/release_manifest.py build --out ../release-1.2
    python tools/release_manifest.py sign --release ../release-1.2 --key D:/keys/publisher.key
    python tools/release_manifest.py verify --release ../release-1.2 --trust D:/keys/trusted.json
    python tools/release_manifest.py sign-update --commit HEAD --key D:/keys/publisher.key

The manifest is written outside the commit it describes, so it never has to
contain its own hash. `verify` prints SAFE (exit 0) only when a key in the
verifier's own trust store signed it and the checkout and SBOM files match.
The trust store is the updater's (see app/update_manager.py): rotate a key by
adding the new one and marking the old one "revoked".
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

_ROOT = Path(__file__).resolve().parents[1]
for _path in (_ROOT, _ROOT / "app", _ROOT / "tools"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import gen_sbom  # noqa: E402
import update_manager  # noqa: E402
from roop import provenance_v2  # noqa: E402

SCHEMA = "roop.release.v1"
MANIFEST, SIGNATURE = "release-manifest.json", "release-manifest.sig.json"
SBOMS = ("sbom.cdx.json", "mlbom.cdx.json")
PROFILES = ("rtx4070_12gb", "rtx3060_laptop_6gb")
_DOMAIN = b"roop-release-manifest-v1\0"
_KEYS = {"schema", "created_utc", "git", "files", "contracts", "tools", "sboms",
         "models", "device_receipts", "evidence_levels"}


def _git(repo: Path, *args: str) -> bytes:
    result = subprocess.run(["git", *args], cwd=str(repo), capture_output=True, check=False)
    if result.returncode:
        raise ValueError(f"git {args[0]} failed: {result.stderr.decode('utf-8', 'replace').strip()}")
    return result.stdout


def _dirty(repo: Path) -> bool:
    return bool(_git(repo, "status", "--porcelain", "--untracked-files=no").strip())


def file_digests(repo: Path, commit: str) -> dict[str, str]:
    """SHA-256 of every file in the commit, read from git, not the working tree."""
    entries = []
    for line in _git(repo, "ls-tree", "-r", "-z", commit).split(b"\0"):
        if line:
            meta, name = line.split(b"\t", 1)
            _mode, kind, blob = meta.split()
            if kind == b"blob":
                entries.append((name.decode("utf-8"), blob))
    result = subprocess.run(["git", "cat-file", "--batch"], cwd=str(repo), capture_output=True,
                            input=b"".join(blob + b"\n" for _, blob in entries), check=True)
    out, offset, digests = result.stdout, 0, {}
    for name, _blob in entries:
        header_end = out.index(b"\n", offset)
        size = int(out[offset:header_end].split()[-1])
        start = header_end + 1
        digests[name] = hashlib.sha256(out[start:start + size]).hexdigest()
        offset = start + size + 1
    return digests


def _public_origin(url: str) -> str | None:
    """The repository address with any credentials removed; None if not HTTPS."""
    parts = urlsplit(url.strip())
    if parts.scheme != "https" or not parts.hostname:
        return None
    return update_manager._canonical_https_origin(
        f"https://{parts.netloc.rsplit('@', 1)[-1]}{parts.path}")


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"),
                      object_pairs_hook=update_manager._unique_json_object)


def _constant(path: Path, name: str):
    try:
        match = re.search(rf"^{name}\s*=\s*[\"']?([\w.\-]+)", path.read_text(encoding="utf-8"), re.M)
    except OSError:
        return "UNVERIFIED"
    return match.group(1) if match else "UNVERIFIED"


def _contracts(repo: Path) -> dict:
    try:
        compatibility = _read_json(repo / "update_manifest.json")["compatibility"]
    except (OSError, ValueError, KeyError):
        compatibility = {}
    app = repo / "app"
    return {
        "application": compatibility.get("application_contract", "UNVERIFIED"),
        "providers": compatibility.get("providers", "UNVERIFIED"),
        "runtime_pins": compatibility.get("runtime", "UNVERIFIED"),
        "update_manifest_schema": update_manager.MANIFEST_SCHEMA_VERSION,
        "provenance_receipt_schema": _constant(app / "roop" / "provenance_v2.py", "RECEIPT_SCHEMA"),
        "project_file_version": _constant(app / "roop" / "render_plan.py", "PROJECT_VERSION"),
        "project_checkpoint_schema": _constant(app / "project_checkpoint.py", "PROJECT_SCHEMA_VERSION"),
        "queue_schema": _constant(app / "routes_queue.py", "SCHEMA_VERSION"),
        # No migration has been run or tested between releases.
        "state_migrations": "UNVERIFIED",
    }


def _version_of(*command: str) -> str | None:
    try:
        result = subprocess.run(list(command), capture_output=True, text=True, check=False, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.splitlines()[0].strip() if result.returncode == 0 and result.stdout else None


def build(repo: Path, out: Path, hash_models: bool = False, receipts: list[str] | None = None) -> Path:
    repo, out = Path(repo).resolve(), Path(out).resolve()
    if _dirty(repo):
        raise ValueError("commit or set aside tracked changes first: a release describes one commit")
    commit = _git(repo, "rev-parse", "HEAD").decode().strip()
    files = file_digests(repo, commit)
    sbom, mlbom = gen_sbom.build(repo, installed=True)
    out.mkdir(parents=True, exist_ok=True)
    sbom_digests = {}
    for name, document in zip(SBOMS, (sbom, mlbom)):
        data = (json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        (out / name).write_bytes(data)
        sbom_digests[name] = hashlib.sha256(data).hexdigest()

    models: dict | str = "UNVERIFIED"
    if hash_models:
        models = {}
        for artifact in _read_json(repo / "app" / "artifact_registry.json")["artifacts"]:
            path = repo / str(artifact.get("path") or "")
            if artifact.get("path") and path.is_file():
                models[artifact["id"]] = update_manager._sha256_file(path)

    device = {profile: {"baseline": "UNVERIFIED", "candidate": "UNVERIFIED"} for profile in PROFILES}
    for item in receipts or []:
        match = re.fullmatch(rf"({'|'.join(PROFILES)}):(baseline|candidate)=(.+)", item)
        if not match:
            raise ValueError(f"--receipt wants profile:baseline=FILE or profile:candidate=FILE, not {item!r}")
        device[match[1]][match[2]] = {"status": "RECORDED",
                                      "sha256": update_manager._sha256_file(Path(match[3]))}

    origin = subprocess.run(["git", "remote", "get-url", "origin"], cwd=str(repo),
                            capture_output=True, text=True, check=False).stdout
    manifest = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": {"commit": commit, "tree": _git(repo, "rev-parse", "HEAD^{tree}").decode().strip(),
                "origin": _public_origin(origin)},
        "files": files,
        "contracts": _contracts(repo),
        "tools": {"python": sys.version.split()[0], "git": _version_of("git", "--version"),
                  "node": _version_of("node", "--version"), "ffmpeg": _version_of("ffmpeg", "-version")},
        "sboms": sbom_digests,
        "models": {"installed_sha256": models},
        "device_receipts": device,
        "evidence_levels": {
            "files": "computed from the commit",
            "sbom": "declared locks plus the Python packages installed in the building interpreter",
            "vulnerability_audit": "UNVERIFIED",
            "clean_host_install": "UNVERIFIED",
        },
    }
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                encoding="utf-8", newline="\n")
    (out / SIGNATURE).unlink(missing_ok=True)
    return out / MANIFEST


def _private_key(key_path: Path):
    """Load the publisher key, making it on first use; never inside the repository."""
    key_path = Path(key_path).resolve()
    if _ROOT in key_path.parents:
        raise ValueError("keep the signing key outside the repository")
    return provenance_v2.Ed25519PrivateKey.from_private_bytes(
        provenance_v2.load_or_create_local_key(key_path))


def _public(private) -> tuple[str, str]:
    raw = private.public_key().public_bytes_raw()
    return provenance_v2.key_id_for_public_key(raw), base64.b64encode(raw).decode("ascii")


def sign_update(repo: Path, commit: str, key_path: Path) -> dict:
    """The trust-store entries that let the updater install `commit`."""
    repo = Path(repo)
    commit = _git(repo, "rev-parse", "--verify", f"{commit}^{{commit}}").decode().strip()
    manifest = json.loads(_git(repo, "show", f"{commit}:update_manifest.json").decode("utf-8"),
                          object_pairs_hook=update_manager._unique_json_object)
    private = _private_key(key_path)
    key_id, public = _public(private)
    signature = private.sign(update_manager._candidate_commit_binding(manifest, commit))
    return {"keys": [{"key_id": key_id, "public_key": public}],
            "release_signatures": [{
                "schema_version": 1, "algorithm": "Ed25519", "key_id": key_id,
                "candidate_sha": commit,
                "manifest_sha256": hashlib.sha256(provenance_v2._canonical(manifest)).hexdigest(),
                "signature": base64.b64encode(signature).decode("ascii")}]}


def _payload(manifest: dict) -> bytes:
    return _DOMAIN + hashlib.sha256(provenance_v2._canonical(manifest)).digest()


def sign(out: Path, key_path: Path) -> Path:
    out = Path(out).resolve()
    if out in Path(key_path).resolve().parents:
        raise ValueError("keep the signing key outside the release folder")
    manifest = _read_json(out / MANIFEST)
    private = _private_key(key_path)
    key_id, public = _public(private)
    signature = {"schema_version": 1, "algorithm": "Ed25519", "key_id": key_id, "public_key": public,
                 "signature": base64.b64encode(private.sign(_payload(manifest))).decode("ascii")}
    (out / SIGNATURE).write_text(json.dumps(signature, indent=2) + "\n", encoding="utf-8")
    return out / SIGNATURE


def verify(out: Path, repo: Path, trust: Path | None) -> dict:
    """SAFE, UNVERIFIED (cannot establish who) or MISMATCH (something differs)."""
    out, repo = Path(out), Path(repo)
    wrong: list[str] = []
    unknown: list[str] = []
    try:
        manifest = _read_json(out / MANIFEST)
        if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA or set(manifest) != _KEYS:
            raise ValueError("unsupported schema or unknown fields")
        if not all(isinstance(manifest[key], dict) for key in ("git", "files", "sboms")):
            raise ValueError("malformed fields")
        payload = _payload(manifest)
    except Exception as exc:  # any unreadable manifest is the same answer
        return {"status": "MISMATCH", "problems": [f"release manifest is unreadable or unsupported: {exc}"]}

    for name in SBOMS:
        path = out / name
        if not path.is_file() or update_manager._sha256_file(path) != manifest["sboms"].get(name):
            wrong.append(f"{name} is missing or differs from the manifest")

    try:
        commit = manifest["git"]["commit"]
        if _git(repo, "rev-parse", "HEAD").decode().strip() != commit:
            wrong.append("the checkout is at a different commit")
        elif _dirty(repo):
            wrong.append("tracked files in the checkout have local changes")
        if file_digests(repo, commit) != manifest["files"]:
            wrong.append("file digests differ from the commit")
    except (ValueError, KeyError, subprocess.CalledProcessError) as exc:
        unknown.append(f"the release commit could not be checked: {exc}")

    try:
        store = update_manager._load_trusted_key_store(trust)
        signature = _read_json(out / SIGNATURE)
        key_id = signature.get("key_id")
        if manifest["git"].get("origin") not in store["allowed_origins"]:
            unknown.append("the release's repository is not in the trust store")
        if key_id in store["revoked_keys"]:
            unknown.append(f"signing key {key_id} is revoked")
        elif key_id not in store["keys"]:
            unknown.append(f"signing key {key_id} is not trusted")
        else:
            try:
                provenance_v2.Ed25519PublicKey.from_public_bytes(store["keys"][key_id]).verify(
                    base64.b64decode(signature["signature"], validate=True), payload)
            except Exception:
                wrong.append("the signature does not match this manifest")
    except FileNotFoundError:
        unknown.append("the release is not signed")
    except (update_manager.UpdateError, OSError, ValueError, AttributeError, KeyError) as exc:
        unknown.append(f"publisher trust could not be established: {exc}")

    status = "MISMATCH" if wrong else "UNVERIFIED" if unknown else "SAFE"
    return {"status": status, "problems": wrong + unknown}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    build_parser = commands.add_parser("build", help="describe the current commit")
    build_parser.add_argument("--out", type=Path, required=True)
    build_parser.add_argument("--hash-models", action="store_true", help="also hash installed model files")
    build_parser.add_argument("--receipt", action="append", default=[], help="profile:baseline|candidate=FILE")
    sign_parser = commands.add_parser("sign", help="sign a built manifest")
    sign_parser.add_argument("--release", type=Path, required=True)
    sign_parser.add_argument("--key", type=Path, required=True, help="private key file, created if absent")
    update_parser = commands.add_parser("sign-update", help="print trust-store entries admitting one commit")
    update_parser.add_argument("--commit", default="HEAD")
    update_parser.add_argument("--key", type=Path, required=True, help="private key file, created if absent")
    verify_parser = commands.add_parser("verify", help="check a release against this checkout")
    verify_parser.add_argument("--release", type=Path, required=True)
    verify_parser.add_argument("--trust", type=Path, help="trusted publisher store (JSON)")
    for item in (build_parser, update_parser, verify_parser):
        item.add_argument("--repo", type=Path, default=_ROOT)
    args = parser.parse_args(argv)
    if args.command == "build":
        print(build(args.repo, args.out, args.hash_models, args.receipt))
        return 0
    if args.command == "sign":
        print(sign(args.release, args.key))
        return 0
    if args.command == "sign-update":
        print(json.dumps(sign_update(args.repo, args.commit, args.key), indent=2))
        return 0
    result = verify(args.release, args.repo, args.trust)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "SAFE" else 2


if __name__ == "__main__":
    sys.exit(main())
