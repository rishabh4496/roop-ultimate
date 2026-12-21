"""Generate deterministic CycloneDX inventories from declared Python/npm and model-rights inputs.

    python tools/gen_sbom.py --requirements app/requirements.txt --requirements app/requirements-ci.txt \
        --lock react-ui/package-lock.json --lock react-ui-v2/package-lock.json -o release/software-sbom.cdx.json
    python tools/gen_sbom.py --requirements app/requirements.txt --lock react-ui-v2/package-lock.json \
        --model-registry app/artifact_registry.json --ml-output release/model-rights-bom.cdx.json \
        -o release/software-sbom.cdx.json

Only `name==version` in a requirements file gives a version; other specifiers
are kept with no version and a `roop:declared-spec` property. The npm lockfile
must be lockfileVersion 2 or 3 (`packages` map). No timestamp is written, so the
same inputs give the same bytes. Npm SRI digests are preserved as CycloneDX hashes.
The optional separate model-rights BOM records only what the supplied registry says;
it is not a verified model catalog, installed closure, vulnerability scan, or license audit.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import json
import os
import re
import sys
from pathlib import Path

_REQ = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(\[[^\]]*\])?\s*(.*)$")


def _pypi_component(line: str) -> dict | None:
    line = re.sub(r"\s+#.*$|^#.*$", "", line).split(";")[0].split("--hash")[0].strip()
    if not line or line.startswith("-"):
        return None
    m = _REQ.match(line)
    if not m:
        raise ValueError(f"unparseable requirement: {line!r}")
    name = m.group(1).lower().replace("_", "-")
    spec = m.group(3).strip()
    version = spec[2:].strip() if spec.startswith("==") else ""
    purl = f"pkg:pypi/{name}" + (f"@{version}" if version else "")
    props = [] if version else [{"name": "roop:declared-spec", "value": spec or "any"}]
    return {"type": "library", "bom-ref": purl, "name": name, "version": version or None,
            "purl": purl, "properties": props}


def _npm_hashes(integrity: str) -> list[dict]:
    names = {"sha1": "SHA-1", "sha256": "SHA-256", "sha384": "SHA-384", "sha512": "SHA-512"}
    result = []
    for token in integrity.split():
        algorithm, separator, encoded = token.partition("-")
        if not separator or algorithm not in names:
            raise ValueError(f"unsupported npm integrity digest: {token!r}")
        try:
            digest = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"malformed npm integrity digest: {token!r}") from exc
        if len(digest) != hashlib.new(algorithm).digest_size:
            raise ValueError(f"wrong length for npm integrity digest: {token!r}")
        result.append({"alg": names[algorithm], "content": digest.hex()})
    return result


def _npm_component(key: str, entry: dict) -> dict | None:
    name = key.rsplit("node_modules/", 1)[-1]
    version = entry.get("version")
    if not name or not version:
        return None
    if name.startswith("@"):
        scope, short = name.split("/", 1)
        purl = f"pkg:npm/%40{scope[1:]}/{short}@{version}"
    else:
        purl = f"pkg:npm/{name}@{version}"
    props = [{"name": "npm:dev", "value": "true"}] if entry.get("dev") else []
    if isinstance(entry.get("license"), str) and entry["license"]:
        props.append({"name": "npm:license-declared", "value": entry["license"]})
    component = {"type": "library", "bom-ref": purl, "name": name, "version": version,
                 "purl": purl, "properties": props}
    if isinstance(entry.get("integrity"), str) and entry["integrity"].strip():
        component["hashes"] = _npm_hashes(entry["integrity"])
    return component


def _source_properties(paths: list[str]) -> list[dict]:
    properties = []
    for path in sorted(set(paths)):
        raw = Path(path).read_bytes()
        label = Path(path).as_posix() if not Path(path).is_absolute() else Path(path).name
        properties.extend((
            {"name": "roop:source-file", "value": label},
            {"name": "roop:source-sha256", "value": hashlib.sha256(raw).hexdigest()},
        ))
    return properties


def build_sbom(requirements: list[str], locks: list[str]) -> dict:
    components: dict[str, dict] = {}
    for path in requirements:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                comp = _pypi_component(line.strip())
                if comp:
                    components.setdefault(comp["bom-ref"], comp)
    for path in locks:
        with open(path, encoding="utf-8") as fh:
            lock = json.load(fh)
        if (not isinstance(lock, dict) or lock.get("lockfileVersion") not in (2, 3)
                or not isinstance(lock.get("packages"), dict)):
            raise ValueError(f"{path}: needs an npm lockfileVersion 2 or 3 `packages` map")
        for key, entry in lock["packages"].items():
            if not isinstance(key, str) or not isinstance(entry, dict):
                raise ValueError(f"{path}: npm `packages` entries must map string paths to objects")
            if key == "":
                continue
            comp = _npm_component(key, entry)
            if comp:
                components.setdefault(comp["bom-ref"], comp)
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "tools": {"components": [
                {"type": "application", "name": "gen_sbom.py", "version": "1"}]},
            "properties": _source_properties(requirements + locks) + [
                {"name": "roop:inventory-scope", "value":
                 "declared Python requirements and npm lock entries; not the installed or binary dependency closure"}
            ],
        },
        "components": [components[k] for k in sorted(components)],
    }


def build_model_bom(registries: list[str]) -> dict:
    """Keep model rights/status records in a separate BOM from software packages."""
    components: dict[str, dict] = {}
    for path in registries:
        with open(path, encoding="utf-8") as fh:
            registry = json.load(fh)
        if not isinstance(registry, dict) or not isinstance(registry.get("artifacts"), list):
            raise ValueError(f"{path}: expected a registry object with an artifacts list")
        for artifact in registry["artifacts"]:
            if not isinstance(artifact, dict) or not isinstance(artifact.get("id"), str) or not artifact["id"]:
                raise ValueError(f"{path}: every model registry artifact needs a non-empty id")
            artifact_id = artifact["id"]
            ref = f"urn:roop:model-rights:{artifact_id}"
            if ref in components:
                raise ValueError(f"duplicate model registry artifact id: {artifact_id}")
            properties = []
            code_license = artifact.get("code_license")
            checkpoint_grant = artifact.get("checkpoint_grant")
            training_data = artifact.get("training_data")
            code_license = code_license.get("expression") if isinstance(code_license, dict) else None
            checkpoint_grant = checkpoint_grant.get("expression") if isinstance(checkpoint_grant, dict) else None
            training_data = training_data.get("provenance") if isinstance(training_data, dict) else None
            unresolved = artifact.get("unresolved_dependencies")
            unresolved = "; ".join(x for x in unresolved if isinstance(x, str)) if isinstance(unresolved, list) else None
            for key, value in (
                ("roop:registry-id", artifact_id),
                ("roop:artifact-role", artifact.get("role")),
                ("roop:artifact-path", artifact.get("path")),
                ("roop:registry-declared-sha256", artifact.get("sha256")),
                ("roop:hash-status", artifact.get("hash_status")),
                ("roop:rights-disposition", artifact.get("disposition")),
                ("roop:code-license-status", code_license),
                ("roop:checkpoint-grant-status", checkpoint_grant),
                ("roop:training-data-provenance", training_data),
                ("roop:unresolved-dependencies", unresolved),
            ):
                if isinstance(value, str) and value:
                    properties.append({"name": key, "value": value})
            permissions = artifact.get("permissions")
            if isinstance(permissions, dict):
                for name in ("personal_use", "commercial_use", "redistribution", "modification"):
                    value = permissions.get(name)
                    if isinstance(value, str) and value:
                        properties.append({"name": f"roop:permission:{name}", "value": value})
            role = artifact.get("role") if isinstance(artifact.get("role"), str) else artifact_id
            components[ref] = {
                "type": "machine-learning-model",
                "bom-ref": ref,
                "name": artifact_id,
                "description": role,
                "properties": properties,
            }
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "tools": {"components": [
                {"type": "application", "name": "gen_sbom.py", "version": "1"}]},
            "properties": _source_properties(registries) + [
                {"name": "roop:inventory-scope", "value":
                 "model rights overlay as declared by source registries; not a complete model catalog or verified artifact-byte inventory"}
            ],
        },
        "components": [components[k] for k in sorted(components)],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--requirements", action="append", default=[], help="requirements file (repeatable)")
    parser.add_argument("--lock", action="append", default=[], help="npm package-lock.json (repeatable)")
    parser.add_argument("--model-registry", action="append", default=[], help="model rights registry JSON (repeatable)")
    parser.add_argument("-o", "--output", help="write here instead of stdout")
    parser.add_argument("--ml-output", help="write a separate CycloneDX model-rights BOM here")
    args = parser.parse_args(argv)
    if os.environ.get("ROOP_OWNER_LOCAL_RIGHTS", "").strip():
        parser.error("ROOP_OWNER_LOCAL_RIGHTS is set: owner-local rights are never for release; unset it first")
    if not args.requirements and not args.lock:
        parser.error("give at least one --requirements or --lock")
    if bool(args.model_registry) != bool(args.ml_output):
        parser.error("--model-registry and --ml-output must be supplied together")
    if args.ml_output and args.output and Path(args.ml_output).resolve() == Path(args.output).resolve():
        parser.error("--ml-output must be different from --output")
    text = json.dumps(build_sbom(args.requirements, args.lock), indent=2, sort_keys=True,
                      allow_nan=False) + "\n"
    model_text = None
    if args.model_registry:
        model_text = json.dumps(build_model_bom(args.model_registry), indent=2, sort_keys=True,
                                allow_nan=False) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)
    if model_text is not None:
        with open(args.ml_output, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(model_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
