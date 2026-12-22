"""Ed25519 detached receipts binding disclosure metadata to final media bytes.

The embedded public key permits cryptographic verification without implying that
the key belongs to a trusted publisher. A local key proves only continuity for
this user's installation; it does not prove identity, consent, or lawful use.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import re
import secrets
import stat
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

import rfc8785
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

RECEIPT_SCHEMA = "roop.provenance.v2"
LEGACY_SCHEMA = "roop.provenance.v1"
ALG = "Ed25519"
ORIGIN_CLAIM = "A signature binds exact bytes to a key; an embedded untrusted key does not prove publisher identity or consent."
UNKNOWN_HARDWARE = "UNKNOWN"
_KEY_ID = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_MANIFEST_KEYS = {"sha256", "size_bytes", "container", "generator_version", "disclosure",
                  "settings", "hardware", "created_utc"}
_SIGNATURE_KEYS = {"alg", "key_id", "public_key", "value"}
_SUPPORTED_CONTAINERS = {"png", "jpeg", "webp", "gif", "isobmff", "matroska"}
_CHUNK = 1 << 20
_MAX_RECEIPT_BYTES = 16 << 20
_DOMAIN = "roop.provenance.v2"
_TRANSACTION_SCHEMA = "roop.provenance.transaction.v1"


def new_signing_key() -> bytes:
    """Generate a raw 32-byte Ed25519 private key with the OS CSPRNG."""
    key = Ed25519PrivateKey.generate()
    return key.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                             serialization.NoEncryption())


def public_key_bytes(private_key: bytes) -> bytes:
    """Return the raw public key corresponding to a raw 32-byte private key."""
    key = Ed25519PrivateKey.from_private_bytes(private_key)
    return key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def key_id_for_public_key(public_key: bytes) -> str:
    """Stable non-secret key identifier derived from a raw Ed25519 public key."""
    if not isinstance(public_key, bytes) or len(public_key) != 32:
        raise ValueError("Ed25519 public key must be exactly 32 bytes")
    return "ed25519-" + hashlib.sha256(public_key).hexdigest()[:24]


def local_signing_key_path() -> Path:
    """Stable user-local key path outside the repository; Windows ACLs are inherited."""
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        root = Path(os.environ["LOCALAPPDATA"])
    elif os.environ.get("XDG_CONFIG_HOME"):
        root = Path(os.environ["XDG_CONFIG_HOME"])
    else:
        root = Path.home() / ".config"
    return root / "roop-ultimate" / "provenance-v2-ed25519.key"


_store_lock = threading.RLock()


def _trust_store_path() -> Path:
    return local_signing_key_path().with_name("provenance-v2-trusted.json")


def _read_trust_store() -> dict | None:
    """{"trusted": [base64 public keys], "revoked": [key IDs]}. None if the file is damaged: a revocation may be lost."""
    try:
        data = json.loads(_trust_store_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        data = {}
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    store = {name: data.get(name, []) for name in ("trusted", "revoked")}
    if not all(isinstance(items, list) and all(isinstance(item, str) for item in items) for items in store.values()):
        return None
    return store


def _writable_trust_store() -> dict:
    store = _read_trust_store()
    if store is None:
        raise ValueError(f"the list of trusted keys is damaged; repair or delete {_trust_store_path()}")
    return store


def revoke_key(key_id: str) -> None:
    """Stop trusting a key on this PC. If it is the current one, the next render signs with a new key."""
    with _store_lock:
        store = _writable_trust_store()
        if key_id not in store["revoked"]:
            store["revoked"].append(key_id)
            _trust_store_path().parent.mkdir(parents=True, exist_ok=True)
            write_receipt(store, str(_trust_store_path()))


def trusted_public_keys() -> dict[str, bytes]:
    """The current key and every key this PC has signed with or was told to trust, less the revoked ones."""
    store = _read_trust_store()
    if store is None:
        return {}
    keys = {}
    for text in store["trusted"]:
        try:
            public = base64.b64decode(text, validate=True)
            keys[key_id_for_public_key(public)] = public
        except (ValueError, binascii.Error):
            continue
    try:
        current = local_signing_key_path().read_bytes()
        if len(current) == 32:
            public = public_key_bytes(current)
            keys[key_id_for_public_key(public)] = public
    except OSError:
        pass  # no key yet
    return {key_id: public for key_id, public in keys.items() if key_id not in store["revoked"]}


def _current_key(key: bytes, key_path: Path) -> bytes:
    """Remember the key's public half (so it stays trusted after rotation), and never sign with a revoked one."""
    public = public_key_bytes(key)
    key_id = key_id_for_public_key(public)
    with _store_lock:
        store = _writable_trust_store()
        if key_id in store["revoked"]:
            os.replace(key_path, key_path.with_name(key_path.name + "." + key_id + ".revoked"))
            return load_or_create_local_key()
        text = base64.b64encode(public).decode("ascii")
        if text not in store["trusted"]:
            store["trusted"].append(text)
            write_receipt(store, str(_trust_store_path()))
    return key


def load_or_create_local_key(path: str | os.PathLike[str] | None = None) -> bytes:
    """Read or create a per-user key without replacing an existing file.

    POSIX directories/files are restricted to the current user. Windows uses
    LOCALAPPDATA's inherited ACL; this helper does not establish a publisher trust root.
    """
    key_path = Path(path) if path is not None else local_signing_key_path()
    key_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        fd = os.open(key_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        if not stat.S_ISREG(key_path.lstat().st_mode):
            raise ValueError("existing local provenance key must be a regular file")
        key = key_path.read_bytes()
        if len(key) != 32:
            raise ValueError(f"existing local provenance key must be exactly 32 bytes; move {key_path} aside "
                             "and a new one is made")
        if os.name != "nt" and stat.S_IMODE(key_path.stat().st_mode) & 0o077:
            os.chmod(key_path, 0o600)
        return _current_key(key, key_path) if path is None else key

    key = new_signing_key()
    with os.fdopen(fd, "wb") as fh:
        fh.write(key)
        fh.flush()
        os.fsync(fh.fileno())
    return _current_key(key, key_path) if path is None else key


def _reject_duplicates(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate key {key!r}")
        out[key] = value
    return out


def _reject_constant(name):
    raise ValueError(f"non-finite number {name} not allowed")


def _canonical(obj) -> bytes:
    return rfc8785.dumps(obj)


def _signed_payload(manifest: dict, key_id: str, public_key: str) -> dict:
    return {"domain": _DOMAIN, "schema": RECEIPT_SCHEMA, "manifest": manifest,
            "signature": {"alg": ALG, "key_id": key_id, "public_key": public_key}}


def _sniff(head: bytes) -> str | None:
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if head[4:8] == b"ftyp":
        return "isobmff"
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return "matroska"
    return None


def _digest(path: str) -> tuple[int, str, str | None]:
    """Stream the exact file: (size, SHA-256 hex, container sniffed from first bytes)."""
    h = hashlib.sha256()
    size = 0
    head = b""
    borrowed = hasattr(path, "read") and hasattr(path, "seek")
    fh = path if borrowed else open(path, "rb")
    position = fh.tell() if borrowed else None
    try:
        fh.seek(0)
        while chunk := fh.read(_CHUNK):
            if not head:
                head = chunk[:16]
            h.update(chunk)
            size += len(chunk)
    finally:
        if borrowed:
            fh.seek(position)
        else:
            fh.close()
    return size, h.hexdigest(), _sniff(head)


def file_sha256(path: str) -> str:
    return _digest(path)[1]


def build_receipt(media_path: str, key_id: str, key: bytes, generator_version: str,
                  disclosure: str, settings: Mapping[str, str | int | float | bool] | None = None,
                  hardware: str | None = None, created_utc: str | None = None) -> dict:
    """Sign exact final file bytes after encoding, muxing and metadata edits are finished."""
    if not isinstance(key_id, str) or not _KEY_ID.fullmatch(key_id) or not isinstance(key, bytes) or len(key) != 32:
        raise ValueError("key_id or 32-byte private key is malformed")
    if not isinstance(generator_version, str) or not isinstance(disclosure, str):
        raise ValueError("generator_version and disclosure must be strings")
    if settings is not None and not isinstance(settings, Mapping):
        raise ValueError("settings must be a mapping")
    size, digest, container = _digest(media_path)
    if container is None:
        raise ValueError("unsupported container")
    created = created_utc or datetime.now(timezone.utc).isoformat()
    try:
        timestamp = datetime.fromisoformat(created)
    except (TypeError, ValueError) as exc:
        raise ValueError("created_utc must be an ISO-8601 timestamp with timezone") from exc
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("created_utc must include a timezone")
    manifest = {"sha256": digest, "size_bytes": size, "container": container,
                "generator_version": generator_version, "disclosure": disclosure,
                "settings": dict(settings or {}), "hardware": hardware or UNKNOWN_HARDWARE,
                "created_utc": created}
    private = Ed25519PrivateKey.from_private_bytes(key)
    public = private.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    public_text = base64.b64encode(public).decode("ascii")
    signed = _signed_payload(manifest, key_id, public_text)
    signature = base64.b64encode(private.sign(_canonical(signed))).decode("ascii")
    return {"schema": RECEIPT_SCHEMA, "manifest": manifest,
            "signature": {"alg": ALG, "key_id": key_id, "public_key": public_text,
                          "value": signature}}


def write_receipt(receipt: dict, receipt_path: str) -> None:
    """Atomically replace a sidecar, removing incomplete temps and syncing its directory."""
    target = os.path.abspath(os.fspath(receipt_path))
    parent = os.path.dirname(target)
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(target) + ".", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
        if os.name != "nt":
            dir_fd = os.open(parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def verify_receipt(media_path: str, receipt_path: str,
                   trusted_keys: Mapping[str, bytes] | None = None) -> dict:
    """Verify schema, Ed25519 signature and exact bytes; report key trust separately."""
    def out(status: str, reason: str) -> dict:
        return {"status": status, "reason": reason, "origin_claim": ORIGIN_CLAIM}

    try:
        with open(receipt_path, "rb") as fh:
            raw = fh.read(_MAX_RECEIPT_BYTES + 1)
        if len(raw) > _MAX_RECEIPT_BYTES:
            return out("INVALID_SIGNATURE", "receipt exceeds the 16 MiB size limit")
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_reject_duplicates,
                         parse_constant=_reject_constant)
    except FileNotFoundError:
        return out("MISSING", "receipt not found")
    except (OSError, ValueError, UnicodeError) as exc:
        return out("INVALID_SIGNATURE", f"malformed receipt: {exc}")
    if not isinstance(doc, dict):
        return out("INVALID_SIGNATURE", "receipt is not an object")
    if doc.get("schema") == LEGACY_SCHEMA:
        return out("LEGACY_METADATA_ONLY", "v1 manifest: no authenticated content binding")
    if set(doc) != {"schema", "manifest", "signature"} or doc.get("schema") != RECEIPT_SCHEMA:
        return out("INVALID_SIGNATURE", "unknown schema or receipt fields")
    manifest, sig = doc.get("manifest"), doc.get("signature")
    if not isinstance(manifest, dict) or set(manifest) != _MANIFEST_KEYS:
        return out("INVALID_SIGNATURE", "manifest fields missing or unexpected")
    if (not isinstance(manifest["sha256"], str) or not _HEX64.fullmatch(manifest["sha256"])
            or isinstance(manifest["size_bytes"], bool) or not isinstance(manifest["size_bytes"], int)
            or manifest["size_bytes"] < 0 or not isinstance(manifest["container"], str)
            or manifest["container"] not in _SUPPORTED_CONTAINERS
            or not isinstance(manifest["generator_version"], str)
            or not isinstance(manifest["disclosure"], str) or not isinstance(manifest["settings"], dict)
            or not isinstance(manifest["hardware"], str) or not isinstance(manifest["created_utc"], str)):
        return out("INVALID_SIGNATURE", "manifest field types or values are invalid")
    try:
        timestamp = datetime.fromisoformat(manifest["created_utc"])
    except ValueError:
        return out("INVALID_SIGNATURE", "manifest timestamp is invalid")
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        return out("INVALID_SIGNATURE", "manifest timestamp lacks a timezone")
    if not isinstance(sig, dict) or set(sig) != _SIGNATURE_KEYS or sig.get("alg") != ALG:
        return out("INVALID_SIGNATURE", "unsupported or malformed signature fields")
    key_id, public_text, value = sig.get("key_id"), sig.get("public_key"), sig.get("value")
    if not isinstance(key_id, str) or not _KEY_ID.fullmatch(key_id):
        return out("UNVERIFIED_KEY", "signing key ID is invalid")
    try:
        public = base64.b64decode(public_text, validate=True)
        signature = base64.b64decode(value, validate=True)
        if len(public) != 32 or len(signature) != 64:
            raise ValueError("wrong Ed25519 key or signature length")
        Ed25519PublicKey.from_public_bytes(public).verify(
            signature, _canonical(_signed_payload(manifest, key_id, public_text)))
    except (ValueError, TypeError, binascii.Error, InvalidSignature,
            rfc8785.CanonicalizationError) as exc:
        return out("INVALID_SIGNATURE", f"Ed25519 signature is malformed or invalid: {exc}")
    try:
        size, digest, container = _digest(media_path)
    except FileNotFoundError:
        return out("MISSING", "media file not found")
    except OSError as exc:
        return out("MISSING", f"media file could not be read: {exc}")
    if container is None:
        return out("UNSUPPORTED_CONTAINER", "file is not a supported container")
    if container != manifest["container"] or size != manifest["size_bytes"] or not secrets.compare_digest(
            digest, manifest["sha256"]):
        return out("CONTENT_MISMATCH", "container, size or exact file bytes differ from the signed manifest")
    known = (trusted_keys or {}).get(key_id)
    if known is None:
        return out("VERIFIED_UNTRUSTED_KEY_CONTENT", "signature and exact bytes match the embedded key, which is not trusted here")
    if not isinstance(known, bytes) or len(known) != 32 or not secrets.compare_digest(known, public):
        return out("VERIFIED_UNTRUSTED_KEY_CONTENT", "signature and exact bytes match, but the embedded key conflicts with this key ID's trust entry")
    return out("VERIFIED_TRUSTED_KEY_AND_CONTENT", "trusted Ed25519 signature and exact file bytes match")


def publish_local_receipt(media_path: str, *, disclosure: str, generator_version: str,
                          settings: Mapping[str, str | int | float | bool] | None = None,
                          hardware: str | None = None) -> dict:
    """Sync finalized bytes, write their local receipt, then verify it before returning."""
    media_path = os.fspath(media_path)
    with open(media_path, "r+b") as media:
        os.fsync(media.fileno())
    private = load_or_create_local_key()
    public = public_key_bytes(private)
    key_id = key_id_for_public_key(public)
    receipt_path = media_path + ".provenance.json"
    receipt = build_receipt(media_path, key_id, private, generator_version, disclosure,
                            settings=settings, hardware=hardware)
    write_receipt(receipt, receipt_path)
    result = verify_receipt(media_path, receipt_path, {key_id: public})
    if result["status"] != "VERIFIED_TRUSTED_KEY_AND_CONTENT":
        raise RuntimeError(f"local provenance receipt verification failed: {result['status']}: {result['reason']}")
    return {**result, "receipt_path": receipt_path}


def _transaction_signature_payload(record: dict, key_id: str, public_text: str) -> dict:
    return {"domain": _TRANSACTION_SCHEMA, "record": record,
            "signature": {"alg": ALG, "key_id": key_id, "public_key": public_text}}


def _write_transaction_record(record: dict, path: str, private_key: bytes) -> None:
    public = public_key_bytes(private_key)
    public_text = base64.b64encode(public).decode("ascii")
    key_id = key_id_for_public_key(public)
    signature = Ed25519PrivateKey.from_private_bytes(private_key).sign(
        _canonical(_transaction_signature_payload(record, key_id, public_text)))
    write_receipt({**record, "signature": {"alg": ALG, "key_id": key_id,
                   "public_key": public_text, "value": base64.b64encode(signature).decode("ascii")}}, path)


def verify_transaction_ledger(path: str, trusted_keys: Mapping[str, bytes] | None = None) -> dict:
    """Authenticate a durable job record and its signed receipt set."""
    try:
        with open(path, "rb") as fh:
            raw = fh.read(_MAX_RECEIPT_BYTES + 1)
        if len(raw) > _MAX_RECEIPT_BYTES:
            return {"status": "INVALID_TRANSACTION", "reason": "transaction ledger exceeds the 16 MiB size limit"}
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_reject_duplicates,
                         parse_constant=_reject_constant)
    except (OSError, ValueError, UnicodeError) as exc:
        return {"status": "INVALID_TRANSACTION", "reason": f"transaction ledger could not be read: {exc}"}
    if not isinstance(doc, dict) or set(doc) != {
            "schema", "transaction_id", "state", "output_names", "receipts", "signature"}:
        return {"status": "INVALID_TRANSACTION", "reason": "transaction ledger fields are malformed"}
    record = {key: doc[key] for key in ("schema", "transaction_id", "state", "output_names", "receipts")}
    if (record["schema"] != _TRANSACTION_SCHEMA
            or not isinstance(record["transaction_id"], str)
            or not re.fullmatch(r"[0-9a-f]{32}", record["transaction_id"])
            or record["state"] not in {"PREPARED", "COMMITTED"}
            or not isinstance(record["output_names"], list)
            or not 1 <= len(record["output_names"]) <= 256
            or any(not isinstance(name, str) or not name or name in {".", ".."}
                   or os.path.basename(name) != name or any(c in name for c in ("/", "\\", "\x00"))
                   for name in record["output_names"])
            or len(set(record["output_names"])) != len(record["output_names"])
            or not isinstance(record["receipts"], dict)
            or set(record["receipts"]) != set(record["output_names"])):
        return {"status": "INVALID_TRANSACTION", "reason": "transaction record contents are invalid"}
    sig = doc["signature"]
    if not isinstance(sig, dict) or set(sig) != _SIGNATURE_KEYS or sig.get("alg") != ALG:
        return {"status": "INVALID_TRANSACTION", "reason": "transaction signature fields are malformed"}
    key_id, public_text, value = sig.get("key_id"), sig.get("public_key"), sig.get("value")
    try:
        public = base64.b64decode(public_text, validate=True)
        signature = base64.b64decode(value, validate=True)
        if (not isinstance(key_id, str) or not _KEY_ID.fullmatch(key_id)
                or len(public) != 32 or len(signature) != 64):
            raise ValueError("wrong transaction key or signature length")
        Ed25519PublicKey.from_public_bytes(public).verify(
            signature, _canonical(_transaction_signature_payload(record, key_id, public_text)))
    except (ValueError, TypeError, binascii.Error, InvalidSignature,
            rfc8785.CanonicalizationError) as exc:
        return {"status": "INVALID_TRANSACTION", "reason": f"transaction signature is invalid: {exc}"}
    for name, receipt in record["receipts"].items():
        manifest = receipt.get("manifest") if isinstance(receipt, dict) else None
        settings = manifest.get("settings") if isinstance(manifest, dict) else None
        if (not isinstance(receipt, dict) or receipt.get("schema") != RECEIPT_SCHEMA
                or not isinstance(settings, dict)
                or settings.get("job_transaction_id") != record["transaction_id"]
                or settings.get("job_output_names") != record["output_names"]):
            return {"status": "INVALID_TRANSACTION", "reason": f"receipt set does not bind output {name!r}"}
        receipt_sig = receipt.get("signature")
        if (not isinstance(receipt_sig, dict) or receipt_sig.get("key_id") != key_id
                or receipt_sig.get("public_key") != public_text):
            return {"status": "INVALID_TRANSACTION", "reason": f"receipt signer differs for output {name!r}"}
    known = (trusted_keys or {}).get(key_id)
    trusted = isinstance(known, bytes) and len(known) == 32 and secrets.compare_digest(known, public)
    return {"status": "VERIFIED_TRUSTED_KEY_AND_CONTENT" if trusted
            else "VERIFIED_UNTRUSTED_KEY_CONTENT", "reason": "transaction ledger signature is valid",
            "record": record, "public_key": public, "key_id": key_id}


def prepare_local_transaction(media_paths, *, disclosure: str, generator_version: str,
                              settings: Mapping[str, str | int | float | bool] | None = None,
                              hardware: str | None = None, exports: Mapping[str, dict] | None = None) -> dict:
    """Durably stage a signed receipt set before publishing any member sidecar.

    ``exports``: file name -> `finalize_output.export_receipt`, signed with the file it describes."""
    paths = [os.path.abspath(os.fspath(path)) for path in media_paths]
    if not paths or len(paths) > 256 or len({os.path.dirname(path) for path in paths}) != 1:
        raise ValueError("transaction outputs must be 1..256 files in one output folder")
    names = [os.path.basename(path) for path in paths]
    if len(set(names)) != len(names):
        raise ValueError("transaction output names must be unique")
    names.sort()
    transaction_id = uuid.uuid4().hex
    private = load_or_create_local_key()
    receipts = {}
    for name in names:
        path = os.path.join(os.path.dirname(paths[0]), name)
        with open(path, "r+b") as media:
            os.fsync(media.fileno())
        transaction_settings = {**dict(settings or {}),
                                "output_format": os.path.splitext(name)[1].lower(),
                                "job_transaction_id": transaction_id,
                                "job_output_names": names}
        if exports:
            transaction_settings["export"] = exports[name]
        receipts[name] = build_receipt(path, key_id_for_public_key(public_key_bytes(private)), private,
                                       generator_version, disclosure, settings=transaction_settings,
                                       hardware=hardware)
        if exports and exports[name]["output_sha256"] != receipts[name]["manifest"]["sha256"]:
            raise ValueError(f"{name} changed between its check and its signature")
    record = {"schema": _TRANSACTION_SCHEMA, "transaction_id": transaction_id,
              "state": "PREPARED", "output_names": names, "receipts": receipts}
    ledger_path = os.path.join(os.path.dirname(paths[0]),
                               f".roop-provenance-transaction-{transaction_id}.json")
    _write_transaction_record(record, ledger_path, private)
    return {"transaction_id": transaction_id, "ledger_path": ledger_path, "record": record}


def recover_transaction_ledger(ledger_path: str, private_key: bytes) -> dict:
    """Verify every final byte, publish missing sidecars, and commit the signed job record."""
    public = public_key_bytes(private_key)
    key_id = key_id_for_public_key(public)
    verified = verify_transaction_ledger(ledger_path, {key_id: public})
    if verified.get("status") == "VERIFIED_UNTRUSTED_KEY_CONTENT":
        # Nothing is published from another key's record, so it must not read as a verified recovery.
        return {"status": "INCOMPLETE_TRANSACTION", "reason": "the job record is not signed by this PC's key"}
    if verified.get("status") != "VERIFIED_TRUSTED_KEY_AND_CONTENT":
        return verified
    record = verified["record"]
    if record["state"] == "COMMITTED":
        return verified
    root = os.path.dirname(os.path.abspath(ledger_path))
    # Windows can keep a just-deleted file's folder busy for a moment; that must not undo a verified recovery.
    with tempfile.TemporaryDirectory(prefix="roop-transaction-check-", ignore_cleanup_errors=True) as temp_dir:
        for index, name in enumerate(record["output_names"]):
            media_path = os.path.join(root, name)
            receipt_path = os.path.join(temp_dir, f"{index}.json")
            write_receipt(record["receipts"][name], receipt_path)
            result = verify_receipt(media_path, receipt_path, {key_id: public})
            if result.get("status") != "VERIFIED_TRUSTED_KEY_AND_CONTENT":
                return {"status": "INCOMPLETE_TRANSACTION",
                        "reason": f"final output {name!r} failed recovery verification: {result.get('status')}"}
    for name in record["output_names"]:
        write_receipt(record["receipts"][name], os.path.join(root, name) + ".provenance.json")
    record["state"] = "COMMITTED"
    _write_transaction_record(record, ledger_path, private_key)
    return {"status": "VERIFIED_TRUSTED_KEY_AND_CONTENT", "reason": "transaction recovered and committed",
            "record": record, "public_key": public, "key_id": key_id}


def publish_local_transaction(media_paths, *, disclosure: str, generator_version: str,
                              settings: Mapping[str, str | int | float | bool] | None = None,
                              hardware: str | None = None, exports: Mapping[str, dict] | None = None) -> list[dict]:
    """Prepare, recover/commit and verify one durable final-output receipt set."""
    paths = [os.path.abspath(os.fspath(path)) for path in media_paths]
    prepared = prepare_local_transaction(paths, disclosure=disclosure,
                                         generator_version=generator_version,
                                         settings=settings, hardware=hardware, exports=exports)
    private = load_or_create_local_key()
    result = recover_transaction_ledger(prepared["ledger_path"], private)
    if result.get("status") != "VERIFIED_TRUSTED_KEY_AND_CONTENT":
        raise RuntimeError(f"output transaction did not commit: {result.get('status')}: {result.get('reason')}")
    public = public_key_bytes(private)
    key_id = key_id_for_public_key(public)
    return [verify_receipt(path, path + ".provenance.json", {key_id: public}) for path in paths]
