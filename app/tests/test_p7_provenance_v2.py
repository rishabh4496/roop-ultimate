"""Adversarial tests for Ed25519 receipts over exact final media bytes."""
import base64
import hashlib
import json
import os
import stat
import struct
import sys
import tempfile
import zlib
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
for _path in (_ROOT, _ROOT / "app"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from roop import provenance_v2 as pv  # noqa: E402


def _chunk(kind: bytes, data: bytes) -> bytes:
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


# A valid 1x1 RGB PNG, assembled with standard-library CRC and zlib functions.
PNG = (b"\x89PNG\r\n\x1a\n"
       + _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
       + _chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00"))
       + _chunk(b"IEND", b""))
KEY = b"k" * 32
PUBLIC = pv.public_key_bytes(KEY)
KEYS = {pv.key_id_for_public_key(PUBLIC): PUBLIC}
KEY_ID = next(iter(KEYS))


def _make(tmp: Path, data: bytes = PNG, key: bytes = KEY, key_id: str = KEY_ID):
    media = tmp / "out.png"
    media.write_bytes(data)
    receipt_path = tmp / "out.png.provenance.json"
    receipt = pv.build_receipt(str(media), key_id, key, "2.2", "AI-generated",
                               created_utc="2027-01-02T03:04:05+00:00")
    pv.write_receipt(receipt, str(receipt_path))
    return media, receipt_path


def _verify(media, receipt, keys=KEYS):
    return pv.verify_receipt(str(media), str(receipt), keys)["status"]


def test_signed_exact_bytes_verify_and_claim_no_third_party_origin():
    with tempfile.TemporaryDirectory() as d:
        media, receipt = _make(Path(d))
        res = pv.verify_receipt(str(media), str(receipt), KEYS)
        doc = json.loads(receipt.read_text(encoding="utf-8"))
        assert res["status"] == "VERIFIED_TRUSTED_KEY_AND_CONTENT"
        assert doc["manifest"]["size_bytes"] == len(PNG)
        assert doc["manifest"]["sha256"] == hashlib.sha256(PNG).hexdigest()
        assert "does not prove publisher identity" in res["origin_claim"]


def test_embedded_unknown_public_key_is_verified_but_not_trusted():
    with tempfile.TemporaryDirectory() as d:
        media, receipt = _make(Path(d))
        assert _verify(media, receipt, {}) == "VERIFIED_UNTRUSTED_KEY_CONTENT"


def test_payload_substitution_and_copied_receipt_are_content_mismatch():
    with tempfile.TemporaryDirectory() as d:
        media, receipt = _make(Path(d))
        media.write_bytes(PNG + b"\x01")
        assert _verify(media, receipt) == "CONTENT_MISMATCH"
        other = Path(d) / "other.png"
        other.write_bytes(PNG + b"\x02")
        assert _verify(other, receipt) == "CONTENT_MISMATCH"


def test_metadata_and_signature_tampering_are_rejected():
    with tempfile.TemporaryDirectory() as d:
        media, receipt = _make(Path(d))
        doc = json.loads(receipt.read_text(encoding="utf-8"))
        doc["manifest"]["disclosure"] = "no label"
        receipt.write_text(json.dumps(doc), encoding="utf-8")
        assert _verify(media, receipt) == "INVALID_SIGNATURE"
        doc = json.loads(receipt.read_text(encoding="utf-8"))
        value = base64.b64decode(doc["signature"]["value"])
        doc["manifest"]["disclosure"] = "AI-generated"
        doc["signature"]["value"] = base64.b64encode(value[:-1] + bytes([value[-1] ^ 1])).decode("ascii")
        receipt.write_text(json.dumps(doc), encoding="utf-8")
        assert _verify(media, receipt) == "INVALID_SIGNATURE"


def test_missing_media_and_receipt():
    with tempfile.TemporaryDirectory() as d:
        media, receipt = _make(Path(d))
        assert _verify(Path(d) / "gone.png", receipt) == "MISSING"
        assert _verify(media, Path(d) / "gone.json") == "MISSING"


def test_wrong_trusted_key_id_mapping_is_not_accepted_as_trusted():
    with tempfile.TemporaryDirectory() as d:
        media, receipt = _make(Path(d))
        assert _verify(media, receipt, {KEY_ID: b"z" * 32}) == "VERIFIED_UNTRUSTED_KEY_CONTENT"


def test_duplicate_keys_nonfinite_values_and_unknown_fields_are_rejected():
    with tempfile.TemporaryDirectory() as d:
        media, receipt = _make(Path(d))
        receipt.write_text('{"schema":"roop.provenance.v2","schema":"x"}', encoding="utf-8")
        assert _verify(media, receipt) == "INVALID_SIGNATURE"
        receipt.write_text('{"schema":"roop.provenance.v2","manifest":{"x":NaN},"signature":{}}',
                           encoding="utf-8")
        assert _verify(media, receipt) == "INVALID_SIGNATURE"
        doc = json.loads(_receipt_text(media, KEY_ID))
        doc["unexpected"] = "critical field"
        receipt.write_text(json.dumps(doc), encoding="utf-8")
        assert _verify(media, receipt) == "INVALID_SIGNATURE"


def _receipt_text(media: Path, key_id: str) -> str:
    receipt = pv.build_receipt(str(media), key_id, KEY, "2.2", "AI-generated",
                               created_utc="2027-01-02T03:04:05+00:00")
    return json.dumps(receipt)


def test_unsupported_container_and_legacy_v1_status():
    with tempfile.TemporaryDirectory() as d:
        media, receipt = _make(Path(d))
        media.write_bytes(b"plain text, not a container")
        assert _verify(media, receipt) == "UNSUPPORTED_CONTAINER"
        receipt.write_text(json.dumps({"schema": "roop.provenance.v1"}), encoding="utf-8")
        assert _verify(media, receipt) == "LEGACY_METADATA_ONLY"


def test_sniff_covers_supported_app_output_containers():
    assert pv._sniff(b"\x89PNG\r\n\x1a\n") == "png"
    assert pv._sniff(b"\xff\xd8\xff\xe0") == "jpeg"
    assert pv._sniff(b"RIFF\x00\x00\x00\x00WEBP") == "webp"
    assert pv._sniff(b"GIF89a") == "gif"
    assert pv._sniff(b"\x00\x00\x00\x18ftypisom") == "isobmff"
    assert pv._sniff(b"\x1a\x45\xdf\xa3") == "matroska"


def test_jcs_canonicalization_is_used_for_signed_payload():
    assert pv._canonical({"z": 1, "negative_zero": -0.0, "a": 2}) == b'{"a":2,"negative_zero":0,"z":1}'


def test_build_refuses_unknown_container_short_key_and_unzoned_time():
    with tempfile.TemporaryDirectory() as d:
        bad = Path(d) / "x.bin"
        bad.write_bytes(b"nope")
        try:
            pv.build_receipt(str(bad), KEY_ID, KEY, "2", "x", created_utc="2027-01-01T00:00:00+00:00")
        except ValueError:
            pass
        else:
            raise AssertionError("unsupported container accepted")
        with open(Path(d) / "x.png", "wb") as fh:
            fh.write(PNG)
        png = Path(d) / "x.png"
        for private, timestamp in ((b"short", "2027-01-01T00:00:00+00:00"),
                                   (KEY, "2027-01-01T00:00:00")):
            try:
                pv.build_receipt(str(png), KEY_ID, private, "2", "x", created_utc=timestamp)
            except ValueError:
                continue
            raise AssertionError("malformed key or timezone-free timestamp accepted")


def test_local_key_is_stable_and_created_without_overwriting():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "private" / "provenance.key"
        key = pv.load_or_create_local_key(path)
        assert len(key) == 32
        assert pv.load_or_create_local_key(path) == key
        assert path.read_bytes() == key
        if os.name != "nt":
            assert path.stat().st_mode & 0o077 == 0


def test_generated_private_key_and_key_id_are_stable():
    private = pv.new_signing_key()
    public = pv.public_key_bytes(private)
    assert len(private) == len(public) == 32
    assert pv.key_id_for_public_key(bytes(32)) == "ed25519-66687aadf862bd776c8fc18b"


def test_local_key_refuses_malformed_existing_key_without_replacing_it():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "provenance.key"
        path.write_bytes(b"not-a-key")
        try:
            pv.load_or_create_local_key(path)
        except ValueError:
            pass
        else:
            raise AssertionError("malformed existing local key accepted")
        assert path.read_bytes() == b"not-a-key"


def test_publish_local_receipt_syncs_and_verifies_temp_png(tmp_path, monkeypatch):
    key_path = tmp_path / "user-config" / "provenance.key"
    monkeypatch.setattr(pv, "local_signing_key_path", lambda: key_path)
    media = tmp_path / "final.png"
    media.write_bytes(PNG)

    result = pv.publish_local_receipt(media, disclosure="AI-generated", generator_version="test")

    private = pv.load_or_create_local_key(key_path)
    public = pv.public_key_bytes(private)
    key_id = pv.key_id_for_public_key(public)
    assert result["status"] == "VERIFIED_TRUSTED_KEY_AND_CONTENT"
    assert result["receipt_path"] == str(media) + ".provenance.json"
    assert pv.verify_receipt(str(media), result["receipt_path"], {key_id: public})["status"] == \
        "VERIFIED_TRUSTED_KEY_AND_CONTENT"


def test_prepared_output_transaction_recovers_sidecars_and_commits(tmp_path, monkeypatch):
    key_path = tmp_path / "user-config" / "provenance.key"
    monkeypatch.setattr(pv, "local_signing_key_path", lambda: key_path)
    media = [tmp_path / "a.png", tmp_path / "b.png"]
    media[0].write_bytes(PNG)
    media[1].write_bytes(PNG + b"tail")

    prepared = pv.prepare_local_transaction(media, disclosure="AI-generated",
                                            generator_version="test")
    assert not Path(str(media[0]) + ".provenance.json").exists()
    assert not Path(str(media[1]) + ".provenance.json").exists()
    private = pv.load_or_create_local_key(key_path)
    public = pv.public_key_bytes(private)
    key_id = pv.key_id_for_public_key(public)

    recovered = pv.recover_transaction_ledger(prepared["ledger_path"], private)

    assert recovered["status"] == "VERIFIED_TRUSTED_KEY_AND_CONTENT"
    ledger = pv.verify_transaction_ledger(prepared["ledger_path"], {key_id: public})
    assert ledger["record"]["state"] == "COMMITTED"
    assert all(Path(str(path) + ".provenance.json").is_file() for path in media)
    assert all(pv.verify_receipt(str(path), str(path) + ".provenance.json", {key_id: public})[
               "status"] == "VERIFIED_TRUSTED_KEY_AND_CONTENT" for path in media)


def test_transaction_ledger_state_is_signature_bound(tmp_path, monkeypatch):
    key_path = tmp_path / "user-config" / "provenance.key"
    monkeypatch.setattr(pv, "local_signing_key_path", lambda: key_path)
    media = tmp_path / "out.png"
    media.write_bytes(PNG)
    prepared = pv.prepare_local_transaction([str(media)], disclosure="AI-generated",
                                            generator_version="test")
    ledger_path = Path(prepared["ledger_path"])
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    ledger["state"] = "COMMITTED"
    ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
    assert pv.verify_transaction_ledger(str(ledger_path))["status"] == "INVALID_TRANSACTION"


def test_write_receipt_cleans_temp_on_failure_and_syncs_parent_directory(tmp_path, monkeypatch):
    path = tmp_path / "receipt.json"
    fsynced_directories = []
    real_fsync = pv.os.fsync

    def record_fsync(fd):
        if os.name != "nt" and stat.S_ISDIR(os.fstat(fd).st_mode):
            fsynced_directories.append(True)
        return real_fsync(fd)

    monkeypatch.setattr(pv.os, "fsync", record_fsync)
    with pytest.raises(TypeError):
        pv.write_receipt({"not-json": {1, 2}}, str(path))
    assert not path.exists()
    assert not list(tmp_path.glob("receipt.json.*.tmp"))

    pv.write_receipt({"schema": "ok"}, str(path))
    assert path.exists()
    if os.name != "nt":
        assert fsynced_directories == [True]


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
