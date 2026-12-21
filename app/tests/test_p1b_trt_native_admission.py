"""P1B negative tests for opt-in native TensorRT engine admission."""

import hashlib
import json
import os
from unittest import mock

import pytest

from roop import model_integrity, trt_native_runner


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def test_native_engine_rejects_missing_digest_receipt_before_deserialization(tmp_path):
    source = tmp_path / "restoreformer.onnx"
    engine = tmp_path / "restoreformer.engine"
    source.write_bytes(b"admitted onnx")
    engine.write_bytes(b"synthetic engine")
    engine.with_suffix(".json").write_text(json.dumps({"model": str(source)}), encoding="utf-8")

    with mock.patch.object(model_integrity, "require_admitted_model_file", return_value=str(source)), \
         mock.patch.object(trt_native_runner, "NativeEngine") as construct:
        with pytest.raises(RuntimeError, match="no independent trusted build receipt"):
            trt_native_runner.NativeSession(str(engine), onnx_path=str(source))

    construct.assert_not_called()


def test_native_engine_denies_forged_engine_and_sidecar_pair(tmp_path):
    source = tmp_path / "restoreformer.onnx"
    engine = tmp_path / "restoreformer.engine"
    source_bytes, forged_bytes = b"admitted onnx", b"forged engine"
    source.write_bytes(source_bytes)
    engine.write_bytes(forged_bytes)
    engine.with_suffix(".json").write_text(json.dumps({
        "source_sha256": _sha(source_bytes),
        "engine_sha256": _sha(forged_bytes),
    }), encoding="utf-8")

    with mock.patch.object(model_integrity, "require_admitted_model_file", return_value=str(source)), \
         mock.patch.dict(trt_native_runner.TRUSTED_NATIVE_RECEIPTS, {}, clear=True), \
         mock.patch.object(trt_native_runner, "NativeEngine") as construct:
        with pytest.raises(RuntimeError, match="no independent trusted build receipt"):
            trt_native_runner.NativeSession(str(engine), onnx_path=str(source))

    construct.assert_not_called()

    # Even if an independent trusted receipt exists for the original engine, forging
    # both the engine and adjacent JSON sidecar together must still be denied.
    independent = {
        "source_sha256": _sha(source_bytes),
        "engine_sha256": _sha(b"original engine"),
    }
    with mock.patch.object(model_integrity, "require_admitted_model_file", return_value=str(source)), \
         mock.patch.object(trt_native_runner, "NativeEngine") as construct:
        with pytest.raises(RuntimeError, match="do not match their independent trusted receipt"):
            trt_native_runner.NativeSession(
                str(engine), onnx_path=str(source), trusted_receipt=independent,
            )

    construct.assert_not_called()


def test_native_session_rejects_missing_onnx_provenance_before_deserialization():
    with mock.patch.object(trt_native_runner, "NativeEngine") as construct:
        with pytest.raises(RuntimeError, match="requires an admitted ONNX source path"):
            trt_native_runner.NativeSession("synthetic.engine")

    construct.assert_not_called()


def test_native_engine_rejects_unverified_bytes_before_tensorRT_import():
    with pytest.raises(RuntimeError, match="requires digest-verified bytes"):
        trt_native_runner.NativeEngine("synthetic.engine")


def test_native_engine_receipt_binds_exact_source_and_engine_bytes(tmp_path):
    source = tmp_path / "restoreformer.onnx"
    engine = tmp_path / "restoreformer.engine"
    source_bytes, engine_bytes = b"admitted onnx", b"synthetic engine"
    source.write_bytes(source_bytes)
    engine.write_bytes(engine_bytes)
    trusted = {
        "source_sha256": _sha(source_bytes),
        "engine_sha256": _sha(engine_bytes),
    }

    with mock.patch.object(model_integrity, "require_admitted_model_file", return_value=str(source)), \
         mock.patch.object(trt_native_runner, "NativeEngine") as construct:
        result = trt_native_runner.admitted_native_engine_bytes(
            str(engine), str(source), trusted_receipt=trusted,
        )
        assert result == engine_bytes
        session = trt_native_runner.NativeSession(
            str(engine), onnx_path=str(source), trusted_receipt=trusted,
        )

    assert session.engine_path == str(engine)
    assert construct.call_args.kwargs["engine_bytes"] == engine_bytes
    engine.write_bytes(b"tampered engine")
    with mock.patch.object(model_integrity, "require_admitted_model_file", return_value=str(source)):
        with pytest.raises(RuntimeError, match="do not match their independent trusted receipt"):
            trt_native_runner.admitted_native_engine_bytes(
                str(engine), str(source), trusted_receipt=trusted,
            )


def test_native_engine_receipt_lookup_normalizes_case(tmp_path):
    source = tmp_path / "restoreformer.onnx"
    engine = tmp_path / "RestoreFormer.engine"
    source_bytes, engine_bytes = b"admitted onnx", b"synthetic engine"
    source.write_bytes(source_bytes)
    engine.write_bytes(engine_bytes)
    trusted = {
        "source_sha256": _sha(source_bytes),
        "engine_sha256": _sha(engine_bytes),
    }
    variant = os.path.join(str(tmp_path), "restoreformer.ENGINE")
    if os.path.normcase(variant) != os.path.normcase(str(engine)):
        pytest.skip("filesystem path normalization is case-sensitive")

    with mock.patch.object(model_integrity, "require_admitted_model_file", return_value=str(source)), \
         mock.patch.dict(
             trt_native_runner.TRUSTED_NATIVE_RECEIPTS,
             {os.path.normcase(str(engine)): trusted},
             clear=True,
         ):
        result = trt_native_runner.admitted_native_engine_bytes(variant, str(source))

    assert result == engine_bytes


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
