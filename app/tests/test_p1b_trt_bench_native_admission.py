"""The restorer batch benchmark must deny unreceipted native engine bytes."""

import importlib.util
from pathlib import Path
from unittest import mock

import pytest

from roop import model_integrity, trt_native_runner

REPO = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "bench_restorer_batch_p1b_test", REPO / "tools" / "bench_restorer_batch.py"
)
_BENCH = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BENCH)


def test_native_benchmark_arm_denies_missing_receipt_before_deserializer(tmp_path):
    source = tmp_path / "restoreformer.onnx"
    source.write_bytes(b"synthetic admitted source")
    engine = tmp_path / "restoreformer.engine"
    engine.write_bytes(b"unreceipted native engine")

    with mock.patch.object(
        model_integrity, "require_admitted_model_file", return_value=str(source)
    ), mock.patch.object(trt_native_runner, "NativeEngine") as deserialize:
        with pytest.raises(SystemExit, match="native engine is not admitted"):
            _BENCH.NativeArm("native:restoreformer", "restoreformer", str(source), engine_dir=tmp_path)

    deserialize.assert_not_called()


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
