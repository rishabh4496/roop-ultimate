"""P1B: recognition sessions are created only for admitted exact model paths."""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
sys.path.insert(0, str(APP))

pytest.importorskip("cv2")
pytest.importorskip("onnxruntime")

from roop import artifact_registry, recognition_engine, recognition_registry  # noqa: E402


@pytest.fixture
def synthetic_model():
    spec = recognition_registry.get_model_spec("default")
    with tempfile.TemporaryDirectory(dir=APP) as directory:
        model_dir = Path(directory)
        model_path = model_dir / spec.filename
        model_path.parent.mkdir(parents=True)
        model_bytes = b"synthetic recognition model fixture"
        model_path.write_bytes(model_bytes)
        record = {
            "id": "synthetic-recognition-fixture",
            "path": model_path.relative_to(ROOT).as_posix(),
            "disposition": "STRICT_FREE",
            "hash_status": "VERIFIED",
            "sha256": spec.sha256,
            "size_status": "VERIFIED",
            "expected_size_bytes": len(model_bytes),
        }
        yield spec, model_dir, model_path, record


def test_unadmitted_model_path_stops_before_ort_session(synthetic_model):
    _, model_dir, _, record = synthetic_model
    with (
        mock.patch.object(artifact_registry, "load_registry", return_value={"fixture": record}),
        mock.patch.object(artifact_registry, "is_admitted_path", return_value=False),
        mock.patch.object(recognition_engine.ort, "get_available_providers",
                          return_value=["CPUExecutionProvider"]),
        mock.patch.object(recognition_engine.ort, "InferenceSession") as create_session,
    ):
        with pytest.raises(RuntimeError, match="complete rights and dependency admission check"):
            recognition_engine.RecognitionInferenceEngine("default", str(model_dir), device="cpu")

    create_session.assert_not_called()


def test_admitted_model_path_is_passed_to_ort_session(synthetic_model):
    spec, model_dir, model_path, record = synthetic_model
    session = mock.Mock()
    session.get_inputs.return_value = [SimpleNamespace(name="input.1")]
    session.get_outputs.return_value = [SimpleNamespace(name="output.1")]
    session.get_providers.return_value = ["CPUExecutionProvider"]
    session.run.return_value = [np.zeros((1, spec.output_dim), dtype=np.float32)]

    with (
        mock.patch.object(artifact_registry, "load_registry", return_value={"fixture": record}),
        mock.patch.object(artifact_registry, "is_admitted_path", return_value=True),
        mock.patch.object(recognition_registry, "compute_file_sha256", return_value=spec.sha256),
        mock.patch.object(recognition_engine.ort, "get_available_providers",
                          return_value=["CPUExecutionProvider"]),
        mock.patch.object(recognition_engine.ort, "InferenceSession", return_value=session) as create_session,
    ):
        engine = recognition_engine.RecognitionInferenceEngine("default", str(model_dir), device="cpu")

    resolved_path = str(model_path.resolve())
    assert engine.model_path == resolved_path
    create_session.assert_called_once()
    assert create_session.call_args.args[0] == resolved_path


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
