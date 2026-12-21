"""P2C swapper boundary tests; synthetic admission never claims model execution."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from roop import face_util, model_integrity, recognition_registry
from roop.processors.FaceSwapInsightFace import FaceSwapInsightFace, SWAP_MODELS
from roop.processors.frame import onnx_swappers
from roop.swapper_contract import (
    EmbeddingBoundaryError,
    contract_for,
    validate_source_face_embedding,
)


def _unit_vector(width=512):
    vector = np.zeros(width, dtype=np.float32)
    vector[0] = 1.0
    return vector


def test_contract_publishes_registered_default_namespace_and_width():
    source_spec = recognition_registry.get_model_spec("default")
    contract = contract_for("inswapper", SWAP_MODELS["inswapper"])

    assert contract.source_embedding_dim == source_spec.output_dim == 512
    assert contract.embedding_space_id == source_spec.embedding_space_id
    assert contract.as_dict()["embedding_space_id"] == source_spec.embedding_space_id


def test_identity_boundary_accepts_matching_default_space_and_rejects_other_space():
    contract = contract_for("inswapper", SWAP_MODELS["inswapper"])
    valid_face = {
        "embedding": _unit_vector(contract.source_embedding_dim),
        "embedding_space_id": contract.embedding_space_id,
    }
    accepted = validate_source_face_embedding(valid_face, contract)
    assert accepted.shape == (1, contract.source_embedding_dim)

    wrong_face = dict(valid_face, embedding_space_id="other-recognition-space")
    with pytest.raises(EmbeddingBoundaryError) as caught:
        validate_source_face_embedding(wrong_face, contract)
    assert caught.value.code == "source_embedding_namespace_mismatch"
    assert caught.value.as_dict()["ok"] is False


def test_identity_boundary_rejects_width_mismatch_with_machine_readable_code():
    contract = contract_for("inswapper", SWAP_MODELS["inswapper"])
    face = {"embedding": _unit_vector(128), "embedding_space_id": contract.embedding_space_id}
    with pytest.raises(EmbeddingBoundaryError) as caught:
        validate_source_face_embedding(face, contract)
    assert caught.value.code == "source_embedding_width_mismatch"


@pytest.mark.parametrize("model_key", ["hyperswap", "inswapper", "hififace"])
def test_faceswap_validates_namespace_before_cached_latent_lookup(model_key):
    contract = contract_for(model_key, SWAP_MODELS[model_key])
    processor = object.__new__(FaceSwapInsightFace)
    processor.embedding_mode = SWAP_MODELS[model_key]["embedding"]
    processor.model_contract = contract
    processor.loaded_model_key = model_key

    # A cache entry must not allow a differently labelled, equal-width vector through.
    face = {
        "embedding": _unit_vector(contract.source_embedding_dim),
        "embedding_space_id": "unrelated-512d-space",
        f"_latent_{model_key}": np.zeros((1, 512), np.float32),
    }
    with pytest.raises(EmbeddingBoundaryError) as caught:
        processor._compute_latent(face)
    assert caught.value.code == "source_embedding_namespace_mismatch"


def test_faceswap_accepts_synthetic_valid_source_at_converter_boundary():
    contract = contract_for("hififace", SWAP_MODELS["hififace"])
    calls = []

    def convert(_outputs, feed):
        calls.append(feed["input"].copy())
        return [np.ones((1, 512), np.float32)]

    processor = object.__new__(FaceSwapInsightFace)
    processor.embedding_mode = "converted_raw"
    processor.model_contract = contract
    processor.loaded_model_key = "hififace"
    processor.converter_input = "input"
    processor.converter = SimpleNamespace(run=convert)
    face = {
        "embedding": _unit_vector(contract.source_embedding_dim),
        "embedding_space_id": contract.embedding_space_id,
    }

    latent = processor._compute_latent(face)
    assert latent.shape == (1, 512)
    assert len(calls) == 1
    assert calls[0].shape == (1, contract.source_embedding_dim)


def test_onnx_frame_swapper_refuses_unlabelled_and_accepts_tagged_face(monkeypatch):
    source_spec = recognition_registry.get_model_spec("default")
    processor = onnx_swappers.OnnxSpecSwapper(spec_key="hyperswap")
    processor.session = object()
    processor.input_specs = {"target": object(), "source": object()}
    monkeypatch.setattr(onnx_swappers, "validate_tensor", lambda value, *_args, **_kwargs: value)
    crop = np.zeros((processor.model_output_size, processor.model_output_size, 3), dtype=np.uint8)

    with pytest.raises(EmbeddingBoundaryError) as caught:
        processor.pre_process(crop, {"embedding": _unit_vector(source_spec.output_dim)})
    assert caught.value.code == "source_embedding_namespace_missing"

    face = {
        "embedding": _unit_vector(source_spec.output_dim),
        "embedding_space_id": source_spec.embedding_space_id,
    }
    feed = processor.pre_process(crop, face)
    assert feed[processor.embed_input_name].shape == (1, source_spec.output_dim)


def test_blocked_bundle_never_reaches_namespace_qualification(tmp_path, monkeypatch):
    spec = recognition_registry.get_model_spec("default")
    model_path = str(tmp_path)
    recognition_file = tmp_path / "models" / spec.filename
    recognition_file.parent.mkdir(parents=True)
    recognition_file.write_bytes(b"synthetic placeholder; not a model")

    calls = []

    def blocked(path):
        calls.append(path)
        raise model_integrity.DownloadError("rights status blocks this artifact")

    monkeypatch.setattr(model_integrity, "require_admitted_model_file", blocked)
    monkeypatch.setattr(
        recognition_registry,
        "compute_file_sha256",
        lambda _path: pytest.fail("hash comparison must not run after admission refusal"),
    )
    with pytest.raises(model_integrity.DownloadError, match="rights status blocks"):
        face_util._admit_buffalo_l_embedding_namespace(model_path, [str(recognition_file)])
    assert calls == [str(recognition_file)]


def test_synthetic_admitted_bundle_needs_exact_default_spec_hash(tmp_path, monkeypatch):
    """Mocks admission + digest only; it proves the gate, not licensed model execution."""
    spec = recognition_registry.get_model_spec("default")
    model_path = str(tmp_path)
    recognition_file = tmp_path / "models" / spec.filename
    auxiliary_file = recognition_file.parent / "det_10g.onnx"
    recognition_file.parent.mkdir(parents=True)
    recognition_file.write_bytes(b"synthetic placeholder; not a model")
    auxiliary_file.write_bytes(b"synthetic auxiliary placeholder")

    admitted = []
    monkeypatch.setattr(model_integrity, "require_admitted_model_file", lambda path: admitted.append(path) or path)
    monkeypatch.setattr(recognition_registry, "compute_file_sha256", lambda _path: spec.sha256)
    namespace = face_util._admit_buffalo_l_embedding_namespace(
        model_path, [str(recognition_file), str(auxiliary_file)])

    assert namespace == spec.embedding_space_id
    assert admitted == [str(recognition_file), str(auxiliary_file)]


def test_synthetic_admitted_bundle_with_wrong_digest_refuses_namespace(tmp_path, monkeypatch):
    spec = recognition_registry.get_model_spec("default")
    model_path = str(tmp_path)
    recognition_file = tmp_path / "models" / spec.filename
    recognition_file.parent.mkdir(parents=True)
    recognition_file.write_bytes(b"synthetic placeholder; not a model")
    monkeypatch.setattr(model_integrity, "require_admitted_model_file", lambda path: path)
    monkeypatch.setattr(recognition_registry, "compute_file_sha256", lambda _path: "0" * 64)

    with pytest.raises(RuntimeError, match="do not match"):
        face_util._admit_buffalo_l_embedding_namespace(model_path, [str(recognition_file)])


def test_face_namespace_stamping_requires_admitted_analyser_marker():
    spec = recognition_registry.get_model_spec("default")
    face = {"embedding": _unit_vector(spec.output_dim)}
    face_util._stamp_admitted_embedding_namespace(SimpleNamespace(), [face])
    assert "embedding_space_id" not in face

    admitted_fa = SimpleNamespace(_roop_admitted_embedding_space_id=spec.embedding_space_id)
    face_util._stamp_admitted_embedding_namespace(admitted_fa, [face])
    assert face["embedding_space_id"] == spec.embedding_space_id


def test_face_namespace_stamping_does_not_overwrite_conflicting_claim():
    face = {"embedding": _unit_vector(), "embedding_space_id": "different-space"}
    admitted_fa = SimpleNamespace(
        _roop_admitted_embedding_space_id=recognition_registry.get_model_spec("default").embedding_space_id)
    with pytest.raises(RuntimeError, match="conflicts"):
        face_util._stamp_admitted_embedding_namespace(admitted_fa, [face])



def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
