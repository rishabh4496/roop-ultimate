"""Tests for Stage 1 asset capability, synthetic fixtures, and cache contracts."""

import json
import os
import sys
from dataclasses import replace

import numpy as np
import pytest

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from roop.engine3d.cache import cache_key, calibration_record, write_json_atomic  # noqa: E402
from roop.engine3d.capabilities import CapabilityRegistry  # noqa: E402
from roop.engine3d.fixtures import create_synthetic_head_fixture  # noqa: E402


def test_synthetic_fixture_is_deterministic_and_keeps_uv_seam_indices_independent():
    first = create_synthetic_head_fixture(rings=3, segments=6)
    second = create_synthetic_head_fixture(rings=3, segments=6)
    np.testing.assert_array_equal(first.T_bar, second.T_bar)
    np.testing.assert_array_equal(first.triangles, second.triangles)
    np.testing.assert_array_equal(first.uv_faces, second.uv_faces)
    assert first.provenance.synthetic is True
    assert "not a production asset" in first.provenance.rights_status
    assert first.uv_faces.shape == first.triangles.shape
    assert first.uv.shape[0] != first.T_bar.shape[0]
    assert first.uv_faces.max() >= first.T_bar.shape[0]


def test_model_asset_validation_rejects_non_normalized_skinning_weights():
    asset = create_synthetic_head_fixture(rings=3, segments=6)
    with pytest.raises(ValueError, match="skinning-weight"):
        replace(asset, weights=np.zeros_like(asset.weights))


def test_provider_listing_does_not_claim_model_validation_and_assets_are_explicit():
    registry = CapabilityRegistry()
    assert registry.assets == {}
    registry.record_preflight({"available_providers": ["CPUExecutionProvider"],
                               "active_provider": "CPUExecutionProvider"})
    record = registry.providers["CPUExecutionProvider"]
    assert record.runtime_listed is True
    assert record.preflight_usable is True
    assert record.model_validated is False

    asset = create_synthetic_head_fixture(rings=3, segments=6)
    recorded = registry.register_asset("synthetic-head-test-only", asset)
    assert recorded.synthetic is True
    assert recorded.provenance_status == "unverified"
    assert recorded.geometry_validated is True and recorded.uv_validated is True


def test_registration_derives_validation_flags_from_real_topology():
    asset = create_synthetic_head_fixture(rings=3, segments=6)
    registry = CapabilityRegistry()
    flipped = asset.triangles.copy()
    flipped[0] = flipped[0][::-1]  # one reversed face: adjacent faces now disagree on winding
    broken = replace(asset, triangles=flipped)
    recorded = registry.register_asset("broken", broken)
    assert recorded.geometry_validated is False and recorded.uv_validated is False


def test_registered_support_flags_are_read_only():
    asset = create_synthetic_head_fixture(rings=3, segments=6)
    recorded = CapabilityRegistry().register_asset("a", asset, support={"x": True})
    with pytest.raises(TypeError):
        recorded.support["x"] = False


def test_cache_key_binds_asset_inputs_calibration_crop_config_and_code_version():
    calibration = {"K": np.eye(3, dtype=np.float32), "shot_id": "shot-a"}
    arguments = dict(
        asset_hash="asset-digest",
        input_hashes=("input-a", "input-b"),
        calibration=calibration,
        crop_transform=np.eye(3),
        schema_version=1,
        config={"iterations": 4},
        code_version="test-revision",
    )
    base = cache_key(**arguments)
    assert cache_key(**arguments) == base
    changed_crop = dict(arguments, crop_transform=np.array(((1, 0, 2), (0, 1, 0), (0, 0, 1))))
    assert cache_key(**changed_crop) != base
    changed_code = dict(arguments, code_version="next-revision")
    assert cache_key(**changed_code) != base


def test_calibration_record_preserves_per_shot_camera_and_crop_assumptions():
    from roop.engine3d.contracts import Calibration

    calibration = Calibration(
        image_size=(1280, 720),
        K=np.array(((900.0, 0.0, 640.0), (0.0, 900.0, 360.0), (0.0, 0.0, 1.0))),
        distortion=None,
        crop_transform=np.array(((0.5, 0.0, -20.0), (0.0, 0.5, -30.0), (0.0, 0.0, 1.0))),
        rectified=True,
        shot_id="shot-7",
        metric_quality="assumed",
    )
    record = calibration_record(calibration)
    assert record["image_size"] == [1280, 720]
    assert record["K"][0][0] == 900.0
    assert record["distortion"] is None
    assert record["crop_transform"][0][2] == -20.0
    assert record["shot_id"] == "shot-7"
    assert record["metric_quality"] == "assumed"


def test_versioned_json_metadata_is_atomically_serialized(tmp_path):
    destination = tmp_path / "cache.json"
    write_json_atomic(destination, {"status": "ready", "frame_ids": [3, 4]}, schema_version=7)
    data = json.loads(destination.read_text(encoding="utf-8"))
    assert data == {"schema_version": 7, "payload": {"status": "ready", "frame_ids": [3, 4]}}


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
