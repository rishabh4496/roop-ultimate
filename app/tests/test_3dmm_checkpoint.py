"""Contracts for versioned, identity-bound 3DMM temporal checkpoints."""

import json
import os
import sys
from dataclasses import replace

import numpy as np
import pytest

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from roop.engine3d.checkpoint import (  # noqa: E402
    CheckpointIdentity,
    CheckpointInvalidatedError,
    CheckpointMismatchError,
    CheckpointState,
    deterministic_rng_seed,
    load_checkpoint,
    save_checkpoint,
)


def identity(**changes):
    values = dict(project_hash="project-a", input_hash="input-a", shot_id="shot-a", track_id="track-a",
                  pts=1.0, frame_index=30, config_hash="config-a", schema_hash="schema-a", model_hash="model-a",
                  calibration_hash="calibration-a", source_identity_hash="source-identity-a",
                  target_identity_hash="target-identity-a", source_cache_key="source-cache-a",
                  target_cache_key="target-cache-a", rig_hash="rig-a")
    values.update(changes)
    return CheckpointIdentity(**values)


def state(**changes):
    values = dict(raw_pose={"rotation": np.eye(3, dtype=np.float32), "translation": [0.1, 0.2, 1.0]},
                  smoothed_pose={"rotation": np.eye(3, dtype=np.float64)},
                  raw_pivot_translation=np.array([0.0, 0.1, 0.2]),
                  smoothed_pivot_translation=np.array([0.01, 0.1, 0.19]),
                  pivot_rates=np.array([0.2, 0.0, -0.1]),
                  articulation={"jaw": np.array([0.03]), "expression": [0.1, -0.2]},
                  gaze={"left": [0.0, 0.1], "right": [0.0, -0.1]},
                  spherical_harmonics=np.zeros((3, 9), dtype=np.float32), wrinkle_confidence=np.array([0.2, 0.8]),
                  ownership={"track": "track-a", "owner": "target"}, rng_seed=98231,
                  reset_metadata={"last_reset": "shot_start", "reason": "initial"}, previous_pts=0.967,
                  warmup_frames_remaining=2, warmup_policy="fixed-two-frames-v1",
                  source_identity_hash="source-identity-a", target_identity_hash="target-identity-a",
                  source_cache_key="source-cache-a", target_cache_key="target-cache-a", rig_hash="rig-a",
                  raw_rate=np.array([0.01, 0.02]), filtered_rate=np.array([0.03, 0.04]),
                  prior_flow_state={"flow": np.zeros((2, 3), dtype=np.float32)},
                  last_valid_state={"status": "valid", "pts": 0.967})
    values.update(changes)
    return CheckpointState(**values)


def test_round_trip_restores_full_temporal_state_and_seed_deterministically(tmp_path):
    path = tmp_path / "track.checkpoint.json"
    key = save_checkpoint(path, identity(), state())
    restored = load_checkpoint(path, identity(), next_pts=1.041, cut=False, max_gap_seconds=0.2)

    assert restored.identity_key == key == identity().key()
    assert restored.state.rng_seed == 98231
    np.testing.assert_array_equal(restored.state.raw_pose["rotation"], np.eye(3, dtype=np.float32))
    np.testing.assert_array_equal(restored.state.pivot_rates, [0.2, 0.0, -0.1])
    np.testing.assert_array_equal(restored.state.raw_pivot_translation, [0.0, 0.1, 0.2])
    np.testing.assert_array_equal(restored.state.smoothed_pivot_translation, [0.01, 0.1, 0.19])
    np.testing.assert_array_equal(restored.state.spherical_harmonics, np.zeros((3, 9), dtype=np.float32))
    assert restored.state.ownership["owner"] == "target"
    assert restored.state.source_identity_hash == "source-identity-a"
    assert restored.state.target_cache_key == "target-cache-a"
    assert restored.state.last_valid_state["status"] == "valid"
    np.testing.assert_array_equal(restored.state.raw_rate, [0.01, 0.02])
    np.testing.assert_array_equal(restored.state.prior_flow_state["flow"], np.zeros((2, 3), dtype=np.float32))
    assert restored.state.reset_metadata["reason"] == "initial"
    assert (restored.state.warmup_frames_remaining, restored.state.warmup_policy) == (2, "fixed-two-frames-v1")
    assert np.array_equal(np.random.default_rng(restored.state.rng_seed).integers(0, 2**31, 8),
                          np.random.default_rng(state().rng_seed).integers(0, 2**31, 8))


def test_checkpoint_rejects_raw_image_payloads(tmp_path):
    with pytest.raises(ValueError, match="raw imagery"):
        save_checkpoint(tmp_path / "bad.json", identity(),
                        replace(state(), raw_pose={"rotation": np.eye(3), "image": np.zeros((4, 4, 3))}))


def test_failed_atomic_replace_preserves_previous_checkpoint_and_rejects_partial_file(tmp_path, monkeypatch):
    path = tmp_path / "track.checkpoint.json"
    original = state()
    save_checkpoint(path, identity(), original)
    original_bytes = path.read_bytes()

    def fail_replace(_source, _destination):
        raise OSError("simulated replace failure")

    monkeypatch.setattr("roop.engine3d.checkpoint.os.replace", fail_replace)
    with pytest.raises(OSError, match="simulated"):
        save_checkpoint(path, identity(), replace(original, rng_seed=100))
    assert path.read_bytes() == original_bytes
    assert not list(tmp_path.glob("*.tmp"))

    path.write_text('{"format":"roop-engine3d-checkpoint",', encoding="utf-8")
    with pytest.raises(ValueError, match="missing or incomplete"):
        load_checkpoint(path, identity(), next_pts=1.01, cut=False, max_gap_seconds=0.2)


def test_rng_seed_is_stable_and_bound_to_project_shot_track_pts_and_config():
    original = identity()
    assert deterministic_rng_seed(original) == deterministic_rng_seed(original)
    assert deterministic_rng_seed(original) != deterministic_rng_seed(identity(project_hash="project-b"))
    assert deterministic_rng_seed(original) != deterministic_rng_seed(identity(shot_id="shot-b"))
    assert deterministic_rng_seed(original) != deterministic_rng_seed(identity(track_id="track-b"))
    assert deterministic_rng_seed(original) != deterministic_rng_seed(identity(pts=1.001))
    assert deterministic_rng_seed(original) != deterministic_rng_seed(identity(frame_index=31))
    assert deterministic_rng_seed(original) != deterministic_rng_seed(identity(config_hash="config-b"))


def test_schema_and_each_content_identity_change_invalidates_resume(tmp_path):
    path = tmp_path / "track.checkpoint.json"
    save_checkpoint(path, identity(), state())
    document = json.loads(path.read_text(encoding="utf-8"))
    document["schema_version"] = 999
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(CheckpointMismatchError, match="schema version"):
        load_checkpoint(path, identity(), next_pts=1.01, cut=False, max_gap_seconds=0.2)

    save_checkpoint(path, identity(), state())
    for field, changed in (("project_hash", "project-b"), ("input_hash", "input-b"),
                           ("shot_id", "shot-b"), ("track_id", "track-b"),
                           ("pts", 1.001), ("frame_index", 31), ("config_hash", "config-b"),
                           ("schema_hash", "schema-b"), ("model_hash", "model-b"),
                           ("calibration_hash", "calibration-b"),
                           ("source_identity_hash", "source-identity-b"),
                           ("target_identity_hash", "target-identity-b"),
                           ("source_cache_key", "source-cache-b"),
                           ("target_cache_key", "target-cache-b"), ("rig_hash", "rig-b")):
        with pytest.raises(CheckpointMismatchError, match="identity"):
            load_checkpoint(path, identity(**{field: changed}), next_pts=1.01, cut=False, max_gap_seconds=0.2)


def test_distinct_decoded_frames_with_same_pts_have_distinct_identity_keys():
    first = identity(pts=1.0, frame_index=30)
    second = identity(pts=1.0, frame_index=31)
    assert first.key() != second.key()


def test_vfr_resume_uses_monotonic_pts_and_invalidates_track_cut_or_gap(tmp_path):
    path = tmp_path / "track.checkpoint.json"
    save_checkpoint(path, identity(pts=10.0), state(previous_pts=9.967))
    # Irregular intervals are valid; continuity is based on seconds, not nominal FPS/frame number.
    assert load_checkpoint(path, identity(pts=10.0), next_pts=10.037, cut=False,
                           max_gap_seconds=0.2).next_pts == 10.037
    with pytest.raises(CheckpointInvalidatedError, match="cut"):
        load_checkpoint(path, identity(pts=10.0), next_pts=10.037, cut=True, max_gap_seconds=0.2)
    with pytest.raises(CheckpointInvalidatedError, match="gap"):
        load_checkpoint(path, identity(pts=10.0), next_pts=10.3, cut=False, max_gap_seconds=0.2)
    with pytest.raises(CheckpointInvalidatedError, match="follow"):
        load_checkpoint(path, identity(pts=10.0), next_pts=10.0, cut=False, max_gap_seconds=0.2)
    with pytest.raises(CheckpointMismatchError, match="identity"):
        load_checkpoint(path, identity(pts=10.0, track_id="replacement-track"), next_pts=10.037,
                        cut=False, max_gap_seconds=0.2)


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
