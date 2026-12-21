from dataclasses import FrozenInstanceError, fields
import inspect
from types import SimpleNamespace

import pytest

from roop.ProcessMgr import ProcessMgr
from roop import recognizer_adaface as ada
from roop.recognition_registry import get_model_spec
from roop.track_permission import TrackPermission, get_track_permission


def _permission(**changes):
    values = {
        "run_generation": 7,
        "frame_index": 42,
        "track_id": 3,
        "source_index": 1,
        "visibility_state": "visible",
        "namespace_id": get_model_spec("default").embedding_space_id,
    }
    values.update(changes)
    return TrackPermission(**values)


def test_visible_exact_route_authorizes_only_its_live_generation_frame_and_source():
    permission = _permission()

    assert permission.identity_authorized is True
    assert permission.allows_identity(run_generation=7, frame_index=42, source_index=1)
    assert permission.allows_render(run_generation=7, frame_index=42,
                                    source_index=1, mask_available=False)
    assert not permission.allows_identity(run_generation=8, frame_index=42, source_index=1)
    assert not permission.allows_identity(run_generation=7, frame_index=43, source_index=1)
    assert not permission.allows_identity(run_generation=7, frame_index=42, source_index=0)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"source_index": None, "refusal_reason": "no source assignment"}, "no source assignment"),
        ({"refusal_reason": "ambiguous global assignment"}, "ambiguous global assignment"),
        ({"run_generation": None, "refusal_reason": "run generation unavailable"}, "run generation unavailable"),
        ({"frame_index": None, "refusal_reason": "frame index unavailable"}, "frame index unavailable"),
        ({"namespace_id": None, "refusal_reason": "identity namespace unavailable"}, "identity namespace unavailable"),
    ],
)
def test_refused_or_unverifiable_record_never_authorizes_identity(changes, reason):
    permission = _permission(**changes)

    assert permission.refusal_reason == reason
    assert not permission.identity_authorized
    assert not permission.allows_identity(run_generation=7, frame_index=42, source_index=1)


def test_missing_source_cannot_be_constructed_without_a_refusal_reason():
    with pytest.raises(ValueError, match="refused permission requires"):
        _permission(source_index=None)


def test_namespace_display_alias_is_not_accepted_as_an_embedding_space_id():
    with pytest.raises(ValueError, match="full embedding-space SHA-256"):
        _permission(namespace_id="w600k")


def test_imputed_geometry_requires_a_persistent_track_and_explicit_source():
    permission = _permission(visibility_state="imputed")
    untracked = _permission(track_id=None, visibility_state="imputed",
                            refusal_reason="imputed geometry without track identity")

    assert permission.identity_authorized is True
    assert not permission.allows_render(run_generation=7, frame_index=42,
                                        source_index=1, mask_available=True)
    assert not untracked.identity_authorized


def test_coast_requires_a_persistent_track_and_explicit_source():
    permission = _permission(visibility_state="coasted")
    untracked = _permission(track_id=None, visibility_state="coasted",
                            refusal_reason="coasted geometry without track identity")

    assert permission.identity_authorized is True
    assert not permission.allows_render(run_generation=7, frame_index=42,
                                        source_index=1, mask_available=True)
    assert not untracked.identity_authorized


@pytest.mark.parametrize("state", ["partial", "occluded", "unknown"])
def test_visibility_state_is_separate_from_identity_and_render_permission(state):
    permission = _permission(visibility_state=state)

    assert permission.identity_authorized
    assert not permission.allows_render(run_generation=7, frame_index=42,
                                        source_index=1, mask_available=False)
    assert permission.allows_render(run_generation=7, frame_index=42,
                                    source_index=1, mask_available=True) is (state == "partial")


def test_process_manager_stamps_identity_and_visibility_separately():
    manager = object.__new__(ProcessMgr)
    manager._dispatch_epoch = 12
    face = {"_track_id": 9}

    permission = manager._stamp_track_permission(face, 2, 41)
    assert permission is face["_track_permission"]
    assert permission.run_generation == 12
    assert permission.frame_index == 41
    assert permission.track_id == 9
    assert permission.source_index == 2
    model_name = "default" if not ada.ready() else "adaface"
    assert permission.namespace_id == get_model_spec(model_name).embedding_space_id
    assert permission.identity_authorized

    face["occlusion_state"] = "partial"
    partial = manager._stamp_track_permission(face, 2, 41)
    assert partial.visibility_state == "partial"
    assert partial.identity_authorized
    assert not manager._track_permission_allows_render(face, 2, 41)
    assert manager._track_permission_allows_render(face, 2, 41, mask_available=True)


def test_render_gate_is_wired_before_the_compositor_paste():
    source = inspect.getsource(ProcessMgr.process_face)
    assert source.index("_track_permission_allows_render") < source.index("self.paste_upscale(")


def test_process_face_checks_permission_freshness_and_source_before_work():
    manager = object.__new__(ProcessMgr)
    manager._dispatch_epoch = 12
    manager._tls = SimpleNamespace(frame_idx=41)
    frame = object()
    face = {"_track_permission": _permission()}

    assert manager.process_face(0, face, frame) is frame


def test_permission_is_frozen_and_contains_scalar_fields_only():
    permission = _permission()

    with pytest.raises(FrozenInstanceError):
        permission.source_index = 2
    assert {field.name for field in fields(permission)} == {
        "run_generation", "frame_index", "track_id", "source_index",
        "visibility_state", "namespace_id", "refusal_reason",
    }
    assert all(not isinstance(getattr(permission, field.name), (list, dict, set, tuple))
               for field in fields(permission))


def test_permission_reader_accepts_face_mapping_and_rejects_untyped_values():
    permission = _permission()

    assert get_track_permission({"_track_permission": permission}) is permission
    assert get_track_permission({"_track_permission": {"source_index": 1}}) is None
    assert get_track_permission(None) is None


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
