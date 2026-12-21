"""Project media references carry a content hash; changed or lost media must not resolve silently."""

import os
import sys

import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop import project_io  # noqa: E402


def _clip(path, payload=b"frame-bytes"):
    path.write_bytes(payload)
    return str(path)


def test_reference_records_content_hash_and_missing_media_has_none(tmp_path):
    project = tmp_path / "show.roop"
    clip = _clip(tmp_path / "clip.mp4")
    assert "sha256" in project_io.media_reference(clip, str(project), kind="target")
    missing = project_io.media_reference(str(tmp_path / "gone.mp4"), str(project), kind="target")
    assert "sha256" not in missing


def test_unchanged_media_resolves_to_the_saved_file(tmp_path):
    project = tmp_path / "show.roop"
    clip = _clip(tmp_path / "clip.mp4")
    reference = project_io.media_reference(clip, str(project), kind="target")
    assert project_io.resolve_media(reference, str(project)) == os.path.abspath(clip)


def test_changed_media_is_refused(tmp_path):
    project = tmp_path / "show.roop"
    clip = tmp_path / "clip.mp4"
    reference = project_io.media_reference(_clip(clip), str(project), kind="target")
    clip.write_bytes(b"re-cut clip, same name")
    with pytest.raises(project_io.MediaMismatchError, match="no longer matches"):
        project_io.resolve_media(reference, str(project))


def test_lost_media_is_refused_instead_of_returning_a_dead_path(tmp_path):
    project = tmp_path / "show.roop"
    clip = tmp_path / "clip.mp4"
    reference = project_io.media_reference(_clip(clip), str(project), kind="target")
    clip.unlink()
    with pytest.raises(project_io.MediaMismatchError, match="missing"):
        project_io.resolve_media(reference, str(project))


def test_moved_project_relinks_through_the_absolute_path_when_the_bytes_match(tmp_path):
    project = tmp_path / "show.roop"
    clip = _clip(tmp_path / "clip.mp4")
    reference = project_io.media_reference(clip, str(project), kind="target")
    moved_project = tmp_path / "elsewhere" / "show.roop"
    moved_project.parent.mkdir()
    # The relative path no longer exists from the moved project, but the absolute path still matches.
    assert project_io.resolve_media(reference, str(moved_project)) == os.path.abspath(clip)


def test_legacy_reference_without_a_hash_resolves_exactly_as_before(tmp_path):
    project = tmp_path / "show.roop"
    legacy = {"id": "old", "kind": "target", "absolute_path": str(tmp_path / "gone.mp4"),
              "relative_path": "gone.mp4", "name": "gone.mp4"}
    # Old projects open and resolve to the absolute fallback, even if the file is missing; no hash, no refusal.
    assert project_io.resolve_media(legacy, str(project)) == os.path.abspath(str(tmp_path / "gone.mp4"))


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
