"""P1B tests for CLIPSeg and ViTSeg local model-load boundaries."""

import pickle
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from clip import clipseg, vitseg


def test_clipseg_direct_constructor_requires_pipeline_admission_before_clip_load():
    with mock.patch.object(clipseg.artifact_registry, "is_admitted", return_value=False), \
         mock.patch("clip.load") as load:
        with pytest.raises(RuntimeError, match="exact model and dependency rights"):
            clipseg.CLIPDenseBase("ViT-B/16", None, 64, "fixed", None)

    load.assert_not_called()


def test_clipseg_admitted_prompt_cache_does_not_unpickle_cwd_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "precomputed_prompt_vectors.pickle").write_bytes(b"untrusted pickle")
    model = torch.nn.Module()
    model.visual = torch.nn.Identity()
    with mock.patch.object(clipseg.artifact_registry, "is_admitted", return_value=True), \
         mock.patch("clip.load", return_value=(model, None)), \
         mock.patch.object(pickle, "load") as load:
        dense = clipseg.CLIPDenseBase("ViT-B/16", None, 64, "fixed", None)

    assert dense.precomputed_prompts == {}
    load.assert_not_called()


def test_vitseg_stays_blocked_even_if_pipeline_record_is_marked_admitted():
    create_model = mock.Mock()
    with mock.patch.dict(sys.modules, {"timm": SimpleNamespace(create_model=create_model)}), \
         mock.patch.object(pickle, "load") as load:
        with pytest.raises(RuntimeError, match="no exact admitted local byte binding"):
            vitseg.VITDensePredT()

    create_model.assert_not_called()
    load.assert_not_called()


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
