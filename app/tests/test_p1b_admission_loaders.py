"""P1B negative tests for model loaders with no admitted artifact records."""

import pickle
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

from clip import vitseg
from roop import face_util, model_integrity
from roop.processors import Enhance_DMDNet


def test_buffalo_bundle_is_denied_before_face_analysis_constructs_sessions(tmp_path):
    app_root = tmp_path / "app"
    model_dir = app_root / "models" / "buffalo_l"
    model_dir.mkdir(parents=True)
    (model_dir / "det_10g.onnx").write_bytes(b"unqualified synthetic bytes")

    with mock.patch.object(face_util, "resolve_relative_path", return_value=str(app_root)), \
         mock.patch.object(model_integrity, "require_admitted_model_file",
                           side_effect=RuntimeError("model path is not uniquely admitted for STRICT_FREE use")), \
         mock.patch.object(face_util.insightface.app, "FaceAnalysis") as construct:
        with pytest.raises(RuntimeError, match="not uniquely admitted"):
            face_util._build_face_analyser()

    construct.assert_not_called()


def test_dmdnet_is_denied_before_network_or_checkpoint_deserialization():
    processor = Enhance_DMDNet.Enhance_DMDNet()
    with mock.patch.object(model_integrity, "require_admitted_model_file",
                           side_effect=RuntimeError("model path is not uniquely admitted for STRICT_FREE use")), \
         mock.patch.object(Enhance_DMDNet, "DMDNet") as construct, \
         mock.patch.object(Enhance_DMDNet.torch, "load") as load:
        with pytest.raises(RuntimeError, match="not uniquely admitted"):
            processor.create("cpu")

    construct.assert_not_called()
    load.assert_not_called()


def test_vitseg_is_denied_before_timm_download_or_pickle_loading():
    create_model = mock.Mock()
    with mock.patch.object(vitseg.torch, "load") as load, \
         mock.patch.object(pickle, "load") as pickle_load, \
         mock.patch.dict(sys.modules, {"timm": SimpleNamespace(create_model=create_model)}):
        with pytest.raises(RuntimeError, match="no exact admitted local byte binding"):
            vitseg.VITDensePredT()

    create_model.assert_not_called()
    load.assert_not_called()
    pickle_load.assert_not_called()


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
