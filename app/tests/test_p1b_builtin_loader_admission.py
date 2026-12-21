"""P1B: exact rights/byte admission happens before built-in model use."""
import hashlib
import importlib
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
os.sys.path.insert(0, str(APP))

from roop import artifact_registry, model_integrity  # noqa: E402


def _record(path, data):
    return {
        "path": path,
        "expected_size_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_status": "VERIFIED",
        "hash_status": "VERIFIED",
    }


@pytest.fixture
def local_model():
    with tempfile.TemporaryDirectory(dir=APP) as directory:
        path = Path(directory) / "fixture.onnx"
        expected = b"good"
        path.write_bytes(expected)
        relative = path.relative_to(ROOT).as_posix()
        yield str(path), _record(relative, expected)


def _run_colorizer_before_session(path, record, *, admitted):
    module = importlib.import_module("roop.processors.Frame_Colorizer")
    processor = module.Frame_Colorizer()
    processor.plugin_options = None
    processor.model_colorizer = None
    processor.prev_type = None
    with (mock.patch.object(module, "resolve_relative_path", return_value=path),
          mock.patch.object(artifact_registry, "load_registry", return_value={"fixture": record}),
          mock.patch.object(artifact_registry, "is_admitted_path", return_value=admitted),
          mock.patch("roop.strict_session.create_strictly_accelerated_session") as create):
        with pytest.raises(model_integrity.DownloadError):
            processor.Initialize({"devicename": "cpu", "subtype": "deoldify_artistic"})
        create.assert_not_called()


def test_unadmitted_path_stops_before_ort_session(local_model):
    path, record = local_model
    _run_colorizer_before_session(path, record, admitted=False)


def test_tampered_bytes_stop_before_ort_session(local_model):
    path, record = local_model
    Path(path).write_bytes(b"evil")  # same size; the SHA check must still fail
    _run_colorizer_before_session(path, record, admitted=True)


def test_dmdnet_stops_before_module_or_torch_load():
    module = importlib.import_module("roop.processors.Enhance_DMDNet")
    processor = module.Enhance_DMDNet()
    with (mock.patch.object(model_integrity, "require_admitted_model_file",
                            side_effect=model_integrity.DownloadError("blocked")),
          mock.patch.object(module, "DMDNet") as construct,
          mock.patch.object(module.torch, "load") as load):
        with pytest.raises(model_integrity.DownloadError):
            processor.create("cpu")
        construct.assert_not_called()
        load.assert_not_called()


def test_dmdnet_loads_admitted_state_dict_without_pickle_execution():
    module = importlib.import_module("roop.processors.Enhance_DMDNet")
    processor = module.Enhance_DMDNet()
    model_path = str(APP / "models" / "DMDNet.pth")
    model = mock.MagicMock()
    model.parameters.return_value = []
    with (mock.patch.object(model_integrity, "require_admitted_model_file", return_value=model_path),
          mock.patch.object(module, "DMDNet", return_value=model),
          mock.patch.object(module.torch, "load", return_value={}) as load):
        processor.create("cpu")
    load.assert_called_once_with(model_path, map_location="cpu", weights_only=True)


def test_clip_state_dict_loader_disables_pickle_execution():
    module = importlib.import_module("clip.clip")
    model = mock.MagicMock()
    model.visual.input_resolution = 224
    model.to.return_value = model
    model.float.return_value = model

    def reject_jit_after_reading(handle, **_kwargs):
        handle.read(1)
        raise RuntimeError("not a JIT archive")

    def load_state(handle, **kwargs):
        assert handle.tell() == 0
        assert kwargs == {"map_location": "cpu", "weights_only": True}
        return {"weight": "tensor"}

    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "synthetic-clip.pt"
        checkpoint.write_bytes(b"fixture")
        with (mock.patch.object(module, "_record_for_path", return_value={"id": "fixture"}),
              mock.patch.object(module, "verify_admitted_file"),
              mock.patch.object(module.torch.jit, "load", side_effect=reject_jit_after_reading),
              mock.patch.object(module.torch, "load", side_effect=load_state) as load,
              mock.patch.object(module, "build_model", return_value=model),
              mock.patch.object(module, "_transform", return_value="preprocess")):
            loaded, preprocess = module.load(str(checkpoint), device="cpu")
    assert loaded is model
    assert preprocess == "preprocess"
    load.assert_called_once()


def test_clipseg_failed_checkpoint_load_can_retry_cleanly():
    module = importlib.import_module("roop.processors.Mask_Clip2Seg")
    processor = module.Mask_Clip2Seg()

    class Model:
        def eval(self):
            return self

        def load_state_dict(self, _state, strict=False):
            assert strict is False

        def to(self, _device):
            return self

    constructor = mock.Mock(side_effect=[Model(), Model()])
    with (mock.patch.object(module, "is_admitted", return_value=True),
          mock.patch.object(module, "CLIPDensePredT", constructor),
          mock.patch.object(module, "resolve_relative_path", return_value="admitted.pth"),
          mock.patch.object(module, "load_admitted_checkpoint",
                            side_effect=[RuntimeError("first load denied"), {"weight": "tensor"}])):
        with pytest.raises(RuntimeError, match="first load denied"):
            processor.Initialize({"devicename": "cpu"})
        assert processor.model_clip is None
        processor.Initialize({"devicename": "cpu"})
    assert constructor.call_count == 2
    assert processor.model_clip is not None


@pytest.mark.parametrize("module_name,class_name,model_attr,options", [
    ("roop.processors.Enhance_RestoreFormerPPlus", "Enhance_RestoreFormerPPlus",
     "model_restoreformerpplus", {"devicename": "cpu"}),
    ("roop.processors.Enhance_CodeFormer", "Enhance_CodeFormer",
     "model_codeformer", {"devicename": "cpu", "fp16": False}),
    ("roop.processors.Enhance_UltraMax", "Enhance_UltraMax", "session", {"devicename": "cpu"}),
    ("roop.processors.Mask_XSeg", "Mask_XSeg", "model_xseg", {"devicename": "cpu"}),
    ("roop.processors.Frame_Masking", "Frame_Masking", "model_masking", {"devicename": "cpu"}),
    ("roop.processors.Frame_Upscale", "Frame_Upscale", "model_upscale",
     {"devicename": "cpu", "subtype": "esrganx4"}),
])
def test_unadmitted_builtin_loaders_stop_before_session(
        module_name, class_name, model_attr, options):
    module = importlib.import_module(module_name)
    processor_class = getattr(module, class_name)
    setattr(processor_class, model_attr, None)
    processor = processor_class()
    processor.plugin_options = None
    with (mock.patch.object(model_integrity, "require_admitted_model_file",
                            side_effect=model_integrity.DownloadError("blocked")),
          mock.patch("roop.strict_session.create_strictly_accelerated_session") as create):
        with pytest.raises(model_integrity.DownloadError):
            processor.Initialize(options)
        create.assert_not_called()


def test_buffalo_bundle_stops_before_faceanalysis_constructor(monkeypatch):
    module = importlib.import_module("roop.face_util")
    with tempfile.TemporaryDirectory(dir=APP) as directory:
        bundle = Path(directory) / "models" / "buffalo_l"
        bundle.mkdir(parents=True)
        (bundle / "det.onnx").write_bytes(b"fixture")
        with (mock.patch.object(module, "resolve_relative_path", return_value=directory),
              mock.patch.object(model_integrity, "require_admitted_model_file",
                                side_effect=model_integrity.DownloadError("blocked")),
              mock.patch.object(module.insightface.app, "FaceAnalysis") as construct):
            with pytest.raises(model_integrity.DownloadError):
                module._build_face_analyser()
            construct.assert_not_called()


def test_gfpgan_rejects_tampered_model_before_session_tuning(local_model):
    module = importlib.import_module("roop.processors.Enhance_GFPGAN")
    processor = module.Enhance_GFPGAN()
    processor.plugin_options = None
    processor.model_gfpgan = None
    model_path, record = local_model
    Path(model_path).write_bytes(b"evil")  # same size; admission must verify the digest
    with (mock.patch.object(module, "resolve_relative_path", return_value=model_path),
          mock.patch.object(artifact_registry, "load_registry", return_value={"fixture": record}),
          mock.patch.object(artifact_registry, "is_admitted_path", return_value=True),
          mock.patch.object(module.graph_tune, "plan_for") as plan,
          mock.patch("roop.strict_session.create_strictly_accelerated_session") as create):
        with pytest.raises(model_integrity.DownloadError, match="SHA256"):
            processor.Initialize({"devicename": "cpu"})
    plan.assert_not_called()
    create.assert_not_called()


def test_dfm_stops_before_session_constructor(tmp_path, monkeypatch):
    module = importlib.import_module("roop.processors.FaceSwapInsightFace")
    model = tmp_path / "dfm" / "fixture.dfm"
    model.parent.mkdir()
    model.write_bytes(b"synthetic DFM")
    monkeypatch.setattr(module, "resolve_relative_path", lambda rel: str(tmp_path))
    processor = module.FaceSwapInsightFace()
    with (mock.patch.object(model_integrity, "require_admitted_model_file",
                            side_effect=model_integrity.DownloadError("blocked")),
          mock.patch("roop.strict_session.create_strictly_accelerated_session") as create):
        with pytest.raises(ValueError, match="verified bytes"):
                processor._initialize_dfm("dfm:fixture", {"devicename": "cpu"})
        create.assert_not_called()


def test_codeformer_keeps_a_verified_w32_path_for_session_build(monkeypatch, tmp_path):
    module = importlib.import_module("roop.processors.Enhance_CodeFormer")
    from roop import aux_canary, backend_manager, utilities
    from roop.processors import codeformer_w32

    base = str(tmp_path / "source.onnx")
    derived = str(tmp_path / "w32" / "source.onnx")
    Path(base).write_bytes(b"admitted source")
    Path(derived).parent.mkdir()
    Path(derived).write_bytes(b"verified derived model")
    source_hash = hashlib.sha256(Path(base).read_bytes()).hexdigest()
    derived_hash = hashlib.sha256(Path(derived).read_bytes()).hexdigest()
    monkeypatch.setattr(codeformer_w32, "_verified_targets",
                        {(os.path.abspath(base), source_hash): derived_hash})
    seen = []

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(type="tensor(float)"), SimpleNamespace(type="tensor(float)")]

        def get_outputs(self):
            return [SimpleNamespace(name="output")]

    session = Session()

    def build(factory, providers, **_kwargs):
        return factory(providers[0]), providers

    monkeypatch.setattr(module.Enhance_CodeFormer, "model_codeformer", None)
    processor = module.Enhance_CodeFormer()
    with (mock.patch.object(module, "resolve_relative_path", return_value=base),
          mock.patch.object(model_integrity, "require_admitted_model_file", return_value=base),
          mock.patch.object(codeformer_w32, "model_for", return_value=derived),
          mock.patch.object(utilities, "get_onnx_session_options", return_value=object()),
          mock.patch.object(module, "providers_for", return_value=(["CPUExecutionProvider"], None)),
          mock.patch.object(backend_manager, "build_session_with_fallback", side_effect=build),
          mock.patch("roop.strict_session.create_strictly_accelerated_session",
                     side_effect=lambda path, **_kwargs: seen.append(path) or session),
          mock.patch.object(aux_canary, "guard", side_effect=lambda _key, current, _path,
                            providers, _builder: (current, providers, None)),
          mock.patch.object(module.graph_tune, "plan_for",
                            return_value=(SimpleNamespace(use=False), ["CPUExecutionProvider"], 0)),
          mock.patch.object(module.session_pool, "pooling_enabled", return_value=False)):
        processor.Initialize({"devicename": "cpu", "fp16": False})
    assert seen == [derived]


def test_codeformer_derived_cache_hash_is_checked_before_reuse(monkeypatch):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper
    from roop.processors import codeformer_w32

    inp = helper.make_tensor_value_info("w", TensorProto.DOUBLE, [])
    out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [])
    node = helper.make_node("Cast", ["w"], ["y"], to=TensorProto.FLOAT)
    model = helper.make_model(helper.make_graph([node], "tiny", [inp], [out]))
    monkeypatch.delenv("ROOP_CODEFORMER_W32", raising=False)
    with tempfile.TemporaryDirectory(dir=APP) as directory:
        source = os.path.join(directory, "codeformer.fp16.onnx")
        onnx.save(model, source)
        target = codeformer_w32.model_for(source)
        assert target != source
        expected_target_hash = hashlib.sha256(Path(target).read_bytes()).hexdigest()
        with open(target, "rb+") as handle:
            raw = handle.read()
            handle.seek(0)
            handle.write(bytes([raw[0] ^ 1]) + raw[1:])
        tampered_hash = hashlib.sha256(Path(target).read_bytes()).hexdigest()
        source_stat = os.stat(source)
        with open(target + ".json", "w", encoding="utf-8") as handle:
            json.dump({
                "source_size": source_stat.st_size,
                "source_mtime_ns": source_stat.st_mtime_ns,
                "source_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
                "version": 2,
                "target_sha256": tampered_hash,
            }, handle)
        repaired = codeformer_w32.model_for(source)
        assert repaired == target
        assert hashlib.sha256(Path(target).read_bytes()).hexdigest() == expected_target_hash


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
