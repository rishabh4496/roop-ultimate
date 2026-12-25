"""Stage 0 of the tracking work: where its weights come from, how tapnet is installed, and the benchmark's scoring."""
import json
import re
import sys
from pathlib import Path
from unittest import mock

import pytest

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
for _p in (str(APP), str(APP / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from roop import model_integrity as mi  # noqa: E402
from roop import tracking_models as tm  # noqa: E402

WEIGHTS = (tm.TAPNEXTPP, tm.BOOTSTAPNEXT, tm.NEUFLOW)


def test_tracking_weights_are_registered_and_not_hashed_at_startup(tmp_path):
    entries = {e.file: e for e in mi.load_manifest()}
    for name in (*WEIGHTS, "sam2/sam2.1_hiera_tiny.pt"):
        assert entries[name].license == "Apache-2.0" and entries[name].on_demand, name
    status = mi.IntegrityStatus()
    with mock.patch.object(status, "begin", wraps=status.begin) as begin:
        mi.verify_and_repair(str(tmp_path), status=status, log=lambda *_: None)
    checked = {e.file for e in begin.call_args.args[0]}
    assert "inswapper_128.onnx" in checked and not [f for f in checked if entries[f].on_demand]


@pytest.mark.parametrize("name", WEIGHTS)
def test_missing_weight_is_never_fetched_past_the_rights_gate(name, tmp_path, monkeypatch):
    monkeypatch.setattr(mi, "DEFAULT_MODELS_DIR", str(tmp_path))
    monkeypatch.delenv("ROOP_OWNER_LOCAL_RIGHTS", raising=False)
    with mock.patch.object(mi, "download_resumable") as download, pytest.raises(mi.DownloadError):
        tm.weight_path(name)
    download.assert_not_called()


def test_wrong_bytes_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(mi, "DEFAULT_MODELS_DIR", str(tmp_path))
    (tmp_path / tm.NEUFLOW).write_bytes(b"not a model")
    with pytest.raises(mi.DownloadError):
        tm.weight_path(tm.NEUFLOW)


def test_the_upstream_module_that_downloads_to_the_home_cache_is_never_imported():
    for path in [*APP.glob("*.py"), *(APP / "roop").rglob("*.py"), *(ROOT / "face_engine").rglob("*.py")]:
        assert not re.search(r"^\s*(from|import)\s.*votsp2026(\.|\s+import\s+)tracker", path.read_text(encoding="utf-8"),
                             re.M), path


def test_every_installer_adds_the_same_tapnet_without_its_jax_dependencies():
    pins = set()
    for name in ("install.js", "update.js", "portable/bootstrap.py"):
        text = (ROOT / name).read_text(encoding="utf-8")
        pins.update(re.findall(r"google-deepmind/tapnet(?:\.git@|/archive/)([0-9a-f]{40})", text))
        for line in text.splitlines():
            if "uv pip install" in line and "tapnet" in line:
                assert "--no-deps" in line, name
    assert len(pins) == 1
    names = [re.split(r"[=<>\[ ;@]", line)[0].lower() for line in
             (APP / "requirements.txt").read_text(encoding="utf-8").splitlines()]
    assert not {"jax", "jaxlib", "tapnet", "dm-haiku", "flax", "optax", "cotracker"} & set(names)


def test_neuflow_file_has_the_input_the_manifest_states():
    path = APP / "models" / tm.NEUFLOW
    if not path.is_file():
        pytest.skip("neuflow_mixed.onnx is not on this machine")
    onnx = pytest.importorskip("onnx")
    record = next(m for m in json.loads((APP / "model_manifest.json").read_text(encoding="utf-8"))["models"]
                  if m["file"] == tm.NEUFLOW)
    graph = onnx.load(str(path)).graph
    shapes = {i.name: [d.dim_value for d in i.type.tensor_type.shape.dim] for i in (*graph.input, *graph.output)}
    assert shapes == {**{n: record["input"]["shape"] for n in record["input"]["names"]},
                      record["output"]["name"]: record["output"]["shape"]}


def test_benchmark_scoring():
    from bench_tracking_baseline import score

    def face(x, track, **flags):
        return {"bbox": (x - 10, 90, x + 10, 110), "_track_id": track, **flags}

    truth = [[(100, 100), (300, 100)]] * 6
    plan = {0: [face(100, 1), face(300, 2)],
            1: [face(100, 1), face(300, 2, _interpolated=True)],        # gap filled: a detector miss, no dropout
            2: [face(100, 1)],                                          # person 2 off for one frame ...
            3: [face(100, 1), face(300, 3)],                            # ... and back under a new number
            4: [face(100, 3), face(300, 1), face(700, 9)],              # numbers exchanged, and a face nobody has
            5: [face(100, 3), face(300, 1)]}
    assert score(plan, truth, [False, False, True, False, False, False], 100) == {
        "frames": 6, "people": 2, "hard_frames": 1, "missed_by_detector": 2, "dropout_frames": 1,
        "dropout_frames_hard": 1, "flicker_count": 1, "ghost_faces": 1, "id_switches": 3, "id_swaps": 2}


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
