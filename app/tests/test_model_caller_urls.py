"""Ensure model caller URLs exactly match URLs admitted by the manifest."""

import ast
import json
from pathlib import Path

APP = Path(__file__).resolve().parents[1]


def _string_assignments(path, names):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    values = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        for key, value in zip(node.keys, node.values):
            if isinstance(key, ast.Constant) and key.value in names:
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    values.append((key.value, value.value))
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in names
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)):
            values.append((node.targets[0].id, node.value.value))
    return values


def _model_url(path, filename):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        values = {
            key.value: value
            for key, value in zip(node.keys, node.values)
            if isinstance(key, ast.Constant) and isinstance(key.value, str)
        }
        file_node = values.get("file")
        url_node = values.get("url")
        if (isinstance(file_node, ast.Constant) and file_node.value == filename
                and isinstance(url_node, ast.Constant) and isinstance(url_node.value, str)):
            return url_node.value
    return None


def _literal_constant(path, name):
    return next((value for key, value in _string_assignments(path, {name}) if key == name), None)


def test_caller_model_urls_are_in_manifest():
    manifest = json.loads((APP / "model_manifest.json").read_text(encoding="utf-8"))
    urls_by_file = {model["file"]: set(model["urls"]) for model in manifest["models"]}
    callers = {
        "inswapper_128.onnx": [
            (APP / "roop/processors/FaceSwapInsightFace.py", "url"),
            (APP / "roop/processors/frame/face_swapper.py", "_SWAPPER_URL"),
        ],
        "GPEN-BFR-512.onnx": [
            (APP / "roop/processors/Enhance_GPEN.py", "url"),
            (APP / "roop/processors/face_enhancer.py", "GPEN_MODEL_URL"),
        ],
    }
    mismatches = []
    for filename, entries in callers.items():
        for path, name in entries:
            value = (_model_url(path, filename) if name == "url"
                     else _literal_constant(path, name))
            if value not in urls_by_file.get(filename, set()):
                mismatches.append(f"{path.relative_to(APP)}:{name} -> {value!r} (manifest: {sorted(urls_by_file.get(filename, set()))})")
    assert not mismatches, "Caller URLs absent from manifest:\n" + "\n".join(mismatches)


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
