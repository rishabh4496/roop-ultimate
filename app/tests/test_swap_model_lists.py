"""Swap model ids the UIs hardcode must be SWAP_MODELS keys; the mock server must list what api.py lists.

Reads the UI sources as text (no build, no node_modules), so a moved or renamed list fails loudly.
"""
import ast
import os
import re
import sys

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

ROOT = os.path.dirname(APP)
QUOTED = re.compile(r"'([^']+)'")
SINGLE = re.compile(r"swap_model: '(?!swap_models')([a-z][a-z0-9_]*)'|bind\('swap_model', '([a-z][a-z0-9_]*)'\)")

# (file, regex capturing one list body, regex of the ids inside it)
LIST_SOURCES = [
    ("react-ui/src/components/faceswap/sweepParameters.js", r"id: 'swap_model'[\s\S]*?options: \[([^\]]*)\]", QUOTED),
    ("react-ui/src/components/faceswap/sweepParameters.js", r"id: 'swap_model'[\s\S]*?defaultRange: \[([^\]]*)\]", QUOTED),
    ("react-ui/src/components/faceswap/pipelineRules.js", r"SWAPPER_PRESETS = \[([\s\S]*?)\];", re.compile(r"value: '([^']+)'")),
    ("react-ui/src/components/FaceSwap.jsx", r"'roop_grid_swappers',\s*defaults: \[([^\]]*)\]", QUOTED),
    ("react-ui-v2/src/studio/preview/grid.js", r"key: 'swap_model', list: 'swap_models', defaults: \[([^\]]*)\]", QUOTED),
    ("react-ui-v2/src/studio/preview/sweep.js", r"id: 'swap_model', label: 'Swapper', list: 'swap_models', defaults: \[([^\]]*)\]", QUOTED),
]


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def _ui_ids():
    """(where, id) for every hardcoded swap id in the UI source; fails if a list extracts empty."""
    found = []
    for rel, block, token in LIST_SOURCES:
        text = _read(rel)
        hits = [m for m in re.finditer(block, text)]
        assert hits, f"{rel}: list not found by {block!r}; a moved list must fail, not pass"
        for m in hits:
            where = f"{rel}:{text.count(chr(10), 0, m.start()) + 1}"
            found += [(where, i) for i in token.findall(m.group(1))]
    for rel in _ui_sources():
        text = _read(rel)
        for m in SINGLE.finditer(text):
            where = f"{rel}:{text.count(chr(10), 0, m.start()) + 1}"
            found.append((where, m.group(1) or m.group(2)))
    assert found, "extracted no UI swap ids at all"
    return found


def _ui_sources():
    out = [os.path.join("react-ui", "mock-server", "server.ts")]
    for base in ("react-ui/src", "react-ui-v2/src"):
        for dirpath, _, names in os.walk(os.path.join(ROOT, base)):
            out += [os.path.relpath(os.path.join(dirpath, n), ROOT).replace(os.sep, "/")
                    for n in names if n.endswith((".js", ".jsx", ".ts", ".tsx"))]
    return [p.replace(os.sep, "/") for p in out]


def _server_keys():
    tree = ast.parse(_read("app/roop/processors/FaceSwapInsightFace.py"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "SWAP_MODELS" for t in node.targets):
            return {k.value for k in node.value.keys}
    raise AssertionError("SWAP_MODELS literal not found")


def _api_list():
    """The literal part of api.py's "swap_models" (its `+ _dfm_swap_models()` tail is dynamic)."""
    tree = ast.parse(_read("app/api.py"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value == "swap_models":
                    return set(ast.literal_eval(v.left if isinstance(v, ast.BinOp) else v))
    raise AssertionError("api.py swap_models literal not found")


def _mock_list():
    m = re.search(r"swap_models: \[([^\]]*)\]", _read("react-ui/mock-server/server.ts"))
    assert m, "swap_models list not found in react-ui/mock-server/server.ts"
    return set(QUOTED.findall(m.group(1)))


def test_ui_hardcoded_swap_ids_are_server_keys():
    keys = _server_keys()
    bad = sorted({(where, i) for where, i in _ui_ids() if i not in keys})
    assert not bad, f"UI offers swap ids the server does not have (where, id): {bad}"


def test_mock_server_swap_list_matches_api():
    assert _mock_list() == _api_list()


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
