"""Stage 3: the swapper contract and the explicit alignment templates."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from roop import face_util
from roop.swapper_contract import (audit_contract, audit_table, canonical_template, check_graph,
                                   contract_for, input_range_of)

SWAP_MODELS = pytest.importorskip("roop.processors.FaceSwapInsightFace").SWAP_MODELS


def _legacy_arcface(size):
    """The 'arcface' arithmetic as written before Stage 3."""
    if size % 112 == 0:
        ratio, dx = size / 112.0, 0
    elif size % 128 == 0:
        ratio, dx = size / 128.0, 8.0 * (size / 128.0)
    elif size % 512 == 0:
        ratio, dx = size / 512.0, 32.0 * (size / 512.0)
    else:
        ratio, dx = size / 112.0, 0
    dst = face_util.arcface_dst * ratio
    dst[:, 0] += dx
    return dst


@pytest.mark.parametrize("size", [112, 128, 224, 256, 320, 384, 448, 512, 1024])
def test_canonical_template_reproduces_legacy_crop_points_bitwise(size):
    canonical = canonical_template("arcface", size)
    assert np.array_equal(face_util.swap_template_points(size, canonical), _legacy_arcface(size))
    assert np.array_equal(face_util.swap_template_points(size, "arcface"), _legacy_arcface(size))


def test_arcface_128_is_the_published_normalised_template():
    # FaceFusion-style normalised arcface_128 coordinates (x shifted by 8/128).
    ref = np.array([[0.36167656, 0.40387734], [0.63696719, 0.40235469], [0.50019687, 0.56044219],
                    [0.38710391, 0.72160547], [0.61507734, 0.72034453]], np.float32)
    for size in (128, 256, 384, 512):
        np.testing.assert_allclose(face_util.swap_template_points(size, "arcface_128") / size, ref, atol=1e-6)


def test_ffhq_256_is_ffhq_512_normalised():
    np.testing.assert_array_equal(face_util.swap_template_points(256, "ffhq_256"),
                                  face_util.WARP_TEMPLATES["ffhq_512"] * 256.0)


def test_estimate_norm_identical_for_legacy_and_canonical_names():
    rng = np.random.default_rng(3)
    for _ in range(20):
        kps = (rng.uniform(80, 400, (5, 2))).astype(np.float32)
        for size in (128, 256, 512):
            a = face_util.estimate_norm(kps, size, "arcface", sar=1.0)
            b = face_util.estimate_norm(kps, size, canonical_template("arcface", size), sar=1.0)
            assert np.array_equal(a, b)


def test_shipped_table_has_no_contract_problems():
    assert audit_table(SWAP_MODELS) == []


def test_every_shipped_arcface_model_lands_on_the_shifted_128_template():
    for key, spec in SWAP_MODELS.items():
        c = contract_for(key, spec)
        if c.table_template == "arcface":
            assert c.template == "arcface_128", key


def test_ranges_and_layout():
    c = contract_for("hyperswap", SWAP_MODELS["hyperswap"])
    assert (c.input_range, c.output_range, c.layout, c.color_order) == ("[-1,1]", "[-1,1]", "NCHW", "RGB")
    c = contract_for("inswapper", SWAP_MODELS["inswapper"])
    assert (c.input_range, c.output_range, c.identity) == ("[0,1]", "[0,1]", "normed_emap")
    assert contract_for("simswap", SWAP_MODELS["simswap"]).input_range == "imagenet"
    assert input_range_of((0.1, 0.2, 0.3), (1, 1, 1)) == "custom"


def test_audit_catches_the_mistakes_it_exists_for():
    bad = dict(SWAP_MODELS["hyperswap"])
    bad["output_size"] = 896                     # divides 112 and 128: unshifted template
    assert any("unshifted 112" in p for p in audit_contract(contract_for("x", bad)))
    bad = dict(SWAP_MODELS["hyperswap"]); bad["output_size"] = 320
    assert any("fallback" in p for p in audit_contract(contract_for("x", bad)))
    bad = dict(SWAP_MODELS["inswapper"]); bad["denormalize"] = True
    assert any("de-normalised" in p for p in audit_contract(contract_for("x", bad)))
    bad = dict(SWAP_MODELS["hififace"]); bad.pop("converter_file")
    assert any("converter" in p for p in audit_contract(contract_for("x", bad)))
    table = dict(SWAP_MODELS); spec = dict(table["realswap"]); spec["secondary"] = "inswapper"
    table["realswap"] = spec
    assert any("secondary" in p for p in audit_contract(contract_for("realswap", spec), table))


def test_check_graph_against_declared_shapes():
    c = contract_for("hyperswap", SWAP_MODELS["hyperswap"])
    ok = check_graph(c, [("source", [1, 512]), ("target", [1, 3, 256, 256])], [("output", [1, 3, 256, 256])])
    assert ok == []
    wrong = check_graph(c, [("source", [1, 512]), ("target", [1, 3, 128, 128])], [("output", [1, 3, 128, 128])])
    assert any("128 px" in p for p in wrong)
    assert check_graph(c, [("target", ["N", 3, "H", "W"]), ("source", ["N", 512])], [("o", [])]) == []


@pytest.mark.parametrize("key", ["inswapper", "hyperswap", "hififace", "reswapper"])
def test_local_model_graphs_match_their_contracts(key):
    onnx = pytest.importorskip("onnx")
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models",
                        SWAP_MODELS[key]["file"])
    if not os.path.isfile(path):
        pytest.skip("model not downloaded")
    m = onnx.load(path, load_external_data=False)
    inits = {i.name for i in m.graph.initializer}
    dims = lambda vi: [d.dim_value if d.dim_value else (d.dim_param or None)
                       for d in vi.type.tensor_type.shape.dim]
    ins = [(i.name, dims(i)) for i in m.graph.input if i.name not in inits]
    outs = [(o.name, dims(o)) for o in m.graph.output]
    assert check_graph(contract_for(key, SWAP_MODELS[key]), ins, outs) == []


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
