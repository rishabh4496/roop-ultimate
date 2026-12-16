"""Stage 5B: region-controlled expression restorer maths (roop/expression_restorer.py)."""
import pytest
import types

import numpy as np

from roop import expression_restorer as er
from roop.processors import Expression_LivePortrait as LP

N = 21


def _exp(seed=0, scale=0.02):
    return np.random.default_rng(seed).normal(0, scale, (1, N, 3)).astype(np.float32)


def test_the_region_sets_are_livePortraits_own_plus_brows():
    assert er.EYES == LP.EYE_INDICES and er.LIPS == LP.LIP_INDICES
    used = set(er.EYES) | set(er.LIPS) | set(er.BROWS)
    assert not used & set(er.ANCHORS)
    assert len(set(er.EYES) | set(er.LIPS) | set(er.BROWS)) == len(er.EYES) + len(er.LIPS) + len(er.BROWS)


def test_defaults_match_the_brief_where_measured_and_bad_values_are_clamped():
    c = er.ExpressionConfig.from_source(types.SimpleNamespace())
    assert (c.enabled, c.eyes, c.brows, c.lips, c.neutral) == (False, 1.0, 0.75, 1.0, 1.10)
    # position and anchoring differ from the brief: both measured worse on the 5B gate (module docstring)
    assert (c.eyes_threshold, c.max_open_ratio, c.position) == (0.40, 0.45, 'beginning')
    assert not (c.relative_eyes or c.relative_brows or c.relative_lips) and c.smooth
    c = er.ExpressionConfig.from_source({'expression_restorer': 'on', 'expression_eyes_factor': 9,
                                         'expression_lips_factor': 'nan', 'expression_brows_factor': -2,
                                         'expression_pipeline_position': 'somewhere'})
    assert c.enabled and c.eyes == 3.0 and c.lips == 1.0 and c.brows == 0.0
    assert c.position == 'beginning'


def test_settings_globals_and_the_ui_defaults_agree_with_the_dataclass():
    import os
    import re
    import roop.globals as G
    from settings import Settings
    s = Settings.__new__(Settings)
    s.default_get = lambda data, key, default: default
    app = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = open(os.path.join(app, 'settings.py'), encoding='utf-8').read()
    ui = open(os.path.join(app, '..', 'react-ui', 'src', 'components', 'faceswap', 'defaults.js'), encoding='utf-8').read()
    d = er.ExpressionConfig()
    for key, field in er.ExpressionConfig.KEYS.items():
        want = getattr(d, field)
        assert getattr(G, key) == want, key
        m = re.search(r"self\.%s = self\.default_get\(data, '%s', ([^)]+)\)" % (key, key), src)
        assert m and eval(m.group(1)) == want, key
        m = re.search(r"\n  %s: ([^,]+)," % key, ui)
        assert m and eval(m.group(1).replace('true', 'True').replace('false', 'False')) == want, key


def test_only_region_keypoints_move_and_each_takes_neutral_times_its_factor():
    cfg = er.ExpressionConfig(enabled=True, eyes=2.0, brows=0.5, lips=1.0, neutral=1.1,
                              relative_eyes=False, relative_brows=False, relative_lips=False)
    s, t = _exp(1), _exp(2)
    d = er.region_delta(s, t, cfg)[0]
    raw = (t - s)[0]
    for idx, f in ((er.EYES, 2.0), (er.BROWS, 0.5), (er.LIPS, 1.0)):
        np.testing.assert_allclose(d[list(idx)], 1.1 * f * raw[list(idx)], rtol=1e-5, atol=1e-7)
    rest = [i for i in range(N) if i not in er.EYES + er.BROWS + er.LIPS]
    assert np.all(d[rest] == 0)


def test_relative_anchoring_removes_a_common_shift_and_keeps_a_mouth_opening():
    # the control (off by default: measured worse on real faces, see the module docstring) does what it says
    cfg = er.ExpressionConfig(enabled=True, relative_eyes=True, relative_brows=True, relative_lips=True)
    s = _exp(3)
    shifted = s + np.array([0.03, -0.02, 0.01], np.float32)      # whole-face misread, no expression change
    assert np.abs(er.region_delta(s, shifted, cfg)).max() < 1e-6
    absolute = er.region_delta(s, shifted, er.ExpressionConfig(enabled=True))
    assert np.abs(absolute).max() > 0.02                         # the default passes the shift through
    opened = shifted.copy()
    opened[0, 19, 1] += 0.05                                      # lower lip drops, on top of the shift
    d = er.region_delta(s, opened, cfg)[0]
    np.testing.assert_allclose(d[19], [0.0, 1.1 * 0.05, 0.0], atol=1e-6)


def test_zero_factors_give_a_zero_delta_and_an_inactive_config():
    cfg = er.ExpressionConfig(enabled=True, eyes=0, brows=0, lips=0)
    assert np.all(er.region_delta(_exp(4), _exp(5), cfg) == 0)
    assert not cfg.active
    assert er.ExpressionConfig(enabled=True, eyes=0, brows=0, lips=0, normalize_eyes=True).active
    assert not er.ExpressionConfig(enabled=False).active


def test_eye_normalisation_caps_open_eyes_and_passes_blinks():
    r = er.normalize_eye_ratio([0.05, 0.30, 0.42, 0.55], 0.40, 0.45)
    np.testing.assert_allclose(r, [0.05, 0.30, 0.42, 0.45], atol=1e-6)
    plan = er.ExpressionPlan(er.ExpressionConfig(enabled=True, normalize_eyes=True))
    assert plan.needs_eye_mlp
    np.testing.assert_allclose(plan.target_ratio([0.6, 0.1]), [0.45, 0.1], atol=1e-6)


@pytest.mark.xfail(strict=True, reason="removed with the angle/temporal code in 019c14d; restore in the geometry/temporal rebuild: expression delta smoothing is a passthrough")
def test_the_smoother_damps_jitter_passes_a_blink_and_resets_on_a_gap():
    sm = er.DeltaSmoother()
    rng = np.random.default_rng(0)
    base = np.zeros((1, N, 3), np.float32)
    outs = [sm('t', i, base + rng.normal(0, 0.004, base.shape)) for i in range(40)]
    raw_jit = 0.004 * np.sqrt(2)
    out_jit = np.mean([np.abs(outs[i] - outs[i - 1]).mean() for i in range(10, 40)]) / np.sqrt(2 / np.pi)
    assert out_jit < 0.7 * raw_jit
    blink = base.copy()
    blink[0, 11, 1] = 0.08                                       # a lid closing: a large, fast move
    got = [sm('t', 40 + k, blink)[0, 11, 1] for k in range(3)]
    assert got[0] > 0.6 * 0.08 and got[2] > 0.95 * 0.08
    assert sm.stats['seeded'] == 1
    np.testing.assert_allclose(sm('t', 60, base), base)          # gap: re-seeded, no blend with frame 42
    assert sm.stats['seeded'] == 2
    np.testing.assert_allclose(sm(None, 61, blink), blink)       # no track: unfiltered (preview)


def test_chain_slot_places_the_step_or_defers_it_past_the_stabilisers():
    assert er.chain_slot('beginning', 2) == 0
    assert er.chain_slot('after_first_restorer', 2) == 1
    assert er.chain_slot('after_second_restorer', 2) is None
    assert er.chain_slot('after_first_restorer', 1) is None      # single restorer: the old place
    assert er.chain_slot('beginning', 1) == 0
    assert er.chain_slot('beginning', 0) is None                 # no restorer at all


KPS = np.array([[38, 52], [74, 52], [56, 72], [42, 92], [70, 92]], np.float32) * 2     # a 224 crop


def test_the_composite_keeps_the_render_only_over_the_moved_regions():
    cfg = er.ExpressionConfig(enabled=True)
    m = er.composite_mask((224, 224), KPS, cfg)[..., 0]
    assert m[104, 76] > 0.99 and m[104, 148] > 0.99                 # both eyes
    assert m[184, 112] > 0.99                                       # mouth and jaw
    assert 0.3 < m[70, 76] < 1.0                                    # brow (feathered edge)
    assert m[150, 20] == 0.0 and m[10, 112] == 0.0                  # cheek edge, top of the forehead
    crop, render = np.full((224, 224, 3), 100, np.uint8), np.full((224, 224, 3), 200, np.uint8)
    out = er.composite(render, crop, KPS, cfg)
    assert (out[104, 76] == 200).all() and (out[150, 20] == 100).all()


def test_the_composite_follows_the_factors_and_never_guesses_a_region():
    lips_off = er.composite_mask((224, 224), KPS, er.ExpressionConfig(enabled=True, lips=0.0))[..., 0]
    assert lips_off[184, 112] == 0.0 and lips_off[104, 76] > 0.99
    brows_off = er.composite_mask((224, 224), KPS, er.ExpressionConfig(enabled=True, brows=0.0))[..., 0]
    assert brows_off[66, 76] < 0.2
    render = np.zeros((224, 224, 3), np.uint8)
    crop = np.ones((224, 224, 3), np.uint8)
    for bad in (None, np.full((5, 2), np.nan), np.zeros((5, 2))):
        assert er.composite(render, crop, bad, er.ExpressionConfig(enabled=True)) is render


def test_the_region_restorer_never_stitches_and_composites_its_render():
    import inspect
    from roop import ProcessMgr
    body = inspect.getsource(LP.Expression_LivePortrait._infer_once)
    assert 'if use_stitching and plan is None and "stitching" in sessions:' in body
    src = inspect.getsource(ProcessMgr.ProcessMgr._restore_expression)
    assert "_out = _er.composite(_out, crop, kps_crop, _cfg)" in src


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
