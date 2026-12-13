"""Stage 3: source <-> target identity strength (roop/identity_strength.py) and its ProcessMgr / settings wiring."""
import os
import sys

import numpy as np
import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)

from roop import identity_strength as ids  # noqa: E402


def _unit(seed):
    v = np.random.default_rng(seed).standard_normal(512)
    return v / np.linalg.norm(v)


class _Face(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e


def test_strength_one_is_a_no_op_and_the_endpoints_are_exact():
    s, t = _unit(1), _unit(2)
    src, tgt = _Face(normed_embedding=s, embedding=s * 21.0), _Face(normed_embedding=t)
    assert ids.mixed_identity(src, tgt, 1.0) is None
    assert ids.mixed_identity(src, tgt, 0.9995) is None
    z0 = ids.mixed_identity(src, tgt, 0.0)
    np.testing.assert_allclose(z0, t, atol=1e-6)
    z = ids.mixed_identity(src, tgt, 0.7)
    assert abs(np.linalg.norm(z) - 1.0) < 1e-5
    # slerp: the angle to the source is (1 - 0.7) of the whole arc, to the target 0.7 of it
    omega = np.arccos(s @ t)
    assert np.arccos(np.clip(z @ s, -1, 1)) == pytest.approx(0.3 * omega, abs=1e-4)
    assert np.arccos(np.clip(z @ t, -1, 1)) == pytest.approx(0.7 * omega, abs=1e-4)


def test_cosine_to_source_falls_monotonically_with_strength():
    s, t = _unit(3), _unit(4)
    src, tgt = _Face(normed_embedding=s), _Face(normed_embedding=t)
    cos = [float(ids.mixed_identity(src, tgt, a) @ s) for a in (0.0, 0.25, 0.5, 0.75, 0.95)]
    assert all(b > a for a, b in zip(cos, cos[1:]))


def test_the_track_mean_is_preferred_over_the_frame_embedding():
    s, t_frame, t_track = _unit(5), _unit(6), _unit(7)
    src = _Face(normed_embedding=s)
    tgt = _Face(normed_embedding=t_frame, _track_id=3)
    z = ids.mixed_identity(src, tgt, 0.0, {3: (0, t_track * 17.0)})
    np.testing.assert_allclose(z, t_track, atol=1e-6)
    # unknown track -> the frame's own vector
    z = ids.mixed_identity(src, tgt, 0.0, {9: (0, t_track)})
    np.testing.assert_allclose(z, t_frame, atol=1e-6)


def test_missing_or_bad_vectors_leave_the_source_alone():
    s = _unit(8)
    assert ids.mixed_identity(_Face(normed_embedding=s), _Face(), 0.5) is None
    assert ids.mixed_identity(_Face(), _Face(normed_embedding=s), 0.5) is None
    assert ids.mixed_identity(_Face(normed_embedding=s), _Face(normed_embedding=np.full(512, np.nan)), 0.5) is None


def test_strength_from_env_wins_and_is_clamped():
    class C:
        swap_identity_strength = 0.8
    assert ids.strength_from(C(), {}) == 0.8
    assert ids.strength_from(C(), {ids.ENV: "0.6"}) == 0.6
    assert ids.strength_from(C(), {ids.ENV: "7"}) == 1.0
    assert ids.strength_from(C(), {ids.ENV: "nan"}) == 1.0
    assert ids.strength_from(None, {}) == 1.0


def test_settings_persist_and_export_the_env():
    import settings
    assert ('swap_identity_strength', 'ROOP_SWAP_IDENTITY_STRENGTH', 'value') in settings.ENV_SETTINGS
    assert 'swap_identity_strength' in settings.LIVE_ENV_SETTINGS
    src = open(os.path.join(APP, 'settings.py'), encoding='utf-8').read()
    assert "'swap_identity_strength': float(self.swap_identity_strength)" in src


def test_process_face_applies_it_after_the_identity_blender():
    """The site: after the Identity Blender block, before frontalization, through _with_unit_embedding,
    skipping image-source / cscs_dual / DFM ('none') swappers."""
    src = open(os.path.join(APP, 'roop', 'ProcessMgr.py'), encoding='utf-8').read()
    i_blend = src.index("inputface = _stage0.blended_input(")
    i_strength = src.index("from roop.identity_strength import mixed_identity")
    i_front = src.index("# ── Option 2: Target frontalization")
    assert i_blend < i_strength < i_front
    block = src[i_strength - 600:i_strength + 600]
    assert "not in ('cscs_dual', 'none')" in block and "not _swap_is_image" in block
    assert "_with_unit_embedding(inputface, _mixed)" in block


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
