"""Occluder crop fill, depth-ordered RGBA layer compositing, depth estimate and the 11.5GB VRAM ceiling. CPU only."""
import math
import os
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import roop.globals                                                     # noqa: E402
from roop import depth_order, face_contact, face_overlap, foreground_cutout, occlusion_mask  # noqa: E402
from roop import vram_governor as vg                                    # noqa: E402
from roop.layer_composite import Layer, composite                       # noqa: E402
from roop.occluder_fill import fill_crop                                # noqa: E402

SKIN = np.array([120, 150, 200], np.uint8)


# ── occluder_fill ──────────────────────────────────────────────────────────

@pytest.mark.parametrize('side', [128, 256, 512])
def test_fill_crop_replaces_the_occluder_with_skin(side):
    ramp = np.linspace(-10, 10, side, dtype=np.float32)[None, :, None]
    face = np.clip(SKIN + ramp, 0, 255).astype(np.uint8) * np.ones((side, 1, 1), np.uint8)
    crop, occluder = face.copy(), np.zeros((side, side), np.float32)
    hand = (slice(side // 3, 2 * side // 3), slice(side // 3, 2 * side // 3))
    crop[hand], occluder[hand] = 0, 1.0
    before = crop.copy()
    out = fill_crop(crop, occluder)
    assert np.array_equal(crop, before)
    assert out.dtype == np.uint8 and out[hand].min() > 0
    assert np.abs(out[hand].astype(int) - face[hand]).max() <= 8
    feather = 2 if side == 128 else 4
    far = slice(0, side // 3 - feather - 1)
    assert np.array_equal(out[far], crop[far])


def test_fill_crop_seeds_from_the_skin_mask_only():
    crop = np.full((128, 128, 3), 250, np.uint8)                        # bright background
    crop[:, :64] = SKIN
    occluder, skin = np.zeros((128, 128), bool), np.zeros((128, 128), bool)
    occluder[50:80, 50:80], skin[:, :60] = True, True
    out = fill_crop(crop, occluder, skin)
    assert np.abs(out[50:80, 50:80].astype(int) - SKIN.astype(int)).max() <= 1


def test_fill_crop_fast_path_returns_the_input():
    crop = np.random.default_rng(0).integers(0, 255, (128, 128, 3), np.uint8)
    assert fill_crop(crop, None) is crop
    assert fill_crop(crop, np.zeros((128, 128), np.float32)) is crop
    assert fill_crop(crop, np.ones((128, 128), np.float32)) is crop      # nothing to fill from: no black


# ── layer_composite ────────────────────────────────────────────────────────

def plate():
    return np.random.default_rng(1).integers(0, 255, (96, 128, 3), np.uint8)


def layer(box, colour, depth=0.0, track_id=-1, alpha=1.0, **kw):
    h, w = box[3] - box[1], box[2] - box[0]
    return Layer(np.full((h, w, 3), colour, np.float32), np.full((h, w), alpha, np.float32), box, depth,
                 track_id, **kw)


def test_plate_and_layers_are_never_written():
    base, one = plate(), layer((10, 10, 70, 70), 255, 0.8, inst_mask=np.ones((60, 60), np.float32))
    two = layer((40, 10, 100, 70), 0, 0.2)
    kept = base.copy(), one.rgb.copy(), one.alpha.copy(), one.inst_mask.copy()
    out = composite(base, [one, two], seam_ema_state={})
    assert out is not base
    for now, then in zip((base, one.rgb, one.alpha, one.inst_mask), kept):
        assert np.array_equal(now, then)
    assert composite(base, []) is not base


def test_bystander_in_front_keeps_their_own_pixels():
    base = plate()
    swap = layer((10, 10, 70, 70), 255, 0.2, 1)
    mask = np.zeros((60, 60), np.float32)
    mask[:, :30] = 1.0
    other = layer((40, 10, 100, 70), 0, 0.9, 2, inst_mask=mask)
    out = composite(base, [swap], bystanders=[other])
    assert np.array_equal(out[10:70, 40:70], base[10:70, 40:70])        # bystander: 0/255 diff
    assert np.all(out[10:70, 10:40] == 255)                             # the rest is swapped
    assert np.array_equal(out[:, 70:], base[:, 70:])
    behind = composite(base, [swap], bystanders=[layer((40, 10, 100, 70), 0, -0.5, 2, inst_mask=mask)])
    assert np.all(behind[10:70, 10:70] == 255)


def test_foreground_occluder_zeroes_the_swap():
    base, occ = plate(), np.zeros((60, 60), np.float32)
    occ[:30] = 1.0
    out = composite(base, [layer((10, 10, 70, 70), 255, occ_fg_mask=occ)])
    assert np.array_equal(out[10:40, 10:70], base[10:40, 10:70]) and np.all(out[40:70, 10:70] == 255)


def test_dual_order_invariance_and_nearer_wins():
    base = plate()
    near, far = layer((10, 10, 70, 70), 200, 0.9, 1), layer((40, 20, 100, 80), 40, 0.3, 2)
    out = composite(base, [near, far])
    assert np.array_equal(out, composite(base, [far, near]))
    assert np.all(out[20:70, 40:70] == 200) and np.all(out[75, 80] == 40)
    tie_a, tie_b = layer((10, 10, 70, 70), 200, 0.5), layer((40, 20, 100, 80), 40, 0.5)
    tie = composite(base, [tie_a, tie_b])
    assert np.array_equal(tie, composite(base, [tie_b, tie_a]))
    assert np.all(np.abs(tie[20:70, 40:70].astype(int) - 120) <= 1)


@pytest.mark.parametrize('depths', [(1e9, -1e9, 0.0), (0.51, 0.5, 0.49)])
def test_weights_never_pass_one(depths):
    base = np.zeros((96, 128, 3), np.uint8)
    rng = np.random.default_rng(2)
    layers = [layer((10 * i, 10, 10 * i + 80, 90), 255, d, i + 1) for i, d in enumerate(depths)]
    for one in layers:
        one.alpha = rng.random((80, 80)).astype(np.float32)
    with np.errstate(over='raise'):
        for count in (2, 3):
            out = composite(base, layers[:count])
            assert out.max() <= 255
    # all weights on white layers over black: the result is 255 * sum(W), and clipping must not be what bounds it
    total = np.zeros((96, 128))
    for k in range(3):
        only = [Layer(np.full_like(x.rgb, 255 if i == k else 0), x.alpha, x.box, x.depth, x.track_id)
                for i, x in enumerate(layers)]
        total += composite(base, only)[..., 0]
    assert total.max() <= 255 + 2                                        # rounding of three parts


def test_three_layers_compose_back_to_front():
    base = plate()
    a, b, c = (layer((10, 10, 60, 60), 30, 0.2, 1), layer((30, 10, 80, 60), 130, 0.5, 2),
               layer((50, 10, 100, 60), 230, 0.9, 3))
    out = composite(base, [b, c, a])
    assert (out[30, 20, 0], out[30, 40, 0], out[30, 55, 0], out[30, 90, 0]) == (30, 130, 230, 230)
    assert np.array_equal(out, composite(base, [a, b, c]))


def test_depth_map_gives_each_pixel_to_the_face_seen_there():
    base = plate()
    one, two = layer((10, 10, 70, 70), 200, track_id=1), layer((40, 10, 100, 70), 40, track_id=2)
    z = np.zeros((96, 128), np.float32)
    z[10:70, 10:40], z[10:70, 70:100] = 0.7, 0.5                         # each face where only it is
    z[10:70, 40:70] = 0.7
    z[30:50, 40:70] = 0.5                                                # here the second one pokes in front
    out = composite(base, [one, two], depth_map=z)
    assert np.all(out[20, 42:68] > 185) and np.all(out[40, 42:68] < 55)


def test_seam_ema_damps_alternating_depth_noise():
    base = plate()

    def frames(state):
        seen = []
        for n in range(8):
            d = (0.55, 0.45) if n % 2 else (0.45, 0.55)
            pair = [layer((10, 10, 70, 70), 200, d[0], 1), layer((40, 10, 100, 70), 40, d[1], 2)]
            seen.append(int(composite(base, pair, seam_ema_state=state)[40, 55, 0]))
        return seen[4:]

    raw, smooth = frames(None), frames({})
    assert np.ptp(smooth) < np.ptp(raw) / 2


def test_box_past_the_frame_edge_is_clipped():
    base = plate()
    out = composite(base, [layer((-20, -20, 30, 30), 255)])
    assert np.all(out[:30, :30] == 255) and np.array_equal(out[30:], base[30:])


# ── depth_order ────────────────────────────────────────────────────────────

def face(box, **kw):
    return dict(bbox=np.array(box, np.float32), **kw)


def test_geometry_without_weights_orders_by_size(tmp_path):
    est = depth_order.DepthOrderEstimator(model_dir=str(tmp_path))
    assert est.backend == 'geometry'
    big, small = face((20, 20, 140, 160)), face((180, 60, 230, 120))
    d = est.estimate(np.zeros((240, 320, 3), np.uint8), [big, small])
    assert d.shape == (240, 320) and d.dtype == np.float32 and 0 <= d.min() <= d.max() <= 1
    assert d[90, 80] > d[90, 205] > d[5, 300]


def test_mask_overlap_decides_between_equal_faces(tmp_path):
    est = depth_order.DepthOrderEstimator('geometry', model_dir=str(tmp_path))
    a, b = face((40, 40, 140, 160)), face((100, 40, 200, 160))
    ma, mb = np.zeros((240, 320), np.float32), np.zeros((240, 320), np.float32)
    ma[40:160, 40:100], mb[40:160, 100:200] = 1, 1                       # the second one owns the overlap
    d = est.estimate(np.zeros((240, 320, 3), np.uint8), [a, b], masks=[ma, mb])
    assert d[100, 160] > d[100, 60] + 0.1


def test_unapproved_depth_anything_falls_back(tmp_path, capsys):
    (tmp_path / 'depth_anything_v2_vits_fp16.onnx').write_bytes(b'not approved')
    with mock.patch('roop.strict_session.create_strictly_accelerated_session') as build:
        est = depth_order.DepthOrderEstimator('depth_anything_v2', model_dir=str(tmp_path))
    build.assert_not_called()
    assert est.backend == 'geometry' and 'using geometry' in capsys.readouterr().out
    est.estimate(np.zeros((64, 64, 3), np.uint8), [])
    est.close()


def test_temporal_average_damps_flicker_and_resets_on_a_jump(tmp_path):
    est = depth_order.DepthOrderEstimator('geometry', ema_alpha=0.3, model_dir=str(tmp_path))
    frame = np.zeros((120, 160, 3), np.uint8)
    values = []
    for n in range(6):
        other = face((90, 30, 150, 90)) if n % 2 else face((90, 30, 190, 130))
        values.append(est.estimate(frame, [face((10, 30, 70, 100)), other], frame_index=n)[60, 40])
    fresh = [depth_order.DepthOrderEstimator('geometry', model_dir=str(tmp_path)).estimate(
        frame, [face((10, 30, 70, 100)), face(b)])[60, 40] for b in ((90, 30, 150, 90), (90, 30, 190, 130))]
    assert np.ptp(values[2:]) < np.ptp(fresh) / 2
    jumped = est.estimate(frame, [face((10, 30, 70, 100)), face((90, 30, 190, 130))], frame_index=99)[60, 40]
    assert jumped == pytest.approx(fresh[1], abs=1e-6)


def test_gate_holds_for_ten_frames():
    gate = depth_order.OcclusionGate(cooldown_frames=10)
    apart, together = [(0, 0, 50, 50), (200, 0, 250, 50)], [(0, 0, 50, 50), (40, 0, 90, 50)]
    assert gate.update(apart) is False
    assert gate.update(together) is True
    assert [gate.update(apart) for _ in range(11)] == [True] * 10 + [False]
    assert gate.update([(0, 0, 50, 50)], occluded=True) is True
    assert depth_order.OcclusionGate().update([(0, 0, 50, 50), (58, 0, 108, 50)]) is True    # approaching


# ── metadata and masks for the two above ───────────────────────────────────

def test_stamp_occlusion_and_measured_depth_in_demarcation():
    z = np.full((200, 300), 0.25, np.float32)
    z[:, 150:] = 0.75
    occ = np.zeros((200, 300), np.float32)
    occ[:100] = 1.0

    class Face(dict):
        __getattr__ = dict.get

    a, b = Face(bbox=np.array((60, 50, 150, 150.0))), Face(bbox=np.array((130, 50, 220, 150.0)))
    a_only = face_overlap.build_regions([a, b], (200, 300), order=[0, 1])
    face_contact.stamp_occlusion([a, b], z, occ)
    assert b['depth_value'] == pytest.approx(0.75) and 0.3 < a['occlusion_ratio'] < 0.7
    measured = face_overlap.build_regions([a, b], (200, 300), order=[0, 1])
    assert measured[1].own.sum() > a_only[1].own.sum()                  # the nearer face takes more of the overlap


def test_occluder_masks_for_crop_and_box():
    engine = np.ones((64, 64), np.float32)                              # engine says "keep original" everywhere
    out = occlusion_mask.foreground_occluder_mask(engine)
    assert out[32, 32] == 1 and out[0, 0] == 0                          # but background is no occluder
    assert occlusion_mask.foreground_occluder_mask(np.zeros((64, 64))) is None
    grid = np.zeros((10, 10), bool)
    grid[:, :5] = True
    piece = np.r_[0, 0, 100, 100, 10, 10, foreground_cutout.rle_encode(grid)['counts']].astype(np.uint32)
    person = SimpleNamespace(_front_cutout=piece)
    box = (20, 10, 90, 50)
    m = foreground_cutout.occ_fg_mask(person, np.array([[1, 0, -20], [0, 1, -10]]), (40, 70))
    assert m.shape == (box[3] - box[1], box[2] - box[0]) and m[20, 10] == 1 and m[20, 60] == 0
    assert foreground_cutout.occ_fg_mask(SimpleNamespace(), np.eye(2, 3), (40, 70)) is None


# ── vram_governor ──────────────────────────────────────────────────────────

def test_ceiling_per_tier(monkeypatch):
    monkeypatch.delenv('ROOP_VRAM_CEILING_GB', raising=False)
    monkeypatch.setattr(roop.globals, 'vram_ceiling_gb', None, raising=False)
    assert vg.ceiling_mb(12282) <= 11.5 * 1024
    assert vg.ceiling_mb(6144) == pytest.approx(0.9 * 6144) and math.isinf(vg.hard_cap_mb(6144))
    assert vg.ceiling_mb(24576) == pytest.approx(0.9 * 24576)
    small = vg.JobSpec(threads=8, batch_cap=4, swap_contexts=1, detmask_contexts=1, enhancer_contexts=1)
    assert vg.plan_job(small, 5300, 6144).actions == []
    monkeypatch.setenv('ROOP_VRAM_CEILING_GB', '8')
    plan = vg.plan_job(small, 11000, 12282)
    assert plan.margin_mb == pytest.approx(12282 - 8 * 1024)
    with mock.patch.object(vg, 'query_vram_mb', return_value=(5000, 7282, 12282)):
        assert vg.admit_transient('probe', 1500) is False
        monkeypatch.delenv('ROOP_VRAM_CEILING_GB')
        assert vg.admit_transient('probe', 1500) is True
    vg.free_transient('probe')
    assert 'probe' not in vg._transient


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
