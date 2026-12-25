"""Occlusion layer pipeline wiring: settings, enhancer damping, colour statistics, layers, telemetry.

The layer compositor and the crop filler belong to other modules; both are faked here, so these tests also state
what this side assumes of them: `box` = (x0, y0, x1, y1), `alpha` float box-sized, `rgb` in the frame's channel order.
"""
import json
import os
import sys
import types
from unittest import mock

import cv2
import numpy as np
import pytest

import roop.globals
import settings
from roop.ProcessMgr import ProcessMgr, _fill_occluded_crop
from roop.procmgr_masking import build_layer, external_occluder
from roop.procmgr_stabilization import enhancer_gamma, occlusion_damp

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULTS = {
    'occlusion_soft_nms': True, 'occlusion_gap_bridge_max': 45, 'occlusion_weighted_alignment': True,
    'occlusion_crop_fill': True, 'occlusion_rgba_layers': True, 'occlusion_depth_backend': 'auto',
    'occlusion_pose_emb_interp': True, 'occlusion_damped_enhance': True, 'occlusion_seam_ema_alpha': 0.35,
}
CHANGED = {
    'occlusion_soft_nms': False, 'occlusion_gap_bridge_max': 20, 'occlusion_weighted_alignment': False,
    'occlusion_crop_fill': False, 'occlusion_rgba_layers': False, 'occlusion_depth_backend': 'geometry',
    'occlusion_pose_emb_interp': False, 'occlusion_damped_enhance': False, 'occlusion_seam_ema_alpha': 0.6,
}


# ── settings ────────────────────────────────────────────────────────────────
def test_settings_defaults_and_round_trip(tmp_path):
    path = str(tmp_path / 'config.yaml')
    fresh = settings.Settings(path)
    assert {k: getattr(fresh, k) for k in DEFAULTS} == DEFAULTS
    for key, value in CHANGED.items():
        setattr(fresh, key, value)
    fresh.save()
    again = settings.Settings(path)
    assert {k: getattr(again, k) for k in CHANGED} == CHANGED
    assert {k: getattr(roop.globals, k) for k in DEFAULTS} == DEFAULTS


def test_settings_are_in_schema_and_palette():
    with open(os.path.join(APP, 'settings.schema.json'), encoding='utf-8') as fh:
        schema = fh.read()
    with open(os.path.join(os.path.dirname(APP), 'react-ui', 'src', 'components', 'settingsCatalog.js'),
              encoding='utf-8') as fh:
        catalog = fh.read()
    for key in DEFAULTS:
        assert f'"{key}"' in schema and f"'{key}'" in catalog, key


def test_bad_depth_backend_and_short_halo_are_corrected(tmp_path):
    path = tmp_path / 'config.yaml'
    path.write_text('occlusion_depth_backend: nonsense\ndistributed_halo_frames: 12\n', encoding='utf-8')
    loaded = settings.Settings(str(path))
    assert loaded.occlusion_depth_backend == 'auto'
    assert loaded.distributed_halo_frames == 30


# ── enhancer damping ────────────────────────────────────────────────────────
def test_gamma_is_one_frontal_and_unoccluded_and_only_falls():
    assert enhancer_gamma(0.0, 0.0) == enhancer_gamma(0.15, 45.0) == enhancer_gamma(0.1, -45.0) == 1.0
    by_cover = [enhancer_gamma(o, 0.0) for o in np.linspace(0, 1, 41)]
    by_yaw = [enhancer_gamma(0.0, y) for y in np.linspace(0, 100, 41)]
    for curve in (by_cover, by_yaw):
        assert all(a >= b for a, b in zip(curve, curve[1:]))
        assert 0.0 < curve[-1] < 0.5
    assert enhancer_gamma(0.5, 70) == enhancer_gamma(0.5, -70) < min(enhancer_gamma(0.5, 0), enhancer_gamma(0, 70))


def _high(image):
    return image.astype(np.float32) - cv2.GaussianBlur(image.astype(np.float32), (0, 0), 2.0)


def test_texture_is_kept_inside_and_nothing_is_drawn_along_the_cover():
    rng = np.random.default_rng(0)
    base = np.full((256, 256, 3), 120, np.uint8)
    texture = rng.integers(-12, 13, (256, 256, 1))
    enhanced = np.clip(base.astype(int) + 25 + texture, 0, 255).astype(np.uint8)   # regraded + pores
    covered = np.zeros((256, 256), np.float32)
    covered[:, 200:] = 1.0

    out = occlusion_damp(enhanced, base, 0.3, covered)

    inner = (slice(40, 210), slice(20, 150))
    assert np.std(_high(out)[inner]) > 0.9 * np.std(_high(enhanced)[inner])        # pores kept
    assert abs(float(out[inner].mean()) - (120 + 0.3 * 25)) < 1.5                   # regrade damped to gamma
    assert np.abs(out[:, 199:].astype(int) - 120).max() <= 1                        # edge of the cover: the swap
    assert np.array_equal(occlusion_damp(enhanced, base, 1.0), enhanced)            # nothing to damp


# ── colour statistics ───────────────────────────────────────────────────────
@pytest.mark.parametrize('mode', ['rct', 'lct', 'mkl'])
def test_colour_match_ignores_what_is_in_front(mode):
    rng = np.random.default_rng(1)
    skin = np.clip(np.array([110, 140, 190]) + rng.integers(-6, 7, (128, 128, 3)), 0, 255).astype(np.uint8)
    swap = np.clip(skin.astype(int) - 15, 0, 255).astype(np.uint8)
    occluded = np.zeros((128, 128), bool)
    occluded[:, 72:] = True
    target = skin.copy()
    target[occluded] = (200, 60, 10)                                                # a blue object
    mgr = ProcessMgr.__new__(ProcessMgr)
    with mock.patch.object(roop.globals, 'color_transfer_mode', mode, create=True):
        out = mgr.apply_color_transfer(swap, target, occluded=occluded)
        skewed = mgr.apply_color_transfer(swap, target)
    seen = out[40:90, 30:60].reshape(-1, 3).mean(0)
    assert np.abs(seen - [110, 140, 190]).max() < 6, seen
    assert np.abs(skewed[40:90, 30:60].reshape(-1, 3).mean(0) - [110, 140, 190]).max() > 15


# ── occluder mask and crop fill ─────────────────────────────────────────────
class _Face(dict):
    def __init__(self, cx, cy, size, **extra):
        super().__init__(bbox=np.array([cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2]), **extra)

    __getattr__ = dict.get


def test_external_occluder_follows_the_crop_affine():
    mask = np.zeros((200, 300), np.uint8)
    mask[60:140, 150:300] = 255
    M = np.array([[1.0, 0.0, -100.0], [0.0, 1.0, -36.0]])                         # crop = frame[36:164, 100:228]
    got = external_occluder(_Face(160, 100, 120, _ext_fg_mask=mask), M, 128)
    assert got.shape == (128, 128) and got[60, 100] > 0.99 and got[60, 20] == 0
    assert external_occluder(_Face(160, 100, 120), M, 128) is None


def test_crop_fill_is_optional_and_checked():
    crop = np.full((16, 16, 3), 9, np.uint8)
    occluded = np.ones((16, 16), np.float32)
    with mock.patch.dict(sys.modules, {'roop.occluder_fill': None}):               # absent
        assert _fill_occluded_crop(crop, occluded, None) is crop
    fake = types.SimpleNamespace(fill_crop=lambda c, o, s=None: c + 1)
    with mock.patch.dict(sys.modules, {'roop.occluder_fill': fake}):
        assert _fill_occluded_crop(crop, occluded, None)[0, 0, 0] == 10
    fake.fill_crop = lambda c, o, s=None: c[:4]                                    # wrong shape
    with mock.patch.dict(sys.modules, {'roop.occluder_fill': fake}):
        assert _fill_occluded_crop(crop, occluded, None) is crop


# ── layers ──────────────────────────────────────────────────────────────────
SHAPE = (240, 400, 3)


class _Layer:
    def __init__(self, rgb, alpha, box, depth=0.0, track_id=-1, inst_mask=None, occ_fg_mask=None):
        self.__dict__.update(rgb=rgb, alpha=alpha, box=box, depth=depth, track_id=track_id,
                             occ_fg_mask=occ_fg_mask)


def _fake_compositor(calls):
    def composite(plate, layers, depth_map=None, tau_z=0.05, delta_z=0.02, seam_ema_state=None):
        calls.append((layers, seam_ema_state))
        out = plate.astype(np.float32)
        for layer in sorted(layers, key=lambda item: item.depth):
            x0, y0, x1, y1 = layer.box
            out[y0:y1, x0:x1] += (layer.rgb - out[y0:y1, x0:x1]) * layer.alpha[:, :, None]
        return np.rint(out).astype(np.uint8)
    return types.SimpleNamespace(Layer=_Layer, composite=composite)


def _mgr(seen):
    """A manager whose swap paints a soft square of the face's source colour, as paste_upscale would."""
    mgr = ProcessMgr.__new__(ProcessMgr)
    mgr._tls = types.SimpleNamespace(frame_idx=3)
    mgr._dispatch_epoch = 1

    def process_face(source, face, frame, plate=None, region=None):
        x0, y0, x1, y1 = (int(v) for v in face.bbox)
        matte = cv2.GaussianBlur(np.pad(np.ones((y1 - y0 - 20, x1 - x0 - 20), np.float32), 10), (0, 0), 3)
        colour = np.array([(250, 20, 20), (20, 250, 20)][source], np.float32)
        under = frame[y0:y1, x0:x1].astype(np.float32)
        seen.append(np.array_equal(frame, plate))
        frame[y0:y1, x0:x1] = np.rint(under + (colour - under) * matte[:, :, None])
        if getattr(mgr._tls, 'layer_sink', None) is not None:
            mgr._tls.layer_sink.append((x0, y0, matte))
        return frame

    mgr.process_face = process_face
    return mgr


def _run(faces, module, bystanders=None):
    seen = []
    plate = np.random.default_rng(2).integers(0, 255, SHAPE, dtype=np.uint8)
    before = plate.copy()
    with mock.patch.dict(sys.modules, {'roop.layer_composite': module}):
        out = _mgr(seen)._composite_faces(list(enumerate(faces)), plate, plate.copy(), bystanders)
    assert np.array_equal(plate, before), 'the plate was written to'
    return out, plate, seen


def test_one_layer_composites_back_to_the_painted_frame():
    plate = np.random.default_rng(3).integers(0, 255, SHAPE, dtype=np.uint8)
    painted = plate.copy()
    matte = cv2.GaussianBlur(np.pad(np.ones((60, 60), np.float32), 20), (0, 0), 6)
    painted[50:150, 100:200] = np.rint(plate[50:150, 100:200] * (1 - matte[..., None]) + 200 * matte[..., None])
    painted[10:14, 20:24] = 7                                                      # an edit outside the matte
    rgb, alpha, box, front = build_layer(painted, plate, [(100, 50, matte)], _Face(150, 100, 100))
    out = _fake_compositor([]).composite(plate, [_Layer(rgb, alpha, box)])
    assert front is None
    assert np.abs(out.astype(int) - painted.astype(int)).max() <= 1


def test_touching_faces_are_layers_from_the_untouched_frame():
    calls = []
    faces = [_Face(150, 120, 120), _Face(230, 120, 100)]
    out, plate, seen = _run(faces, _fake_compositor(calls))
    assert seen == [True, True]                                                    # neither saw the other's swap
    (layers, state), = calls
    assert [layer.depth for layer in layers] == [0.0, 1.0] and state['alpha'] == 0.35
    assert not np.array_equal(out, plate)


def test_measured_depth_decides_the_paint_order():
    calls = []
    faces = [_Face(150, 120, 120, depth_value=0.9), _Face(230, 120, 100, depth_value=0.2)]
    _run(faces, _fake_compositor(calls))
    (layers, _), = calls
    assert [layer.depth for layer in layers] == [0.2, 0.9]                         # the bigger face is nearer


def test_without_the_compositor_the_paint_is_sequential():
    faces = [_Face(150, 120, 120), _Face(230, 120, 100)]
    out, plate, seen = _run(faces, None)
    assert seen == [True, False]                                                   # the running frame, as before
    assert not np.array_equal(out, plate)


def test_separated_single_faces_stay_on_the_fast_path():
    calls = []
    _run([_Face(80, 120, 80), _Face(320, 120, 80)], _fake_compositor(calls))
    assert calls == []


def test_a_failing_compositor_still_paints():
    module = _fake_compositor([])
    module.composite = mock.Mock(side_effect=RuntimeError('boom'))
    faces = [_Face(150, 120, 120), _Face(230, 120, 100)]
    out, _, _ = _run(faces, module)
    good, _, _ = _run(faces, _fake_compositor([]))
    assert np.abs(out.astype(int) - good.astype(int)).max() <= 1


def test_layers_off_by_setting():
    calls = []
    with mock.patch.object(roop.globals, 'occlusion_rgba_layers', False):
        _run([_Face(150, 120, 120), _Face(230, 120, 100)], _fake_compositor(calls))
    assert calls == []


def test_what_is_in_front_of_a_flagged_face_stays_original():
    mask = np.zeros(SHAPE[:2], np.uint8)
    mask[:, 200:] = 255
    out, plate, _ = _run([_Face(200, 120, 120, _ext_fg_mask=mask)], _fake_compositor([]))
    assert np.array_equal(out[:, 200:], plate[:, 200:])
    assert not np.array_equal(out[:, :200], plate[:, :200])


def test_layers_from_the_real_paste_match_the_sequential_paint():
    """Two overlapping faces through paste_upscale: the recorded matte keeps the soft join of the running frame."""
    plate = cv2.GaussianBlur(np.random.default_rng(4).integers(60, 190, SHAPE, dtype=np.uint8), (0, 0), 3)
    faces = [_Face(150, 120, 128), _Face(230, 120, 112)]

    def run(module):
        mgr = ProcessMgr.__new__(ProcessMgr)
        mgr._tls = types.SimpleNamespace(frame_idx=3)
        mgr._dispatch_epoch = 1
        mgr.options = types.SimpleNamespace(show_face_area_overlay=False, show_face_masking=False, blend_ratio=1.0)

        def process_face(source, face, frame, plate=None, region=None):
            x0, y0, x1, y1 = (float(v) for v in face.bbox)
            crop = np.full((128, 128, 3), [(150, 90, 90), (90, 150, 90)][source], np.uint8)
            M = np.array([[128 / (x1 - x0), 0, -x0 * 128 / (x1 - x0)], [0, 128 / (y1 - y0), -y0 * 128 / (y1 - y0)]])
            return mgr.paste_upscale(crop, crop, M, frame, 1, None, region=region, inplace=True,
                                     original_plate=plate)

        mgr.process_face = process_face
        with mock.patch.dict(sys.modules, {'roop.layer_composite': module}):
            return mgr._composite_faces(list(enumerate(faces)), plate, plate.copy())

    sequential, layered = run(None), run(_fake_compositor([]))
    assert not np.array_equal(sequential, plate)
    difference = np.abs(layered.astype(int) - sequential.astype(int))
    assert difference.max() <= 6 and difference.mean() < 0.05, (difference.max(), difference.mean())


# ── telemetry ───────────────────────────────────────────────────────────────
def test_telemetry_is_off_without_the_variable(tmp_path, monkeypatch):
    monkeypatch.delenv('ROOP_AUDIT_TELEMETRY_PATH', raising=False)
    with mock.patch('roop.ProcessMgr._write_telemetry') as write:
        _run([_Face(150, 120, 120)], None)
    write.assert_not_called()


def test_telemetry_writes_one_json_row_per_face(tmp_path, monkeypatch):
    path = tmp_path / 'audit.jsonl'
    monkeypatch.setenv('ROOP_AUDIT_TELEMETRY_PATH', str(path))
    faces = [_Face(150, 120, 120, kps=np.float32([[130, 100], [170, 100], [150, 120], [135, 140], [165, 140]])),
             _Face(230, 120, 100, depth_value=np.float32(0.4))]
    _run(faces, _fake_compositor([]))
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    assert len(rows) == 2
    assert set(rows[0]) == {'frame_idx', 'track_id', 'bbox', 'M', 'kps', 'yaw', 'occlusion_ratio', 'depth_value',
                            'layer_count', 'painted', 'swap_model', 'enhancer', 'peak_vram_mb'}
    assert rows[0]['frame_idx'] == 3 and rows[0]['layer_count'] == 2 and len(rows[0]['kps']) == 5


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())
