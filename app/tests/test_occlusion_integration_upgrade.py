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
from roop.procmgr_masking import build_layer, external_occluder, inner_face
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


def _run(faces, module, bystanders=None, parallel=False):
    seen = []
    plate = np.random.default_rng(2).integers(0, 255, SHAPE, dtype=np.uint8)
    before = plate.copy()
    mgr = _mgr(seen)
    mgr._parallel_stab = parallel
    with mock.patch.dict(sys.modules, {'roop.layer_composite': module}):
        out = mgr._composite_faces(list(enumerate(faces)), plate, plate.copy(), bystanders)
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
    with mock.patch.object(roop.globals, 'occlusion_depth_backend', 'off'):
        out, plate, seen = _run(faces, _fake_compositor(calls), parallel=True)
        _run(faces, _fake_compositor(calls))                                       # threaded path
    assert seen == [True, True]                                                    # neither saw the other's swap
    (layers, state), (_, threaded_state) = calls
    assert [layer.depth for layer in layers] == [0.0, 1.0] and state['alpha'] == 0.35
    assert threaded_state is None                                                  # no seam average there
    assert not np.array_equal(out, plate)


def test_measured_depth_decides_the_paint_order():
    calls = []
    faces = [_Face(150, 120, 120, depth_value=0.9), _Face(230, 120, 100, depth_value=0.2)]
    with mock.patch.object(ProcessMgr, '_stamp_depth') as stamp:                   # keep the depths given here
        _run(faces, _fake_compositor(calls))
    assert stamp.call_count == 1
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


def test_telemetry_writes_one_record_per_frame_the_audit_harness_loads(tmp_path, monkeypatch):
    path = tmp_path / 'audit.jsonl'
    monkeypatch.setenv('ROOP_AUDIT_TELEMETRY_PATH', str(path))
    faces = [_Face(150, 120, 120, kps=np.float32([[130, 100], [170, 100], [150, 120], [135, 140], [165, 140]])),
             _Face(230, 120, 100)]
    _run(faces, _fake_compositor([]))
    record, = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    assert record['frame_idx'] == 3 and len(record['tracks']) == 2
    first = next(iter(record['tracks'].values()))
    assert set(first) == {'track_id', 'bbox', 'warp_matrix', 'yaw_deg', 'landmarks', 'occlusion_ratio',
                          'depth_value', 'swap_model', 'enhancer', 'peak_vram_mb'}
    assert len(first['landmarks']) == 5
    assert all(row['depth_value'] is not None for row in record['tracks'].values())    # depth wired (P1-5)

    harness = _harness()
    loaded = harness.load_records(path, harness.TELEMETRY_SCHEMA)
    harness._validate_telemetry(loaded)
    assert set(loaded['_frames']) == {3}
    # The app keys tracks by track id, the manifest by cluster name: boxes match them up.
    manifest = {'Cluster_A': {'bbox': faces[1].bbox.tolist()}, 'Cluster_B': {'bbox': faces[0].bbox.tolist()}}
    named = harness.match_tracks(harness._frame_map(loaded, 3), manifest)
    assert named['Cluster_A']['bbox'] == faces[1].bbox.tolist()
    assert named['Cluster_B']['landmarks'] is not None and len(named) == 2


def test_telemetry_skips_a_discarded_pass_and_an_unnumbered_frame(tmp_path, monkeypatch):
    path = tmp_path / 'audit.jsonl'
    monkeypatch.setenv('ROOP_AUDIT_TELEMETRY_PATH', str(path))
    mgr = ProcessMgr.__new__(ProcessMgr)
    for tls in (types.SimpleNamespace(frame_idx=None), types.SimpleNamespace(frame_idx=4, pass_is_discarded=True)):
        mgr._tls = tls
        mgr._emit_telemetry(str(path), [(0, _Face(150, 120, 120))], [0])
    assert not path.exists()


def test_half_covered_layer_pixel_matches_the_sequential_paint():
    plate = np.full((40, 40, 3), 100, np.uint8)
    painted = np.full((40, 40, 3), 150, np.uint8)
    face = _Face(20, 20, 40, _ext_fg_mask=np.full((40, 40), 0.5, np.float32))
    rgb, alpha, box, front = build_layer(painted, plate, [(0, 0, np.ones((40, 40), np.float32))], face)
    from roop.layer_composite import Layer, composite
    out = composite(plate, [Layer(rgb, alpha, box, occ_fg_mask=front)])
    assert np.abs(out.astype(int) - 125).max() <= 1                               # twice would give 112


def test_object_occluder_runs_once_and_reaches_the_crop_fill():
    crop = np.random.default_rng(5).integers(0, 255, (128, 128, 3), np.uint8)
    keep = np.zeros((128, 128), np.float32)
    keep[50:80, 50:80] = 1.0                                                       # an object over the face
    engine = mock.Mock(processorname='mask_occluder', pool=None)
    engine.Run.return_value = keep
    mgr = ProcessMgr.__new__(ProcessMgr)
    mgr._tls = types.SimpleNamespace()
    mgr.options = types.SimpleNamespace(masking_text='')
    mgr.processors = [engine]
    occ = mgr._occluder_over(crop, _Face(64, 64, 100), np.eye(2, 3), 128, None)
    assert occ[60, 60] == 1.0 and occ[5, 5] == 0.0
    assert mgr._tls.occluder_raw[0] is engine and mgr._tls.occluder_raw[1] is crop and engine.Run.call_count == 1
    mgr._stab_active = False                                                      # the mask step, same pixels
    mgr.process_mask(engine, crop, crop, orig_frame=crop, target_face=_Face(64, 64, 100), M=np.eye(2, 3),
                     defer_composite=True)
    assert engine.Run.call_count == 1
    mgr.process_mask(engine, 255 - crop, crop, orig_frame=crop, target_face=_Face(64, 64, 100), M=np.eye(2, 3),
                     defer_composite=True)
    assert engine.Run.call_count == 2                                             # other pixels: asked again
    mgr.processors = []
    assert mgr._occluder_over(crop, _Face(64, 64, 100), np.eye(2, 3), 128, None) is None


def _oval_face(half_width, **extra):
    """A 256 px crop's face with an upright oval outline around the centre."""
    t = np.linspace(0.0, 2.0 * np.pi, 106, endpoint=False)
    outline = np.stack((128 + half_width * np.cos(t), 130 + 100 * np.sin(t)), 1).astype(np.float32)
    outline[:, 1] = np.maximum(outline[:, 1], 80)               # the model's points stop at the brows
    kps = np.float32([[100, 105], [156, 105], [128, 140], [105, 180], [151, 180]])
    return _Face(128, 130, 200, kps=kps, landmark_2d_106=outline, **extra)


def _seen_in_front(keep, face, others=None):
    mgr = ProcessMgr.__new__(ProcessMgr)
    mgr._tls = types.SimpleNamespace()
    mgr.options = types.SimpleNamespace(masking_text='')
    mgr.processors = [mock.Mock(processorname='mask_occluder', pool=None, Run=mock.Mock(return_value=keep))]
    occ = mgr._occluder_over(np.zeros((256, 256, 3), np.uint8), face, np.eye(2, 3), 256, others)
    assert mgr._tls.occluder_raw[2] is keep                     # the paste still restores all hair and background
    return occ


@pytest.mark.parametrize('shift', [0, 20])                      # narrow head; turned head, background on one side
def test_hair_and_background_beside_a_face_are_not_in_front_of_it(shift):
    face = _oval_face(74)
    face.landmark_2d_106[:, 0] += shift
    yy, xx = np.mgrid[:256, :256]
    background = ((((xx - 128 - shift) / 74.0) ** 2 + ((yy - 130) / 100.0) ** 2) > 1).astype(np.float32)
    background[:60] = 1.0                                       # a hairline low on the forehead
    assert _seen_in_front(background, face) is None
    cutout = np.zeros((256, 256), np.float32)
    cutout[10:40, 5:30] = 1.0                                   # a person in front is counted wherever they are
    assert np.array_equal(_seen_in_front(background, face, cutout), cutout)

    hand = background.copy()
    hand[150:210, 60:140] = 1.0                                 # over the mouth and one cheek, joined to the background
    occ = _seen_in_front(hand, face)
    assert occ[180, 90 + shift] == 1.0 and occ[180, 128] == 1.0
    assert not (occ > 0.5)[:140].any()


def test_without_landmarks_the_middle_of_the_crop_is_the_face():
    assert inner_face(_Face(64, 64, 100), np.eye(2, 3), 128) is None


def test_a_covered_face_is_stabilised_with_its_own_carry():
    from roop.temporal_smoother import HighFrequencyFlowStabilizer
    rng = np.random.default_rng(6)
    first, second = (np.clip(120 + rng.normal(0, 8, (64, 64, 3)), 0, 255).astype(np.uint8) for _ in range(2))

    def second_frame(**kw):
        stab = HighFrequencyFlowStabilizer(weight=0.5, backend='dis', vram_filter='off', reset_residual=255.0)
        stab.stabilize(first, track_id=1, frame_index=0, **kw)
        return stab.stabilize(second, track_id=1, frame_index=1, **kw).astype(np.float32)

    configured, clamped = second_frame(), second_frame(weight=0.1)
    assert np.abs(clamped - second).mean() < np.abs(configured - second).mean()       # less history carried
    assert np.array_equal(second_frame(weight=0.5), configured)


@pytest.mark.parametrize('turned', [False, True])
def test_the_real_per_face_pass_feeds_the_swapper(turned, monkeypatch):
    """process_face itself, with only the swap and occluder nets replaced: the occluder is asked once, its
    object is painted out of the swapper's input, and a turned head gets the pose blend of a .fsz3d set."""
    import roop.ProcessMgr as procmgr
    from roop.FaceSet import FaceSet
    from roop.face_util import Face
    from roop.ProcessOptions import ProcessOptions
    monkeypatch.setattr(procmgr, 'VERIFY_SWAP', False)
    monkeypatch.setattr(roop.globals, 'oral_cavity_restore', False, raising=False)
    monkeypatch.setattr(roop.globals, 'occlusion_crop_fill', True, raising=False)
    monkeypatch.setattr(roop.globals, 'occlusion_pose_emb_interp', True, raising=False)
    got = {}

    class Swap:
        type, processorname, model_output_size, model_template = 'swap', 'faceswap', 128, 'arcface'
        embedding_mode, model_denormalize = 'normed', False

        def Run(self, source, target, blob):
            got['embedding'], got['blob'] = np.asarray(source.embedding), np.array(blob)
            return np.full((3, 128, 128), 0.6, np.float32)

        def take_masks(self):
            return None

        def set_plate_context(self, *a):
            pass

        def clear_plate_context(self):
            pass

    keep = np.zeros((128, 128), np.float32)
    keep[60:80, 50:78] = 1.0
    occluder = mock.Mock(processorname='mask_occluder', type='mask', pool=None)
    occluder.Run.return_value = keep

    views = np.eye(3, 512, dtype=np.float32)
    fs = FaceSet()
    fs.faces = [Face(embedding=v) for v in views]
    fs.attach_v2_metadata({'schema': 'roop.faceset', 'version': 2, '_archive_format': 'roop.fsz3d', 'sources': [
        {'geometry': {'yaw': y, 'pitch': 0.0}, 'identity': {'normalized_embedding': v.tolist()}}
        for v, y in zip(views, (-60.0, 0.0, 60.0))],
        'default_embedding': views[1].tolist(), 'mean_embedding': views[1].tolist()})

    mgr = ProcessMgr(None)
    mgr.options = ProcessOptions({}, 0.6, 1.0, 'all', 0, '', None, 1, 128, False, False)
    mgr.processors = [Swap(), occluder]
    mgr.input_face_datas = [fs]
    mgr._dispatch_epoch = 1
    mgr._tls.frame_idx, mgr._tls.withheld = 5, 0
    mgr._track_permission_allows_render = lambda *a, **k: True
    kps = np.float32([[104, 110], [152, 110], [128, 138], [108, 162], [148, 162]])
    if turned:
        kps[2, 0] += 22.0
    face = Face(bbox=np.float32([80, 70, 176, 190]), kps=kps, det_score=0.9)
    mgr._stamp_track_permission(face, 0, 5)
    frame = np.random.default_rng(0).integers(60, 120, (256, 256, 3), np.uint8)
    out = mgr.process_face(0, face, frame.copy())

    assert not np.array_equal(out, frame) and occluder.Run.call_count == 1
    filled = got['blob'][0][:, 62:78, 52:76]                  # under the object: smooth fill, not the noisy crop
    assert np.std(filled) < 0.6 * np.std(got['blob'][0][:, 20:36, 52:76])
    if turned:
        assert abs(face['_adaptive_yaw']) > 30.0 and np.count_nonzero(got['embedding'][:3] > 0.05) >= 2
    else:
        assert '_adaptive_yaw' not in face and np.count_nonzero(got['embedding'][:3] > 0.05) <= 1


def _harness():
    import importlib.util
    path = os.path.join(os.path.dirname(APP), 'scripts', 'audit_occlusion_frames.py')
    spec = importlib.util.spec_from_file_location('audit_occlusion_frames', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())
