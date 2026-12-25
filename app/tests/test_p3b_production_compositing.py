"""P3B on the real render path: what a mask hides stays the original picture.

Drives the real `ProcessMgr.process_face` with a stub swapper and stub mask engines, so the
assertions are on the composed frame after every later edit. Synthetic pictures, no GPU, no models.
"""
import os
import sys
import types
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))

import roop.globals                                               # noqa: E402
from roop import procmgr_masking                                  # noqa: E402
from roop.oral_cavity import coarticulate_jawline_frame           # noqa: E402
from roop.ProcessMgr import ProcessMgr                            # noqa: E402
from roop.procmgr_masking import EditSupport, keep_union          # noqa: E402

SIZE = 480
KPS = np.array([[180, 190], [300, 190], [240, 250], [195, 320], [285, 320]], np.float32)
MASK_INPUTS = []                         # the crops the stub mask engine saw in the last _run
HAND = np.s_[285:420, 100:235]          # over one mouth corner and the cheek


class _Face(dict):
    """The dict-with-attributes shape of an insightface Face."""
    __getattr__ = dict.get


def _landmarks():
    points = np.full((106, 2), (240, 210), np.float32)
    t = np.linspace(0, 2 * np.pi, 33, endpoint=False)
    points[:33] = np.c_[240 + 130 * np.cos(t), 250 + 170 * np.sin(t)]
    outer = (52, 64, 63, 71, 67, 68, 61, 58, 59, 53, 56, 55)
    a = np.linspace(np.pi, 3 * np.pi, 12, endpoint=False)
    points[list(outer)] = np.c_[240 + 45 * np.cos(a), 320 + 34 * np.sin(a)]
    points[[65, 66, 62, 70, 69, 57, 60, 54]] = [(205, 320), (220, 306), (240, 302), (260, 306),
                                                (275, 320), (260, 334), (240, 338), (220, 334)]
    return points


def _face():
    return _Face(kps=KPS.copy(), landmark_2d_106=_landmarks(), det_score=0.9,
                 bbox=np.array([110, 80, 370, 420], np.float32))


def _plate():
    noise = np.random.default_rng(3).uniform(60, 170, (120, 120, 3)).astype(np.float32)
    plate = cv2.resize(noise, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC).clip(0, 255).astype(np.uint8)
    cv2.fillPoly(plate, [_landmarks()[[65, 66, 62, 70, 69, 57, 60, 54]].astype(np.int32)], (25, 20, 45))
    cv2.rectangle(plate, (222, 307), (258, 313), (225, 230, 232), -1)
    for x, y in ((180, 190), (300, 190)):
        cv2.ellipse(plate, (x, y), (24, 14), 0, 0, 360, (215, 220, 225), -1)
        cv2.circle(plate, (x, y), 10, (40, 35, 30), -1)
    plate[HAND] = np.random.default_rng(9).integers(90, 200, plate[HAND].shape, np.uint8)
    return plate


def _hidden():
    frame = np.zeros((SIZE, SIZE), np.float32)
    frame[HAND] = 1.0
    return frame


def _run(mask_name='mask_xseg', plate=None, frontalize=False, extra=(), **settings):
    """One face through the real process_face; the masks see exactly the hand."""
    plate = _plate() if plate is None else plate
    mgr = ProcessMgr(progress=lambda *args: None)
    mgr.options = types.SimpleNamespace(
        subsample_size=256, swap_mode='all', show_face_area_overlay=False, show_face_masking=False,
        blend_ratio=1.0, masking_text='', restore_original_mouth=False, use_frontalization=frontalize, frontalization_threshold=-1.0,
        stabilize_face=False, num_swap_steps=1, processors={'faceswap': {}, mask_name: {}})
    mgr.input_face_datas = [types.SimpleNamespace(faces=[_face()], mask_offsets=[0, 0, 0, 0, 20.0, 10.0])]
    face = _face()
    face['landmark_3d_68'] = np.random.default_rng(1).uniform(150, 330, (68, 3)).astype(np.float32)

    class Swap:
        type, processorname, model_output_size, embedding_mode = 'swap', 'faceswap', 256, 'none'

        def Run(self, *_, **__):
            painted.append(1)
            return np.full((256, 256, 3), (90, 120, 200), np.uint8)

    class Mask:
        type, processorname = 'mask', mask_name

        def Run(self, crop, *_, **__):
            seen.append(crop)
            return cv2.warpAffine(_hidden(), face.matrix, crop.shape[1::-1])

    mgr._tls.frame_idx = 0
    mgr._stamp_track_permission(face, 0, 0)
    painted, seen = [], MASK_INPUTS
    seen.clear()
    mgr.processors = [Swap(), Mask(), *extra]
    names = {'verify_swap': False, 'autorotate_faces': False, 'lipsync_enabled': False,
             'jaw_reshape': False, 'restore_original_mouth': False, 'restore_original_eyes': False,
             'pupil_gaze_retention': 0.0, 'micro_expression_restore': 0.0,
             'inner_mouth_preserve': False, 'oral_cavity_restore': True, **settings}
    with patch.multiple(roop.globals, create=True, **names), \
            patch.object(mgr, 'prepare_crop_frame', lambda crop, p: crop), \
            patch.object(mgr, 'normalize_swap_frame', lambda crop, p: crop):
        out = mgr.process_face(0, face, plate.copy(), plate=plate)
    assert painted, 'the stub swapper never ran'
    return out, plate


class HiddenObject(unittest.TestCase):
    INNER = np.s_[289:416, 104:231]        # the hand, minus the mask's own soft edge

    def test_every_later_edit_leaves_the_object_alone(self):
        edits = {
            'paste only': {},
            'mouth': {'restore_original_mouth': True},
            'eyes': {'restore_original_eyes': True},
            'iris and creases': {'pupil_gaze_retention': 1.0, 'micro_expression_restore': 1.0},
            'inner mouth': {'inner_mouth_preserve': True},
        }
        for engine in ('mask_xseg', 'mask_occluder'):
            for name, settings in edits.items():
                with self.subTest(engine=engine, edit=name):
                    out, plate = _run(engine, **settings)
                    np.testing.assert_array_equal(out[self.INNER], plate[self.INNER])
                    self.assertGreater(np.abs(out[230:270, 250:330].astype(int)
                                              - plate[230:270, 250:330]).mean(), 10)   # still swapped

    def test_the_edits_still_work_beside_the_object(self):
        base, _ = _run(oral_cavity_restore=False)
        for name in ('restore_original_mouth', 'restore_original_eyes', 'inner_mouth_preserve'):
            with self.subTest(name):
                out, _ = _run(oral_cavity_restore=False, **{name: True})
                self.assertGreater((out != base).any(-1).sum(), 200)

    def test_a_resized_face_does_not_move_the_object(self):
        out, plate = _run(output_face_scale=0.08)
        np.testing.assert_array_equal(out[self.INNER], plate[self.INNER])

    def test_the_masks_see_the_crop_that_is_pasted_when_the_swap_was_frontalized(self):
        _run()
        plain = MASK_INPUTS[0]
        shift = np.array([[1., 0., 40.], [0., 1., 0.]])
        moved = []

        def frontalize(crop, _):
            moved.append(1)
            return cv2.warpAffine(crop, shift, crop.shape[1::-1]), shift

        with patch('roop.face_frontalize.frontalize_crop', frontalize):
            out, plate = _run(frontalize=True)
        self.assertTrue(moved)
        np.testing.assert_array_equal(MASK_INPUTS[0], plain)
        np.testing.assert_array_equal(out[self.INNER], plate[self.INNER])


class EditSupportMap(unittest.TestCase):
    def test_unknown_and_outside_the_crop_are_closed_and_ownership_still_counts(self):
        keep = keep_union(None, np.array([[0., np.nan], [0., 1.]], np.float32))
        self.assertEqual(keep[-1, -1], 1.0)
        self.assertEqual(keep[0, -1], 1.0)
        support = EditSupport(None, keep, np.array([[1., 0, 0], [0, 1., 0]]), 256)
        self.assertEqual(support.crop(0, 0, 10, 10).min(), 1.0)
        self.assertEqual(support.crop(300, 0, 310, 10).max(), 0.0)
        half = types.SimpleNamespace(crop=lambda x0, y0, x1, y1: np.full((y1 - y0, x1 - x0), .5, np.float32))
        shared = EditSupport(half, keep, np.array([[1., 0, 0], [0, 1., 0]]), 256)
        self.assertEqual(shared.crop(0, 0, 10, 10).max(), 0.5)

    def test_the_lip_sync_jaw_warp_respects_it(self):
        closed = types.SimpleNamespace(crop=lambda x0, y0, x1, y1: np.zeros((y1 - y0, x1 - x0), np.float32))
        plate, face = _plate(), _face()
        moved = coarticulate_jawline_frame(plate, face, 1.0, 1.0, 1.0)
        self.assertTrue((moved != plate).any())
        np.testing.assert_array_equal(
            coarticulate_jawline_frame(plate, face, 1.0, 1.0, 1.0, region=closed), plate)


class RestoreEdges(unittest.TestCase):
    """A feathered restore must not draw a dark rim (it mixed sRGB codes and truncated)."""

    def _manager(self):
        mgr = ProcessMgr.__new__(ProcessMgr)
        mgr.options = types.SimpleNamespace(show_face_area_overlay=False)
        mgr.apply_color_transfer = lambda source, target: source
        return mgr

    def test_equal_pictures_come_back_unchanged(self):
        mgr, face, plate = self._manager(), _face(), _plate()
        cutout, box, polygon = mgr.create_mouth_mask(face, plate)
        for name, out in {
            'mouth': mgr.apply_mouth_area(plate.copy(), cutout, box, polygon, 10.0),
            'eyes': mgr.apply_eyes_area(plate.copy(), plate, face),
            'teeth': mgr.preserve_visible_teeth(plate.copy(), plate, face),
        }.items():
            with self.subTest(name):
                np.testing.assert_array_equal(out, plate)

    def test_a_black_to_white_edge_is_mixed_in_light_not_in_code_values(self):
        mgr, face = self._manager(), _face()
        white, black = np.full((SIZE, SIZE, 3), 255, np.uint8), np.zeros((SIZE, SIZE, 3), np.uint8)
        weight = {}
        real = procmgr_masking.linear_blend.blend
        with patch.object(procmgr_masking.linear_blend, 'blend',
                          lambda top, base, a: weight.update(a=np.squeeze(a)) or real(top, base, a)):
            out = mgr.apply_eyes_area(black.copy(), white, face, feather=100.0)
        middle = (weight['a'] > .45) & (weight['a'] < .55)
        self.assertTrue(middle.any())
        ys, xs = np.nonzero(out.any(-1))
        lit = out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        # Half of white light is code ~180; the old code-value mix gave ~127.
        self.assertGreater(int(((lit > 170) & (lit < 192)).sum()), 0)
        self.assertGreater(weight['a'].max(), .9)
        np.testing.assert_allclose(np.sort(lit[lit > 0])[-1], 255 * np.sqrt(weight['a'].max()), atol=1)


class LandmarkFloor(unittest.TestCase):
    """The mask-size floor may not turn a hidden face back into a swap by itself."""
    M = np.array([[256 / 300, 0, -90 * 256 / 300], [0, 256 / 300, -100 * 256 / 300]])

    def _mask(self, engines, tls=None):
        mgr = ProcessMgr.__new__(ProcessMgr)
        mgr._tls = tls or types.SimpleNamespace(frame_idx=0)
        mgr._stab_active, mgr.mask_stabilizer = False, None
        mgr.options = types.SimpleNamespace(masking_text='')
        hidden = np.ones((256, 256), np.float32)
        hidden[20:60, 60:200] = 0.0                                    # a hand covers all but the brow
        mgr.processors = [types.SimpleNamespace(type='mask', processorname=n, Run=lambda *a, **k: hidden)
                          for n in engines]
        crop = np.zeros((256, 256, 3), np.uint8)
        masks = [mgr.process_mask(p, crop, crop, orig_frame=_plate(), target_face=_face(), M=self.M,
                                  defer_composite=True)[1] for p in mgr.processors]
        return hidden, masks

    def test_without_an_occluder_the_mask_engine_is_believed(self):
        hidden, (mask,) = self._mask(['mask_xseg'])
        np.testing.assert_array_equal(mask, hidden)

    def test_with_one_the_floor_may_widen_and_the_occluder_closes_the_hand_again(self):
        hidden, (mask, occluder) = self._mask(['mask_xseg', 'mask_occluder'])
        self.assertLess(mask[150, 128], 0.5)
        self.assertGreater(occluder[150, 128], 0.99)


if __name__ == '__main__':
    unittest.main()
