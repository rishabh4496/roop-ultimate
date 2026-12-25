"""P2D in the production composite: whose pixels a render may never change.

Drives `ProcessMgr._composite_faces`, `MaskingMixin.process_mask` and
`MaskingMixin.paste_upscale` with numpy inputs. No GPU, no models, no real people.
"""
import os
import sys
import types
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))

from roop import face_overlap                                     # noqa: E402
from roop.face_overlap import actor_territory, build_regions      # noqa: E402
from roop.mask_engine import build_mask                           # noqa: E402
from roop.ownership_receipt import (                              # noqa: E402
    build_ownership_receipt, restore_protected)
from roop.ProcessMgr import ProcessMgr                            # noqa: E402
from roop.track_permission import TrackPermission                 # noqa: E402
from test_face_overlap import SHAPE, _Face                        # noqa: E402


class _FaceDict(dict):
    """The dict-with-attributes shape of an insightface Face."""

    def __init__(self, face):
        super().__init__(bbox=face.bbox, kps=face.kps, landmark_2d_106=face.landmark_2d_106)

    def __getattr__(self, name):
        return self.get(name)


def _hull(face):
    mask = np.zeros(SHAPE[:2], np.uint8)
    cv2.fillConvexPoly(mask, face_overlap._claim_polygon(face), 1)
    return mask > 0


def _plate():
    return np.random.default_rng(0).integers(0, 200, SHAPE, np.uint8)


def _manager(withhold=(), flood=False):
    """A real ProcessMgr whose per-face swap is a white, spilling, feathered blob."""
    mgr = ProcessMgr.__new__(ProcessMgr)
    mgr._tls = types.SimpleNamespace(frame_idx=7)
    mgr._dispatch_epoch = 3

    def paint(index, face, frame, plate=None, region=None):
        if index in withhold:
            mgr._count_unpainted()
            return frame
        matte = np.ones(SHAPE[:2], np.float32)
        if not flood:
            spill = cv2.dilate(_hull(face).astype(np.float32), np.ones((31, 31)))
            matte = cv2.GaussianBlur(spill, (0, 0), 6)
            if region is not None:
                region.trim_frame(matte)
        sink = getattr(mgr._tls, 'layer_sink', None)      # as paste_upscale records its matte
        if sink is not None:
            sink.append((0, 0, matte.astype(np.float32)))
        return np.rint(frame * (1 - matte[..., None]) + 255 * matte[..., None]).astype(np.uint8)

    mgr.process_face = paint
    return mgr


def _changed(out, plate):
    return (out != plate).any(axis=-1)


class BystanderPixels(unittest.TestCase):
    LAYOUTS = {
        'touching': (_Face(340, 200, 140), _Face(460, 200, 140)),
        'overlapping': (_Face(340, 200, 140), _Face(440, 200, 150)),
        'small beside big': (_Face(340, 200, 200), _Face(460, 220, 60)),
        'just apart': (_Face(300, 200, 140), _Face(460, 200, 140)),
        'no landmarks': (_Face(340, 200, 140), _Face(440, 200, 150, landmarks=False)),
        'cut by the frame edge': (_Face(690, 200, 140), _Face(780, 200, 140)),
    }

    def _run(self, mgr, swapped, other):
        plate = _plate()
        out = mgr._composite_faces([(0, swapped)], plate, plate.copy(), [other])
        return plate, out, mgr._tls.ownership_receipts

    def test_no_protected_pixel_changes_even_if_the_paste_ignores_its_region(self):
        for name, (swapped, other) in self.LAYOUTS.items():
            for flood in (False, True):
                with self.subTest(name, flood=flood):
                    plate, out, receipts = self._run(_manager(flood=flood), swapped, other)
                    receipt, = receipts
                    territory = receipt.full_mask()
                    self.assertGreater(int(territory.sum()), 0)
                    self.assertEqual(int((_changed(out, plate) & territory).sum()), 0)
                    # Nobody but the bystander claims these, so all of them must be covered.
                    self.assertFalse((_hull(other) & ~_hull(swapped) & ~territory).any())
                    self.assertTrue(_changed(out, plate).any(), 'the swap itself vanished')

    def test_the_blend_ramp_ends_at_the_boundary_so_the_final_select_cuts_no_seam(self):
        swapped, other = self.LAYOUTS['overlapping']
        contest = {}
        region = build_regions([swapped, other], SHAPE, [0], contest=contest)[0]
        x, y, mask = actor_territory(contest, 1, [0], SHAPE)
        own = np.ones(SHAPE[:2], np.float32)
        region.trim_frame(own)
        self.assertEqual(float(own[y:y + mask.shape[0], x:x + mask.shape[1]][mask].max()), 0.0)

    def test_a_duplicate_box_of_the_swapped_face_protects_nothing(self):
        swapped = _Face(340, 200, 140)
        plate, out, receipts = self._run(_manager(), swapped, _Face(344, 202, 120))
        self.assertEqual(receipts, ())
        self.assertTrue(_changed(out, plate)[200, 340])

    def test_receipt_names_the_frame_run_and_reason(self):
        _, _, (receipt,) = self._run(_manager(), *self.LAYOUTS['touching'])
        self.assertEqual((receipt.frame_id, receipt.generation), (7, 3))
        self.assertIsNone(receipt.track_id)
        self.assertEqual(receipt.reasons, ('not_selected',))
        self.assertGreater(receipt.protected_count, 0)
        self.assertEqual(receipt.uncertain_count, 0)

    def test_a_frame_without_bystanders_publishes_no_receipt_and_clears_the_last_one(self):
        mgr = _manager()
        self._run(mgr, *self.LAYOUTS['touching'])
        plate = _plate()
        mgr._composite_faces([(0, _Face(340, 200, 140))], plate, plate.copy())
        self.assertEqual(mgr._tls.ownership_receipts, ())
        self._run(mgr, *self.LAYOUTS['touching'])
        mgr._composite_faces([], plate, plate.copy())
        self.assertEqual(mgr._tls.ownership_receipts, ())


class WithheldActor(unittest.TestCase):
    def test_a_selected_face_withheld_at_paint_time_keeps_its_original_pixels(self):
        for withheld in (0, 1):
            with self.subTest(withheld=withheld):
                faces = [_Face(340, 200, 140), _Face(440, 200, 150)]
                plate = _plate()
                mgr = _manager(withhold=(withheld,))
                out = mgr._composite_faces(list(enumerate(faces)), plate, plate.copy())
                receipt, = mgr._tls.ownership_receipts
                self.assertEqual(receipt.reasons, ('withheld',))
                self.assertGreater(receipt.uncertain_count, 0)
                self.assertFalse((_changed(out, plate) & receipt.full_mask()).any())
                self.assertFalse((_changed(out, plate) & _hull(faces[withheld])
                                  & ~_hull(faces[1 - withheld])).any())

    def test_two_painted_faces_are_unchanged_by_this_stage(self):
        plate = _plate()
        mgr = _manager()
        pair = [(0, _Face(340, 200, 140)), (1, _Face(440, 200, 150))]
        out = mgr._composite_faces(pair, plate, plate.copy())
        self.assertEqual(mgr._tls.ownership_receipts, ())
        self.assertGreater(int(out[200, 390].min()), 250, 'the join must not show the plate')


class SilentlySkippedFace(unittest.TestCase):
    def test_a_face_whose_faceset_is_empty_counts_as_unpainted(self):
        real = ProcessMgr.process_face
        face, neighbour = _FaceDict(_Face(340, 200, 140)), _Face(440, 200, 150)
        for refusal in (True, False):
            with self.subTest('permission' if refusal else 'empty faceset'):
                mgr = _manager()
                mgr.total_swaps = 0
                mgr.processors = []
                mgr.options = types.SimpleNamespace(swap_mode='all', subsample_size=256)
                mgr.input_face_datas = [types.SimpleNamespace(faces=[])] * 2
                stub = mgr.process_face
                mgr.process_face = lambda i, f, frame, plate=None, region=None: (
                    real(mgr, i, f, frame, plate, region) if i == 0
                    else stub(i, f, frame, plate, region))
                if refusal:
                    face['_track_permission'] = TrackPermission(
                        run_generation=3, frame_index=7, track_id=None, source_index=0,
                        visibility_state='visible', namespace_id='0' * 64, refusal_reason='test')
                else:
                    face.pop('_track_permission', None)
                plate = _plate()
                out = mgr._composite_faces([(0, face), (1, neighbour)], plate, plate.copy())
                receipt, = mgr._tls.ownership_receipts
                self.assertEqual(receipt.reasons, ('withheld',))
                self.assertFalse((_changed(out, plate) & receipt.full_mask()).any())


class FirstFaceMode(unittest.TestCase):
    def test_the_other_scanned_faces_keep_their_pixels(self):
        from unittest.mock import patch
        mgr = _manager(flood=True)
        mgr.options = types.SimpleNamespace(swap_mode='first', selected_index=0)
        mgr.input_face_datas = [object()]
        mgr._temporal_mode, mgr._temporal_faces, mgr._temporal_covered = True, {}, 10
        mgr.face_masks = {}
        left, right = _FaceDict(_Face(340, 200, 140)), _FaceDict(_Face(440, 200, 150))
        mgr._temporal_faces[7] = [right, left]
        mgr._stab_active = False
        plate = _plate()
        allow = types.SimpleNamespace(allows_identity=lambda **k: True, namespace_id='x')
        with patch.object(ProcessMgr, '_stamp_track_permission', lambda *a, **k: allow):
            count, out = mgr.swap_faces(plate, frame_idx=7)
        self.assertEqual(count, 1)
        receipt, = mgr._tls.ownership_receipts
        self.assertTrue(receipt.full_mask()[200, 480])
        self.assertFalse((_changed(out, plate) & receipt.full_mask()).any())
        self.assertTrue(_changed(out, plate)[200, 320])


class ReceiptLifetime(unittest.TestCase):
    """A receipt is only ever readable for the frame that was just processed."""

    def _process(self, swapped):
        from unittest.mock import patch
        import roop.globals
        from roop.ProcessMgr import eNoFaceAction
        mgr = _manager()
        mgr.input_face_datas = [object()]
        mgr.options = types.SimpleNamespace(show_face_masking=False, max_num_reuse_frame=0)
        mgr._tls.ownership_receipts = ('stale',)
        seen = []

        def swap(frame, *args, **kwargs):
            seen.append(mgr._tls.ownership_receipts)
            if getattr(mgr._tls, 'rotated_retry', False):
                mgr._tls.ownership_receipts = ('turned',)
                return 1, frame
            return swapped, frame

        with patch.object(mgr, 'swap_faces', swap), \
                patch.object(mgr, '_publish_live', lambda frame: None), \
                patch.object(roop.globals, 'no_face_action', eNoFaceAction.RETRY_ROTATED):
            ProcessMgr.process_frame.__wrapped__(mgr, _plate())     # past the pause gate
        return seen[0], mgr._tls.ownership_receipts

    def test_the_previous_frames_receipts_are_dropped(self):
        self.assertEqual(self._process(swapped=0)[0], ())

    def test_a_rotated_retry_publishes_none_because_its_coordinates_are_turned(self):
        self.assertIsNone(self._process(swapped=0)[1])


class ReceiptBinding(unittest.TestCase):
    def _receipt(self):
        state = np.array([[1, 0], [2, 0]], np.uint8)
        return build_ownership_receipt(5, 2, None, state, ('not_selected',),
                                       origin=(1, 1), frame_shape=(4, 4))

    def test_restores_protected_and_uncertain_pixels_only(self):
        plate, image = np.zeros((4, 4, 3), np.uint8), np.full((4, 4, 3), 9, np.uint8)
        restore_protected(self._receipt(), image, plate, frame_id=5, generation=2)
        expected = np.full((4, 4), 9)
        expected[1, 1] = expected[2, 1] = 0
        self.assertTrue(np.array_equal(image[..., 0], expected))

    def test_another_frame_run_or_size_is_refused(self):
        plate, image = np.zeros((4, 4, 3), np.uint8), np.ones((4, 4, 3), np.uint8)
        for kwargs in ({'frame_id': 6, 'generation': 2}, {'frame_id': 5, 'generation': 1},
                       {'frame_id': 5, 'generation': None}):
            with self.assertRaises(ValueError):
                restore_protected(self._receipt(), image, plate, **kwargs)
        with self.assertRaises(ValueError):
            restore_protected(self._receipt(), image[:3], plate[:3], frame_id=5, generation=2)
        self.assertTrue((image == 1).all())

    def test_the_published_mask_cannot_be_edited(self):
        with self.assertRaises(ValueError):
            self._receipt().hard_mask[0, 0] = False

    def test_a_mask_reaching_outside_the_frame_is_refused(self):
        with self.assertRaises(ValueError):
            build_ownership_receipt(0, 0, None, np.ones((3, 3), np.uint8),
                                    origin=(2, 2), frame_shape=(4, 4))


class UnreadableMaskPixels(unittest.TestCase):
    """NaN or inf from a mask model means "unknown", and unknown keeps the original."""

    def _mask(self, name, raw):
        mgr = ProcessMgr.__new__(ProcessMgr)
        mgr._tls = types.SimpleNamespace(frame_idx=0)
        mgr._stab_active = False
        mgr.processors = []
        mgr.options = types.SimpleNamespace(masking_text='', show_face_masking=False)
        engine = types.SimpleNamespace(processorname=name, Run=lambda *a, **k: raw.copy())
        plate = np.full((64, 64, 3), 40, np.uint8)
        swap = np.full((64, 64, 3), 220, np.uint8)
        out, _ = mgr.process_mask(engine, plate, swap, M=np.eye(2, 3, dtype=np.float32))
        return out

    def test_every_engine_keeps_the_original_there(self):
        for name in ('mask_occluder', 'mask_xseg', 'mask_faceparser'):
            for bad in (np.nan, np.inf, -np.inf):
                with self.subTest(name, bad=bad):
                    raw = np.zeros((64, 64), np.float32)
                    raw[20:44, 20:44] = bad
                    out = self._mask(name, raw)
                    self.assertTrue((out[28:36, 28:36] == 40).all(), 'painted over an unknown region')
                    self.assertTrue((out[:8, :8] == 220).all(), 'the readable part stopped swapping')

    def test_stage4_bundle_keeps_the_original_there(self):
        visibility = np.ones((256, 256), np.float32)
        visibility[100:150, 100:150] = np.nan
        bundle = build_mask(visibility, None, np.ones((256, 256), np.float32))
        self.assertEqual(float(bundle.final_alpha[100:150, 100:150].max()), 0.0)
        self.assertGreater(float(bundle.final_alpha[200, 200]), 0.9)


class OccluderOnTheRealPaste(unittest.TestCase):
    """A hand-shaped hole in the Stage 4 alpha, through the production `paste_upscale`."""

    def test_pixels_fully_behind_the_occluder_equal_the_original_exactly(self):
        from roop.compositor import Stage4Layer
        from roop.stage4_settings import DEFAULTS, Stage4Settings
        rng = np.random.default_rng(1)
        plate = rng.integers(0, 256, (300, 400, 3), np.uint8)
        matrix = np.array([[1.28, 0.1, -90.0], [-0.1, 1.28, -30.0]], np.float32)
        crop = cv2.warpAffine(plate, matrix, (256, 256))
        visibility = np.ones((256, 256), np.float32)
        visibility[90:170, 100:190] = 0.0
        outline = np.zeros((256, 256), np.float32)
        cv2.circle(outline, (128, 128), 110, 1.0, -1)
        bundle = build_mask(visibility, None, outline)
        mgr = ProcessMgr.__new__(ProcessMgr)
        mgr._tls = types.SimpleNamespace(frame_idx=0, frame_faces=None)
        mgr.options = types.SimpleNamespace(show_face_area_overlay=False, blend_ratio=1.0,
                                            show_face_masking=False)
        swap = np.full((256, 256, 3), 230, np.uint8)
        inverse = cv2.invertAffineTransform(matrix)
        # Exact only where EVERY contributing crop pixel is protected.
        behind = cv2.warpAffine((bundle.final_alpha == 0).astype(np.float32), inverse,
                                (400, 300), flags=cv2.INTER_LINEAR) >= 1.0
        self.assertGreater(int(behind.sum()), 3000)
        for mode in ('multiband', 'soft_alpha'):
            with self.subTest(mode):
                settings = Stage4Settings.from_values(dict(DEFAULTS, compositing_mode=mode))
                layer = Stage4Layer(settings, bundle, bundle.final_alpha.copy(), crop, plate)
                out = mgr.paste_upscale(swap, swap, matrix, plate.copy(), 1, None, stage4=layer,
                                        original_plate=plate)
                self.assertTrue(np.array_equal(out[behind], plate[behind]))
                self.assertGreater(int(_changed(out, plate).sum()), 5000, 'the swap itself vanished')


if __name__ == '__main__':
    unittest.main()
