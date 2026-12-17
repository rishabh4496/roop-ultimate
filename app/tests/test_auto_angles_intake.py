"""What /api/target/auto_angles is allowed to put in a person's angle bank.

The bank is the reference every identity gate in the swap measures against, and
each of them takes the MINIMUM over a person's angles — so one wrong angle makes
a stranger's whole track measure ~0 to that person and inherit their source. A
polluted bank silently defeats gates that are otherwise working.

Two of auto-capture's four identity guards are relative (is anyone else in this
frame a better match?), which is why they can be strict without punishing a hard
pose — but both need a second face to compare against. On a frame holding one
face, and by definition on every frame where the target has walked off, neither
can run and only absolute distances remain. A typical stranger fails those; a
DEGRADED frame is what crosses them, because a blurred or tiny crop produces an
embedding that sits near everybody.

Hence an intake gate on image quality. The trap it must avoid is obvious once
stated: this feature exists to harvest PROFILES, so a gate that judges pose
would reject its whole purpose while happily admitting a crisp frontal frame of
the wrong person. These pin that separation, and the blur rule that follows from
it.
"""

import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from roop.face_quality import (image_quality, score_face, blur_outlier,   # noqa: E402
                               BLUR_FRAC, BLUR_WARMUP)


def _face_image(size=200):
    """A face is mostly SMOOTH. Random noise is the worst possible stand-in:
    it keeps high-frequency detail through a blur, so a sharpness gate measured
    against it would look far more forgiving than it really is."""
    img = np.zeros((size, size, 3), np.uint8)
    s = size / 200.0
    cv2.ellipse(img, (int(100 * s), int(110 * s)),
                (int(70 * s), int(95 * s)), 0, 0, 360, (180, 150, 130), -1)
    cv2.circle(img, (int(75 * s), int(90 * s)), max(1, int(9 * s)), (40, 40, 40), -1)
    cv2.circle(img, (int(125 * s), int(90 * s)), max(1, int(9 * s)), (40, 40, 40), -1)
    cv2.ellipse(img, (int(100 * s), int(150 * s)),
                (int(28 * s), int(12 * s)), 0, 0, 180, (90, 60, 60), -1)
    return img


class _Face:
    def __init__(self, px=200, det_score=0.9, yaw=0.0):
        self.bbox = np.array([0, 0, px, px], np.float32)
        self.det_score = det_score
        self.embedding = np.ones(512, np.float32) * 0.9
        # Both pose sources agree, so neither can quietly carry the result.
        self.pose = np.array([0.0, yaw, 0.0], np.float32)
        off = 0.5 * min(yaw, 80.0) / 80.0
        self.kps = np.array([[0.3 * px, 0.4 * px], [0.7 * px, 0.4 * px],
                             [(0.5 + off) * px, 0.55 * px],
                             [0.35 * px, 0.7 * px], [0.65 * px, 0.7 * px]], np.float32)


class PoseIndependenceTest(unittest.TestCase):
    """The property the whole gate rests on."""

    def test_a_profile_is_not_penalised(self):
        """Same crop, same size, same confidence — only the pose differs. The
        intake score must not move; if it does, the gate is rejecting the
        angles the feature was built to collect."""
        crop = _face_image()
        frontal, _ = image_quality(_Face(yaw=0.0), crop)
        profile, _ = image_quality(_Face(yaw=80.0), crop)
        self.assertAlmostEqual(frontal, profile, places=6)

    def test_frontality_is_absent_from_the_breakdown(self):
        _q, bits = image_quality(_Face(), _face_image())
        self.assertNotIn('frontality', bits)
        self.assertIn('sharpness', bits)


class DegradationIsDetectedTest(unittest.TestCase):

    def _sharp(self, face, crop):
        return image_quality(face, crop)[1]['sharpness']

    def test_blur_collapses_the_sharpness_axis(self):
        clean = _face_image()
        mild = cv2.GaussianBlur(clean, (9, 9), 3)
        heavy = cv2.GaussianBlur(clean, (31, 31), 12)
        f = _Face()
        self.assertGreater(self._sharp(f, clean), 0.5)
        self.assertLess(self._sharp(f, mild), 0.2)
        self.assertLess(self._sharp(f, heavy), self._sharp(f, mild) + 1e-6)

    def test_face_px_is_reported_for_the_size_floor(self):
        _q, bits = image_quality(_Face(px=48), _face_image(48))
        self.assertEqual(bits['face_px'], 48)

    def test_the_composite_cannot_be_the_blur_gate(self):
        """Why a dedicated blur rule exists: a heavily blurred but LARGE,
        confidently-detected face still totals mid-range, because size and
        confidence prop up exactly the frame whose embedding is worthless."""
        heavy = cv2.GaussianBlur(_face_image(), (31, 31), 12)
        q, _ = image_quality(_Face(px=200, det_score=0.7), heavy)
        self.assertGreater(q, 0.35, 'a weighted average hides this — hence blur_outlier')


class RelativeBlurRuleTest(unittest.TestCase):
    """An absolute sharpness cutoff cannot serve both a crisp and a soft clip,
    so the bar is the median of what this clip actually offers."""

    def test_rejects_a_candidate_far_below_the_clips_median(self):
        samples = [0.9] * 10
        self.assertTrue(blur_outlier(0.05, samples))

    def test_keeps_an_ordinary_candidate(self):
        samples = [0.9] * 10
        self.assertFalse(blur_outlier(0.8, samples))

    def test_a_uniformly_soft_clip_is_not_wiped_out(self):
        """The failure mode of a fixed threshold: every face on a soft or
        heavily compressed clip scores low, and an absolute gate would refuse
        all of them. Relative to its own median, an ordinary frame passes."""
        samples = [0.12, 0.14, 0.11, 0.13, 0.15, 0.10, 0.13, 0.12]
        self.assertFalse(blur_outlier(0.11, samples))
        self.assertTrue(blur_outlier(0.02, samples), 'the worst is still refused')

    def test_nothing_is_refused_before_the_median_is_trustworthy(self):
        self.assertFalse(blur_outlier(0.01, [0.9, 0.9, 0.9]))
        self.assertFalse(blur_outlier(0.01, []))

    def test_disabled_by_zero(self):
        self.assertFalse(blur_outlier(0.0, [0.9] * 20, frac=0))

    def test_the_shipped_default_is_on(self):
        """Every other assertion here passes `frac` explicitly, so all of them
        would still pass with the gate disabled by env — which is exactly how a
        gate ends up dead with a green suite. This one calls it the way api.py
        does, with no override, so it fails if the default is ever turned off.
        """
        self.assertGreater(BLUR_FRAC, 0)
        self.assertGreaterEqual(BLUR_WARMUP, 1)
        self.assertTrue(blur_outlier(0.02, [0.9] * BLUR_WARMUP))

    def test_median_not_mean(self):
        """One pristine frame among blurred ones must not drag the bar up: the
        median ignores it, a mean would not."""
        samples = [0.10] * 9 + [1.0]
        self.assertFalse(blur_outlier(0.09, samples))


class EndpointHarvestsTest(unittest.TestCase):
    """The route was once a stub answering "angle capture removed": drive it end to end."""

    def test_a_new_pose_of_the_person_is_banked(self):
        from unittest import mock
        import api
        import roop.face_util as face_util
        import roop.globals as g
        import ui.globals as ui_g

        def face(yaw, emb):
            f = _Face(px=120, yaw=yaw)
            f.embedding = np.asarray(emb, np.float32)
            return type('F', (), dict(vars(f), __getitem__=lambda self, k: getattr(self, k)))()

        seed, turned = face(0.0, [1.0, 0.0]), face(70.0, [0.8, 0.6])
        person, asked = 'person-a', []
        with mock.patch.object(api, 'list_files_process', [type('E', (), {'filename': 'clip.mp4'})()]), \
             mock.patch.object(api, '_activate_target_from_payload', lambda *a, **k: (0, 'm', None)), \
             mock.patch.object(api, '_target_person_id_for_payload', lambda p: person), \
             mock.patch.object(api, '_target_face_indices_for_person', lambda pid: [0]), \
             mock.patch.object(api, '_save_active_target_context_locked', lambda: None), \
             mock.patch.object(api, '_target_faces_payload', lambda extra=None: extra), \
             mock.patch.object(api, 'get_video_frame_total', lambda p: 1000), \
             mock.patch.object(api, 'get_video_frame', lambda p, n: asked.append(n) or _face_image()), \
             mock.patch.object(face_util, 'get_all_faces', lambda img: [turned]), \
             mock.patch.object(face_util, '_attach_source_crops', lambda f, img: None), \
             mock.patch.object(g, 'TARGET_FACES', [seed]), \
             mock.patch.object(g, 'TARGET_FACE_GROUP', [0]), \
             mock.patch.object(g, 'TARGET_FACE_PERSON_IDS', [person]), \
             mock.patch.object(g, 'TARGET_REFERENCE_FACE_IDS', ['r0']), \
             mock.patch.object(g, 'target_path', None), \
             mock.patch.object(ui_g, 'ui_target_thumbs', [None]):
            out = api.target_auto_angles({'target_person_id': person, 'index': 0})
            self.assertEqual(out['count'], 1, out)
            self.assertEqual(g.TARGET_FACE_PERSON_IDS, [person, person])
            # A budget that cuts the scan short must not cut off the end of the clip.
            self.assertGreater(max(asked[:20]), 700, asked[:20])


if __name__ == '__main__':
    unittest.main()
