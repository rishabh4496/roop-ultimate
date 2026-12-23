"""V5 P4A: the temporal filters follow real frame times, and never delay an object that covers the face.

CPU only. The clip in `UnevenClip` is really encoded and probed; the face scene is drawn."""
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (APP, os.path.join(APP, 'tests')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from roop import vfr_timing                                                      # noqa: E402
from roop.mask_fusion import FusionMaskStabilizer                                 # noqa: E402
from roop.one_euro import MaskStabilizer                                          # noqa: E402
from roop.temporal_stabilizer import TemporalStabilizer, frame_rates, smooth_track  # noqa: E402
from test_flow_gapfill import _Mgr, _track                                        # noqa: E402

KPS = np.array([[90, 100], [166, 100], [128, 140], [100, 180], [156, 180]], np.float32)


def _faces(xs):
    return {i: {'kps': KPS + np.float32([x, 0]), 'bbox': np.float32([60 + x, 60, 200 + x, 220])}
            for i, x in enumerate(xs)}


def _smooth(xs, times=None, cuts=()):
    faces = _faces(xs)
    smooth_track(faces, set(cuts), 30.0, min_cutoff=0.1, beta=0.1, times=times)
    return np.array([faces[i]['kps'][0, 0] - 90 for i in range(len(xs))])


class FrameTimes(unittest.TestCase):
    def test_rates_and_breaks(self):
        rates, breaks = frame_rates([0.0, 0.04, 0.04, 0.03, 0.05, 0.60, 0.65, float('nan'), 0.70], 25.0)
        self.assertAlmostEqual(rates[1], 25.0)
        self.assertAlmostEqual(rates[4], 50.0)
        # repeated, backward, stall, not a number (and the frame after it)
        self.assertEqual(breaks, {2, 3, 5, 7, 8})
        self.assertTrue(np.isfinite(rates).all())

    def test_a_tiny_step_does_not_freeze_the_face(self):
        self.assertEqual(frame_rates([0.0, 0.04, 0.0401], 25.0)[0][2], 100.0)

    def test_a_slow_clip_is_not_one_long_stall(self):
        self.assertEqual(frame_rates([0.0, 0.5, 1.0, 1.6], 2.0)[1], frozenset())

    def test_even_times_change_nothing(self):
        xs = 2.0 * np.sin(np.arange(40) / 4)
        np.testing.assert_allclose(_smooth(xs, np.arange(40) / 30.0), _smooth(xs), atol=1e-4)

    def test_a_long_step_is_smoothed_less_than_a_short_one(self):
        xs = np.where(np.arange(20) < 10, 0.0, 2.5)
        times = np.arange(20) / 30.0
        late = times.copy()
        late[10:] += 0.15
        self.assertLess(abs(_smooth(xs, late) - xs).max(), 0.7 * abs(_smooth(xs, times) - xs).max())

    def test_nothing_is_smoothed_across_a_stall(self):
        xs = np.where(np.arange(20) < 10, 0.0, 2.5)
        times = np.arange(20) / 30.0
        times[10:] += 0.5
        self.assertGreater(abs(_smooth(xs) - xs).max(), 0.5)
        np.testing.assert_allclose(_smooth(xs, times), xs, atol=1e-4)

    def test_a_missed_face_is_filled_in_by_time(self):
        def centre(times):
            mgr = _Mgr()
            mgr._frame_times = times
            with contextlib.redirect_stdout(io.StringIO()):
                out = mgr._build_temporal_faces([_track()], 10)
            return float(out[5][0]['bbox'][[0, 2]].mean())
        even = [i / 30.0 for i in range(12)]
        uneven = even[:5] + [t + 0.12 for t in even[5:]]        # frame 5 is shown late: the head has moved on
        self.assertAlmostEqual(centre(even), centre(None), places=3)
        self.assertGreater(centre(uneven), centre(even) + 5.0)


class RunEnds(unittest.TestCase):
    def test_a_moving_face_is_not_pulled_back_beside_a_cut(self):
        xs = 1.5 * np.arange(40)
        error = abs(_smooth(xs, cuts={20}) - xs)
        self.assertLess(error.max(), 0.05)

    def test_noise_is_still_removed_and_stays_in_range(self):
        xs = np.random.default_rng(0).normal(0, 1, 60)
        out = _smooth(xs)
        self.assertLess(np.std(np.diff(out)), 0.2 * np.std(np.diff(xs)))
        self.assertTrue((out >= xs.min() - 1e-4).all() and (out <= xs.max() + 1e-4).all())

    def test_one_and_two_frame_runs(self):
        first, second, alone = _smooth(np.array([3.0, 4.0, 9.0]), cuts={2})
        self.assertTrue(3.0 <= first <= second <= 4.0)
        self.assertAlmostEqual(alone, 9.0, places=4)


class UnevenClip(unittest.TestCase):
    def test_times_come_from_the_file_and_follow_the_trim(self):
        from roop.ffmpeg_path import ffmpeg_binary
        with tempfile.TemporaryDirectory() as folder:
            for name, pts in (('even', 'N/30/TB'), ('uneven', "'(N/30+0.5*gte(N,20))/TB'")):
                path = os.path.join(folder, name + '.mp4')
                subprocess.run([ffmpeg_binary(), '-y', '-loglevel', 'error', '-f', 'lavfi', '-i',
                                'testsrc=s=64x64:r=30:d=1', '-vf', f'setpts={pts}', '-fps_mode', 'vfr',
                                '-c:v', 'libx264', '-pix_fmt', 'yuv420p', path], check=True, timeout=60)
                timing = vfr_timing.probe_source_timing(path)
                times = vfr_timing.frame_times(timing, 5, 25)
                if name == 'even':
                    self.assertIsNone(times)
                    continue
                self.assertEqual(len(times), 25)
                self.assertEqual(frame_rates(times, 30.0)[1], {15})        # source frame 20 of a render from 5
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertIsNone(vfr_timing.frame_times(timing, 5, 26))   # one frame too many
        self.assertIsNone(vfr_timing.frame_times(None, 0, 10))


class ResumedRender(unittest.TestCase):
    def test_times_are_read_after_the_resume_shift(self):
        """Frame 0 is the first frame still to render. The whole batch needs the model stack, so this reads the source."""
        with open(os.path.join(APP, 'roop', 'procmgr_batch.py'), encoding='utf-8') as handle:
            text = handle.read()
        self.assertEqual(text.count('vfr_timing.frame_times('), 1)
        shift, read = text.index('frame_start += skip'), text.index('vfr_timing.frame_times(')
        self.assertLess(shift, read)
        self.assertLess(read, text.index('self._precompute_temporal('))


class RenderReset(unittest.TestCase):
    """The real swap_faces, with nobody in the picture."""

    def _run(self, breaks, frame_idx=7):
        from test_stage1_swap_continuity import A, _manager
        mgr = _manager([A], 'selected')
        mgr._stab_active, mgr._parallel_stab = True, False
        mgr._temporal_mode, mgr._temporal_faces, mgr._temporal_covered = True, {}, 100
        mgr._frame_rates, mgr._time_breaks = np.full(100, 12.0), breaks
        engine = mgr._tls.stage2_stabilizer = TemporalStabilizer(30.0)
        frame = np.full((48, 64, 3), 90, np.uint8)
        engine.begin_frame(frame, frame_idx - 1)
        engine.observe_face(1, {'kps': KPS, 'bbox': np.float32([60, 60, 200, 220])})
        self.assertIn(1, engine.tracks)
        mgr._observe_track_status = mock.Mock()
        with contextlib.redirect_stdout(io.StringIO()), \
                mock.patch('roop.scene_detector.flush_pipeline_temporal_buffers') as flush:
            mgr.swap_faces(frame, stabilize=True, frame_idx=frame_idx)
        return engine, flush.called, mgr._observe_track_status.call_args.args[2]

    def test_a_stall_drops_the_history_but_is_not_a_new_shot(self):
        engine, flushed, cut = self._run(frozenset({7}))
        self.assertEqual((engine.tracks, flushed, cut), ({}, True, False))

    def test_an_ordinary_frame_keeps_it_and_uses_its_own_rate(self):
        engine, flushed, _ = self._run(frozenset())
        self.assertIn(1, engine.tracks)
        self.assertFalse(flushed)
        self.assertEqual(engine.fps, 12.0)


class ArrivingObject(unittest.TestCase):
    """A hand the colour of the cheek it covers: brightness cannot tell the motion check that anything moved."""

    def _run(self, mask_at, frames=9, st=None):
        rng = np.random.default_rng(1)
        ys, xs = np.mgrid[:256, :256].astype(np.float32)
        skin = np.stack([v + 20 * np.sin(xs / 25) + 10 * np.cos(ys / 18) for v in (120, 140, 190)], -1)
        st = st or MaskStabilizer(strength=0.6, motion_beta=0.0, flow_warp=True, confidence_flow=True)
        for t in range(frames):
            guide = np.clip(skin + rng.normal(0, 1.5, skin.shape), 0, 255).astype(np.uint8)
            raw = mask_at(t).astype(np.float32)[..., None]
            yield raw, st.apply(raw, KPS, t, guide=guide, track_id=('mask_xseg', 1))

    @staticmethod
    def _hand(t):
        mask = np.zeros((256, 256))
        if 5 <= t < 7:
            mask[60:200, 150:230] = 1
        return mask

    def test_it_is_protected_on_its_first_frame(self):
        opts = {'strength': 0.6, 'motion_beta': 0.0}
        for name, st in (('default', None), ('no motion check', MaskStabilizer(**opts)),
                         ('plain flow', MaskStabilizer(flow_warp=True, **opts)), ('fusion', FusionMaskStabilizer(**opts))):
            for t, (raw, out) in enumerate(self._run(self._hand, st=st)):
                if raw.any():
                    with self.subTest(name, frame=t):
                        self.assertEqual(float(out[64:196, 154:226].min()), 1.0)      # all but a 4 px rim

    def test_the_swap_still_returns_gradually_when_it_leaves(self):
        out = [o for _raw, o in self._run(self._hand)]
        self.assertGreater(float(out[7][130, 190, 0]), 0.1)

    def test_thin_edge_jitter_is_still_smoothed(self):
        def edge(t):
            mask = np.zeros((256, 256))
            mask[:, 200 + 3 * (t % 2):] = 1
            return mask
        raws, outs = zip(*self._run(edge, 12))
        moved = [np.mean([abs(b - a).mean() for a, b in zip(seq[4:], seq[5:])]) for seq in (raws, outs)]
        self.assertLess(moved[1], 0.8 * moved[0])


if __name__ == '__main__':
    unittest.main()
