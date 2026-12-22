"""V5 P4B: the per-face record says what was painted, and the review list names every face wrongly left alone."""
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

import roop.globals
from roop import face_ledger, procmgr_runtime, selected_routing
from roop.face_ledger import FaceLedger, FaceRow
from roop.ProcessMgr import ProcessMgr, _changed_share
from roop.quality_event import QualityStatus as S

APP = Path(__file__).resolve().parents[1]
SHAPE = (240, 320, 3)


class Face(dict):
    __getattr__ = dict.get


def face(x, track=None):
    kps = np.float32([[x - 14, 90], [x + 14, 90], [x, 108], [x - 11, 124], [x + 11, 124]])
    return Face(bbox=np.float32([x - 35, 60, x + 35, 150]), kps=kps, _track_id=track, det_score=0.9)


def row(track=0, status=S.APPLIED_UNVERIFIED, reason='pixels changed', source=0):
    return FaceRow(track, source, status, reason, (0, 0, 9, 9), 0.5 if status is S.APPLIED_UNVERIFIED else 0.0, 0)


def manager(outcome):
    mgr = ProcessMgr.__new__(ProcessMgr)
    mgr._tls = types.SimpleNamespace(frame_idx=5)
    mgr._dispatch_epoch, mgr.face_ledger = 2, FaceLedger(mode='selected')

    def paint(index, target, frame, plate=None, region=None):
        what = outcome[index]
        if what == 'withheld':
            mgr._withhold_render(target)
        elif what == 'discarded':
            mgr._count_unpainted()
        elif what == 'painted':
            x0, y0, x1, y1 = (int(v) for v in target.bbox)
            frame = frame.copy()
            cv2.rectangle(frame, (x0 + 5, y0 + 5), (x1 - 5, y1 - 5), (255, 255, 255), -1)
        return frame            # 'nothing': reported as done, not one pixel changed

    mgr.process_face = paint
    return mgr


class WhatWasPainted(unittest.TestCase):
    def rows(self, outcome, visibility=None):
        mgr = manager([outcome])
        target, stranger = face(80, 1), face(240, 2)
        if visibility:
            target['occlusion_state'] = visibility
        with mock.patch.object(ProcessMgr, '_dispatch_epoch', 2, create=True):
            mgr._stamp_track_permission(target, 0, 5)
            mgr._stamp_track_permission(stranger, None, 5, selected_routing.REFUSED_OVER_THRESHOLD)
        plate = np.random.default_rng(0).integers(0, 200, SHAPE, np.uint8)
        mgr._composite_faces([(0, target)], plate, plate.copy(), [stranger])
        mgr._observe_track_status([target, stranger], 5)
        mgr._record_faces(5)
        return mgr.face_ledger.frames[5]

    def test_a_painted_face_is_applied_but_never_called_verified(self):
        painted, stranger = self.rows('painted')
        self.assertIs(painted.status, S.APPLIED_UNVERIFIED)
        self.assertEqual((painted.track, painted.source), (1, 0))
        self.assertGreater(painted.changed, 0.5)
        self.assertIs(stranger.status, S.NO_TARGET)
        self.assertEqual(stranger.reason, selected_routing.REFUSED_OVER_THRESHOLD)
        self.assertGreater(stranger.protected, 0)

    def test_a_swap_that_changed_no_pixel_is_not_applied(self):
        painted, _ = self.rows('nothing')
        self.assertEqual((painted.status, painted.reason, painted.changed), (S.OCCLUSION, face_ledger.MASKED_OUT, 0.0))

    def test_withheld_and_discarded_faces_keep_their_reason(self):
        withheld, _ = self.rows('withheld', visibility='occluded')
        self.assertEqual((withheld.status, withheld.reason), (S.OCCLUSION, 'occluded'))
        discarded, _ = self.rows('discarded')
        self.assertEqual((discarded.status, discarded.reason), (S.INVALID_OUTPUT, face_ledger.DISCARDED))


class WhichPassCounts(unittest.TestCase):
    def test_a_warm_up_pass_never_replaces_the_written_one_and_a_retry_does(self):
        mgr = manager([])
        mgr._tls.face_rows = (row(),)
        mgr._record_faces(3)
        mgr._tls.face_rows = (row(status=S.OCCLUSION, reason='occluded'),)
        mgr._tls.pass_is_discarded = True
        mgr._record_faces(3)
        mgr._void_faces(3, 'warm-up failed')
        self.assertIs(mgr.face_ledger.frames[3][0].status, S.APPLIED_UNVERIFIED)
        mgr._tls.pass_is_discarded, mgr._tls.stage_count_off = False, True      # a memory retry IS written
        mgr._record_faces(3)
        self.assertIs(mgr.face_ledger.frames[3][0].status, S.OCCLUSION)

    def test_warm_up_is_the_only_discarded_pass(self):
        source = (APP / 'roop/ProcessMgr.py').read_text(encoding='utf-8')
        warm_up = source.index('if pristine is None:')
        self.assertIn('pass_is_discarded = True', source[warm_up:warm_up + 120])
        self.assertEqual(source.count('pass_is_discarded = True'), 1)

    def test_a_face_inside_an_excluded_zone_or_without_a_real_box_is_not_called_swapped(self):
        frame = np.zeros(SHAPE, np.uint8)
        swapped = frame.copy()
        swapped[10:60, 10:60] = 255
        self.assertGreater(_changed_share(swapped, frame, (10, 10, 60, 60)), 0.9)
        self.assertEqual(_changed_share(swapped, frame, (100, 100, 150, 150)), 0.0)
        for box in (None, (np.nan, 0, 9, 9), (-90, -90, -50, -50)):
            self.assertEqual(_changed_share(swapped, frame, box), 0.0)
        _, report = ReviewList.report(self, {0: [row(1)], 1: [row(1, S.NO_TARGET, face_ledger.EXCLUDED_ZONE)]}, 2)
        self.assertEqual(report['exceptions'], [])
        self.assertEqual(report['frames_by_source'], {0: 1})

    def test_a_frame_that_failed_is_not_reported_as_swapped(self):
        mgr = manager([])
        mgr.face_ledger.put(5, [row()])
        mgr._void_faces(5, *mgr._failure(MemoryError()))
        mgr._void_faces(6, *mgr._failure(ValueError('secret path')))
        self.assertIs(mgr.face_ledger.frames[5][0].status, S.RESOURCE_LIMIT)
        self.assertEqual(mgr.face_ledger.frames[5][0].changed, 0.0)
        failed, = mgr.face_ledger.frames[6]
        self.assertEqual((failed.status, failed.reason), (S.INVALID_OUTPUT, 'ValueError, original written'))


class ReviewList(unittest.TestCase):
    def report(self, frames, count, **kw):
        ledger = FaceLedger(generation=4, mode='selected')
        for frame, rows in frames.items():
            ledger.put(frame, rows)
        return ledger, face_ledger.build_report(ledger, 'D:/private/me.mp4', kw.get('start', 0), count, 25.0)

    def test_a_stranger_is_not_listed_but_a_dropout_of_the_swapped_person_is(self):
        stranger = row(9, S.NO_TARGET, 'no_source_assignment', None)
        missed = row(1, S.NO_TARGET, selected_routing.REFUSED_OVER_THRESHOLD, None)
        _, report = self.report({0: [row(1), stranger], 1: [missed, stranger], 2: [stranger], 3: [row(1)], 4: [stranger],
                                 5: []}, 7, start=100)
        self.assertEqual([(e['status'], e['reason'], e['track'], e['ranges']) for e in report['exceptions']], [
            ('AMBIGUOUS_ID', selected_routing.REFUSED_OVER_THRESHOLD, 1, [[102, 102]]),
            ('NO_VISIBLE_FACE', face_ledger.LOST_BETWEEN, 1, [[103, 103]])])
        self.assertEqual(report['outcome'], {
            'swapped': 2, 'needs_review': 2, 'nobody_selected': 1, 'no_face': 1, 'not_recorded': 1})
        self.assertEqual(sum(report['outcome'].values()), report['frames'])
        self.assertNotIn('private', repr(report))
        self.assertFalse(report['identity_verified'])
        self.assertEqual(len(face_ledger.review_lines(report)), 2)

    def test_events_carry_time_and_no_invented_certainty(self):
        ledger, _ = self.report({0: [row(1)], 1: []}, 2)
        event, = face_ledger.frame_events(ledger, 0, 50, 25.0)
        self.assertEqual((event.frame_id, event.pts_num, event.pts_den, event.generation), ('51', 2, 1, 4))
        self.assertIs(event.status, S.APPLIED_UNVERIFIED)
        self.assertIsNone(event.visibility_certainty)
        empty, = face_ledger.frame_events(ledger, 1, 0, 25.0, times=[0.0, 0.5])
        self.assertEqual((empty.status, empty.pts_num, empty.pts_den), (S.NO_VISIBLE_FACE, 1, 2))
        self.assertEqual(face_ledger.frame_events(ledger, 9, 0, 25.0), [])

    def test_endpoints_answer_from_the_last_render_and_say_when_nothing_was_recorded(self):
        import routes_quality
        ledger, report = self.report({0: [row(1)]}, 3, start=10)
        kept = [{'report': report, 'ledger': ledger, 'frame_start': 10, 'fps': 25.0, 'times': None}]
        with mock.patch.object(roop.globals, 'last_face_ledgers', kept, create=True):
            self.assertEqual(routes_quality.quality_exceptions(), {'videos': [report]})
            self.assertEqual(routes_quality.quality_events(frame=11)['events'][0]['status'], 'APPLIED_UNVERIFIED')
            for frame, video in ((10, 0), (12, 0), (99, 0), (11, 1), (11, -1)):
                self.assertEqual(routes_quality.quality_events(frame=frame, video=video).status_code, 404)
        with mock.patch.object(roop.globals, 'last_face_ledgers', [], create=True):
            self.assertEqual(routes_quality.quality_exceptions(), {'videos': []})


class EndOfRender(unittest.TestCase):
    def test_the_list_is_kept_and_the_job_log_names_the_frames(self):
        from roop.procmgr_batch import _publish_faces
        ledger = FaceLedger()
        for frame, rows in enumerate(([row(1)], [], [row(1)])):
            ledger.put(frame, rows)
        mgr = types.SimpleNamespace(face_ledger=ledger, _dispatch_epoch=4, _frame_times=None, total_frames=3)
        with mock.patch.object(roop.globals, 'last_face_ledgers', [], create=True), mock.patch.object(roop.globals, 'last_needs_review', ['x'], create=True):
            _publish_faces(mgr, 'C:/private/clip.mp4', 10, 30.0)
            _publish_faces(mgr, 'C:/private/clip.mp4', 10, 30.0)       # nothing left to publish
            entry, = roop.globals.last_face_ledgers
            kept, line = roop.globals.last_needs_review
        self.assertIsNone(mgr.face_ledger)
        self.assertEqual(entry['report']['exceptions'][0]['ranges'], [[12, 12]])
        self.assertEqual(kept, 'x')
        self.assertTrue(line.startswith('clip.mp4: NOT SWAPPED') and line.endswith(': 12'), line)


class Reasons(unittest.TestCase):
    def test_the_tracked_modes_hand_the_real_reason_to_the_face(self):
        hits = procmgr_runtime.audit_face_begin(3, face(80))
        for key in ('faces seen', procmgr_runtime.VETO_FAR_FROM_OWN, 'fallback missed (over match threshold)',
                    '  of those, gap-filled'):
            procmgr_runtime._audit_hit(key)
        procmgr_runtime.audit_faces_end()
        procmgr_runtime._audit_hit('refused: later, about nobody in particular')
        self.assertEqual(procmgr_runtime.last_refusal(hits), 'fallback missed (over match threshold)')
        self.assertIsNone(procmgr_runtime.last_refusal(['faces seen', 'swapped (identity lock)']))

    def test_every_not_selected_reason_is_one_the_router_still_uses(self):
        source = (APP / 'roop/ProcessMgr.py').read_text(encoding='utf-8')
        used = {reason for reason in face_ledger._NOT_SELECTED if reason.startswith('fallback missed') and reason in source}
        used |= {v for k, v in vars(selected_routing).items() if k.startswith('REFUSED_')}
        used |= {'no_source_assignment', 'source_unavailable', face_ledger.DUPLICATE, face_ledger.EXCLUDED_ZONE}
        self.assertLessEqual(face_ledger._NOT_SELECTED, used)


if __name__ == '__main__':
    unittest.main()
