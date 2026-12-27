"""What became of every face in every frame of one render, and which frames need a look.

One FaceRow per detected face, written when its frame is finished, from what was painted and not from what
was planned. APPLIED_UNVERIFIED means pixels of the face changed; that the right person is on them is for a
check of the finished file (docs/APPLIED_SOURCE.md). No image, embedding or path is kept.
"""
from collections import Counter
from fractions import Fraction
import os
from typing import NamedTuple

from roop import selected_routing as _routing
from roop.quality_event import QualityStatus as S, build_quality_event
from roop.timeline_tracks import frames_to_ranges, ui_ranges

MASKED_OUT = 'the mask kept every original pixel'
DISCARDED = 'discarded: the swap put the face somewhere it was not'
EMPTY_SOURCE = 'the chosen source has no usable face'
BROKEN_OUTPUT = 'the swap model returned a broken picture'
DUPLICATE = 'second detection of a face being swapped'
OLD_PERMISSION = 'its permission belongs to another frame or run'
EXCLUDED_ZONE = 'inside a zone the user excluded'
LOST_BETWEEN = 'not detected between two swapped frames'

# The face belongs to nobody who was selected, or repeats one that was: leaving it alone is correct.
_NOT_SELECTED = {
    "fallback missed (a closer match already has this person's source)",
    'no_source_assignment', 'source_unavailable', DUPLICATE, EXCLUDED_ZONE, _routing.REFUSED_NO_SOURCE, _routing.REFUSED_OVER_THRESHOLD,
    'fallback missed (over match threshold)', 'fallback missed (person mapped to no source)',
    'fallback missed (no source for person)', 'fallback missed (no candidate person left)',
}
_STATUS = {
    **dict.fromkeys(_NOT_SELECTED, S.NO_TARGET),
    **dict.fromkeys(('occluded', 'partial', 'coasted', 'imputed', 'unknown', 'visibility_state_unavailable', MASKED_OUT),
                    S.OCCLUSION),
    **dict.fromkeys(('imputed_geometry_without_track_identity', 'coasted_geometry_without_track_identity'),
                    S.UNQUALIFIED_ALIGNMENT),
    **dict.fromkeys(('run_generation_unavailable', 'frame_index_unavailable', 'identity_namespace_changed',
                     'no permission record', OLD_PERMISSION), S.STALE_GENERATION),
    'identity_namespace_unavailable': S.UNQUALIFIED_MODEL,
    DISCARDED: S.INVALID_OUTPUT,
    EMPTY_SOURCE: S.INVALID_OUTPUT,
    BROKEN_OUTPUT: S.INVALID_OUTPUT,
}


def status_for(reason):
    """An unknown reason is an unsettled identity, so it reaches the review list instead of passing as a stranger."""
    return _STATUS.get(reason, S.AMBIGUOUS_ID)


class FaceRow(NamedTuple):
    track: int | None
    source: int | None
    status: S
    reason: str
    box: tuple           # x0, y0, x1, y1 in the decoded frame
    changed: float       # share of the box that differs from the original
    protected: int       # original pixels put back over this face


class FaceLedger:
    """Rows by clip-relative frame. Each frame is written by the one worker that renders it."""

    def __init__(self, generation=0, mode=''):
        self.generation, self.mode = generation, mode
        self.frames = {}

    def put(self, frame, rows):
        """The last pass counts: a retry after a memory error is the one that is written."""
        self.frames[frame] = tuple(rows)

    def void(self, frame, status, reason):
        """The frame's own swap did not reach the output."""
        rows = self.frames.get(frame) or (FaceRow(None, None, status, reason, (), 0.0, 0),)
        self.frames[frame] = tuple(r._replace(status=status, reason=reason, changed=0.0) for r in rows)


def _review_rows(frames, max_lost_gap=45):
    """(frame, row) of every face that was, or may have been, wrongly left alone."""
    painted = {}
    for frame, rows in frames.items():
        for row in rows:
            if row.status is S.APPLIED_UNVERIFIED and row.track is not None:
                painted.setdefault(row.track, []).append(frame)
    present = {track: set() for track in painted}
    for frame, rows in frames.items():
        for row in rows:
            if row.track in present:
                present[row.track].add(frame)
            if row.status is S.APPLIED_UNVERIFIED or row.reason in (DUPLICATE, EXCLUDED_ZONE):
                continue
            if row.status is not S.NO_TARGET:
                yield frame, row
            elif row.track in painted:      # this very track was swapped elsewhere in the clip
                yield frame, row._replace(status=S.AMBIGUOUS_ID)
    for track, hits in painted.items():
        ordered = sorted(set(hits))
        for prev_f, next_f in zip(ordered, ordered[1:]):
            # Only flag short dropouts between consecutive hits; tracks stitched across
            # scene cuts otherwise generate tens of thousands of false LOST_BETWEEN rows.
            if next_f - prev_f > max_lost_gap:
                continue
            for frame in range(prev_f + 1, next_f):
                if frame in frames and frame not in present[track]:
                    yield frame, FaceRow(track, None, S.NO_VISIBLE_FACE, LOST_BETWEEN, (), 0.0, 0)


def build_report(ledger, video, frame_start, frame_count, fps, times=None):
    """Counts over ALL frames of the range plus the exceptions, with the 1-based frame numbers the UI shows."""
    frames = dict(ledger.frames)
    groups = {}
    for frame, row in _review_rows(frames):
        groups.setdefault((row.status, row.reason, row.track), []).append(frame)
    review = {f for hits in groups.values() for f in hits}
    outcome = Counter()
    for frame in range(frame_count):
        rows = frames.get(frame)
        outcome['not_recorded' if rows is None else 'needs_review' if frame in review
                else 'swapped' if any(r.status is S.APPLIED_UNVERIFIED for r in rows)
                else 'nobody_selected' if rows else 'no_face'] += 1
    # A chosen source missing here was painted on nobody, which no per-face entry can show.
    by_source = Counter(s for rows in frames.values()
                        for s in {r.source for r in rows if r.status is S.APPLIED_UNVERIFIED})
    exceptions = [{
        'status': status.value, 'reason': reason, 'track': track, 'frames': len(set(hits)),
        'ranges': ui_ranges(frames_to_ranges(hits), frame_start),
        'start_s': round(_seconds(min(hits), frame_start, fps, times), 3),
    } for (status, reason, track), hits in groups.items()]
    exceptions.sort(key=lambda e: e['ranges'][0][0])
    return {'video': os.path.basename(str(video or '')), 'first_frame': frame_start + 1, 'frames': frame_count,
            'outcome': dict(outcome), 'frames_by_source': dict(sorted(by_source.items())), 'exceptions': exceptions, 'identity_verified': False}


def _seconds(frame, frame_start, fps, times):
    return float(times[frame]) if times is not None else (frame_start + frame) / float(fps or 30.0)


def frame_events(ledger, frame, frame_start, fps, times=None):
    """QualityEvents of one clip-relative frame. Certainties are None: the render does not measure them."""
    if times is not None:
        pts = Fraction(round(float(times[frame]) * 90000), 90000)
    else:
        pts = (frame_start + frame) / Fraction(float(fps or 30.0)).limit_denominator(1001)
    rows = ledger.frames.get(frame)
    if rows is None:
        return []
    rows = rows or (FaceRow(None, None, S.NO_VISIBLE_FACE, 'no face detected', (), 0.0, 0),)
    ui_frame = frame_start + frame + 1
    return [build_quality_event(
        frame_id=str(ui_frame), generation=ledger.generation, pts_num=pts.numerator, pts_den=pts.denominator,
        track_id='untracked' if row.track is None else f'track:{row.track}',
        selection_intent=ledger.mode or 'unknown',
        active_source_ref='none' if row.source is None else f'source:{row.source}',
        evidence_level='L0', visibility_certainty=None, ownership_certainty=None, status=row.status,
        protected_count=row.protected, diagnostic_id=f'{ledger.generation}-{ui_frame}-{i}', reasons=(row.reason,),
    ) for i, row in enumerate(rows)]


def review_lines(report, max_lines=6):
    """Job-log lines, longest exception first."""
    shown = sorted(report['exceptions'], key=lambda e: -e['frames'])
    lines = []
    for e in shown[:max_lines]:
        spans = ', '.join(str(a) if a == b else f'{a}-{b}' for a, b in e['ranges'][:8])
        more = len(e['ranges']) - 8
        who = '' if e['track'] is None else f", face track {e['track']}"
        lines.append(f"{report['video']}: NOT SWAPPED ({e['reason']}{who}): {e['frames']} frame(s): {spans}"
                     + (f' and {more} more range(s)' if more > 0 else ''))
    if len(shown) > max_lines:
        lines.append(f"{report['video']}: NOT SWAPPED: {len(shown) - max_lines} more reason(s) in the review list")
    return lines
