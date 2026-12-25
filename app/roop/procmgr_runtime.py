"""Runtime primitives shared by ProcessMgr and its mixins.

The GPU serialisation guard, the per-stage timing probe, the progress-bar
format and the pause gate. These sat in ProcessMgr.py, which meant any mixin
extracted from that file could not use them without an import cycle — so they
live one layer down, where both the class and its mixins can import them.

Moved verbatim from ProcessMgr.py; the tuning constants keep their env vars and
their original comments explaining the measured values behind them.
"""
from roop.degrade import swallowed as _swallowed
from roop import baseline_probe as _bp
from roop import stage_telemetry as _stage_telemetry

import contextlib
import functools
import os
import sys
import time
import threading as _threading
from threading import Lock
from collections import defaultdict as _defaultdict, deque

from tqdm import tqdm

import roop.globals


# Serialises GPU inference across worker threads ONLY when required.
#
# onnxruntime's InferenceSession.run() is thread-safe for the CPU and CUDA
# execution providers, so multiple worker threads can run frames concurrently
# and actually use the GPU + CPU in parallel. The TensorRT EP's execution
# context is NOT thread-safe (concurrent enqueue corrupts the CUDA context →
# error 999), so for TensorRT we serialise GPU work with this lock.
#
# Net effect: CUDA/CPU → full multi-thread throughput; TensorRT → serialised
# (switch to the CUDA provider for parallelism).
_gpu_lock = Lock()


class PauseController:
    """Coordinate a cooperative pause at an output-safe processing boundary.

    A pause request never interrupts an inference call or closes a writer.  A
    worker enters a scope before model work, reserves any produced output
    before leaving that scope, and the writer clears the reservation after the
    frame is durable.  Only then is the request acknowledged.  This keeps the
    existing bounded queues and model sessions alive while paused.
    """

    def __init__(self):
        self._condition = _threading.Condition()
        self._requested = False
        self._paused = False
        self._active = 0
        self._pending_output = 0
        self._owners = _threading.local()

    def start(self):
        """Start a run, preserving a request made during dispatch."""
        with self._condition:
            self._active = 0
            self._pending_output = 0
            if not self._requested:
                self._paused = False
            self._condition.notify_all()

    def request(self) -> dict:
        with self._condition:
            self._requested = True
            self._acknowledge_locked()
            return self.snapshot()

    def resume(self) -> dict:
        with self._condition:
            self._requested = False
            self._paused = False
            self._condition.notify_all()
            return self.snapshot()

    def cancel(self) -> dict:
        return self.resume()

    def finish(self) -> dict:
        """Clear a completed run after its workers and writers have joined."""
        with self._condition:
            self._requested = False
            self._paused = False
            self._active = 0
            self._pending_output = 0
            self._condition.notify_all()
            return self.snapshot()

    def _acknowledge_locked(self):
        if self._requested and self._active == 0 and self._pending_output == 0:
            self._paused = True
            self._condition.notify_all()

    def begin(self, processing, wait=True) -> bool:
        """Wait for a requested pause, then claim one unit of live work.

        Nested scopes are allowed for ``process_frame`` callers.  The owning
        worker must not wait on its own outer scope after a request arrives.

        ``wait=False`` is for bounded parallel chunk workers.  Those workers
        must return their partial result dictionary to the writer before a
        pause can be acknowledged; blocking inside a worker join would leave
        those output reservations stranded forever.
        """
        depth = int(getattr(self._owners, "depth", 0) or 0)
        with self._condition:
            if depth == 0:
                while self._requested and processing():
                    if not wait:
                        self._acknowledge_locked()
                        return False
                    self._acknowledge_locked()
                    self._condition.wait(timeout=0.25)
                if not processing():
                    return False
            self._active += 1
            self._owners.depth = depth + 1
            return True

    def end(self):
        depth = int(getattr(self._owners, "depth", 1) or 1)
        with self._condition:
            self._active = max(0, self._active - 1)
            self._owners.depth = max(0, depth - 1)
            self._acknowledge_locked()
            self._condition.notify_all()

    def pending_output(self, delta: int):
        with self._condition:
            self._pending_output = max(0, self._pending_output + int(delta))
            self._acknowledge_locked()
            self._condition.notify_all()

    def checkpoint(self, processing, wait_for_ack=True) -> bool:
        """Acknowledge and wait at a safe checkpoint, or return on stop.

        A writer may call this after clearing one output reservation while
        other reservations remain; it must keep draining those outputs instead
        of waiting and deadlocking the bounded pipeline. Readers and prepasses
        use the default blocking behavior and therefore admit no new work.
        """
        with self._condition:
            while self._requested and processing():
                if not wait_for_ack:
                    self._acknowledge_locked()
                    return bool(processing())
                self._acknowledge_locked()
                self._condition.wait(timeout=0.25)
            return bool(processing())

    def wait_until_resumed(self, processing) -> bool:
        with self._condition:
            while self._requested and processing():
                self._condition.wait(timeout=0.25)
            return bool(processing())

    def snapshot(self) -> dict:
        with self._condition:
            return {
                "requested": bool(self._requested),
                "acknowledged": bool(self._paused),
                "active_work": int(self._active),
                "pending_output": int(self._pending_output),
            }


pause_controller = PauseController()


_PROFILE = os.environ.get('ROOP_PROFILE', '0') == '1'

# Phase 15 uses the existing timing context as a zero-copy observation point.
# ``None`` is the normal state: _prof then keeps its historical no-op cost.
_RUNTIME_MONITOR = None
_DETAILED_PROFILER = None


def set_runtime_monitor(monitor):
    """Attach/detach the optional per-run monitor without an import cycle."""
    global _RUNTIME_MONITOR
    _RUNTIME_MONITOR = monitor


_STAGE_SINK = None


def set_stage_sink(sink):
    """Attach/detach an observer called as ``sink(stage, seconds)`` per stage.

    Unlike the runtime monitor, nothing inside a render resets this, so a
    caller outside the pipeline (the regression benchmark) can watch every
    ``_prof`` stage of a real render -- including one sample per frame from
    ``frame_total`` -- and read the calls as proof the stage executed.
    ``None`` keeps ``_prof`` at its historical no-op cost.
    """
    global _STAGE_SINK
    _STAGE_SINK = sink


def set_detailed_profiler(profiler):
    """Attach/detach the opt-in Phase 14 profiler."""
    global _DETAILED_PROFILER
    _DETAILED_PROFILER = profiler
    from roop import stage_profiler
    stage_profiler.active = profiler


# ── Identity-lock source veto ────────────────────────────────────────────────
# Guards against a tracked source being applied to the wrong face (people
# crossing, an ID switch, or an unselected bystander standing where a track
# was). Deliberately LOOSER than the face-distance threshold: this is a veto on
# clear mismatches, not a re-selection, so a blurred or turned frame of the
# right person still swaps. Same-person frames measured up to ~0.66 on a hard
# clip while different people sat at ~0.93-1.07, so 0.85 separates them.
_TRACK_VETO_DIST = float(os.environ.get('ROOP_TRACK_VETO', '0.85'))


# Absolute veto for the SINGLE-selected-person case, which _TRACK_VETO_DIST
# deliberately skips (see the reasoning at its use site: with nobody else's
# faceset to protect, an absolute gate can only take swaps away, and a profile
# or motion-blurred frame of the right person routinely exceeds 0.85).
#
# That reasoning holds for a lone subject, but it leaves one hole: if the
# TRACKER itself switches identity — two people cross, or one leaves and another
# stands where the track was — the track keeps its source and every face on it is
# swapped, with no identity check at swap time at all. That reads as the swap
# jumping to the wrong person for a run of frames.
#
# OFF by default (0) because it is the same class of change as the Re-ID gates
# reverted in f7cbdb6, which broke recognition on hard poses. Set it to catch
# UNAMBIGUOUS mismatches only — different people measured ~0.93-1.07 on the clip
# these constants were tuned on, so ~1.0 vetoes strangers while leaving even a
# full profile of the right person (up to ~1.0 from a frontal capture) alone.
# Anything near the match threshold will make hard frames blink instead.
_TRACK_VETO_SINGLE = float(os.environ.get('ROOP_TRACK_VETO_SINGLE', '0'))


# Verbose match diagnostics ([TRACKASSIGN] / [TRACKMATCH]).
# Read once, and treat '0'/'false'/'off' as OFF: the call sites used a bare
# os.environ.get(), which is truthy for the STRING "0", so the documented way to
# turn it back off left it running.
_DEBUG_MATCH = os.environ.get('ROOP_DEBUG_MATCH', '').strip().lower() not in ('', '0', 'false', 'off')


# Appearance gate for track association. The tracking SCAN has always gated on
# this (procmgr_tracking: `if cos_dist > EMB_MAX: continue`) — a detection that
# looks wrong is refused outright rather than merely made expensive, which is
# standard tracking-by-detection practice (BoT-SORT/ByteTrack `appearance_thresh`).
#
# The swap-time re-association did NOT. It scored entries with
#     cost = d_spatial * (1.0 + 2.5 * d_cosine)
# and took the best one however bad the appearance match was, so a large identity
# mismatch could always be outweighed by a small spatial distance. Same tracker,
# two different rules. This constant is now the single source for both.
#
# 0 disables the swap-time gate (restores the pre-fix behaviour).
_TRACK_EMB_MAX = float(os.environ.get('ROOP_TRACK_EMB_MAX', '0.7'))


# Reject when a DIFFERENT selected person explains the face this much better.
_TRACK_VETO_MARGIN = float(os.environ.get('ROOP_TRACK_VETO_MARGIN', '0.15'))


# ── Re-ID (appearance-only) association gate ─────────────────────────────────
# The tracking scan associates a detection to a track on TWO kinds of evidence:
# spatial continuity (IoU against the track's predicted box) AND appearance
# (<= _TRACK_EMB_MAX). When the spatial half fails — occlusion, a fast turn, a
# face that left and came back — it falls back to Re-ID, which matches on
# appearance ALONE: no position, no recency, nothing else.
#
# Both stages used the same 0.7 bar, so the association with the LEAST evidence
# behind it was held to exactly the standard of the one with the most. Standard
# tracking-by-detection does the opposite (BoT-SORT/ByteTrack hold the fallback
# association stage to a stricter appearance threshold than the primary one),
# and the symmetric version is how an unselected face joined the target's track:
# somebody entering the shot for the first time has no track of their own to win
# the nearest-match comparison, so the single 0.7 is all that stands between
# them and the target's (by then retired) track. Different people normally
# measure 0.93-1.07, but a profile or a motion-blurred frame drops well under
# 0.7. Once absorbed they inherit the target's source for every frame they
# appear in, and with one selected person NO swap-time veto runs to catch it.
#
# 0.5 is not a new number: it is the bar the track already applies to its own
# observations before letting one update emb_mean. A detection too far off to
# inform an identity should not be able to claim one with no spatial evidence.
#
# SCOPE — this applies ONLY to Re-ID against a RETIRED track (unseen for STALE
# frames). A track seen within STALE frames keeps _TRACK_EMB_MAX, because
# recency is itself evidence and because the faces that reach Re-ID with a
# recently-seen track are the occluded/blurred/partially-detected ones this
# tracker exists to carry. Applying the tighter bar to those was the earlier
# draft of this fix: it breaks an occluded face out into a track of its own, and
# a swap that blinks off whenever an object or another face crosses the subject
# is the exact regression _TRACK_VETO_SINGLE was reverted for. The bar follows
# the evidence, and an occlusion has plenty of it.
#
# A refused Re-ID does not drop the face — it starts a track of its own, judged
# on its own mean by the source assignment, so a genuine re-acquisition still
# locks. The cost is more fragments; raise toward _TRACK_EMB_MAX if a target
# stops locking after re-entering a shot, and see the `[Track]` refusal count.
_TRACK_REID_MAX = float(os.environ.get('ROOP_TRACK_REID_MAX', '0.5'))


# ── Gap-fill continuity ──────────────────────────────────────────────────────
# The temporal pre-pass fills a track's detection misses by LINEARLY
# INTERPOLATING between the two observations either side of the gap, and the
# only condition was that the gap be short enough (ROOP_TEMPORAL_GAP frames).
# Nothing checked that the two anchors were in the same PLACE.
#
# They need not be. The scan's primary association is IoU-gated so it cannot
# teleport, but the Re-ID fallback matches on embedding ALONE, with no spatial
# constraint at all — by design, since it exists to reconnect a face that left
# and came back. So a track can legitimately jump across the frame between two
# consecutive observations, and the gap-filler would then manufacture a face for
# every frame in between, sliding across whatever the background happens to be.
#
# Those manufactured faces are invisible to every identity check downstream:
# _interp_face sets their embedding to the TRACK MEAN, so their distance to the
# track is 0 (passes the appearance gate) and their distance to the captured
# target is the track's own (which already passed the assignment gate). They are
# swapped unconditionally, wherever they were placed — and because a source can
# only be used once per frame, the real face in that frame is then refused.
#
# So bridge a gap only when the face could plausibly have travelled between the
# anchors: at most this many face-widths per skipped frame, with a bounded size
# change. Generous by construction — a head crossing half its own width every
# frame is already fast motion. 0 disables the guard (pre-fix behaviour).
_INTERP_MAX_TRAVEL = float(os.environ.get('ROOP_INTERP_MAX_TRAVEL', '0.5'))
_INTERP_MAX_SCALE = float(os.environ.get('ROOP_INTERP_MAX_SCALE', '2.0'))

# _bridgeable above only judges the STRAIGHT LINE between two real anchors
# against a travel budget — it has no idea what else is on screen. On a close
# or kissing pair, a real face can curve toward contact and back rather than
# travel in a straight line, so a plausible-looking bridge can still land the
# invented face on top of the OTHER person's actual, correctly-detected face
# for that exact frame. That invented face passes every identity check by
# construction (see _interp_face's track-mean embedding), so nothing
# downstream would ever catch it — it gets swapped and paints a warped patch
# over the real neighbour's face (the "melted nose" artefact measured on
# d6.mp4 frames 2695-2708, 2026-08-17). Refuse the bridge for any single
# frame where the invented bbox overlaps another track's REAL observation by
# more than this fraction of its own area. Same 0.35 bar face_contact.py uses
# for crop contamination, for consistency. 0 disables the guard.
_INTERP_COLLIDE_FRAC = float(os.environ.get('ROOP_INTERP_COLLIDE_FRAC', '0.35'))


# ── Kalman coasting through occlusion ────────────────────────────────────────
# Gap-fill INTERPOLATES between two real observations and is capped at
# ROOP_TEMPORAL_GAP (10). It therefore covers nothing when the gap is longer
# than that, when _bridgeable refuses the bridge, or past the last observation
# of a track. Those are exactly the frames a hand, a mug or a microphone in
# front of a face produces, and they are the frames the swap blinks off on.
#
# Coasting fills them from the Kalman prediction instead. It is deliberately
# SHORTER than the track lifetime: how long a swap may ride a prediction and
# how long a track stays available for re-association are different questions.
# 15 frames is half a second at 30fps — long enough for the hand-across-face
# case measured in the Phase 10 occlusion work, short enough that a
# constant-velocity extrapolation has not yet diverged into fiction.
#
# ROOP_COAST_FRAMES=0 disables coasting and restores the previous output.
_COAST_FRAMES = int(os.environ.get('ROOP_COAST_FRAMES', '15'))
# How long a coasting tracklet stays alive for re-association. Only ever
# consulted inside the per-track coasting pass, never by the whole-clip track
# builder, which has its own STALE/Re-ID policy.
_COAST_LOST_FRAMES = int(os.environ.get('ROOP_COAST_LOST_FRAMES', '30'))
# A track has to have been SEEN this many times before its prediction is
# allowed to carry a swap. A one-observation track is as likely to be a false
# detection as a person, and coasting a false detection paints a face onto
# whatever produced it.
_COAST_MIN_HITS = int(os.environ.get('ROOP_COAST_MIN_HITS', '3'))

# ── Pre-pass association cost ────────────────────────────────────────────────
# 'composite' (Stage 16, default): identity + GIoU + 5-keypoint + pose against the
# track's propagated prior (roop/association_cost.py). 'legacy': the original
# (1 - IoU) + cosine distance, appearance-blind for a contaminated face.
# Measured on real kissing footage in docs/CHANGELOG.md (Stage 16): the
# keypoint term is what stops a face in contact being handed to its neighbour's
# track. ROOP_TRACK_COST=legacy restores the previous association exactly.
_TRACK_COST = os.environ.get('ROOP_TRACK_COST', 'composite').strip().lower()

# ── Bystander exclusion (Stage 16) — OFF by default ──────────────────────────
# A track is bound to a captured person only if it is not CLOSER to a registered
# bystander than to that person. Bystanders are the scene's other long, clean
# tracks that no captured person explains (roop/bystander_bank.py).
#
# DEFAULT OFF, on measured evidence. `tests/probe_bystander_veto_stage16.py`
# (one person captured, veto on vs off, real `_precompute_temporal`): neutral on
# d1/d2/d5 (0 fires), but on Love it removed 35 target face-frames and on Weeds
# 39 -- and rendering the vetoed tracks (veto_inspect) showed BOTH were the real
# target turned away (Weeds: the woman, hair and ear only; Love: the man in dark
# profile), bound at a weak 0.71 against a 0.75 gate. Those are exactly the
# faces whose embedding is noise, and a RELATIVE comparison of two noisy
# readings is noise too. The census that justified the gate (clean/contaminated
# FRONTAL faces, Love margin 0.12: 0% false-bind) did not cover turned-away
# heads. Do not flip this on without a pose-aware evidence rule and a run that
# loses 0 target frames on Love and Weeds. ROOP_BYSTANDER_VETO=1 enables it.
_BYSTANDER_VETO = os.environ.get('ROOP_BYSTANDER_VETO', '0') == '1'
# A track must be this long (clean observations) to register as a bystander.
_BYSTANDER_MIN_OBS = int(os.environ.get('ROOP_BYSTANDER_MIN_OBS', '10'))

# ── Optical-flow landmark propagation through a detector dropout ─────────────
# Interpolation and Kalman coasting place a hidden face from GEOMETRY alone.
# roop/flow_coast.py also looks at the pixels still visible, so a head that
# turns or ducks behind the occluder is placed by its measured motion. During
# the pre-pass scan, an established track that the detector missed is followed
# by pyramidal Lucas-Kanade from its last real detection; the result is used by
# `_build_temporal_faces` only where it ARRIVES at the closing detection (the
# bridge test), or, past the last observation, where every step stayed
# self-consistent. Measured in `docs/CHANGELOG.md` (Stage 16).
#
# ROOP_FLOW_COAST=0 disables it and restores the previous output exactly.
_FLOW_COAST = os.environ.get('ROOP_FLOW_COAST', '1') != '0'
# ROOP_FLOW_ALIGN=1 enables flow-carried alignment through an occluder (Stage 17):
# a SECOND chain per track, anchored on the last trusted detection and stepped on
# every frame; when it reports the face partly covered (survival < 0.70) the
# detected keypoints/landmarks are replaced by the chain's (flow_coast.chain_policy).
#
# DEFAULT OFF, on measured evidence (`tests/probe_align_e2e_stage17.py`: the real
# pre-pass on a clip with a skin-coloured occluder slid over an eye / the mouth /
# half the face, truth = the same clip's clean run; error in 256-px-crop pixels):
#   s6  inside the windows 6.39 -> 4.92 (eye 2.5 -> 1.6, mouth 6.6 -> 3.2, half none)
#       but CLEAN frames outside them 0.04 -> 1.19 (30 replaced)
#   s7  inside 6.69 -> 6.92, clean 1.06 -> 3.08 (33 replaced)
# The controlled single-chain probe was much kinder (0.7 px vs 2-22 px) because it
# ran 3-8 frame chains from a clean anchor; in the scan loop a chain that has lost
# points to blur, rotation or an occluder reads as 'covered' on clean frames, and
# survival does not recover when the occluder leaves. A flow-vs-detector
# disagreement trigger was measured and rejected (fires on 23-81% of clean s5/s7
# chains). Do not enable without a trigger that is quiet on clean frames.
_FLOW_ALIGN = os.environ.get('ROOP_FLOW_ALIGN', '0') == '1'
# A flow chain is abandoned after this many consecutive missed frames. Explicit
# ROOP_FLOW_MAX_GAP wins; otherwise the temporal gap setting supplies the cap.
def _flow_gap_default():
    try:
        import roop.globals
        return max(0, int(getattr(roop.globals, 'occlusion_gap_bridge_max', 45)))
    except (TypeError, ValueError, OverflowError):
        return 45


def _configured_flow_gap():
    raw = os.environ.get('ROOP_FLOW_MAX_GAP')
    if raw is None:
        raw = os.environ.get('ROOP_TEMPORAL_GAP')
    try:
        return max(0, int(raw)) if raw is not None else _flow_gap_default()
    except (TypeError, ValueError, OverflowError):
        return _flow_gap_default()


_FLOW_MAX_GAP = _configured_flow_gap()


# ── Track → source assignment gate ───────────────────────────────────────────
# Binding a track to a source is a DURABLE decision: every face on that track,
# for as long as it runs, is swapped with no further identity check beyond the
# vetoes. It is also made from the track's MEAN embedding over every accepted
# observation — a far cleaner measurement than any single frame.
#
# It was gated on max_face_distance, the same threshold as per-frame matching.
# That threshold is deliberately loose because it has to carry one bad frame of
# the right person; applied to a mean it lets a track that merely resembles the
# target own the source for a whole stretch of frames. Measured: a real person's
# track mean sat at 0.36 while background/blur false detections clustered at
# 0.85-1.0 — i.e. exactly where a 0.75-0.85 threshold sits. A run of a 33k-frame
# clip bound 16 of its 81 tracks to the one selected person.
#
# A track refused here is not dropped: its frames fall through to per-frame
# matching at the full threshold, so a real face still swaps, just without
# identity locking. 0 restores the old behaviour (gate == max_face_distance).
_TRACK_ASSIGN_MAX = float(os.environ.get('ROOP_TRACK_ASSIGN_MAX', '0.6'))

# A track's MEAN can fail the gate above even when the track really is the
# selected person, if the track itself spans a long stretch of pose movement
# (a continuous turn, a stretch/exercise motion): the mean is an average over
# every pose the track saw, so it sits "between" all of them and close to
# none. Measured on a 15s single-continuous-shot yoga clip: the track's own
# individual per-frame observations matched the captured photo at 0.003-0.015
# on its first two frames, then the SAME physical track (confirmed by spatial
# continuity — see _TRACK_EMB_MAX at track-build time) sat at 0.85-1.05 for
# the rest, because the person kept moving through the stretch. The mean
# blurred those two strong hits away entirely and the whole track (masking
# ~70 frames until the pose happened to return near-frontal) got refused.
#
# Fix: if enough of a track's OWN individual observations independently
# match a captured angle within the assignment gate, that is strong direct
# evidence the WHOLE track is that person — track membership already proved
# every frame in it is one continuous physical entity, so a handful of
# confirmed matches anchors the rest even where the blurred mean does not.
# This only ever ADDS candidates the mean-only gate would refuse; it never
# removes one, and it needs `obs` (only populated when the pre-pass is asked
# to collect_obs=True — the temporal-detection path). 0 disables it, falling
# back to mean-only exactly as before.
_TRACK_ASSIGN_MIN_OBS = int(os.environ.get('ROOP_TRACK_ASSIGN_MIN_OBS', '3') or '3')


# ROOP_TRACK_VETO=0 disables the veto entirely (pre-fix behavior: a tracked
# source is applied wherever the spatial association points).
# Fraction of a track's frames that must overlap an already-assigned track of the
# same person before the track is treated as a genuinely concurrent second body
# (and so refused that person's source) rather than an occlusion handoff.
_TRACK_OVERLAP_FRAC = float(os.environ.get('ROOP_TRACK_OVERLAP_FRAC', '0.15'))


# ── Second-and-later track per person ────────────────────────────────────────
# A person may legitimately own SEVERAL tracks: tracking fragments constantly
# (a 23k-frame clip produced 60-130 tracks), so the assignment binds every
# track under _TRACK_ASSIGN_MAX, refusing only those that run CONCURRENTLY with
# a track the person already owns (_TRACK_OVERLAP_FRAC — one person cannot be in
# two places at once).
#
# The contrapositive does not hold, and that was the hole: a track that does NOT
# overlap is not thereby the same person. A bystander's track fragment that
# happens to lie entirely in a stretch where the target is OFF SCREEN is disjoint
# from every track the target owns, so the concurrency guard has nothing to say
# about it, and an absolute gate cannot separate "target on a bad stretch" from
# "different person who scrapes under 0.6". The bystander inherited the target's
# source for exactly the frames the target was absent — the reported "when the
# target is not in the frame, the other face gets swapped".
#
# So a person's FIRST (closest) accepted track sets the anchor, and every later
# one must land within this margin of it. That is the measurement that separates
# them: the target's own fragments cluster around its anchor (measured 0.36 /
# 0.361) while a stranger squeaking under the absolute gate sits near it (0.5-0.6).
#
# Cost of being wrong is bounded and one-sided: a refused track is not dropped,
# it just loses identity LOCKING and falls through to per-frame matching at the
# full threshold, so a genuine target fragment still swaps. 0 disables.
_TRACK_ASSIGN_MARGIN = float(os.environ.get('ROOP_TRACK_ASSIGN_MARGIN', '0.15'))


# ── Holding a swap through one bad frame ─────────────────────────────────────
# The per-frame identity gate is a reading of a PERSON taken from ONE frame, and
# on a turned head, a motion blur or a shadow that reading moves well past the
# gate for a face the run swapped a frame earlier and swaps again a frame later.
# Answering it with "do not paint this face" is what the user sees as the
# swapped face blinking on and off -- the same defect class as the occlusion and
# geometry gates removed on 2026-09-21, which also refused a whole face per
# frame on a noisy verdict.
#
# So a face whose TRACK the whole-clip pre-pass already bound to this person is
# held through those frames, up to this distance. Deliberately looser than the
# match threshold, and for the same reason the track veto is (see
# recognizer_adaface.scale): the gate that CONFIRMS an identity and the gate
# that gives one up cannot be the same number, or the decision flips with the
# noise. Runs on the AdaFace scale rescale it by the same ratio, like every
# other w600k-tuned constant here.
#
# ROOP_SELECTED_HOLD=0 disables the hold and restores the per-frame-only
# decision.
_SELECTED_HOLD_DIST = float(os.environ.get('ROOP_SELECTED_HOLD', '0.95'))


def selected_hold_dist() -> float:
    """ROOP_SELECTED_HOLD read at USE time (once per frame decision), so the
    `track_hold_distance` setting takes effect on the next render or preview
    (settings.LIVE_ENV_SETTINGS). `_SELECTED_HOLD_DIST` keeps the import-time
    value for callers that only report it."""
    try:
        return float(os.environ.get('ROOP_SELECTED_HOLD', '0.95') or '0.95')
    except ValueError:
        return 0.95


# A THIRD tier here -- deciding a face in CONTACT by its track binding, because
# its distance has stopped measuring the person -- was built and REJECTED on
# 2026-09-22. It painted the wrong person on 14 of 21 faces, and still on 2 of 8
# with a distance cap and gap-filled faces excluded. The full measurement and
# why no rule at this layer can separate the two faces is in
# roop/selected_routing.py's module docstring. Do not re-add it without fixing
# the track association first; `tests/diag_contact_identity.py` is the test that
# says whether the right person was painted.
# Reporting only. A refused face whose TRACK MEAN sits this close to a captured
# angle is that person on a track the pre-pass did not bind -- as opposed to a
# bystander, which on real footage reads 0.85-1.0. Halfway between the two
# populations the assignment gates already name (ROOP_TRACK_ASSIGN_FLOOR 0.45,
# and the 0.84-0.97 the other person's tracks actually measure), so it does not
# need to be exact to separate them. Nothing is gated on this value.
_UNBOUND_SAME_PERSON = float(os.environ.get('ROOP_UNBOUND_SAME', '0.65'))


# Floor under the margin above. The margin is relative to the person's best
# track, so an unusually GOOD anchor makes it unusually strict: a clean frontal
# capture matching a clean frontal track can anchor at 0.15, which would then
# refuse that same person's profile-heavy fragment at 0.40 — a distance nothing
# else in the pipeline treats as a stranger. Below this floor the margin never
# binds, so any track this close to the captured person is bound whatever the
# anchor. Typical anchors (0.30-0.40 measured) put the margin at 0.45-0.55
# anyway, so this only takes effect at the good end, and it stays well clear of
# the 0.5-0.6 band where the bystander tracks that motivated the margin sit.
# It matters most alongside _TRACK_REID_MAX, which deliberately trades a tighter
# Re-ID for MORE fragments — each of which then has to pass this gate.
_TRACK_ASSIGN_FLOOR = float(os.environ.get('ROOP_TRACK_ASSIGN_FLOOR', '0.45'))

# The same floor, measured on the AdaFace scale instead of rescaled onto it.
# recognizer_adaface.scale() keeps each w600k constant's RATIO to the match
# threshold (0.45 * 0.5/0.75 = 0.30), but the two recognisers do not spread the
# populations this floor separates by one ratio. Measured with AdaFace driving:
#
#   clip              target's own tracks     nearest bystander track
#   Monica Bellucci   0.27-0.44               0.53-0.60
#   Love.mp4          0.06-0.32               0.71+
#
# The rescaled 0.30 sits INSIDE the target's own band. On Love.mp4 it refused
# the woman's 99-frame kiss track at 0.32 (anchor 0.11 in the same shot, margin
# 0.10), leaving it unbound, so every frame where their faces touched was
# refused as "crop shared" -- the reported on/off flicker in the kiss.
# 0.45 is under the bystander band on both clips and under the 0.5 match gate.
_TRACK_ASSIGN_FLOOR_ADAFACE = float(os.environ.get('ROOP_TRACK_ASSIGN_FLOOR_ADAFACE', '0.45'))


# ── Stitching fragments back together ────────────────────────────────────────
# Every gate above judges a track on its MEAN EMBEDDING against the captured
# stills, and that comparison has a floor set by something nothing in this file
# can fix: for the same person, a profile sits 0.7-1.0 in cosine distance from a
# frontal capture, which is past every gate here and past the per-frame fallback
# too. So a stretch of turned or occluded frames does not merely score badly —
# it breaks ASSOCIATION during the scan (EMB_MAX 0.7), becomes a track of its
# own, and that fragment is then judged on a mean built entirely from the frames
# that broke it. Measured on the clip this was reported from: 15 tracks over 287
# scanned frames, 2 of them matched to a source, 56% of all detected faces left
# un-swapped. That is the "enormous flicker when something crosses the face at a
# lateral pose" — the swap is off for whole stretches, not single frames.
#
# The link that survives what appearance cannot is SPATIO-TEMPORAL: a track that
# ends here and another that begins a moment later, in the same place, at the
# same size, is one person interrupted. So fragments are chained on geometry
# before any of the identity gates run, and appearance is demoted to a veto for
# the clearly-impossible. A chain's mean is then built over both segments, which
# is also a better estimate than either had alone.
#
# It is deliberately one-to-one and refuses ambiguity: a fragment with two
# plausible predecessors is left alone rather than guessed at, because the cost
# of a wrong link is a stranger inheriting a swap for a stretch, while the cost
# of a missed link is what the pipeline already does today.
#
# ROOP_TRACK_STITCH=0 disables it entirely.
_TRACK_STITCH = os.environ.get('ROOP_TRACK_STITCH', '1').strip().lower() not in ('0', 'off', 'false')

# How long a fragment may be missing and still be the same person, in FRAMES of
# the source video. Generous relative to STALE (15) because that constant governs
# live association where a stale track costs matching work every frame, whereas
# this runs once over a finished scan. Someone can be behind a passing head for a
# second and a half.
_TRACK_STITCH_GAP = int(os.environ.get('ROOP_TRACK_STITCH_GAP', '45') or '45')

# How far the face may have moved over that gap, as a multiple of its own width.
# Scaled by face size rather than pixels so it means the same thing on a close-up
# and a wide shot, and applied to the position PREDICTED from the fragment's own
# velocity, so a head that was already moving is not penalised for continuing.
_TRACK_STITCH_DIST = float(os.environ.get('ROOP_TRACK_STITCH_DIST', '1.5'))

# ...and how much its apparent size may change, as a ratio either way. A face
# walking toward the camera grows; a different person standing behind is usually
# a different size to begin with.
_TRACK_STITCH_SIZE = float(os.environ.get('ROOP_TRACK_STITCH_SIZE', '1.8'))

# Appearance VETO only, not evidence. Set above the same-person profile band
# (0.7-1.0) on purpose: the whole point is to survive a stretch where appearance
# has collapsed, so requiring appearance to agree would refuse exactly the links
# worth making. What it still catches is two clearly different people passing
# through the same place — those sit above this.
_TRACK_STITCH_EMB = float(os.environ.get('ROOP_TRACK_STITCH_EMB', '1.05'))

# The runner-up must be this much worse before a link is taken. Two candidates of
# comparable quality means two people crossing, and a coin-flip there hands one
# person's swap to the other.
_TRACK_STITCH_AMBIG = float(os.environ.get('ROOP_TRACK_STITCH_AMBIG', '0.6'))


# ── A fragment INSIDE a track's hole is the same face, occluded (2026-12-12) ──
# Stitching above chains fragments END to START. The case it cannot see is a hand
# (or a microphone, a cup) passing over a face that stays where it is: the
# detector keeps the box, but the embedding under the hand is 0.85-1.0 from the
# person, past the association gate, so those frames start a fragment of their
# own -- while the person's track waits, matches again the moment the hand has
# gone, and is left with a hole exactly where the fragment sits. The fragment
# is too far from any captured face to be bound, and the hole cannot be gap-filled
# because a real detection (the fragment's) occupies it. Measured on the scripted
# pre-pass + the real swap_faces decision: a 5-frame hand left 5 of 5 frames
# unswapped, where losing the detection outright left 0 (gap-fill covers that).
#
# The fragment is folded into the track when the evidence is two-ended: it lies
# wholly inside one track's hole, starts where the track left off and ends where
# it resumes (the stitch distance and size bars, both ends), no cut is crossed,
# and it is not recognisably anybody else the scan tracked. A stranger who takes
# the person's place never qualifies -- the person's track has to come back.
# The absorbed frames carry position only: never the track's identity mean.
# ROOP_TRACK_OCC_ABSORB=0 disables it; _MAX is the longest hole considered.
_TRACK_OCC_ABSORB = os.environ.get('ROOP_TRACK_OCC_ABSORB', '1').strip().lower() not in ('0', 'off', 'false')
_TRACK_OCC_ABSORB_MAX = int(os.environ.get('ROOP_TRACK_OCC_ABSORB_MAX', '15') or '15')


def track_occ_absorb_max() -> int:
    """ROOP_TRACK_OCC_ABSORB_MAX read at USE time (once per pre-pass), for the
    `occlusion_grace_frames` setting (settings.LIVE_ENV_SETTINGS)."""
    try:
        return max(0, int(os.environ.get('ROOP_TRACK_OCC_ABSORB_MAX', '15') or '15'))
    except ValueError:
        return 15


# ── A track's IDENTITY is read off its frontal frames (2026-12-12) ────────────
# A track's identity mean (finalised after the scan, used to bind the track to a
# person and to carry hard frames past the identity-confidence gate) averaged
# every accepted observation equally. A head turn drags it: on a scripted
# 0->70->0 deg turn whose frontal frames sit 0.15-0.25 from the person, the
# profile frames pulled the mean far enough that, under the identity-confidence
# setting this install runs (0.7), the track was refused binding and 26 of 30
# frames went unswapped. The embedder is least reliable exactly where the head is
# turned, so a turned frame now counts for less: full weight up to POSE_W_FULL
# degrees of yaw, falling linearly to POSE_W_FLOOR at POSE_W_ZERO. A track that is
# all-frontal or all-profile gets the same mean as before (uniform weights), and
# the ONLINE association EMA is untouched -- it should follow what the face looks
# like now. ROOP_TRACK_POSE_WEIGHT=0 restores the unweighted mean.
_TRACK_POSE_WEIGHT = os.environ.get('ROOP_TRACK_POSE_WEIGHT', '1').strip().lower() not in ('0', 'off', 'false')
_POSE_W_FULL_DEG = 30.0
_POSE_W_ZERO_DEG = 60.0
_POSE_W_FLOOR = 0.1


# ── Judging a leftover fragment against the TRACK instead of the photo ───────
# Every gate above compares a track's mean to the CAPTURED STILLS, and that
# comparison has a floor nothing can lower: the same person's turned or
# badly-lit stretch sits 0.7-1.0 from a frontal capture. Measured on the clip
# this came from — one target, one bystander, 717 frames:
#
#   track  0   715 frames   0.27  -> source 0
#   track  2   133 frames   0.72  -> refused, over the 0.60 gate
#   track  1   715 frames   1.05  -> refused (the other person)
#   tracks 3,6,8,9,10       0.93-1.07 -> refused
#
# Track 2 is 19% of the clip sitting in the band where a person's own bad
# stretch lives, thrown away while the bystander sat 0.33 further out. No
# threshold fixes that: 0.72 against a PHOTOGRAPH is genuinely ambiguous.
#
# It is not ambiguous against the TRACK. Comparing a fragment to one that ran
# through the same clip — same camera, same lighting, same grade, and a mean
# averaged over many poses rather than a handful of captured angles — is a far
# better posed question, and it is the comparison nobody was making.
#
# Applied only to tracks the first pass REFUSED, only against a track that pass
# accepted, and still subject to the exact concurrency check. 0 disables it.
_TRACK_INHERIT_MAX = float(os.environ.get('ROOP_TRACK_INHERIT_MAX', '0.6'))

# ...and the gate that makes it safe, which an absolute bar cannot be.
#
# A stranger sitting 0.55 from the captured person is indistinguishable from the
# target on a bad stretch BY DISTANCE ALONE — that ambiguity is exactly what
# _TRACK_ASSIGN_MARGIN exists to refuse, and a second pass with a looser absolute
# bar would hand the stranger the swap all over again (it did: the guard test for
# that reported bug failed the moment this was added).
#
# What separates them is not how close the fragment is to the track, but whether
# the TRACK EXPLAINS IT BETTER THAN THE PHOTO DOES. The target's turned stretch
# is far from a frontal capture and near its own frontal track — a large gain.
# A stranger is equally far from both, because the assigned track IS the person
# in the photo — no gain, whatever the absolute numbers happen to be.
#
# So inheritance requires the improvement, not just the proximity. On the
# reported clip that is 0.72 against the stills versus a track distance that has
# to beat 0.57 to count; on the bystander fixture it is 0.55 against 0.55, which
# gains nothing and is refused.
_TRACK_INHERIT_GAIN = float(os.environ.get('ROOP_TRACK_INHERIT_GAIN', '0.15'))


# The OTHER justification for inheriting, for the shape the gain above cannot
# reach: a track that is disjoint from the one it would inherit from because it
# belongs to a different SHOT.
#
# The gain test asks "does the track explain this better than the photo?", which
# works when the photo is a fair description of the person. Across a cut it is
# not: a close-up profile is far from a frontal still AND somewhat far from the
# wide-shot track, so the gain is small even though the answer is obvious. What
# is decisive there is the comparison BETWEEN the selected people. Measured over
# the 15 tracks of the reported clip (two people, one frontal capture each):
#
#   same person, different shot     0.11 - 0.68     (track to track)
#   different people                0.85 - 1.08
#   the same tracks against the PHOTO   0.17 - 1.05  — straddling the 0.60 gate
#
# — a clean gap with nothing in it, against a photo comparison that has no gap
# at all. The smallest correct margin (this person's nearest track versus the
# nearest track of anyone else) was 0.32; 0.25 sits under that and far above the
# 0.0 an ambiguous track produces.
#
# REQUIRES AT LEAST TWO SELECTED PEOPLE, and that is not a detail. With one
# person there is nobody to be further from, the margin is vacuous, and what is
# left is a bare absolute bar on a disjoint track — precisely the bystander that
# _TRACK_ASSIGN_MARGIN and the containment rule were added to refuse. With one
# person selected this path does not exist and nothing changes.
_TRACK_INHERIT_MARGIN = float(os.environ.get('ROOP_TRACK_INHERIT_MARGIN', '0.25'))


# ── Assign-by-elimination for exactly two selected people ───────────────────
# Sustained close contact (measured on d2.mp4, roop-recode session 3 — two
# people kissing for most of a 155s clip) can make appearance matching
# unreliable for BOTH people at once, not just the contaminated frames: the
# clip's single biggest track (46% of it) sat 0.63/0.89 from the two captured
# photos — over the gate for both, and not close enough to trust the smaller
# one either, even though it is unmistakably one of the two people on a
# straight watch of the footage.
#
# What IS still reliable there is who else is on screen. With exactly two
# people selected, a track that runs CONCURRENTLY with an already-bound
# track for a real share of its own length cannot be that same person (one
# body, one place) — and with only one other selected person to be, it must
# be them, independent of how noisy its own embedding reads. This is
# deliberately NOT available with one selected person or three+: "the only
# other option" stops being a safe inference the moment there could be a
# bystander instead of the other selected person, which is exactly the
# reasoning _TRACK_INHERIT_MARGIN's two-or-more requirement already uses.
#
# Runs LAST, after the mean gate and inheritance have both had their normal
# chance — it only ever picks up tracks neither of those bound, never
# overrides one. ROOP_TRACK_ELIM_FRAC=0 disables it.
_TRACK_ELIM_FRAC = float(os.environ.get('ROOP_TRACK_ELIM_FRAC', '0.15'))


_prof_lock = Lock()


_prof_times = _defaultdict(float)


_prof_counts = _defaultdict(int)


def _is_passive_row(stage) -> bool:
    """A `_prof` row that is not work of its own: `wait_*` (a worker or the writer blocked on a queue) and
    `mask_parse` (BiSeNet on RealityUX's helper thread, already inside its caller's `mask`)."""
    return stage == "mask_parse" or str(stage).startswith("wait_")


@contextlib.contextmanager
def _prof(stage):
    monitor = _RUNTIME_MONITOR
    profiler = _DETAILED_PROFILER
    sink = _STAGE_SINK
    if _is_passive_row(stage):
        # Passive rows go to the ROOP_PROFILE table and the HUD (which drops them from its work columns) only.
        # Fed to the RuntimeMonitor, ten workers' summed idle time became the largest "stage": it inflated the peak
        # that `classify_bottleneck` compares encode/decode against (suppressing the verdicts the adaptive controller
        # acts on), `_dominant_stage` could name `wait_work`, and `mask_parse` was counted twice in the job summary.
        # The detailed profiler (GPU-synchronising) and the benchmark sinks time work, not waits (review 2026-12-08).
        monitor = profiler = sink = None
    live_ops = _stage_telemetry._ops_on      # True only while Stage 3 runs: feeds the HUD's ms-per-operation line
    if not _PROFILE and monitor is None and profiler is None and sink is None and not live_ops:
        yield
        return
    t0 = time.perf_counter()
    profile_token = profiler.begin(stage) if profiler is not None else None
    try:
        yield
    finally:
        dt = time.perf_counter() - t0
        with _prof_lock:
            if _PROFILE:
                _prof_times[stage] += dt
                _prof_counts[stage] += 1
        if monitor is not None:
            monitor.record_stage(stage, dt)
        if profiler is not None:
            profiler.end(profile_token)
        if sink is not None:
            sink(stage, dt)
        if live_ops:
            _stage_telemetry.record_op(stage, dt)


def _prof_reset():
    """Clear the stage timings, per clip, alongside _audit_reset.

    They used to accumulate for the life of the backend while the audit next to
    them was cleared per clip, so the two blocks printed together described
    DIFFERENT amounts of work — and nothing said so. Reading a swap count of 858
    against a swap-stage call count of 2368 in the same report looks like the
    pipeline swapping a third of what it processes; it was three clips of timing
    beside one clip of audit. Anything comparing the two (which is the natural
    thing to do, since they are printed one after the other) was wrong by however
    many clips had been rendered since the app started.
    """
    with _prof_lock:
        _prof_times.clear()
        _prof_counts.clear()
    # The baseline counters describe the same run the stage table does.
    _bp.reset()


def _prof_report():
    if not _PROFILE and _DETAILED_PROFILER is None:
        return
    if _PROFILE and _prof_times:
        total = sum(_prof_times.values()) or 1.0
        print("\n==== STAGE TIMING (ROOP_PROFILE) — wall-clock summed across worker threads ====", flush=True)
        print(f"  {'stage':16s} {'total':>9s} {'share':>7s} {'calls':>8s} {'ms/call':>9s}", flush=True)
        for k in sorted(_prof_times, key=lambda x: -_prof_times[x]):
            t = _prof_times[k]
            c = _prof_counts[k]
            print(f"  {k:16s} {t:8.2f}s {100 * t / total:6.1f}% {c:8d} {1000 * t / max(c, 1):8.2f}", flush=True)
        print("=============================================================================\n", flush=True)
    if _PROFILE:
        _bp.report()
    if _DETAILED_PROFILER is not None:
        _DETAILED_PROFILER.print_report()


# ── Swap audit ───────────────────────────────────────────────────────────────
# "The swap flickers on and off" is the hardest class of report to act on,
# because every one of the identity gates below can produce it and they all look
# identical in the output: a frame where the face was found but nothing was
# painted. There is no way to tell from the video which gate refused it.
#
# So count them. Each refusal path tags itself here, and the run prints a
# breakdown at the end. A clip that flickers then says WHICH gate to touch —
# a run of `veto:single-person` is the absolute veto misfiring on hard frames,
# `no track entry` is the appearance gate (ROOP_TRACK_EMB_MAX) refusing to
# associate at all, and `fallback missed` is per-frame matching failing after
# one of those handed the face to it.
#
# Deliberately NOT gated on ROOP_PROFILE: this has to be on when the user first
# notices the flicker, not after a second run with a flag set. The cost is one
# dict increment per face per frame. Increments race across worker threads and
# are not locked — a lost count is harmless for a breakdown that exists to show
# relative magnitude, the same trade ProcessMgr.total_swaps already makes.
_audit = _defaultdict(int)


# Per-FACE trace of the same buckets, for a bench that has to attribute one
# specific un-swapped frame rather than read a total. `None` (the default)
# records nothing and costs one `is None` test per hit; a caller sets it to a
# dict and gets {frame_idx: [(bbox, [bucket, ...]), ...]}.
#
# It hangs off _audit_hit rather than being called at each decision site on
# purpose: there are six of those in swap_faces and a seventh will be added
# without this, whereas a trace that rides the existing counter cannot fall out
# of step with the totals it is explaining.
FACE_LOG = None
_face_ctx = _threading.local()


def audit_face_begin(frame_idx, face):
    """Start attributing bucket hits to this face; returns the list they go to. Kept only when FACE_LOG is set."""
    if FACE_LOG is None or frame_idx is None:
        _face_ctx.cur = []
        return _face_ctx.cur
    try:
        entry = ([float(v) for v in face.bbox], [])
    except Exception as _degrade_error:
        _swallowed("roop/procmgr_runtime.py:706", _degrade_error, "fallback continued")
        _face_ctx.cur = []
        return _face_ctx.cur
    FACE_LOG.setdefault(frame_idx, []).append(entry)
    _face_ctx.cur = entry[1]
    return entry[1]


def audit_faces_end():
    """The per-face decisions of this frame are made; later hits belong to no single face."""
    if FACE_LOG is None:
        _face_ctx.cur = None


def last_refusal(hits):
    """The decision that settled an unswapped face, from its own bucket hits."""
    return next((h for h in reversed(hits) if not h.startswith((' ', 'swapped', 'faces seen', 'identity lock held'))), None)


def _audit_hit(key, n=1):
    _audit[key] += n
    cur = getattr(_face_ctx, 'cur', None)
    if cur is not None:
        cur.append(key)


# The bucket below is a SUB-COUNT of the swap buckets, not a fourth one, so it
# must never begin with "swapped" — _audit_report sums that prefix to get the
# total and would count these twice.
AUDIT_SWAPPED_GAPFILL = '  of those SWAPPED, gap-filled'
# Registered below, once AUDIT_CHILD_OF exists.

# A face on a track the pre-pass bound to the person, whose OWN frame embedding
# fell under identity_confidence_threshold while the track's mean identity
# cleared it, so it was swapped on the track's evidence. Before 2026-12-12 every
# one of these was refused, which is the on/off flicker on a moving or occluded
# face (see ProcessMgr's identity-confidence gate). Same rule as above: never
# starts with "swapped".
AUDIT_CONF_BY_TRACK = ('  of those SWAPPED, frame under the identity-confidence bar '
                       '(carried by its track)')

# A face detected through an occlusion and folded back into its track by the
# pre-pass (procmgr_tracking._absorb_occlusion_fragments); its identity vetoes
# stand down the way a shared crop's do.
AUDIT_OCC_CARRY = '  of those, carried through an occlusion'

# Discarded after the fact by the outcome check, so it is visible rather than
# silently missing from the output.
AUDIT_SWAP_MOVED = 'discarded: the swap put the face somewhere it was not'

# Matched and counted as a swap, then withheld by the final permission check: the
# original pixels were kept. The suffix is the track's visibility state.
AUDIT_WITHHELD = 'withheld at the final permission check: '

# Track status tallies (roop.track_permission.TrackStatus). Status, not permission,
# and not a bucket of faces seen: printed as one line of their own.
AUDIT_STATUS = 'track status: '

# Which line each indented SUB-COUNT belongs under.
#
# The table is sorted by count, and a sub-count is just another key in it, so a
# child landed wherever its own number fell -- under whichever unrelated bucket
# happened to be next largest. On a real run that printed
#
#   refused: over the identity threshold                     60784   22.1%
#     of those, partly behind an object (masked, still swapped)  38661
#
# which reads as "38661 of the refusals were masked and still swapped": a
# self-contradiction, and the indentation is what asserts it. The counts were
# right and the table said something false about them.
#
# SWAP_TOTAL means "a fraction of every bucket that counts as a swap" -- there
# are three of those and a child cannot name one, so it prints after the last
# of them.
AUDIT_SWAP_TOTAL = object()
# One per refusal bucket: how many of ITS faces sat on a track the whole-clip
# pre-pass had already bound to the selected person. Same question three times,
# and the answers mean different things, so they cannot share a line.
AUDIT_BOUND_CHILD = {
    'refused: over the identity threshold':
        '  of those, on a track bound to this person (over the gate)',
    'refused: crop shared with the face beside it':
        '  of those, on a track bound to this person (shared crop)',
    'refused: that person matched a closer face':
        '  of those, on a track bound to this person (closer face)',
}

# The two ways a refused face can have NO binding, PER BUCKET. One pair shared
# across the three buckets was the same mistake the parent map exists to stop:
# the counts summed over all three and printed under one, so a real run showed
# 655 of them under a line reading 148.
AUDIT_UNBOUND_CHILD = {
    parent: ('  of those, on an UNBOUND track that still looks like this '
             'person (%s)' % tag,
             '  of those, on a track that looks like somebody else (%s)' % tag)
    for parent, tag in (('refused: over the identity threshold', 'over the gate'),
                        ('refused: crop shared with the face beside it', 'shared crop'),
                        ('refused: that person matched a closer face', 'closer face'))
}

AUDIT_CHILD_OF = {
    '  of those, gap-filled': 'faces seen',
    '  of those, with the neighbour inside the recognition crop':
        'refused: over the identity threshold',
    '  of those, crop shared with the face beside it': 'faces seen',
    '  of those, partly behind an object (masked, still swapped)':
        AUDIT_SWAP_TOTAL,
    AUDIT_SWAPPED_GAPFILL: AUDIT_SWAP_TOTAL,
    AUDIT_CONF_BY_TRACK: AUDIT_SWAP_TOTAL,
}
AUDIT_CHILD_OF.update({child: parent
                       for parent, child in AUDIT_BOUND_CHILD.items()})
AUDIT_CHILD_OF.update({child: parent
                       for parent, pair in AUDIT_UNBOUND_CHILD.items()
                       for child in pair})

# A frame whose processing RAISED. The worker writes the original frame and
# carries on (a bad frame must not lose a long render), and the per-frame line
# it prints scrolls off within seconds. Counted here, frame-denominated, so a
# render where every frame failed reads as one in the summary: 2026-09-21 an
# `exact[0]` on an int raised for every tracked face, every frame was written
# untouched, and the audit showed 638 faces seen with no refusal bucket at all.
AUDIT_FRAME_FAILED = 'frames whose processing RAISED (original written)'


def audit_frame_failed(exc):
    _audit[AUDIT_FRAME_FAILED] += 1
    key = f'  first failure: {type(exc).__name__}: {str(exc)[:90]}'
    if not any(k.startswith('  first failure:') for k in _audit):
        _audit[key] += 0   # present, count irrelevant -- carries the message


# Master switch for the outcome guard. ROOP_VERIFY_SWAP=0 turns it off, which
# was previously only reachable by pushing VERIFY_MIN_OFFAXIS past any angle a
# head can reach — a workaround, not a setting.
#
# Worth having as a real switch because the guard's cost is not symmetric on all
# footage. On two people in tight profile it re-detects a face that is 120px
# wide with the eyes six pixels apart, and its own measurements there are noisy:
# measured over a 1194-frame two-person clip it discards 79 of 2282 swapped
# faces (3.5%), against 0 in the 229-face contact stretch used to calibrate the
# shape term. Turning it off on that clip takes the second person from 95.1% of
# frames swapped to 98.1% and her on/off transitions from 39 to 15. Leave it on
# for ordinary footage — it is the only thing standing between a head turned
# past 90 degrees and a complete frontal face painted on its cheek.
VERIFY_SWAP = os.environ.get('ROOP_VERIFY_SWAP', '1') != '0'


# How far off-axis a head must be before the outcome guard re-detects the
# swapped result. See ProcessMgr._verify_worth_it for why this is a pre-filter
# rather than a decision. 0 checks every face (the shipped-first behaviour).
#
# Set from the readings themselves, not from the nominal angle. Over the four
# yaw +-90 plates of tests/angle_video.py — the clips where the guard actually
# fires, on 119-134 of 131 faces each — the LOWEST off-axis value the gate ever
# reads is 43.6 deg, and no frame of any of them falls under 40. The frontal
# plates read 9.6 deg at worst. 30 therefore sits 13.6 deg below the tightest
# frame that needs checking and 20 deg above the loosest frame that does not,
# which is the room solve_pose_5pt's 15-20 deg per-person head-shape error needs
# on the side where being wrong costs a wrecked swap.
try:
    VERIFY_MIN_OFFAXIS = float(os.environ.get('ROOP_VERIFY_MIN_OFFAXIS', '30'))
except ValueError:
    VERIFY_MIN_OFFAXIS = 30.0


# A head the pose solver reads as turned PAST profile shows ear and neck, no face
# (`swap_moved_the_face`), and the swapper still paints a frontal one onto it. The
# shipped tolerances (displacement 1.0 AND shape 0.75) were calibrated on
# profiles that are still profiles, and they pass that failure: measured on
# D:\out.mp4 (2026-10-14, harjot + ashna, two women, one head-down and turned
# away), 73 faces with the solver reading 90.3-92.5 deg of yaw sat at
# displacement 0.65-0.88 / shape 0.40-0.54 -- all under both tolerances -- and the
# render showed a doubled eyebrow, a nose past the head's outline and a smeared
# mouth, while the other woman in the same frames swapped cleanly. Every other
# face of that clip reads <= 85.4 deg and scores <= 0.30 / 0.19, so past
# VERIFY_AWAY_YAW the guard judges the result at VERIFY_AWAY_MOVED_TOL /
# VERIFY_AWAY_SHAPE_TOL instead: 71 of those 73 are discarded (the other two
# read 70.8 deg and were clean swaps) and nothing else in the clip is touched.
# The jaw-free yaw is the reading used (it does not move with the mouth).
#
# Measured on ONE clip. The tolerances below are the midpoints of the gap that
# clip leaves; ROOP_VERIFY_AWAY_YAW=0 puts the old tolerances back everywhere.
def _env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


VERIFY_AWAY_YAW = _env_float('ROOP_VERIFY_AWAY_YAW', 88.0)
VERIFY_AWAY_MOVED_TOL = _env_float('ROOP_VERIFY_AWAY_MOVED_TOL', 0.5)
VERIFY_AWAY_SHAPE_TOL = _env_float('ROOP_VERIFY_AWAY_SHAPE_TOL', 0.3)


# Floor on the DETECTOR'S confidence for a face that is swapped only because its
# track is locked to a person. Identity locking exists to carry a recognisable
# face through blur and pose, so it deliberately waives the distance veto while
# the assigned person is still the nearest one -- which also lets it carry a
# detection that is not a face at all. D:\out.mp4 frames 448-479: the woman on
# the right turns away and becomes an out-of-focus back of the head; the
# detector keeps reporting a "face" on the ear at 0.64-0.82 (every other swapped
# face of that clip scores >= 0.84 except three transition flashes), her
# embedding sits 0.89-0.96 from her own identity against the 0.75 match gate, and
# the lock swaps her anyway: a whole ghost face (eye, nose, mouth) on the ear.
# The outcome guard cannot see it (displacement 0.3-0.4 on half of those frames).
# So a locked face under this confidence must ALSO be inside the normal match
# threshold on this frame's own embedding, or it is left alone. Faces that pass
# both are untouched. 0 turns the floor off.
LOCK_MIN_DET = _env_float('ROOP_LOCK_MIN_DET', 0.85)


def _audit_swapped_gapfill(face):
    """Count a swapped face whose landmarks nobody detected.

    How much of the OUTPUT is drawn from a guess. The 'faces seen' gap-fill line
    counts every face detected, which on a two-person clip is dominated by
    whoever is NOT being swapped — so a number that is really about the
    bystander reads as if it were about the face you are looking at. This one is
    only about faces that were actually swapped.

    An interpolated face carries a bbox, kps and 106 landmarks linearly
    interpolated between its neighbours, and those decide the swap crop, the
    paste mask and the mouth region. On a MOVING head a high number here is a
    swap that shifts every other frame — flicker with nothing in front of the
    face. It comes from the scan stride (ROOP_TEMPORAL_STEP) and from real
    detection misses, and only the first of those is free to fix.

    Called from EVERY site that appends to `pending`, which is the thing to keep
    true: there are three of them (identity lock, its per-frame fallback, and
    per-frame identity matching, which is the default mode). Counted at one of
    them, the percentage silently under-reports — and in the default mode it is
    zero, so the line does not print at all and the diagnostic says nothing
    about the one path most runs take. That is the same shape as the bug this
    counter was added to fix.
    """
    # A Face is a dict subclass, but nothing here assumes it.
    if isinstance(face, dict) and face.get('_interpolated'):
        _audit_hit(AUDIT_SWAPPED_GAPFILL)


# How far over the gate the near-misses actually were.
#
# "The largest refusal line is the gate to loosen" is only actionable if the
# refused population is NEAR the gate. Four gate changes in this project have
# been implemented and reverted because it was not, so the audit now carries
# the distribution instead of leaving it to be guessed from the count: each
# genuine over-threshold refusal records how far past `id_threshold` its BEST
# candidate sat, and the report turns that into "loosening to X recovers N".
#
# Same racy-increment trade as _audit itself — this is a shape, not a ledger.
# Frames that reached the matcher, counted separately from the face buckets.
#
# `frames with no face detected at all` is a FRAME count and every other bucket
# is a FACE count, but the report divided all of them by `faces seen` — so a
# real run printed "17047  23.9%" for the no-face line, which reads as a share
# of faces and is a share of nothing. It has to be denominated in frames or it
# cannot be compared with anything, including itself between two clips.
_audit_frames = [0]

_audit_over = []
_AUDIT_OVER_CAP = 200000        # bounded: a 60k-frame render must not grow a list forever


# The best evidence the detector had on a frame where it reported nothing.
#
# The audit's second-largest line is "frames with no face detected at all", and
# the advice attached to it ("try a lower detector threshold") has never been
# checked against the population it would move. A rejected anchor at 0.47
# against a 0.50 gate is a threshold problem; one at 0.03 means the detector
# genuinely saw nothing there and lowering the gate only buys false positives,
# which then compete for a source and a track. Same rule as the match
# threshold: measure the distribution the gate reads before touching the gate.
#
# Costs nothing on a frame that detects: the max is only taken when no anchor
# passed, which is exactly the frame that was about to be given up on anyway.
_audit_det_miss = []
_det_ctx = _threading.local()


def audit_detect_best_rejected(score):
    """Called by the detector when NO anchor cleared the threshold."""
    try:
        v = float(score)
    except (TypeError, ValueError):
        return
    if v != v:
        return
    prev = getattr(_det_ctx, 'best', None)
    # Max across every detect attempt on this frame (full frame, then any ROI
    # re-detects): the question is what the best evidence ANYWHERE on the frame
    # was, not what the last call happened to see.
    if prev is None or v > prev:
        _det_ctx.best = v


def audit_detect_frame_begin():
    _det_ctx.best = None


def audit_detect_miss(threshold):
    """Called when the frame is given up as having no face at all."""
    v = getattr(_det_ctx, 'best', None)
    if v is None:
        return
    if len(_audit_det_miss) < _AUDIT_OVER_CAP:
        try:
            _audit_det_miss.append((v, float(threshold)))
        except (TypeError, ValueError):
            pass


def audit_detect_miss_here(threshold):
    """Record a miss at the DETECTOR, for callers that own the detect call.

    The tracking pre-pass, not `swap_faces`, is where detection happens whenever
    temporal_detection is on — which is the default. `swap_faces` then reads a
    precomputed face list and its own no-face bucket fires without any detector
    call behind it, so the deferred `audit_detect_miss` there records nothing at
    all. Measured: a 8748-frame clip with 113 no-face frames produced ZERO
    samples until the pre-pass called this.
    """
    audit_detect_miss(threshold)
    _det_ctx.best = None


def audit_all_failed(expected):
    """Why this file is not a swap at all, '' when at least one picture went through.

    The untouched original is written for a failed picture, so a card that fails on all of them delivers the original
    under the new name, with the faces already counted as swapped (2026-12-23: 150 of 150 frames, "297 swaps")."""
    failed = _audit.get(AUDIT_FRAME_FAILED, 0)
    if not failed or failed < (_audit_frames[0] or expected):
        return ''
    first = next((k.strip() for k in _audit if k.startswith('  first failure:')), '')
    return f'processing failed on all {failed} picture(s), so this is still the original ({first})'


def audit_frame_seen():
    """One frame entered the matcher. Racy like the rest of the audit."""
    _audit_frames[0] += 1


def audit_over_threshold(best_d, threshold):
    """Record one genuine over-threshold refusal. Ignores unusable inputs."""
    try:
        d, t = float(best_d), float(threshold)
    except (TypeError, ValueError):
        return
    if d != d or t != t or t <= 0:      # NaN / meaningless gate
        return
    if len(_audit_over) < _AUDIT_OVER_CAP:
        _audit_over.append((d, t))


def _audit_reset():
    from roop import gpu_recovery as _gpu_recovery
    from roop import grain_match as _grain_match
    _gpu_recovery.reset()
    _grain_match.reset()
    _audit.clear()
    _audit_over.clear()
    _audit_det_miss.clear()
    _audit_frames[0] = 0


# Bucket names for the four refusals swap_faces can raise. The veto MESSAGES
# interpolate measured distances, so they cannot be counted directly — but they
# must not be pattern-matched either: two of them open with nearly the same
# words ("face is 0.91 from its assigned person" / "face is 1.23 from the
# selected person") and the token that separates them sits at the tail of a
# two-part concatenation. Matching on that is one rewording away from blaming
# the wrong gate, which is worse than no audit at all. So each veto site names
# its own bucket from this list and the message is only ever shown to a human.
VETO_SOURCE_REUSED = 'veto: source used twice in frame'
VETO_SINGLE_ABS    = 'veto: single-person absolute'
VETO_OTHER_FITS    = 'veto: another person fits better'
VETO_FAR_FROM_OWN  = 'veto: far from assigned person'

VETO_BUCKETS = (VETO_SOURCE_REUSED, VETO_SINGLE_ABS,
                VETO_OTHER_FITS, VETO_FAR_FROM_OWN)


def _report_detect_misses():
    """Whether a lower detector threshold would actually recover those frames.

    Only retinaface reports here (the production engine, and the only one whose
    per-anchor scores this code owns), so a run on another engine simply prints
    nothing rather than a partial number dressed up as a whole one.
    """
    if not _audit_det_miss:
        # No samples: another detector engine, or a path that never called the
        # instrumented one. Say what to try rather than nothing at all.
        print("     (no detector scores recorded — only retinaface reports them; "
              "on another engine, compare engines or raise the detector resolution.)",
              flush=True)
        return
    rows = list(_audit_det_miss)
    n = len(rows)
    thr = rows[0][1]
    scores = sorted(v for v, _ in rows)
    print(f"     The detector returned nothing on {n} frame(s) it looked at; its own "
          f"best REJECTED candidate there scored (threshold {thr:.2f}):", flush=True)
    for cut in (thr * 0.9, thr * 0.8, thr * 0.6, thr * 0.4, thr * 0.2):
        k = sum(1 for v in scores if v >= cut)
        print(f"       would return at threshold {cut:4.2f}: {k:7d}  "
              f"({100.0 * k / n:5.1f}% of them)", flush=True)
    mid = scores[n // 2]
    print(f"       median best-rejected score {mid:.3f}.", flush=True)
    if mid < thr * 0.4:
        print("     THE DETECTOR SAW ALMOST NOTHING on the median miss. Lowering "
              "face_detector_threshold recovers few of these and buys false boxes "
              "that then compete for a source and a track — the lever here is the "
              "detector ENGINE or resolution, not the threshold.", flush=True)


def _report_over_threshold():
    """What loosening the match threshold would actually buy, per the run's own
    refusals.

    Prints the recovery curve rather than a mean, because the decision this
    informs is "raise the gate to X" and a mean cannot answer it. A population
    bunched just past the gate says the gate is the problem; one spread out to
    1.0+ says these faces do not resemble the captured person on this frame at
    any threshold worth having, and no amount of loosening reaches them without
    also admitting bystanders.
    """
    if not _audit_over:
        return
    rows = list(_audit_over)            # snapshot: workers may still be appending
    n = len(rows)
    # Every refusal is expressed as a MULTIPLE of its own gate, so runs that
    # used different thresholds (AdaFace rescales it) stay comparable and the
    # curve below is readable as "raise the slider by this much".
    ratios = sorted(d / t for d, t in rows)
    thr = rows[0][1]
    print(f"     Of those, {n} were refused for distance alone, and this is how far past "
          f"the match threshold ({thr:.2f}) their BEST candidate sat:", flush=True)
    for mult in (1.05, 1.1, 1.2, 1.5, 2.0):
        k = sum(1 for r in ratios if r <= mult)
        print(f"       within {mult:>4.2f}x the threshold ({thr * mult:.2f}): "
              f"{k:7d}  ({100.0 * k / n:5.1f}% of them)", flush=True)
    mid = ratios[n // 2]
    print(f"       median refusal sits at {mid:.2f}x the threshold ({mid * thr:.2f}).", flush=True)
    if ratios[n // 2] > 1.5:
        print("     MOST OF THESE ARE NOT NEAR THE GATE. Raising the threshold recovers "
              "few of them and admits look-alikes for the rest — this is an intake or "
              "pose problem (capture more angles for that person), not a slider.",
              flush=True)


def _audit_report():
    """Print the swap-decision breakdown for the run just finished."""
    seen = _audit.get('faces seen', 0)
    if not seen:
        return          # nothing was gated — no faces reached a matcher at all
    # Every bucket that means "this face WAS swapped", by prefix rather than by
    # name: there are now three of them (identity lock, per-frame fallback,
    # per-frame identity match) and a fourth would otherwise be silently counted
    # as a refusal, which would report a clean run as a broken one.
    swapped = sum(v for k, v in _audit.items() if k.startswith('swapped'))
    print("\n==== SWAP AUDIT — why each detected face was or was not swapped ====", flush=True)
    # Widened to the longest bucket actually present rather than a fixed 34, or
    # the two longest refusal names push their own counts out of the column and
    # the table stops being scannable — which is the only thing it is for.
    kw = max(34, max(len(k) for k in _audit if not k.startswith(AUDIT_STATUS)))

    def _row(k):
        print(f"  {k:{kw}s} {_audit[k]:8d} {100.0 * _audit[k] / seen:6.1f}%",
              flush=True)

    ordered = [k for k in sorted(_audit, key=lambda x: -_audit[x])
               if k not in ('frames with no face detected at all',
                            AUDIT_FRAME_FAILED)
               and not k.startswith(('  first failure:', AUDIT_STATUS))]
    children = [k for k in ordered if k in AUDIT_CHILD_OF]
    parents = [k for k in ordered if k not in AUDIT_CHILD_OF]
    # The last bucket that counts as a swap: where a SWAP_TOTAL child belongs.
    swap_rows = [k for k in parents if k.startswith('swapped')]
    last_swap = swap_rows[-1] if swap_rows else None
    shown = set()
    for k in parents:
        _row(k)
        for c in children:
            owner = AUDIT_CHILD_OF[c]
            if owner == k or (owner is AUDIT_SWAP_TOTAL and k == last_swap):
                _row(c)
                shown.add(c)
    # A sub-count whose parent line is absent still has to appear: it is a real
    # measurement, and dropping it would be the same failure as misfiling it.
    for c in children:
        if c not in shown:
            _row(c)
    failed = _audit.get(AUDIT_FRAME_FAILED, 0)
    if failed:
        _fr = _audit_frames[0]
        _of = f" of {_fr} ({100.0 * failed / _fr:.1f}% of frames)" if _fr else ""
        print(f"  !! {failed} frame(s){_of} RAISED during processing and were written "
              "UNTOUCHED. Whatever the buckets above say, those frames are the "
              "original video. This is a code defect, not a gate.", flush=True)
        for k in _audit:
            if k.startswith('  first failure:'):
                print(f"   {k.strip()}", flush=True)
    from roop import gpu_recovery as _gpu_recovery
    for _line in _gpu_recovery.summary_lines():
        print(f"  {_line}", flush=True)
    from roop import grain_match as _grain_match
    for _line in _grain_match.summary_lines():
        print(f"  {_line}", flush=True)
    # The outcome check pastes the plate back over a swap it has already
    # counted, so a discarded face is a face that reached the output UNSWAPPED
    # and was being reported as swapped. Measured on the reported clip, one
    # 800-frame window: 190 refusals and 93 discards, summarised as "190 were
    # NOT swapped" while 283 frames carried the original face. Exactly the
    # instrument failure this report exists to prevent.
    discarded = _audit.get(AUDIT_SWAP_MOVED, 0)
    withheld = sum(v for k, v in _audit.items() if k.startswith(AUDIT_WITHHELD))
    missed = seen - swapped + discarded + withheld
    if swapped > seen:
        # Every face reaches exactly one bucket, so this cannot happen -- and
        # when it did (a swap bucket counted at the decision AND again in the
        # loop that accounts for the leftovers) the report did not complain: it
        # printed more swaps than faces, `missed` went negative, and the
        # un-swapped line simply vanished, which reads as a perfect run.
        print(f"  !! the swap buckets total {swapped} over {seen} faces seen — a face "
              "is being counted more than once, so every percentage above is wrong. "
              "This is a code defect in the audit, not a result.", flush=True)
    if missed > 0:
        print(f"  -> {missed} of {seen} detected faces ({100.0 * missed / seen:.1f}%) were NOT swapped.",
              flush=True)
        if discarded:
            print(f"     {discarded} of those were swapped and then DISCARDED by the outcome "
                  "check, which pastes the original face back — a refusal like any other "
                  "as far as the output is concerned. ROOP_VERIFY_SWAP=0 turns it off.",
                  flush=True)
        if withheld:
            print(f"     {withheld} of those were matched and then WITHHELD: nothing currently "
                  "visible allowed the swap to be painted, so the original pixels were kept.",
                  flush=True)
        print("     Frames where a face was found but left un-swapped are what reads as "
              "flicker. The largest refusal line above is the gate to loosen.", flush=True)
    statuses = [(k[len(AUDIT_STATUS):], v) for k, v in _audit.items()
                if k.startswith(AUDIT_STATUS)]
    if statuses:
        print("     Track status (what was seen, not permission to paint): "
              + ", ".join(f"{k} {v}" for k, v in sorted(statuses)), flush=True)
    interp = _audit.get(AUDIT_SWAPPED_GAPFILL, 0)
    if swapped and interp:
        print(f"     {interp} of the {swapped} faces actually swapped ({100.0 * interp / swapped:.1f}%) "
              "had INTERPOLATED landmarks — nobody detected them, their box and keypoints "
              "were filled in between neighbours.", flush=True)
        # "...from the one above" only when there IS one above: in a mode that
        # refuses nothing (swap_mode 'all') this is the only artefact reported,
        # and pointing at an absent paragraph reads as a missing line.
        print("     That is a different artefact"
              + (" from the one above" if missed > 0 else "")
              + ": the swap is not missing, "
              "it is registered from a guess, so on a moving head it shifts every other frame. "
              "Set ROOP_TEMPORAL_STEP=1 if this is high.", flush=True)
    _report_over_threshold()
    blind = _audit.get('frames with no face detected at all', 0)
    if blind:
        _fr = _audit_frames[0]
        _of = f" of {_fr} ({100.0 * blind / _fr:.1f}% of frames)" if _fr else ""
        # This line used to say "no threshold will bring those back" and then, in
        # the same breath, "try a lower detector threshold". Both halves cannot
        # be right, and which one IS right is now measured rather than asserted —
        # so it states the fact and lets the curve below answer the question.
        print(f"     Separately, {blind} frames{_of} had NO face detected at all — that is the "
              "detector losing the face, not a gate refusing it, so it is a different "
              "problem from every refusal above.", flush=True)
        _report_detect_misses()
    # Detections that were never faces. Reported here rather than per frame
    # because it is only readable as a total: the junction between two touching
    # heads is detected on a large fraction of the frames they are in contact,
    # and each one would otherwise have competed for a source, for pixels and
    # for a track. A large number on footage with nobody touching would mean the
    # rule is firing where it should not — that is what it is here to show.
    try:
        from roop import face_util as _fu
        _merged = _fu.merged_detections_count()
    except Exception as _degrade_error:
        _swallowed("roop/procmgr_runtime.py:1048", _degrade_error, "fallback continued")
        _merged = 0
    if _merged:
        print(f"     Separately, {_merged} detections were dropped as the JUNCTION between "
              "two touching faces rather than a face — half of each neighbour, which the "
              "detector reports at up to 0.99 confidence. ROOP_FACE_MERGE=0 keeps them.",
              flush=True)
    print("===================================================================\n", flush=True)


# One lock PER STAGE, not one for the whole GPU.
#
# THE ONLY THING THIS LOCK IS FOR is TensorRT's rule that a single execution
# context must not be entered by two threads at once. Two threads running
# DIFFERENT models on DIFFERENT contexts is explicitly safe — session_pool's own
# module docstring says so. A single global lock therefore enforces far more
# than TensorRT asks: it makes detect exclude mask, mask exclude swap, and swap
# exclude enhance, none of which share a context with each other.
#
# That over-serialisation is invisible on a card big enough to run pools,
# because `pooled=True` then bypasses the lock at every stage. It is the WHOLE
# STORY on a small card: `_auto_pool_defaults` returns 0/0 below 7GB, so on an
# RTX 3060 6GB every stage falls through to this lock and the entire pipeline
# runs one thread wide. Measured on a 400-frame clip, 8 threads, pools forced
# off (tests/ab_small_card_pools.py, counterbalanced):
#
#     pools OFF, one global lock     9.49 fps   31.6% util   2346 MB
#     pools 2/2                     22.18 fps   39.3%        4100 MB
#
# The 2.34x is not VRAM — the small card cannot afford the extra 1.75 GB and the
# pools must stay off there — it is threads waiting on each other instead of on
# the GPU. Splitting the lock by stage costs NOTHING and is available to every
# card. After, same harness, two independent runs:
#
#     pools OFF, per-stage locks    20.84 / 19.32 fps   44.6 / 44.3% util
#     pools 2/2                     22.22 / 19.34 fps   40.3 / 38.9%
#
# i.e. the unpooled path now lands within 0-6% of the pooled one on 60% of the
# VRAM, and the small card gets its throughput back for free. COMPARE WITHIN A
# RUN, not across: the two runs above differ by 7% on the SAME configuration
# (the machine's idle VRAM moved 4300 -> 4550 MB between them), which is larger
# than the remaining gap and is why the harness counterbalances.
#
# KEYS ARE PER STAGE, DELIBERATELY COARSE. `'analysis'` covers every call into
# the shared FaceAnalysis/detector instances; `'mask'` covers all mask
# processors even when two engines are active, which over-serialises two
# distinct models slightly and is the conservative direction. Getting this wrong
# is a corrupted CUDA context, not a slow render, so the grouping errs toward
# sharing a lock rather than splitting one.
#
# owner=None keeps the old global lock, so any site not explicitly classified
# behaves exactly as before.
_gpu_stage_locks = {}
_gpu_stage_locks_guard = Lock()


def _stage_lock(key):
    lock = _gpu_stage_locks.get(key)
    if lock is None:
        with _gpu_stage_locks_guard:
            lock = _gpu_stage_locks.get(key)
            if lock is None:
                lock = Lock()
                _gpu_stage_locks[key] = lock
    return lock


def _gpu_guard(pooled=False, owner=None):
    """Return the GPU lock only when the active provider needs serialising
    (TensorRT); otherwise a no-op context so threads run concurrently.

    `pooled=True` marks a stage that already guarantees no TensorRT context of
    its own is entered twice at once — which is the only thing this lock is for.
    Usually that guarantee comes from leasing out of a pool of INDEPENDENT
    sessions (the swapper's SessionPool, the FaceAnalysis pool, a mask
    SessionPool): each lease hands one thread its own context. It can equally
    come from a stage holding its own private lock over a single session, which
    is how the expression restorer qualifies without a pool. Either way the work
    is already safely exclusive and must NOT also take a lock here or it would
    re-serialise against unrelated stages — return a no-op context instead.

    `owner` names WHICH contexts are about to be entered, so that two stages
    that share no context do not exclude each other. See the block above for the
    key list and why they are coarse. Omitting it keeps the old global lock.

    Callers pass pooled=True only when that guarantee actually holds, so this is
    safe regardless of which knob (ROOP_TRT_POOL for the swapper,
    ROOP_DETMASK_POOL for detect/mask) is set."""
    if pooled:
        return contextlib.nullcontext()
    needs_lock = any('tensorrt' in str(p).lower() for p in roop.globals.execution_providers)
    if not needs_lock:
        return contextlib.nullcontext()
    return _gpu_lock if owner is None else _stage_lock(owner)


@contextlib.contextmanager
def pause_scope(processing, wait=True):
    """Own one pause-aware unit without changing the GPU-lock API."""
    entered = pause_controller.begin(processing, wait=wait)
    if not entered:
        yield False
        return
    try:
        yield True
    finally:
        pause_controller.end()


def pause_aware(function):
    """Decorate a frame operation while preserving its source-level method.

    ADMISSION IS RUN-SCOPED, AND THE STILL PATH IS NOT PART OF A RUN.
    ``pause_scope``'s predicate is ``roop.globals.processing``, which answers
    "is a batch run in progress and not stopped".  ``PauseController.begin``
    refuses outright when it is False, so the decorated frame operation is
    skipped and the INPUT FRAME IS RETURNED UNCHANGED.

    That flag is owned by ``core.batch_process`` / the API's swap route.  It is
    False for ``core.live_swap`` -- the single-image swap and the UI's preview
    button -- because those are not a run.  The effect was that every still
    swap and every out-of-render preview loaded the models, ran no swap at all,
    and handed back the original plate: bit-identical output, 0.00/255
    face-region delta, zero identity movement, on BOTH validation GPUs.  It is
    the same silent class as the temporal-faces dedent: every stage reported
    success and nothing was swapped.

    A preview manager outside a run therefore bypasses the run-scoped gate --
    there is no run to stop and nothing to pause.  While a run IS in progress
    the normal admission still applies, so a paused render does not get extra
    GPU work through the preview route.
    """
    @functools.wraps(function)
    def wrapped(self, frame, frame_idx=None, output_pending=False):
        if getattr(self, 'is_preview', False) and not bool(
                getattr(roop.globals, 'processing', False)):
            return function(self, frame, frame_idx=frame_idx)
        with pause_scope(lambda: bool(getattr(roop.globals, 'processing', False))) as allowed:
            if not allowed:
                return frame
            result = function(self, frame, frame_idx=frame_idx)
            if output_pending and result is not None:
                pause_controller.pending_output(1)
            return result
    return wrapped


# ANSI escape codes for rich terminal coloring
COLOR_RESET = "\033[0m"
COLOR_BOLD = "\033[1m"
COLOR_DIM = "\033[2m"
COLOR_ACCENT = "\033[1;38;5;205m"      # Bold Pink/Red matching UI #E94560
COLOR_PERCENT = "\033[1;38;5;220m"     # Bold Gold/Yellow for percentage
COLOR_CYAN = "\033[38;5;39m"           # Bright Electric Cyan
COLOR_GREEN = "\033[38;5;78m"          # Emerald Green for elapsed
COLOR_LIME = "\033[1;38;5;84m"         # Bright Lime for ETA
COLOR_GRAY = "\033[90m"                # Gray for borders/delimiters
COLOR_SEP = "\033[38;5;240m"           # Muted divider
COLOR_YELLOW = "\033[1;38;5;214m"      # Warm Amber for rate/FPS
COLOR_WHITE = "\033[1;37m"             # Crisp Bold White for processed counts
COLOR_MUTED = "\033[38;5;248m"         # Muted Silver for totals/labels
COLOR_PURPLE = "\033[38;5;141m"        # Soft Violet for VRAM/GPU

PALETTES = {
    "cyberpunk": [
        (0.0, "\033[38;5;129m"),   # Deep Purple
        (25.0, "\033[38;5;198m"),  # Hot Magenta
        (50.0, "\033[38;5;39m"),   # Electric Cyan
        (75.0, "\033[38;5;84m"),   # Neon Mint
    ],
    "ocean": [
        (0.0, "\033[38;5;27m"),    # Cobalt Blue
        (25.0, "\033[38;5;38m"),   # Aqua Cyan
        (50.0, "\033[38;5;42m"),   # Sea Green
        (75.0, "\033[38;5;48m"),   # Radiant Emerald
    ],
    "flame": [
        (0.0, "\033[38;5;67m"),    # Slate Blue
        (25.0, "\033[38;5;220m"),  # Amber Yellow
        (50.0, "\033[38;5;208m"),  # Warm Orange
        (75.0, "\033[38;5;46m"),   # Laser Green
    ],
    "sunset": [
        (0.0, "\033[38;5;161m"),   # Rose Crimson
        (25.0, "\033[38;5;214m"),  # Warm Amber
        (50.0, "\033[38;5;221m"),  # Solar Gold
        (75.0, "\033[38;5;119m"),  # Spring Mint
    ]
}


def get_progress_color(percentage: float, palette_name: str = None) -> str:
    """Return ANSI color code for the current percentage based on active palette."""
    if palette_name is None:
        palette_name = os.environ.get("ROOP_PROGRESS_PALETTE", "cyberpunk").strip().lower()
    palette = PALETTES.get(palette_name) or PALETTES["cyberpunk"]
    current_color = palette[0][1]
    for threshold, color in palette:
        if percentage >= threshold:
            current_color = color
        else:
            break
    return current_color


PROGRESS_BAR_FORMAT = (
    f"{COLOR_ACCENT}{{desc}}{COLOR_RESET}: "
    f"{COLOR_PERCENT}{{percentage:5.1f}}%{COLOR_RESET} "
    f"{COLOR_GRAY}[{COLOR_CYAN}{{bar}}{COLOR_GRAY}]{COLOR_RESET} "
    f"{COLOR_WHITE}{{n_fmt}}{COLOR_GRAY}/{COLOR_MUTED}{{total_fmt}}{COLOR_RESET} "
    f"{COLOR_SEP}|{COLOR_RESET} {COLOR_MUTED}Elapsed:{COLOR_RESET} {COLOR_GREEN}{{elapsed}}{COLOR_RESET} "
    f"{COLOR_SEP}|{COLOR_RESET} {COLOR_MUTED}ETA:{COLOR_RESET} {COLOR_LIME}{{remaining}}{COLOR_RESET} "
    f"{COLOR_SEP}|{COLOR_RESET} {COLOR_YELLOW}{{rate_fmt}}{COLOR_RESET}"
    f"{{postfix}}"
)


# ── Terminal progress ────────────────────────────────────────────────────────
# A progress bar is something you REWRITE IN PLACE. That needs two things which
# do not hold during a render here: a terminal to move the cursor on, and no
# other output interleaved with it.
#
# The run's output goes to Pinokio's captured log, and the swap loop prints its
# own per-frame diagnostics. Every one of those lands in the middle of the bar's
# line and terminates it, so what should have been ONE line being redrawn became
# one 451-character line per FRAME — measured on a real 48,501-frame render:
# 340 bar lines in the last 671 frames alone, a median of one per frame, burying
# every message actually worth reading.
#
# So when nothing can rewrite a bar, don't draw one. tqdm keeps doing all the
# arithmetic (n, rate, elapsed, and the ETA the web UI reads), but draws to a
# sink, and ChunkedProgress prints one compact line every 500 ms instead.  The
# cadence is wall-clock based, not tied to an arbitrary render/resume chunk: a
# chunk finishing must never turn into a false instantaneous FPS spike.


class _NullStream:
    """Somewhere for tqdm to draw when nobody is watching it draw."""

    def write(self, _s):
        return 0

    def flush(self):
        pass

    def isatty(self):
        return False


def _progress_style() -> str:
    """`auto` (bar on a terminal, chunks otherwise) | `bar` | `chunk`."""
    v = os.environ.get("ROOP_PROGRESS_STYLE", "auto").strip().lower()
    return v if v in ("auto", "bar", "chunk") else "auto"


def _stream_is_terminal() -> bool:
    # Chunk lines are emitted with print(), so stdout is the stream whose
    # behaviour decides whether an in-place rewrite means anything. Checking
    # stderr made auto mode suppress chunks whenever a test runner or launcher
    # attached a terminal only to stderr.
    try:
        return bool(sys.stdout.isatty())
    except Exception as _degrade_error:
        _swallowed("roop/procmgr_runtime.py:1268", _degrade_error, "fallback continued")
        return False


def _progress_every() -> int:
    """Frames per reported chunk."""
    raw = os.environ.get("ROOP_PROGRESS_EVERY")
    if raw is not None:
        try:
            return max(1, int(raw))
        except (TypeError, ValueError):
            pass
    resume_chunk = os.environ.get("ROOP_RESUME_CHUNK")
    if resume_chunk is not None:
        try:
            return max(1, int(resume_chunk))
        except (TypeError, ValueError):
            pass
    return 25


def _progress_max_gap() -> float:
    """Longest silence allowed between lines."""
    try:
        return max(0.0, float(os.environ.get("ROOP_PROGRESS_SECS", "4.0")))
    except (TypeError, ValueError):
        return 4.0


def _progress_rate_window() -> float:
    """Seconds of completions the displayed rate is measured over."""
    try:
        return max(1.0, float(os.environ.get("ROOP_PROGRESS_RATE_WINDOW", "30")))
    except (TypeError, ValueError):
        return 30.0


class ChunkedProgress(tqdm):
    """tqdm with a wall-clock, completion-based throughput display.

    A drop-in replacement: same constructor, same `n`/`format_dict`, so callers
    reading the rate for the web UI are unaffected.  On a real terminal it is
    an ordinary tqdm bar, redrawn at the same 500 ms cadence as captured logs.
    """

    DISPLAY_INTERVAL_SECONDS = 0.5
    RATE_WINDOW_SECONDS = _progress_rate_window()
    # The ETA divides by the stage average once the stage has run this long;
    # before that the average is mostly warm-up and the window rate is better.
    AVERAGE_FOR_ETA_AFTER_SECONDS = 60.0

    # WHY 30 s AND NO EMA, 2026-09-29: the old 3 s window + EMA(0.15) sampled
    # every 500 ms read 20.8 -> 30.3 frames/s within one minute of a render
    # whose frame counter said 24.5 over that minute, and 14.5 -> 16.4 against a
    # measured 16.2. Per-frame cost swings with the face count (0, 1 or 2 faces
    # per frame) and the stabilized path finishes frames in 24-frame blocks, so
    # 3 s holds ~60 frames of content noise. 30 s of completed frames IS the
    # real speed over that half-minute, exactly, with nothing smoothed on top.
    # The stage average is shown beside it: that is the number to plan with.

    # The rate is COMPLETED / ELAPSED over a trailing window, never a mean of
    # per-update instantaneous rates. That distinction is the whole reason this
    # displayed 230 frames/s on a pre-pass whose own bar read 36,950 frames in
    # 14:24 -- 42.8 frames/s -- and quoted "02:17 left" against a real ~12 min.
    #
    # update() used to compute `n / (now - previous_update)` and EMA those. Both
    # stages here feed the bar from a worker POOL, so arrivals are bursty: a
    # batch lands within microseconds, then the loop blocks on the dispatch cap.
    # Each microsecond-apart arrival reports tens of thousands of frames/s, and
    # averaging rates instead of dividing totals lets those dominate (Jensen:
    # E[1/dt] >> 1/E[dt]). Measured against a known-rate synthetic schedule, the
    # old estimator was exact on evenly-spaced arrivals and overstated a bursty
    # 50 f/s as 39,692 f/s -- 795x. The skip path (ROOP_TEMPORAL_STEP > 1), which
    # calls update(1) with no work between calls, measured 1019x.
    #
    # Dividing totals is immune to arrival shape, which is what makes the window
    # correct for a pooled producer and for a chunk finishing all at once alike.

    def __init__(self, *args, writes_in_chunks=False, **kwargs):
        self.writes_in_chunks = writes_in_chunks
        style = _progress_style()
        self._chunked = style == "chunk" or (style == "auto" and not _stream_is_terminal())
        # While a job is live the terminal dashboard (roop/terminal_dashboard.py) paints the pipeline's own bars, so this
        # one keeps all its arithmetic (n, rates, the UI's ETA) and prints nothing: two renderings of one counter would
        # fight for the same lines. Any bar the dashboard does not claim (Upscaling, Interpolating) renders as before.
        from roop import terminal_dashboard as _dashboard
        self._dashboard = _dashboard.claims_bar(kwargs.get("desc"))
        if self._dashboard:
            self._chunked = True
        # Initialize throughput tracker state before super().__init__ because
        # tqdm's constructor immediately calls refresh() -> display() -> format_dict.
        started = time.perf_counter()
        self._last_n = 0
        self._last_t = started
        self._last_rate = None
        self._completion_times = deque([(started, 0)])
        self._ema_rate = None
        self._origin = (started, 0)

        # tqdm otherwise defaults to a 100-ms redraw. Make an interactive
        # terminal and Pinokio's captured log agree on exactly the same cadence.
        self._rate_lock = Lock()
        kwargs["mininterval"] = self.DISPLAY_INTERVAL_SECONDS
        if self._chunked:
            # Draw nowhere. Everything tqdm computes stays available; only the
            # rendering is suppressed, so `set_postfix` and `refresh` calls
            # scattered through the render loops stay harmless no-ops.
            kwargs["file"] = _NullStream()
            kwargs["mininterval"] = float("inf")
        super().__init__(*args, **kwargs)
        self._last_n = int(self.n)
        self._completion_times = deque([(started, int(self.n))])
        # A resumed run starts the bar at a non-zero n; those frames were not
        # rendered by this stage and must not count toward its average.
        self._origin = (started, int(self.n))
        if self._dashboard:
            _dashboard.attach_bar(self)

    @property
    def rolling_rate(self):
        """Frames completed per second, over the trailing RATE_WINDOW_SECONDS."""
        return getattr(self, "_ema_rate", None)

    @property
    def average_rate(self):
        """Frames completed per second since this bar (this stage) started."""
        try:
            t0, n0 = self._origin
            now, n = self._completion_times[-1]
            if now - t0 <= 0.0 or n - n0 <= 0:
                return None
            return (n - n0) / (now - t0)
        except Exception:
            return None

    def eta_rate(self):
        """The rate the remaining frames are divided by: the stage average once
        it is past warm-up (it has seen the most content), else the window."""
        try:
            t0, _ = self._origin
            now, _ = self._completion_times[-1]
            avg = self.average_rate
            if avg and (now - t0) >= self.AVERAGE_FOR_ETA_AFTER_SECONDS:
                return avg
        except Exception:
            pass
        return self.rolling_rate

    @property
    def remaining_seconds(self):
        rate = self.eta_rate()
        if not rate or not self.total or self.n >= self.total:
            return None
        return (self.total - self.n) / rate

    @property
    def format_dict(self):
        """Expose the displayed rate to tqdm, ETA, and existing UI callers."""
        values = super().format_dict
        rate = getattr(self, "_ema_rate", None)
        if rate is not None and rate > 0.0:
            values["rate"] = rate
        return values

    def _record_completion(self, now):
        self._completion_times.append((now, int(self.n)))
        cutoff = now - self.RATE_WINDOW_SECONDS
        while len(self._completion_times) > 1 and self._completion_times[0][0] < cutoff:
            self._completion_times.popleft()

    def _refresh_rate(self):
        """Completed frames / elapsed seconds over the trailing window, as is."""
        if len(self._completion_times) < 2:
            return
        then, previous_n = self._completion_times[0]
        now, current_n = self._completion_times[-1]
        elapsed = now - then
        completed = current_n - previous_n
        if elapsed <= 0.0 or completed <= 0:
            return
        self._ema_rate = completed / elapsed

    def _rate_text(self, rate) -> str:
        unit = self.unit or "it"
        now_txt = f"{rate:.1f} {unit}/s" if rate else f"? {unit}/s"
        avg = self.average_rate
        if avg:
            now_txt += f" (avg {avg:.1f})"
        return now_txt

    # perf_counter, not time(): time() has ~15 ms granularity on Windows, so a
    # chunk that goes by quickly measures as having taken exactly zero seconds
    # and its rate is unreportable. Both uses here are elapsed intervals, which
    # is what a monotonic clock is for.
    def update(self, n=1):
        with self._rate_lock:
            now = time.perf_counter()
            ret = super().update(n)
            self._record_completion(now)
            # Fixed 500 ms heartbeat display interval. The rate is resampled on the
            # same tick in BOTH paths: the bar draws from format_dict, so leaving it
            # to _emit() would have left an interactive terminal on tqdm's own rate.
            if (now - self._last_t) >= self.DISPLAY_INTERVAL_SECONDS or (self.total is not None and self.n >= self.total):
                if self._chunked:
                    self._emit(now)
                else:
                    self._refresh_rate()
                    self._last_t = now
                    if self.total and self.total > 0:
                        pct = (self.n / self.total) * 100.0
                        c = get_progress_color(pct)
                        # Rate and ETA are written in as text rather than left to
                        # tqdm's {rate_fmt}/{remaining}: tqdm would divide the ETA
                        # by the 30 s window, and this one divides by eta_rate().
                        rem = self.remaining_seconds
                        eta_txt = self.format_interval(int(rem)) if rem is not None else "?"
                        rate_txt = self._rate_text(self.rolling_rate)
                        self.bar_format = (
                            f"{COLOR_ACCENT}{{desc}}{COLOR_RESET}: "
                            f"{c}{{percentage:5.1f}}%{COLOR_RESET} "
                            f"{COLOR_GRAY}[{c}{{bar}}{COLOR_GRAY}]{COLOR_RESET} "
                            f"{COLOR_WHITE}{{n_fmt}}{COLOR_GRAY}/{COLOR_MUTED}{{total_fmt}}{COLOR_RESET} "
                            f"{COLOR_SEP}|{COLOR_RESET} {COLOR_MUTED}Elapsed:{COLOR_RESET} {COLOR_GREEN}{{elapsed}}{COLOR_RESET} "
                            f"{COLOR_SEP}|{COLOR_RESET} {COLOR_MUTED}ETA:{COLOR_RESET} {COLOR_LIME}{eta_txt}{COLOR_RESET} "
                            f"{COLOR_SEP}|{COLOR_RESET} {COLOR_YELLOW}{rate_txt}{COLOR_RESET}"
                            f"{{postfix}}"
                        )
                    self.refresh()
            return ret

    def close(self):
        # Always land on a final line, without duplicating an update that already
        # emitted the terminal state at completion.
        if self._chunked and not self.disable and self.n and self.n != self._last_n:
            self._emit(time.perf_counter())
        if getattr(self, "_dashboard", False):
            from roop import terminal_dashboard as _dashboard
            _dashboard.detach_bar(self)
        return super().close()

    def _emit(self, now):
        self._refresh_rate()
        rate = self.rolling_rate
        if not rate:
            elapsed = self.format_dict.get("elapsed") or 0
            rate = (self.n / elapsed) if elapsed > 0 else None
        self._last_n = self.n
        self._last_t = now
        self._last_rate = rate          # what the web UI's ETA must divide by
        if getattr(self, "_dashboard", False):
            return                      # the dashboard prints this bar; the rate above is still what the UI divides by
        try:
            print(self._progress_line(rate), flush=True)
        except Exception as _degrade_error:
            _swallowed("roop/procmgr_runtime.py:1429", _degrade_error, "fallback continued")
            pass

    def _progress_line(self, rate=None) -> str:
        d = self.format_dict
        n = int(d.get("n") or 0)
        total = int(d.get("total") or 0)
        rate = rate or 0
        elapsed = d.get("elapsed") or 0
        unit = self.unit or "it"

        head = self.desc or 'Progress'
        bits = []
        if total:
            pct = (n / total * 100) if total > 0 else 0.0
            pct_color = get_progress_color(pct)
            bits.append(f"{pct_color}{pct:5.1f}%{COLOR_RESET}")
            bits.append(f"{COLOR_WHITE}{n:,}{COLOR_GRAY}/{COLOR_MUTED}{total:,} {unit}{COLOR_RESET}")
        else:
            bits.append(f"{COLOR_WHITE}{n:,} {unit}{COLOR_RESET}")

        if rate:
            bits.append(f"{COLOR_YELLOW}{self._rate_text(rate)}{COLOR_RESET}")
        bits.append(f"{COLOR_MUTED}Elapsed:{COLOR_RESET} {COLOR_GREEN}{self.format_interval(int(elapsed))}{COLOR_RESET}")
        eta_rate = self.eta_rate() or rate
        if eta_rate and total and total > n:
            rem_s = int((total - n) / eta_rate)
            bits.append(f"{COLOR_MUTED}ETA:{COLOR_RESET} {COLOR_LIME}{self.format_interval(rem_s)}{COLOR_RESET}")
            try:
                finish_t = time.localtime(time.time() + rem_s)
                bits.append(f"{COLOR_MUTED}Finish:~{COLOR_CYAN}{time.strftime('%I:%M %p', finish_t)}{COLOR_RESET}")
            except Exception:
                pass
        if self.postfix:
            bits.append(str(self.postfix))
        return f"{COLOR_ACCENT}{head}{COLOR_RESET}  {COLOR_SEP}|{COLOR_RESET}  " + f"  {COLOR_SEP}·{COLOR_RESET}  ".join(bits)


# ── The terminal's ETA, shared with the web UI ───────────────────────────────
# The web UI used to estimate "time left" itself, as
# elapsed * (1 - fraction) / fraction. That is only right if the whole run has
# been going at the rate the finished part went at — and it has not: a run
# spends minutes on model loads, TensorRT engine builds and the temporal
# pre-pass before the swap loop starts, and every one of those seconds is
# charged against a frame counter that was still at zero. Observed on a real
# run: 12m47s elapsed, 7,233 of 44,755 frames, 22.5 fps. The bar says 37,522
# frames / 22.5 = 28 minutes left. The old formula said 66, because ~7 of those
# 12 minutes were setup it silently assumed would keep recurring.
#
# So the UI no longer estimates. The bar publishes the number it is displaying
# and the UI shows that, which is the only way for the two to agree by
# construction rather than by coincidence.
_eta_state = {"seconds": None, "t": 0.0}


def _bar_eta_seconds(bar):
    """Seconds remaining as the TERMINAL is currently rendering them, or None.

    Two display paths, two answers, and this has to give whichever one is on
    screen (see ChunkedProgress):

      * chunked — the printed line divides by that chunk's own rate, so reuse
        the rate the last chunk printed. Between chunks the count keeps falling
        against that rate, so the UI counts down smoothly and lands exactly on
        the terminal's figure each time a new chunk prints.
      * bar — mirror tqdm.format_meter: the smoothed rate from format_dict,
        falling back to the lifetime average exactly as tqdm does when the EMA
        has nothing in it yet.
    """
    try:
        d = bar.format_dict
        n = int(d.get("n") or 0)
        total = int(d.get("total") or 0)
        if not total or n >= total:
            return None
        eta_rate = getattr(bar, "eta_rate", None)
        rate = eta_rate() if callable(eta_rate) else getattr(bar, "rolling_rate", None)
        if not rate:
            rate = (getattr(bar, "_last_rate", None) if getattr(bar, "_chunked", False)
                    else d.get("rate"))
        if not rate:
            elapsed = d.get("elapsed") or 0
            rate = (n / elapsed) if (elapsed > 0 and n > 0) else None
        if not rate:
            return None
        return (total - n) / rate
    except Exception as _degrade_error:
        _swallowed("roop/procmgr_runtime.py:1505", _degrade_error, "fallback continued")
        return None                     # an ETA must never break a render


def publish_eta(bar):
    """Offer the current bar's remaining time to the web UI. Called per frame,
    so it does no work beyond the arithmetic above."""
    now_rate = getattr(bar, "rolling_rate", None)
    avg_rate = getattr(bar, "average_rate", None)
    if now_rate or avg_rate:
        _rate_state.update({"now": now_rate, "avg": avg_rate, "t": time.time()})
    secs = _bar_eta_seconds(bar)
    if secs is None:
        return
    _eta_state["seconds"] = secs
    _eta_state["t"] = time.time()


# The same two rates the terminal prints (30 s window, stage average), for the
# web UI's telemetry. Without this the UI divided frames by time since the JOB
# started, which charges the whole face-analysis pre-pass (22 min on a 79k-frame
# clip) against the render's frame counter and read ~10 fps against a real 17.
_rate_state = {"now": None, "avg": None, "t": 0.0}


def rate_snapshot(max_age=15.0):
    """(window_rate, stage_average) the bar last published, or None if stale."""
    if (time.time() - _rate_state["t"]) > max_age:
        return None
    return _rate_state["now"], _rate_state["avg"]


def reset_eta():
    _eta_state.update({"seconds": None, "t": 0.0})
    _rate_state.update({"now": None, "avg": None, "t": 0.0})


def eta_seconds(max_age=15.0):
    """The published ETA, or None if no bar has reported recently.

    Stale values are dropped rather than shown: between stages (encoding,
    muxing) nothing is updating a frame counter, and an ETA frozen at whatever
    the last stage happened to be saying is worse than none — the UI falls back
    to its own estimate, which at least still moves.
    """
    secs = _eta_state["seconds"]
    if secs is None or (time.time() - _eta_state["t"]) > max_age:
        return None
    return secs


def bar_write(msg):
    """print() that will not corrupt an active progress bar.

    tqdm draws by rewriting the current line, so a bare print() lands in the
    middle of it and terminates it — which is exactly how one rewritten bar
    turned into a line per frame. tqdm.write() clears the bar, prints, and
    redraws it.

    Swallows everything. run.py puts stdout into UTF-8, but if that ever fails
    the console is left on the Windows ANSI codepage, where a single ✓ in a
    status line raises UnicodeEncodeError — and a diagnostic has no business
    killing an hour-long render, so unprintable characters degrade instead."""
    text = str(msg)
    try:
        tqdm.write(text)
        return
    except Exception as _degrade_error:
        _swallowed("roop/procmgr_runtime.py:1553", _degrade_error, "fallback continued")
        pass
    try:
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        print(text.encode(enc, "replace").decode(enc, "replace"), flush=True)
    except Exception as _degrade_error:
        _swallowed("roop/procmgr_runtime.py:1558", _degrade_error, "fallback continued")
        pass


def wait_while_paused():
    """Block at the next safe checkpoint until the run is resumed.

    ``roop.globals.pause`` remains a compatibility input for the legacy test
    watcher and older callers; the controller supplies the acknowledged state
    and condition-based wake-up for API pause/resume.
    """
    if getattr(roop.globals, 'pause', False) and not pause_controller.snapshot()["requested"]:
        pause_controller.request()
    pause_controller.checkpoint(lambda: bool(getattr(roop.globals, 'processing', False)))

