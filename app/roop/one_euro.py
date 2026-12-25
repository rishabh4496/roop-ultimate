"""One Euro filter for temporal smoothing of face keypoints across video frames.

The One Euro filter (Casiez et al., 2012) is an adaptive low-pass filter: it
smooths heavily when the signal is slow/still (kills detector jitter) and lightly
when the signal moves fast (avoids lag), so it beats a fixed-alpha EMA's single
jitter-vs-lag tradeoff.

Time `t` here is a monotonically increasing per-frame index (dt = 1 frame), so
`min_cutoff` / `beta` are expressed in per-frame units.
"""
import math
import os
from collections import defaultdict, deque
import numpy as np


def _env_float(name, default):
    """Numeric environment override that can never break startup.

    A malformed value falls back to the calibrated default rather than raising
    out of a constructor that runs on the render path.
    """
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return float(default)
    try:
        return float(raw)
    except (TypeError, ValueError):
        return float(default)


def _alpha(t_e, cutoff):
    r = 2.0 * math.pi * cutoff * t_e
    return r / (r + 1.0)


class StreamingStabilizationHistory:
    """Bounded, ordered history shared by the streaming stabilization path.

    The filters retain the full-resolution previous value they need to smooth;
    this object records the compact causal context that defines that state:
    landmarks, crop affine matrices, and decimated mask weights.  It also owns
    hard-cut detection so none of those values can bleed into a new shot.
    """

    # ── Why the cut rule is adaptive and not a single number ──────────────
    # The original gate was a bare `mean|diff| >= 0.32` on a 64px luma
    # thumbnail. 0.32 is an enormous difference for that statistic: it is
    # roughly a third of full swing averaged over the WHOLE frame, which in
    # practice only a cut between near-black and near-white produces. That is
    # exactly what the unit test fed it (a black frame then a white one), so
    # the constant passed its test and then never fired again.
    #
    # Measured on the clip this was found on (a 428s, 12840-frame music video
    # that is visibly a montage, tools/cut_threshold_probe.py):
    #
    #     p50 0.0042   p95 0.0482   p99 0.0793   p99.9 0.1616   max 0.2002
    #
    # The LARGEST adjacent-frame difference in the entire clip is 0.2002, so
    # the shipped gate fired on 0 of 12839 pairs. Both consumers of the signal
    # were therefore dead code on this footage: the swap phase never reset its
    # kps/enhancer/mask stabilisers at a shot change, and the tracking pre-pass
    # never learned a shot had changed at all.
    #
    # No fixed number fixes this properly, because the statistic is not
    # scale-free: a high-contrast action clip and a soft-graded interior have
    # different baselines, and a cut is defined relative to how much the
    # picture normally moves. So the rule is BOTH:
    #
    #   * an absolute floor, so grain/exposure ripple in a locked-off shot can
    #     never be called a cut however quiet that shot is, and
    #   * a multiple of the RECENT MEDIAN difference, which is what makes it
    #     mean the same thing on any content.
    #
    # Calibrated against the same probe. floor=0.045 sits just under the clip's
    # p95 and well above its p75; k=6 against a rolling median found 124 cuts
    # (17.4/min, mean shot 3.4s) which matches the actual edit rate of the
    # footage. Loosening to floor=0.030/k=4 finds 272 (38/min) and starts
    # splitting on camera shake; tightening to 0.060/k=8 finds 67 and misses
    # cuts between similar-looking shots. The median is taken over a short
    # trailing window so the reference tracks the current shot rather than the
    # whole clip.
    #
    # ROOP_CUT_FLOOR / ROOP_CUT_RATIO override both; ROOP_CUT_FLOOR=1.0
    # restores the effectively-never-fires behaviour if a regression is ever
    # traced here.
    CUT_FLOOR = 0.045
    CUT_RATIO = 6.0
    CUT_WINDOW = 61

    # Frames after a cut during which another cut is not reported. A shot
    # change is one event; its settling frames are not more of them.
    CUT_REFRACTORY = 3

    # The bar before any baseline exists (the first frames of a clip). Set at
    # the reference clip's p99.9 (0.1616): high enough that ordinary motion
    # cannot reach it, low enough that a genuine opening cut still does.
    CUT_COLD_START = 0.16

    # Differences needed before the ratio test is trusted. Short enough that a
    # new shot is judged on its own terms within a few frames, long enough that
    # the median is not one or two unsettled readings.
    CUT_MIN_BASELINE = 8

    def __init__(self, capacity=32, cut_threshold=None,
                 cut_floor=None, cut_ratio=None):
        self.capacity = max(4, int(capacity))
        # Kept for callers (and tests) that pin an explicit absolute gate. When
        # given it is used as the floor AND disables the adaptive term, which is
        # the old single-number behaviour exactly.
        self.cut_threshold = None if cut_threshold is None else float(cut_threshold)
        self.cut_floor = float(
            _env_float('ROOP_CUT_FLOOR',
                       self.CUT_FLOOR if cut_floor is None else cut_floor))
        self.cut_ratio = float(
            _env_float('ROOP_CUT_RATIO',
                       self.CUT_RATIO if cut_ratio is None else cut_ratio))
        self.frames = deque(maxlen=self.capacity)
        self.landmarks = defaultdict(lambda: deque(maxlen=self.capacity))
        self.affines = defaultdict(lambda: deque(maxlen=self.capacity))
        self.mask_weights = defaultdict(lambda: deque(maxlen=self.capacity))
        self._scene_signature = None
        # Trailing window of recent frame-to-frame differences. Only the
        # differences are kept (a float each), never the frames.
        self._diffs = deque(maxlen=self.CUT_WINDOW)
        # Frames observed since the last cut, for the refractory guard. Starts
        # large so the first frames of a clip are not treated as post-cut.
        self._since_cut = 1 << 30
        self.scene_cuts = 0

    @staticmethod
    def _signature(frame):
        """Small luma thumbnail; no full frame is retained by the FIFO."""
        arr = np.asarray(frame)
        if arr.ndim != 3 or arr.shape[2] < 3:
            return None
        stride = max(1, int(max(arr.shape[:2]) / 64))
        sample = arr[::stride, ::stride, :3].astype(np.float32)
        return (0.114 * sample[:, :, 0] + 0.587 * sample[:, :, 1] +
                0.299 * sample[:, :, 2]) / 255.0

    def observe_frame(self, frame, t):
        """Append the linear frame observation and return ``True`` on a cut."""
        signature = self._signature(frame)
        if signature is None:
            return False
        previous = self._scene_signature
        cut = False
        diff = None
        if previous is not None:
            # A deterministic resize-free comparison: adjacent signatures have
            # the same source dimensions for one stream. Resolution changes are
            # a cut by definition.
            if previous.shape != signature.shape:
                cut = True
            else:
                diff = float(np.mean(np.abs(signature - previous)))
                cut = self._is_cut(diff)
        if cut:
            self.frames.clear()
            self.landmarks.clear()
            self.affines.clear()
            self.mask_weights.clear()
            self.scene_cuts += 1
            # A new shot measures its OWN baseline. Keeping the previous
            # shot's differences here is what made a lively shot following a
            # quiet one report a second cut a few frames in: the median was
            # still describing the quiet shot, so ordinary movement in the new
            # one sat far above `ratio * baseline`. The window is therefore
            # emptied, and `_is_cut` covers the interval where it is refilling
            # with an absolute bar instead of a ratio (see CUT_COLD_START) —
            # which is also what stops the cascade that simply clearing it
            # caused on its own.
            self._diffs.clear()
            self._since_cut = 0
        elif diff is not None:
            self._since_cut += 1
            self._diffs.append(diff)
        self._scene_signature = signature
        self.frames.append((int(t), float(signature.mean()), float(signature.std())))
        return cut

    def _is_cut(self, diff):
        """Absolute floor AND (unless pinned) a multiple of the recent median.

        Below the floor is never a cut, whatever the local baseline: that is
        what stops a perfectly still locked-off shot, whose median difference is
        near zero, from calling its own sensor noise a scene change.
        """
        if diff < self.cut_floor:
            return False
        if self.cut_threshold is not None:
            # Explicit absolute gate requested by the caller.
            return diff >= self.cut_threshold
        if self.cut_ratio <= 0:
            return True
        # A real cut is followed by a settling frame or two (the new shot's
        # first inter-frame difference is often large as well: motion blur
        # resolving, a fade completing, rolling shutter). Reporting those as
        # further cuts would reset the stabilisers again mid-shot, which is the
        # flicker this whole mechanism exists to prevent. One shot change is
        # enough; suppress immediate repeats.
        if self._since_cut < self.CUT_REFRACTORY:
            return False
        if len(self._diffs) < self.CUT_MIN_BASELINE:
            # No baseline for THIS shot yet — the clip has just started, or a
            # cut has just emptied the window. A ratio test is meaningless
            # here, and the floor alone is a motion threshold rather than a cut
            # threshold, so neither can be used. Fall back to a deliberately
            # high absolute bar: high enough that ordinary movement in an
            # unsettled new shot cannot reach it, low enough that a genuine
            # second cut arriving before the baseline is rebuilt is still seen.
            return diff >= self.CUT_COLD_START
        baseline = float(np.median(np.fromiter(self._diffs, dtype=np.float64)))
        return diff >= self.cut_ratio * max(baseline, 1e-4)

    def record_landmarks(self, track_id, kps, t):
        if kps is not None:
            self.landmarks[track_id].append((int(t), np.asarray(kps, np.float32).copy()))

    def record_affine(self, track_id, matrix, t):
        if matrix is not None:
            self.affines[track_id].append((int(t), np.asarray(matrix, np.float32).reshape(2, 3).copy()))

    def record_mask(self, track_id, mask, t):
        if mask is None:
            return
        value = np.asarray(mask, np.float32)
        stride = max(1, int(max(value.shape[:2]) / 32))
        self.mask_weights[track_id].append((int(t), value[::stride, ::stride].copy()))


# Warm-up frames needed before a filter's seed stops showing in its output.
#
# Parallel stabilization splits a clip into contiguous blocks and gives each
# block its own filter, seeded from the first frame it sees rather than from the
# true history. Every one of these filters is an EMA
# (`out = a*x + (1-a)*prev`), so that wrong seed decays geometrically: after W
# frames its weight is exactly (1-a)^W. Priming each block with W frames it then
# discards is what makes a block boundary seam-free — and W is not a taste
# parameter, it is fixed by `a` and the error you are willing to leave behind.
#
# A single hardcoded W cannot be right for every setting: `a` is derived from
# the smoothing strength the user chose, and it varies enormously.
#
#     strength   a       (1-a)^4    W for <=1%
#       0.00     0.725     0.57%        4
#       0.50     0.580     3.10%        6
#       0.75     0.430    10.57%        9
#       1.00     0.112    62.28%       39
#
# So the old fixed WU=4 was right only at the weak end and left 62% of the seed
# error at the strong end — a visible step at every block boundary, in the
# configuration that asked for the MOST smoothing.
_MAX_WARMUP = 240


def ema_warmup_frames(alpha, eps=0.01):
    """Frames for an EMA with factor `alpha` to forget its seed to <= `eps`.

    Solves (1-alpha)^W <= eps. Capped: alpha near 0 is a filter that effectively
    never forgets, and no finite warm-up fixes it — the caller must fall back to
    sequential rather than pretend.
    """
    a = float(alpha)
    if a >= 1.0:
        return 0            # no memory: the seed is gone after one frame
    if a <= 0.0:
        return _MAX_WARMUP  # never forgets
    return min(_MAX_WARMUP, max(1, math.ceil(math.log(eps) / math.log(1.0 - a))))


class OneEuroFilter:
    """Adaptive low-pass filter over an arbitrary-shaped numpy signal (elementwise)."""

    def __init__(self, min_cutoff=0.05, beta=0.02, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    def __call__(self, x, t):
        x = np.asarray(x, dtype=np.float64)
        if self.x_prev is None:
            self.x_prev = x
            self.dx_prev = np.zeros_like(x)
            self.t_prev = t
            return x
        t_e = t - self.t_prev
        if t_e <= 0:
            t_e = 1.0
        a_d = _alpha(t_e, self.d_cutoff)
        dx = (x - self.x_prev) / t_e
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = _alpha(t_e, cutoff)          # per-element adaptive smoothing factor
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        return x_hat


class KpsStabilizer:
    """Smooths face 5-point keypoints across frames, with nearest-centroid
    tracking so each face in a multi-face scene keeps its own filter."""

    def __init__(self, min_cutoff=0.05, beta=0.02, max_missing=8, match_scale=0.6):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.max_missing = int(max_missing)   # drop a track unseen for this many frames
        self.match_scale = float(match_scale)  # match radius as a fraction of face size
        self.tracks = []                       # [{filter, centroid, last_t}]

    def warmup_frames(self, eps=0.01):
        """Warm-up for parallel stabilization. `beta` only ever RAISES the cutoff
        on motion, which speeds convergence, so the still case (cutoff =
        min_cutoff) is the worst case and the one to size for."""
        return ema_warmup_frames(_alpha(1.0, self.min_cutoff), eps)

    def reset(self):
        self.tracks = []

    def apply(self, kps, t):
        """Return temporally-smoothed (5,2) keypoints for the face at frame `t`."""
        kps = np.asarray(kps, dtype=np.float64)
        if kps.shape != (5, 2):
            return kps.astype(np.float32)
        centroid = kps.mean(axis=0)
        size = max(float(np.ptp(kps[:, 0])), float(np.ptp(kps[:, 1])), 1.0)

        best, best_d = None, float('inf')
        for tr in self.tracks:
            d = float(np.linalg.norm(tr['centroid'] - centroid))
            if d < best_d:
                best_d, best = d, tr

        if best is not None and best_d <= self.match_scale * size and (t - best['last_t']) <= self.max_missing:
            tr = best
        else:
            tr = {'filter': OneEuroFilter(self.min_cutoff, self.beta), 'centroid': centroid, 'last_t': t}
            self.tracks.append(tr)

        smoothed = tr['filter'](kps, t)
        tr['centroid'] = smoothed.mean(axis=0)
        tr['last_t'] = t
        # prune stale tracks
        self.tracks = [x for x in self.tracks if (t - x['last_t']) <= self.max_missing]
        return smoothed.astype(np.float32)


class _KalmanCV:
    """Constant-velocity Kalman filter over N independent coordinates, vectorised.

    State per coordinate is (position, velocity) in PIXELS; the 2x2 covariance is kept as
    its three distinct entries. The measurement noise `R` and process noise `q` are passed
    per step because they scale with the face (the state must not: dividing absolute
    coordinates by a fluctuating face size injects exactly the jitter being removed).
    Process noise is raised by `boost` on the coordinates whose innovation exceeds `gate`
    measurement sigmas, so a head turn is followed at once and a still head is smoothed hard.
    """

    __slots__ = ('gate', 'boost', 'x', 'v', 'p00', 'p01', 'p11')

    def __init__(self, z, R, vel_var, gate, boost):
        self.gate, self.boost = gate, boost
        self.x = np.array(z, dtype=np.float64)
        self.v = np.zeros_like(self.x)
        self.p00 = np.full_like(self.x, R)
        self.p01 = np.zeros_like(self.x)
        self.p11 = np.full_like(self.x, vel_var)

    def coast(self, frames):
        self.x = self.x + self.v * frames

    def step(self, z, R, q):
        xp = self.x + self.v
        innov = z - xp
        qk = q * np.where(np.abs(innov) > self.gate * math.sqrt(R), self.boost, 1.0)
        p00 = self.p00 + 2.0 * self.p01 + self.p11 + 0.25 * qk
        p01 = self.p01 + self.p11 + 0.5 * qk
        p11 = self.p11 + qk
        s = p00 + R
        k0, k1 = p00 / s, p01 / s
        self.x = xp + k0 * innov
        self.v = self.v + k1 * innov
        self.p00 = (1.0 - k0) * p00
        self.p01 = (1.0 - k0) * p01
        self.p11 = p11 - k1 * p01
        return self.x


class KalmanKpsStabilizer:
    """Constant-velocity Kalman smoothing of the 5-point keypoints (`stabilize_method: kalman`).

    A drop-in for `KpsStabilizer` (same `apply` / `reset` / `warmup_frames`, same
    nearest-centroid track matching). One Euro's speed estimate is a differentiated,
    barely filtered signal, so detector noise itself opens the filter on a still head:
    measured on a static face rendered with sensor noise through x264 (detector sigma
    0.52 px), the shipped One Euro (0.1 / 0.1) removes 51% of the >2 Hz jitter (58% above
    4 Hz) at half a frame of lag, and no min_cutoff / beta / d_cutoff within its range
    reaches 80% without a frame of lag and a head-turn error 2-3x larger. This filter
    removes 77% / 81% with no measurable lag and a lower overall tracking error against
    the known motion (1.01 px against 1.13 px for One Euro, raw 0.90 px).

    Units are the face's own size (an EMA of the keypoint extent), so the defaults hold
    at any resolution. Defaults come from that one static-face / known-motion clip
    (innovation gate 4 sigma, process noise x1e4 on a gated coordinate). It is NOT the
    default method: on real conversational footage (heads that move, mouths that talk,
    so there is genuine >4 Hz keypoint motion) it measured no better than One Euro
    (6-10% of the >4 Hz band removed against 6-18%), because there the band is not
    detector noise. It is offered, not chosen for you.
    """

    # Measured detector noise on a static 266 px face: 0.52 px = 0.00195 of its size.
    NOISE_REL = 0.00195
    # Process noise for an un-gated coordinate: 3e-4 px^2 on that 266 px face, relative.
    Q_REL = 3e-4 / (266.3 ** 2)
    GATE = 4.0
    BOOST = 1e4
    # Initial velocity uncertainty (~1 px/frame on that face); only the seed transient.
    VEL_REL = 0.004

    def __init__(self, noise_rel=None, q_rel=None, gate=None, boost=None,
                 max_missing=8, match_scale=0.6):
        self.noise_rel = float(self.NOISE_REL if noise_rel is None else noise_rel)
        self.q_rel = float(self.Q_REL if q_rel is None else q_rel)
        self.gate = float(self.GATE if gate is None else gate)
        self.boost = float(self.BOOST if boost is None else boost)
        self.max_missing = int(max_missing)
        self.match_scale = float(match_scale)
        self.tracks = []        # [{kf, scale, centroid, last_t}]

    def warmup_frames(self, eps=0.01):
        """Frames for the filter to forget its seed to <= `eps`: the slowest closed-loop
        pole of the steady-state, un-gated filter (the still case is the worst case)."""
        R, q = self.noise_rel ** 2, self.q_rel
        p = np.array([[R, 0.0], [0.0, 1e-3]])
        F = np.array([[1.0, 1.0], [0.0, 1.0]])
        Q = q * np.array([[0.25, 0.5], [0.5, 1.0]])
        for _ in range(2000):
            pp = F @ p @ F.T + Q
            k = pp[:, 0] / (pp[0, 0] + R)
            p = (np.eye(2) - np.outer(k, [1.0, 0.0])) @ pp
        pp = F @ p @ F.T + Q
        k = pp[:, 0] / (pp[0, 0] + R)
        rho = float(np.max(np.abs(np.linalg.eigvals((np.eye(2) - np.outer(k, [1.0, 0.0])) @ F))))
        return ema_warmup_frames(1.0 - rho, eps)

    def reset(self):
        self.tracks = []

    def apply(self, kps, t):
        """Return temporally-smoothed (5,2) keypoints for the face at frame `t`."""
        kps = np.asarray(kps, dtype=np.float64)
        if kps.shape != (5, 2):
            return kps.astype(np.float32)
        centroid = kps.mean(axis=0)
        size = max(float(np.ptp(kps[:, 0])), float(np.ptp(kps[:, 1])), 1.0)

        best, best_d = None, float('inf')
        for tr in self.tracks:
            d = float(np.linalg.norm(tr['centroid'] - centroid))
            if d < best_d:
                best_d, best = d, tr

        if best is not None and best_d <= self.match_scale * size and (t - best['last_t']) <= self.max_missing:
            tr = best
            tr['scale'] = 0.9 * tr['scale'] + 0.1 * size
            missed = int(t - tr['last_t']) - 1
            if missed > 0:                           # coast through dropped frames
                tr['kf'].coast(missed)
            sc = tr['scale']
            smoothed = tr['kf'].step(kps.reshape(10), (self.noise_rel * sc) ** 2, self.q_rel * sc * sc)
        else:
            tr = {'kf': _KalmanCV(kps.reshape(10), (self.noise_rel * size) ** 2,
                                  (self.VEL_REL * size) ** 2, self.gate, self.boost),
                  'scale': size, 'centroid': centroid, 'last_t': t}
            self.tracks.append(tr)
            smoothed = kps.reshape(10)
        smoothed = smoothed.reshape(5, 2)
        tr['centroid'] = smoothed.mean(axis=0)
        tr['last_t'] = t
        self.tracks = [x for x in self.tracks if (t - x['last_t']) <= self.max_missing]
        return smoothed.astype(np.float32)


class EmaKpsStabilizer:
    """Smooths face 5-point keypoints across frames using an Exponential Moving Average (EMA)."""

    def __init__(self, alpha=0.3, max_missing=8, match_scale=0.6):
        self.alpha = float(alpha)
        self.max_missing = int(max_missing)
        self.match_scale = float(match_scale)
        self.tracks = []

    def warmup_frames(self, eps=0.01):
        """Warm-up for parallel stabilization — a plain fixed-alpha EMA."""
        return ema_warmup_frames(self.alpha, eps)

    def reset(self):
        self.tracks = []

    def apply(self, kps, t):
        kps = np.asarray(kps, dtype=np.float64)
        if kps.shape != (5, 2):
            return kps.astype(np.float32)
        centroid = kps.mean(axis=0)
        size = max(float(np.ptp(kps[:, 0])), float(np.ptp(kps[:, 1])), 1.0)

        best, best_d = None, float('inf')
        for tr in self.tracks:
            d = float(np.linalg.norm(tr['centroid'] - centroid))
            if d < best_d:
                best_d, best = d, tr

        if best is not None and best_d <= self.match_scale * size and (t - best['last_t']) <= self.max_missing:
            tr = best
            smoothed = self.alpha * kps + (1.0 - self.alpha) * tr['prev']
            tr['prev'] = smoothed
        else:
            tr = {'prev': kps, 'centroid': centroid, 'last_t': t}
            self.tracks.append(tr)
            smoothed = kps

        tr['centroid'] = smoothed.mean(axis=0)
        tr['last_t'] = t
        self.tracks = [x for x in self.tracks if (t - x['last_t']) <= self.max_missing]
        return smoothed.astype(np.float32)


class EnhancerStabilizer:
    """Reduces per-frame enhancer texture flicker (GFPGAN/GPEN/Codeformer shimmer)
    by temporally blending the *aligned* enhanced crop with a motion-adaptive
    blend factor (One Euro logic, but the speed is a single scalar — head motion —
    applied uniformly to the whole crop, NOT per-pixel: a per-pixel derivative
    would treat the flicker itself as "motion" and refuse to smooth it).

    Blend hard when the face is still → kills flicker; pass the current frame
    through on fast motion → avoids ghosting. Per-face tracking by kps centroid.

    Structure release (profile ghost audit, 2026-12-06). The scalar motion term
    is the kps CENTROID step, which a head turning in place does not move: on
    a turn into profile the filter sat near its floor and a third of each
    output face was the face from three frames earlier, which showed as a
    second nose edge and a smeared lip line. The 5 keypoints cannot see that
    turn either (at full profile their shape change is the size of frontal
    jitter). So the release is read from the crop itself. The
    current crop and the stored history are compared at a coarse scale
    (`release_size` px, Gaussian `release_sigma`), where the restorer's
    pore/lash shimmer has averaged out and what remains is structure: a
    nose edge, a lip line, a jaw that moved. Where that difference exceeds
    `release_floor` (fraction of full scale) the blend factor rises
    toward 1 over `release_knee`, PER REGION. The cheek keeps its smoothing
    while the moved silhouette takes the current frame. A frame where nothing
    crosses the floor is blended with the scalar alpha exactly as before.
    `release_knee <= 0` switches it off.

    Crop-space motion (same audit). At profile the 5-point alignment wobbles:
    the aligned crop drifts ~1.4 px a frame (median, s7 at |yaw| 75+; 0.6 px
    frontal) while the head's centroid in the frame stays put, so the centroid
    term reads "still" and the filter averaged ~5 misregistered crops. Strands
    and skin smeared, and speckles appeared at the silhouette. The crop's own
    motion is therefore measured too: the sub-pixel phase-correlation shift
    between consecutive INPUT crops (grey, `shift_size` px; 0.02 px on
    shimmer-only frames, within 10% on a real 1.5 px shift). Above
    `shift_floor_px` it raises the cutoff by `shift_beta` per crop pixel.
    Warping the history instead was tried and rejected: one global shift lined
    up the hair and moved the face further off, and DIS flow returned ~15 px of
    noise on flat skin. Texture shimmer during motion is left to the
    flow-gated HF texture stabiliser. `shift_beta <= 0` switches it off.
    """

    def __init__(self, strength=0.5, max_missing=8, match_scale=0.6, motion_beta=8.0,
                 release_floor=0.01, release_knee=0.02, release_sigma=1.5, release_size=64,
                 shift_size=256, shift_floor_px=0.3, shift_beta=0.4, stats=None,
                 freq_split=False):
        self.strength = float(min(max(strength, 0.0), 1.0))
        # strength 0 → light (base_cutoff 0.42), strength 1 → heavy (0.02)
        self.base_cutoff = 0.4 * (1.0 - self.strength) + 0.02
        # Stage 4 frequency split (UltraMax default; ProcessMgr decides). The
        # blend factor computed below -- motion, crop-wobble backoff, keyframe
        # refresh, structure release -- is unchanged; only what it is applied to
        # changes: the LOW band (illumination / shape, sigma 3.2 px) is averaged
        # and the current frame's HIGH band (pores, lashes) passes through, so the
        # smoothing no longer softens texture. One instance per stabiliser, so the
        # per-block instances of the parallel path keep independent state.
        self._freq = None
        self._freq_seq = 0
        if freq_split:
            from roop.processors.ultramax_realism import FrequencySplitEnhancerStabiliser
            # Its EMA alpha = this filter's steady (still-face) alpha, so
            # wobble_backoff = 1 reproduces the scalar blend exactly and the
            # warm-up derivation (warmup_frames) still holds.
            self._freq = FrequencySplitEnhancerStabiliser(
                alpha=max(0.15, _alpha(1.0, self.base_cutoff)))
        self.motion_beta = float(motion_beta)
        self.max_missing = int(max_missing)
        self.match_scale = float(match_scale)
        self.release_floor = float(release_floor)
        self.release_knee = float(release_knee)
        self.release_sigma = float(release_sigma)
        self.release_size = int(release_size)
        self.shift_size = int(shift_size)
        self.shift_floor_px = float(shift_floor_px)
        self.shift_beta = float(shift_beta)
        self._window = None
        # Shared across the per-block instances the parallel path builds, so the
        # end-of-run line counts the whole render (see summary_line).
        self.release_stats = stats if stats is not None else {}
        for k in ('frames', 'released', 'shifted', 'freq_split'):
            self.release_stats.setdefault(k, 0)
        self.tracks = []   # [{prev(float32 crop), centroid, last_t}]
        self._last = None  # the track of the latest apply(), for hide()

    def summary_line(self):
        st = self.release_stats
        n = st['frames']
        if n == 0:
            return ('[Stabilize] enhancer stabiliser: no matched face reached the blend; '
                    'it had no effect on this run')
        line = ('[Stabilize] enhancer stabiliser: %d blends, crop motion backed off %d (%.1f%%), '
                'structure released on %d (%.1f%%)'
                % (n, st['shifted'], 100.0 * st['shifted'] / n,
                   st['released'], 100.0 * st['released'] / n))
        if st.get('freq_split', 0):
            line += '; low band only (frequency split) on %d' % st['freq_split']
        return line

    def _freq_blend(self, current, tr, a, a_map):
        """The frequency-split form of `a * current + (1 - a) * previous`.

        wobble_backoff carries the whole backoff signal: eff_alpha =
        1 - (1 - alpha_fs) * w, so w = (1 - a) / (1 - alpha_fs) gives eff_alpha =
        a exactly (a >= alpha_fs always: it is floored at the steady alpha). 1.0
        = still face, full smoothing; 0.0 = severe crop wobble, no lag. The
        structure-release map goes in as a per-region weight on the low band."""
        fs = self._freq
        w = 0.0 if fs.alpha >= 1.0 else (1.0 - a) / (1.0 - fs.alpha)
        w = min(max(w, 0.0), 1.0)
        amap = a_map if isinstance(a_map, np.ndarray) else None
        out = fs.update_numpy(current, tr['fs_key'], wobble_backoff=w,
                              alpha_map=amap, max_value=255.0)
        self.release_stats['freq_split'] += 1
        return out

    @staticmethod
    def _gray_small(img, size):
        import cv2
        x = img if img.dtype == np.float32 else img.astype(np.float32)
        if x.ndim == 3 and x.shape[2] == 3:
            x = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
        elif x.ndim == 3:
            x = x.mean(axis=2)
        return cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA)

    def _coarse(self, img):
        """Grey, `release_size` square, blurred: the structure of a crop
        without its texture. Float32 0-255 regardless of channel count."""
        import cv2
        return cv2.GaussianBlur(self._gray_small(img, self.release_size), (0, 0), self.release_sigma)

    def _crop_shift(self, crop, tr, t):
        """Crop pixels the aligned content moved since the previous frame of
        this track (0.0 when there is no adjacent previous frame). Always
        records this frame's observation on `tr`."""
        if self.shift_beta <= 0.0 or self.shift_size <= 0:
            return 0.0
        import cv2
        s = self.shift_size
        gray = self._gray_small(crop, s)
        prev_gray = tr.get('gray')
        tr['gray'] = gray
        if prev_gray is None or t - tr['last_t'] != 1:
            return 0.0
        if self._window is None:
            self._window = cv2.createHanningWindow((s, s), cv2.CV_32F)
        (dx, dy), _resp = cv2.phaseCorrelate(prev_gray, gray, self._window)
        h, w = crop.shape[:2]
        return float(np.hypot(dx * w / float(s), dy * h / float(s)))

    def _release(self, current, previous, a):
        """Blend factor for `current` vs the stored history: the scalar `a`
        when no region's structure moved, else an (H, W, 1) map >= a."""
        if self.release_knee <= 0.0:
            return a
        import cv2
        d = np.abs(self._coarse(current) - self._coarse(previous)) / 255.0
        m = np.clip((d - self.release_floor) / self.release_knee, 0.0, 1.0)
        if float(m.max()) <= a:
            return a
        self.release_stats['released'] += 1
        h, w = current.shape[:2]
        m = cv2.resize(np.maximum(m, a), (w, h), interpolation=cv2.INTER_LINEAR)
        return m[:, :, None] if current.ndim == 3 else m

    def hide(self, mask):
        """`mask` (1 = something is in front of the face) for the crop that apply() just took. The mask is made after
        that crop, so it counts for the next frame: what was hidden there and looks different now is not a history of
        this skin. Hair that stays where it is keeps its smoothing."""
        if self._last is None:
            return
        import cv2
        m = np.asarray(mask, dtype=np.float32)
        m = m[:, :, 0] if m.ndim == 3 else m
        self._last['hidden'] = None
        if m.max() > 0.0:
            h, w = self._last['prev'].shape[:2]
            side = max(3, min(h, w) // 32 | 1)               # the soft edge of the hand as well
            self._last['hidden'] = cv2.dilate(cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR),
                                              np.ones((side, side), np.uint8))

    def warmup_frames(self, eps=0.01):
        """Warm-up for parallel stabilization. `motion_beta` only ever RAISES the
        cutoff (faster convergence), so a still face — cutoff = base_cutoff — is
        the worst case. This is the filter that scales hardest with the user's
        strength setting: 4 frames at strength 0, 39 at strength 1."""
        return ema_warmup_frames(_alpha(1.0, self.base_cutoff), eps)

    def reset(self):
        self.tracks = []
        self._last = None
        if self._freq is not None:
            self._freq.reset()

    def _forget(self, t):
        """Drop the faces last seen too long before `t`, also when this frame's face is a new one."""
        gone = [x for x in self.tracks if (t - x['last_t']) > self.max_missing]
        if gone:
            self.tracks = [x for x in self.tracks if (t - x['last_t']) <= self.max_missing]
            for x in gone if self._freq is not None else ():
                if 'fs_key' in x:
                    self._freq.reset(x['fs_key'])        # its low-band state goes with it

    def apply(self, crop, kps, t, track_id=None):
        self._last = None
        if crop is None:
            return crop
        kps = np.asarray(kps, dtype=np.float32)
        if kps.shape != (5, 2):
            return crop
        self._forget(t)
        centroid = kps.mean(axis=0)
        size = max(float(np.ptp(kps[:, 0])), float(np.ptp(kps[:, 1])), 1.0)

        best, best_d = None, float('inf')
        if track_id is not None:
            for tr in self.tracks:
                if (tr.get('track_id') == track_id
                        and (t - tr['last_t']) <= self.max_missing
                        and tr['prev'].shape == crop.shape):
                    best = tr
                    best_d = float(np.linalg.norm(tr['centroid'] - centroid))
                    break
        else:
            for tr in self.tracks:
                if tr.get('track_id') is not None:
                    continue
                d = float(np.linalg.norm(tr['centroid'] - centroid))
                if d < best_d:
                    best_d, best = d, tr

        matched = (best is not None
                   and (track_id is not None or best_d <= self.match_scale * size)
                   and (t - best['last_t']) <= self.max_missing
                   and best['prev'].shape == crop.shape)
        if matched:
            tr = best
            t_e = max(t - tr['last_t'], 1)
            motion = (best_d / t_e) / size            # head motion as a fraction of face size
            cutoff = self.base_cutoff + self.motion_beta * motion
            shift = self._crop_shift(crop, tr, t)        # the aligned content's own motion
            if shift > self.shift_floor_px:
                cutoff += self.shift_beta * (shift - self.shift_floor_px)
                self.release_stats['shifted'] += 1
            a = max(0.15, _alpha(t_e, cutoff))       # floor ensures fine textures don't blur out

            # Long-run quality protection: periodic keyframe refresh prevents progressive blur
            tr['age'] = tr.get('age', 0) + 1
            if tr['age'] >= 30:
                a = max(a, 0.5)
                tr['age'] = 0

            current = crop.astype(np.float32)
            self.release_stats['frames'] += 1
            previous = tr['prev']
            a_map = self._release(current, previous, a)
            hidden = tr.pop('hidden', None)
            if hidden is not None:
                # 13 of 255 is more than an enhancer shimmers; a finger or the gap beside it is far above 26
                other = np.abs(current - previous)
                other = other.max(axis=2) if current.ndim == 3 else other
                hidden = hidden * np.clip(other / 13.0 - 1.0, 0.0, 1.0)
                a_map = np.maximum(a_map, hidden[:, :, None] if current.ndim == 3 else hidden)
            if self._freq is not None and 'fs_key' in tr:
                out = self._freq_blend(current, tr, a, a_map)
            else:
                out = a_map * current + (1.0 - a_map) * previous
            tr['prev'] = out
            tr['centroid'] = centroid
            tr['last_t'] = t
            self._last = tr
            return np.clip(out, 0, 255).astype(np.uint8)
        # new / unmatched track — pass through and seed.
        seed = {'prev': crop.astype(np.float32), 'centroid': centroid, 'last_t': t,
                'track_id': track_id, 'age': 0}
        if self.shift_beta > 0.0 and self.shift_size > 0:
            seed['gray'] = self._gray_small(crop, self.shift_size)
        if self._freq is not None:
            # Keyed by the face's track id, made unique per seed so a re-seeded
            # track (crop size changed) never inherits another seed's low band.
            self._freq_seq += 1
            seed['fs_key'] = (track_id, self._freq_seq)
            self._freq.update_numpy(seed['prev'], seed['fs_key'],
                                    wobble_backoff=0.0, max_value=255.0)
        self.tracks.append(seed)
        self._last = seed
        return crop


def keep_solid(smoothed, current):
    """A smoothed mask (1 = keep the original) that never protects less than the solid inside of the current one.

    History may soften an edge, never delay an object that now covers the face. The flow cannot be trusted to notice
    it: a hand has the colour of the cheek behind it."""
    import cv2
    side = max(3, min(current.shape[:2]) // 32 | 1)
    return np.maximum(smoothed.reshape(current.shape),
                      cv2.erode(current, np.ones((side, side), np.uint8)).reshape(current.shape))


class MaskStabilizer(EnhancerStabilizer):
    """Same motion-adaptive per-track blending as EnhancerStabilizer, applied to
    a mask array instead of a BGR crop.

    Masks in this codebase are float32 in [0, 1] (0 = swap, 1 = restore
    original — see procmgr_masking._composite_mask), not uint8 [0, 255] pixels,
    so the parent's final `np.clip(out, 0, 255).astype(np.uint8)` would corrupt
    every value below 1.0 down to 0. Overriding just that line keeps everything
    else — track matching by kps centroid, motion-adaptive cutoff, warm-up
    derivation for the chunked-parallel path — identical.

    Why the mask needs this at all: XSeg/FaceParser (and their RealityUX
    fusion) recompute the occlusion mask from scratch every frame with no
    memory of the previous one. On a close-up where hair grazes an eye
    slightly differently frame to frame, the boundary jitters — most visible
    as a swapped face's makeup/eyeshadow region flickering in and out along
    that edge. Smoothing the mask temporally, the same way the enhancer output
    already is, damps that without touching identity or swap correctness (the
    mask only controls the blend edge, never which source face gets used).

    `fast_restore_alpha` is an opt-in occlusion policy. In this mask convention
    1.0 means "restore the original plate", so a positive transition is an
    occluder entering the face. That transition is allowed to use a larger EMA
    factor while the reverse transition keeps the normal smoothing factor. This
    prevents a hand/hair edge from being painted over for several frames, while
    still fading the mask out gently when the occluder leaves. It is deliberately
    disabled by default: an aggressive response can expose a one-frame false
    positive from a noisy segmenter, and existing renders must remain unchanged.
    """

    def __init__(self, *args, fast_restore_alpha=0.0, flow_warp=False,
                 flow_stats=None, confidence_flow=False, **kwargs):
        super().__init__(*args, **kwargs)
        try:
            self.fast_restore_alpha = min(1.0, max(0.0, float(fast_restore_alpha)))
        except (TypeError, ValueError):
            self.fast_restore_alpha = 0.0
        # Motion compensation (setting `mask_flow_warp`). Without it the EMA
        # below blends the previous mask IN PLACE: the aligned crop cancels
        # the head's rigid motion, but not a hand crossing the face, hair
        # swinging, or an expression, so anything that moves relative to the
        # face leaves a trail -- the previous boundary fades out over several
        # frames where it WAS, instead of following it. With it, the previous
        # mask is first warped into the current crop along dense optical flow
        # between the two aligned crops:
        #
        #     M_t = a * M_t + (1 - a) * Warp(M_{t-1}, flow)
        #
        # The flow machinery (DIS ultrafast at 128px, backward-flow argument
        # order, per-thread engine) is occlusion_mask.TemporalMaskSmoother's,
        # reused rather than copied. That class itself is not constructed by
        # the render path; this is where its warp actually runs.
        #
        # Warps only across ADJACENT frames (t - last_t == 1). A gap means
        # the stored crop is from further back than a flow field can bridge,
        # and the plain EMA (the pre-existing behaviour) is used instead.
        self.flow_warp = bool(flow_warp)
        self.confidence_flow = self.flow_warp and confidence_flow
        self._guide_frame = None
        self._guide_cache = {}
        self._reprojection_cache = {}
        self._flow = None
        if self.flow_warp:
            from roop.occlusion_mask import TemporalMaskSmoother
            self._flow = TemporalMaskSmoother(enabled=True)
        # Shared across the per-chunk instances the parallel path builds, so
        # the end-of-run line counts the whole render, not one chunk.
        self.flow_stats = (flow_stats if flow_stats is not None
                           else {'applied': 0, 'declined': 0, 'reset': 0})

    def flow_summary_line(self):
        """Counts, printed at the end of a run. A warp that declined on every
        face renders identically to one that is switched off."""
        st = self.flow_stats
        total = st['applied'] + st['declined'] + st['reset']
        if not self.flow_warp:
            return None
        if total == 0:
            return ('[Stabilize] mask flow-warp ENABLED BUT NEVER INVOKED: no '
                    'matched face reached it; it had no effect on this run')
        return ('[Stabilize] mask flow-warp: applied %d/%d (%.1f%%), '
                'declined %d (gap or no guide), flow-reset %d'
                % (st['applied'], total, 100.0 * st['applied'] / total,
                   st['declined'], st['reset']))

    def _flow_gray(self, guide):
        if self._flow is None or guide is None:
            return None
        try:
            if self.confidence_flow:
                import cv2
                size = min(96, self._flow.flow_size)
                small = cv2.resize(guide, (size, size), interpolation=cv2.INTER_LINEAR)
                small = np.clip(small, 0, 255).astype(np.uint8) if small.dtype != np.uint8 else small
                return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
            return self._flow._observation(guide, self._flow.flow_size)
        except Exception as exc:
            from roop.degrade import swallowed
            swallowed("roop/one_euro.py:MaskStabilizer._flow_gray", exc,
                      "flow warp declined for this face")
            return None

    def expire(self, t, track_id=None):
        if self.confidence_flow:
            if t != self._guide_frame or track_id is not None:
                self._guide_frame = t
                self._guide_cache.clear()
                self._reprojection_cache.clear()

            def track_key(tr):
                key = tr['track_id']
                return key[1] if isinstance(key, tuple) else key

            self.tracks = [tr for tr in self.tracks if 0 <= t - tr['last_t'] <= 1
                           and (track_id is None or track_key(tr) != track_id)]

    def apply(self, mask, kps, t, guide=None, track_id=None):
        """`guide` is the aligned crop the mask was computed from (BGR, any
        size). Only read when `flow_warp` is on."""
        if mask is None:
            return mask
        kps = np.asarray(kps, dtype=np.float32)
        if kps.shape != (5, 2):
            return mask
        self.expire(t)
        self._forget(t)
        face_key = track_id[1] if isinstance(track_id, tuple) else track_id
        guide_key = (id(guide), face_key) if face_key is not None else None
        if self.confidence_flow and guide_key is not None:
            if guide_key not in self._guide_cache:
                self._guide_cache[guide_key] = self._flow_gray(guide)
            gray = self._guide_cache[guide_key]
        else:
            gray = self._flow_gray(guide)
        centroid = kps.mean(axis=0)
        size = max(float(np.ptp(kps[:, 0])), float(np.ptp(kps[:, 1])), 1.0)

        best, best_d = None, float('inf')
        if track_id is not None:
            for tr in self.tracks:
                if (tr.get('track_id') == track_id
                        and (t - tr['last_t']) <= self.max_missing
                        and tr['prev'].shape == mask.shape):
                    best = tr
                    best_d = float(np.linalg.norm(tr['centroid'] - centroid))
                    break
        else:
            for tr in self.tracks:
                if tr.get('track_id') is not None:
                    continue
                d = float(np.linalg.norm(tr['centroid'] - centroid))
                if d < best_d:
                    best_d, best = d, tr

        matched = (best is not None
                   and (track_id is not None or best_d <= self.match_scale * size)
                   and (t - best['last_t']) <= self.max_missing
                   and best['prev'].shape == mask.shape)
        if matched:
            tr = best
            t_e = max(t - tr['last_t'], 1)
            motion = (best_d / t_e) / size
            cutoff = self.base_cutoff + self.motion_beta * motion
            a = _alpha(t_e, cutoff)
            current = mask.astype(np.float32)
            previous = tr['prev']
            if self.confidence_flow:
                prev_gray = tr.get('gray')
                out = current
                if gray is not None and prev_gray is not None and t - tr['last_t'] == 1:
                    import cv2
                    from roop.temporal_stabilizer import flow_reprojection
                    try:
                        if cv2.norm(gray, prev_gray, cv2.NORM_INF) <= 2:
                            out = cv2.addWeighted(current, a, previous, 1.0 - a, 0)
                        else:
                            key = (guide_key, id(prev_gray), current.shape[:2])
                            pair = self._reprojection_cache.get(key) if guide_key is not None else None
                            if pair is None:
                                flow = self._flow._dense_flow(gray, prev_gray)
                                pair = flow_reprojection(current.shape[:2], gray, prev_gray, flow)
                                if guide_key is not None:
                                    self._reprojection_cache[key] = pair
                            grid, photo_confidence = pair
                            warped = cv2.remap(previous, grid, None, cv2.INTER_LINEAR)
                            confidence = photo_confidence.copy()
                            # Positive delta restores newly occluded plate pixels.
                            delta = cv2.subtract(warped, current)
                            release = cv2.bitwise_and(cv2.compare(delta, -0.35, cv2.CMP_LT),
                                                      cv2.compare(confidence, 0.9, cv2.CMP_LT))
                            confidence[release != 0] = 0
                            cv2.multiply(delta, confidence, dst=delta, scale=1.0 - a)
                            out = cv2.add(current, delta)
                        out = keep_solid(out, current)
                        self.flow_stats['applied'] += 1
                    except cv2.error:
                        self.flow_stats['reset'] += 1
                else:
                    self.flow_stats['declined'] += 1
                tr.update(prev=out, gray=gray, centroid=centroid, last_t=t)
                return out
            if self.flow_warp:
                prev_gray = tr.get('gray')
                if gray is not None and prev_gray is not None and t - tr['last_t'] == 1:
                    flow = self._flow._dense_flow(gray, prev_gray)
                    # XSeg hands back (H, W, 1) and cv2.remap drops a
                    # trailing unit channel; without the reshape the blend
                    # below broadcasts to (H, W, H) and the track never
                    # matches again.
                    warped = self._flow._warp(
                        np.ascontiguousarray(previous.reshape(previous.shape[:2])),
                        flow, current.shape[:2]).reshape(previous.shape)
                    if float(np.mean(np.abs(warped - current))) > self._flow.reset_residual:
                        # The flow did not explain the change (a cut, a
                        # re-detect jump): keep the unwarped EMA rather than
                        # drag a mask the field could not follow.
                        self.flow_stats['reset'] += 1
                    else:
                        previous = warped
                        self.flow_stats['applied'] += 1
                elif t != tr['last_t']:
                    # t == last_t is the same frame's mask handed back in a
                    # second time (ProcessMgr re-applies the stabilizer after
                    # process_mask already did); blending it with itself is a
                    # no-op, and counting it would read as half the faces
                    # declined.
                    self.flow_stats['declined'] += 1
            if self.fast_restore_alpha > 0.0:
                # Positive delta means more of the original should be restored.
                # Apply the larger factor only to those pixels. The reverse
                # transition remains the ordinary low-pass path, which avoids
                # reintroducing boundary flicker when an occluder disappears.
                delta = current - previous
                out = previous + a * delta
                if float(delta.max()) > 0.0:
                    entering = delta > 0.0
                    restore_a = max(a, self.fast_restore_alpha)
                    out[entering] = (restore_a * current[entering]
                                     + (1.0 - restore_a) * previous[entering])
            else:
                # Keep the legacy arithmetic untouched when the experiment is
                # disabled; this is the default and the compatibility path.
                out = a * current + (1.0 - a) * previous
            tr['prev'] = out
            tr['gray'] = gray
            tr['centroid'] = centroid
            tr['last_t'] = t
            return np.clip(keep_solid(out, current), 0.0, 1.0).astype(np.float32)
        self.tracks.append({'prev': mask.astype(np.float32), 'centroid': centroid,
                            'last_t': t, 'gray': gray,
                            'track_id': track_id})
        return mask

