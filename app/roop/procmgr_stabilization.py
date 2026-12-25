"""Stabilization scheduling policy for ProcessMgr.

The methods here answer one cohesive question: how much ordered filter state
and host memory can a parallel stabilization run safely consume? Keeping this
policy separate from the reader, writer, and face operations makes the 4070
and 3060 resource rules auditable without changing their runtime contract.
"""

from __future__ import annotations

import os

import cv2
import numpy as np
import psutil

from roop.degrade import swallowed as _swallowed
from roop.one_euro import _MAX_WARMUP as _MAX_STAB_WARMUP

# Residual weight of a wrong seed accepted at a block start for the texture/mask filters (see _stab_warmup_frames).
_STAB_TEXTURE_EPS = 0.5


def enhancer_gamma(occlusion, yaw_deg):
    """Restorer strength for one face, 1.0 up to 15 % covered and 45 degrees of yaw, smoothly lower beyond."""
    def fade(value, start, end):
        t = min(1.0, max(0.0, (value - start) / (end - start)))
        return t * t * (3.0 - 2.0 * t)
    return ((1.0 - 0.75 * fade(float(occlusion or 0.0), 0.15, 0.60))
            * (1.0 - 0.60 * fade(abs(float(yaw_deg or 0.0)), 45.0, 90.0)))


def occlusion_damp(enhanced, base, gamma, covered=None):
    """Fade `enhanced` towards `base` (the swap before the restorer, same shape, uint8).

    Low band: by `gamma`. High band (pores, lashes): the restorer's, everywhere except next to `covered`
    (float 0..1, 1 = hidden), where both bands come from `base` so nothing is invented along the edge.
    """
    sigma = max(1.0, enhanced.shape[1] / 128.0)
    e, b = enhanced.astype(np.float32), base.astype(np.float32)
    e_low, b_low = (cv2.GaussianBlur(x, (0, 0), sigma) for x in (e, b))
    inside = 1.0
    if covered is not None:
        r = max(2, enhanced.shape[1] // 48)          # grown by r, feathered within r: still 1 on the cover itself
        near = cv2.dilate(np.asarray(covered, np.float32), np.ones((2 * r + 1, 2 * r + 1), np.uint8))
        inside = (1.0 - np.clip(cv2.GaussianBlur(near, (0, 0), r / 3.0), 0.0, 1.0))[:, :, None]
    out = b_low + (e_low - b_low) * (gamma * inside) + (b - b_low) + ((e - e_low) - (b - b_low)) * inside
    return np.rint(np.clip(out, 0.0, 255.0)).astype(np.uint8)


class StabilizationSchedulingMixin:
    """Own warm-up, RAM budget, and block geometry decisions."""

    def _stab_warmup_frames(self, eps=0.01):
        """How many frames each parallel block must discard before its output is
        trustworthy — asked of the filters themselves rather than hardcoded.

        Every active stabilizer is primed from the wrong seed at a block start,
        so the answer is the SLOWEST of them to forget: whichever needs the most
        frames sets the boundary. `eps` is the residual weight of that seed we
        accept at the boundary (1% by default), which is what "seam-free" means
        here in a way that can actually be checked.

        ROOP_STAB_WARMUP overrides, for A/B-ing a seam against the derivation.
        """
        raw = os.environ.get('ROOP_STAB_WARMUP')
        if raw:
            try:
                return max(0, int(raw))
            except ValueError:
                pass
        need = 0
        # The opt-in temporal engines are stabilizers in every sense that matters
        # here: each keeps a per-track recurrence over frames, so a block that
        # starts mid-clip is primed from the wrong seed exactly as the kps/mask/
        # enhancer filters are. They therefore answer the same question and take
        # part in the same worst-case. The expression engine is deliberately
        # absent -- its `plan()` is read-only and its state is written by the
        # sequential tracking pre-pass, so worker order cannot reach it.
        # The landmark smoother and the HF carry are here for the same reason
        # even though they do NOT force ordered execution: a block that starts
        # mid-clip primes them from the wrong seed exactly as the kps/mask/
        # enhancer filters are primed, so they take part in the worst-case. At
        # their defaults they need 11 and 3 frames, i.e. neither widens the
        # block beyond what `stabilize_face` already asks for.
        _temporal = [engine for engine in (getattr(self, '_temporal_identity', None),
                                           getattr(self, '_temporal_occlusion', None),
                                           getattr(self, '_target_appearance', None),
                                           getattr(self, '_temporal_compositing', None),
                                           getattr(self, '_temporal_quality', None),
                                           getattr(self, '_landmark_smoother', None),
                                           getattr(self, '_hf_stabilizer', None))
                     if engine is not None and getattr(engine, 'enabled', False)]
        # TEXTURE and MASK filters (enhancer, mask, HF carry) are given a looser seed bound than the geometric ones.
        # A wrong seed in a geometric filter (kps, landmarks, the temporal engines) is a POSITION OFFSET that survives
        # into the paste, which is what the 1% bound protects. A wrong seed in a texture/mask filter is just a
        # block-start frame that has not been smoothed yet: its output is the raw frame, i.e. exactly the level the
        # un-stabilised path shows on every frame, with no systematic bias to leave a seam. Measured on Taras.mp4
        # (1500 frames, live config, enhancer + mask smoothing on): warm-up 7f (the 1% rule) 15.5 fps / excess shimmer
        # 1.56; 3f 17.7 / 1.56; 0f 19.8 / 1.60; no smoothing 22.5 / 2.07. The replay was most of the cost and bought
        # nothing visible, and the block-start frames are no noisier than the rest (1.43 vs 1.62).
        # ROOP_STAB_TEXTURE_EPS sets the bound (residual weight of the seed); 0.01 restores the old derivation.
        try:
            tex_eps = float(os.environ.get('ROOP_STAB_TEXTURE_EPS', '') or _STAB_TEXTURE_EPS)
        except ValueError:
            tex_eps = _STAB_TEXTURE_EPS
        tex_eps = min(1.0, max(float(eps), tex_eps))
        _texture_like = {id(self.enh_stabilizer), id(self.mask_stabilizer), id(getattr(self, '_hf_stabilizer', None))}
        for stab in (self.kps_stabilizer, self.enh_stabilizer,
                     self.mask_stabilizer, *_temporal):
            fn = getattr(stab, 'warmup_frames', None)
            if fn is not None:
                try:
                    need = max(need, int(fn(tex_eps if id(stab) in _texture_like else eps)))
                except Exception as _degrade_error:
                    _swallowed("roop/procmgr_stabilization.py:76", _degrade_error, "fallback continued")
                    need = max(need, _MAX_STAB_WARMUP)
        return need

    # A chunk is NOT the only copy of itself. Live at the same moment in
    # _run_stab_parallel, every one of them chunk-sized:
    #     the reader filling the next chunk              1
    #     prefetch_q                                     its capacity
    #     the chunk currently being processed            1
    #     `results`, that chunk's processed output       1
    #     _write_q                                       its capacity
    # So decoded frames alone reach several times the per-chunk budget. The old
    # flat 1536 MB default reserved ~9 GB, which is unremarkable on 32 GB and
    # fatal on 16 GB — measured on a 16 GB / RTX 3060 box, a 40934-frame render
    # died at 12% with ffmpeg's own threads failing malloc (AVERROR(ENOMEM))
    # and numpy unable to allocate a 1.5 MB array.
    #
    # The two chunk queues now use one dedicated slot each. Keep the formula
    # derived from that capacity so the RAM budget and actual queue geometry
    # cannot drift apart again. The scheduler fallback remains for helper
    # calls made before a render has selected the stabilization path.
    _STAB_LIVE_CHUNKS = 6          # fallback only; see _stab_live_chunks()

    def _stab_live_chunks(self):
        """How many chunk-sized frame buffers _run_stab_parallel holds at once."""
        capacity = getattr(self, '_stab_chunk_queue_capacity', None)
        if capacity is None:
            # Keep the scheduler fallback for callers/tests that invoke the
            # geometry helpers outside a fully profiled render.
            capacity = getattr(self._runtime_scheduler, 'queue_capacity', None)
        try:
            capacity = max(1, int(capacity))
        except (TypeError, ValueError):
            return self._STAB_LIVE_CHUNKS
        # reader + processing + results, plus both bounded queues.
        return 3 + 2 * capacity

    def _stab_overlap_depth(self, chunk_frames):
        """How many chunks `_run_stab_parallel` may have in flight: 2, or 1 (the old barrier).

        With one chunk at a time every chunk ends with a tail where the workers that got the cheap blocks sit idle
        until the unluckiest block finishes, and the next chunk cannot start until all of them have joined. Measured
        on a live 720p render (py-spy dump, 8 workers): all 8 alive for ~16 of every 17 samples, then 1-4 of them for
        2-3 samples, then 0 at the join -- GPU util fell to 13-17% in that gap every ~10 s while the CPU sat at 24%.
        Depth 2 lets the pool take the next chunk's blocks as soon as this chunk's queue is empty.

        The price is one more RAW chunk alive at the moment of overlap (the next chunk's results are empty then, so the
        results side does not grow). Stay at 1 when that would not fit inside 92% of the RAM free right now, so the
        16 GB laptop keeps exactly today's footprint. ROOP_STAB_OVERLAP=0 forces the old behaviour.
        """
        if (os.environ.get('ROOP_STAB_OVERLAP', '1') or '1').strip().lower() in ('0', 'false', 'no', 'off'):
            return 1
        try:
            frame_mb = float((getattr(self, '_stab_geometry_info', None) or {}).get('frame_mb', 0.0) or 0.0)
            if frame_mb > 0.0 and chunk_frames > 0:
                avail_mb = psutil.virtual_memory().available / (1024.0 ** 2)
                if (self._stab_live_chunks() + 1) * chunk_frames * frame_mb > 0.92 * avail_mb:
                    return 1
        except Exception as _degrade_error:
            _swallowed("roop/procmgr_stabilization.py:overlap", _degrade_error, "fallback continued")
            return 1
        return 2

    def _default_stab_chunk_mb(self, hard_cap=None):
        """Per-chunk budget that keeps every live copy inside a share of the
        RAM this machine actually has free.

        "Every" is counted by `_stab_live_chunks()` from the queue capacities
        in force, not from a constant -- see the note on `_STAB_LIVE_CHUNKS`.
        """
        try:
            memory = psutil.virtual_memory()
            avail_mb = memory.available / (1024.0 ** 2)
            # `available` is the safety-critical measurement.  Keep the original
            # 1536 MB cap when a lightweight psutil implementation (or a test
            # double) cannot report total RAM, rather than returning the cap
            # before applying the available-memory guard.
            total_mb = float(getattr(memory, 'total', 0) or 0) / (1024.0 ** 2)
        except Exception as _degrade_error:
            # If memory telemetry is unavailable, keep the fallback cap as a
            # TOTAL live-buffer budget rather than handing every live chunk a
            # full 1536 MB.  The latter silently multiplies to ~9 GB on the
            # historical six-buffer path and can recreate the 16 GB laptop
            # allocation failure this guard is meant to prevent.
            _swallowed("roop/procmgr_stabilization.py:128", _degrade_error, "fallback continued")
            try:
                return 1536.0 / max(1, int(self._stab_live_chunks()))
            except Exception as _degrade_error:
                _swallowed("roop/procmgr_stabilization.py:136", _degrade_error, "fallback continued")
                return 1536.0 / self._STAB_LIVE_CHUNKS

        if hard_cap is None:
            # Scale budget cap dynamically with system RAM:
            # 64GB+ RAM: 8192 MB cap
            # 32GB RAM:  4096 MB cap (e.g. desktop workstation)
            # <=16GB RAM: 1536 MB cap (e.g. laptop / low-memory)
            if total_mb >= 55000:
                hard_cap = 8192.0
            elif total_mb >= 28000:
                hard_cap = 4096.0
            else:
                hard_cap = 1536.0

        # The desktop profile needs two complete worker rounds before the block
        # queue can redistribute an expensive face-heavy block.  The old 58%
        # share was enough for the historical 12-frame geometry, but the live
        # 720p render uses 24-frame blocks and started with only one round:
        # `10 blocks x 24f` and 22.89 FPS were observed in the active terminal.
        # With the real queue depth of one, five live chunk copies are held.
        # 75% gives that desktop path enough room for 20 blocks at 720p while
        # retaining roughly 2.0 GB of free host RAM in the observed case.
        #
        # This is deliberately keyed to system RAM, not VRAM: the TensorRT pool
        # policy already owns VRAM and stays at 2/2/2 on the 12 GB card.  Keep
        # the 16 GB laptop at 40%, where its live chunks must stay under the
        # tighter host-memory budget.  If a caller has a deeper queue than the
        # production stabilized path, retain the conservative 58% desktop
        # share because the extra copies consume the headroom this optimization
        # relies on. An explicit environment setting remains authoritative on
        # either machine.
        live = self._stab_live_chunks()
        if total_mb >= 28000.0:
            default_share = 0.75 if live <= 5 else 0.58
        else:
            default_share = 0.40
        try:
            share = float(os.environ.get('ROOP_STAB_RAM_SHARE', '') or default_share)
        except ValueError:
            share = default_share
        share = min(0.90, max(0.05, share))
        # The floor is useful only while the requested RAM share can afford it.
        # Applying an unconditional 96 MB floor makes queue depth part of the
        # memory limit in name only: under pressure, 7 live chunks reserve
        # 672 MB and 11 reserve 1056 MB even when the share is below either
        # amount.  Keep the per-chunk budget proportional to the live-buffer
        # count; geometry already falls back to a sequential path when the
        # resulting budget cannot fund a parallel block.  The one-MB floor is
        # only a finite-value guard and is not a RAM reservation.
        budget = max(1.0, min(hard_cap, (avail_mb * share) / live))
        # Measurement only (baseline_probe.log_stab_geometry): the inputs of this
        # derivation, as they were at the moment it ran.
        self._stab_budget_info = {
            'derived_avail_mb': round(avail_mb, 1), 'derived_total_mb': round(total_mb, 1),
            'ram_share': round(share, 3), 'live_copies': int(live),
            'hard_cap_mb': round(float(hard_cap), 1), 'derived_budget_mb': round(budget, 1)}
        if not getattr(self, '_stab_budget_notified', False):
            self._stab_budget_notified = True
            print(f"[Stabilize] {avail_mb / 1024.0:.1f} GB RAM free of {total_mb / 1024.0:.1f} GB: chunk budget "
                  f"{budget:.0f} MB (cap {hard_cap:.0f} MB), holding {live} live copies "
                  f"(~{budget * live / 1024.0:.1f} GB of frames). "
                  f"ROOP_STAB_CHUNK_MB overrides this exactly.")
        return budget

    # Restorers whose output is a pure function of (crop, face): the network and a stateless finish. The cache serves
    # swap and enhance across blocks, so an enhancer with ANY per-track memory (the adaptive enhancer, a temporal
    # restorer) would hand one block another block's history. Anything not listed here runs today's path untouched.
    _DEDUP_ENHANCERS = ('restore_ultra', 'restoreformer++')

    def _stab_dedup_plan(self, block, warmup, n_frames):
        """(StabRawCache | None, reason). The cache is built only when the raw stage is provably state-independent.

        See docs/perf/stab_warmup.md. The decisive condition is that no per-block filter touches what the networks
        see: with ``temporal_detection`` on, the live kps filter and the landmark smoother are dropped from the render
        loop (procmgr_batch.py: `_temporal_mode`) because the tracking pre-pass already smoothed the cached faces
        sequentially. Anything that could make a block's warm-up differ from its neighbour's real frame - an ordered
        temporal engine, a live kps filter, a processor with hidden state - turns the cache off. ROOP_STAB_DEDUP=0
        turns it off unconditionally.
        """
        if os.environ.get('ROOP_STAB_DEDUP', '1').strip().lower() in ('0', 'false', 'no', 'off'):
            return None, 'disabled by ROOP_STAB_DEDUP=0'
        if warmup <= 0:
            return None, 'no warm-up to deduplicate'
        if warmup > block:
            return None, 'warm-up %d exceeds the %d-frame block (a frame could be visited three times)' % (warmup, block)
        if not getattr(self, '_temporal_mode', False) or getattr(self, '_temporal_faces', None) is None:
            return None, 'temporal_detection is off (faces are not pre-smoothed)'
        if self.kps_stabilizer is not None or getattr(self, '_kps_stab_factory', None) is not None:
            return None, 'a live kps filter changes the alignment per block'
        if getattr(getattr(self, '_landmark_smoother', None), 'enabled', False):
            return None, 'a live landmark smoother changes the alignment per block'
        for name in ('temporal_identity', 'temporal_occlusion', 'target_appearance', 'temporal_compositing',
                     'temporal_quality'):
            if getattr(getattr(self, '_' + name, None), 'enabled', False):
                return None, '%s keeps an ordered per-track history' % name
        # The shared stage is swap -> [enhance]. Every mask processor still runs on every visit (process_mask applies
        # THIS block's MaskStabilizer inside itself for the dense maskers, so nothing it returns may cross blocks),
        # which also means any number and kind of maskers is fine - but all of swap/enhance must come before them,
        # because the seam is "before the first mask processor".
        types = [getattr(p, 'type', None) for p in self.processors]
        if (not types or types[0] != 'swap' or types.count('swap') != 1 or types.count('enhance') > 1
                or any(t not in ('swap', 'enhance', 'mask') for t in types)):
            return None, 'processor chain %s is not swap -> [enhance] -> mask*' % (types,)
        first_mask = types.index('mask') if 'mask' in types else len(types)
        if any(t != 'mask' for t in types[first_mask:]):
            return None, 'a mask processor runs before swap/enhance in %s' % (types,)
        if getattr(getattr(self, '_enhance_gate', None), 'enabled', False):
            return None, 'the enhance gate keeps per-track hysteresis (enhance_min_face_px > 0)'
        for p in self.processors:
            if getattr(p, 'type', None) == 'enhance' and getattr(p, 'processorname', None) not in self._DEDUP_ENHANCERS:
                return None, 'enhancer %r is not on the verified stateless list' % getattr(p, 'processorname', None)
        from roop.stab_dedup import StabRawCache
        return StabRawCache(block, warmup, n_frames), 'on'

    def _stab_parallel_geometry(self, threads):
        """(warm_up, block_frames, width) for parallel stabilization.

        Every block pays `warm_up` frames of full-pipeline work it then discards,
        so a block must be several times the warm-up or the priming eats the
        parallelism it is buying. Blocks are therefore 4x the warm-up, and the
        chunk holds as many as the decoded-frame memory budget allows — at 1080p
        a frame is ~6MB, and a slow filter (strength 1.0 -> 39 warm-up frames ->
        156-frame blocks) wants far more of them than fits.

        `width` is how many such blocks fit, i.e. the REAL concurrency of a
        stabilized run. It can come out at 1, which is the caller's cue to use
        the sequential path instead: 1-wide through the chunking machinery is
        single-threaded with extra bookkeeping, and measured SLOWER than simply
        running sequentially (2.65 vs 2.92 fps at strength 1.0).
        """
        wu = self._stab_warmup or self._stab_warmup_frames()
        # The adaptive shrinks below trade warm-up overhead for width, stepping
        # 4*wu -> 2*wu -> wu. For a 4-6 frame filter warm-up that is a good deal:
        # the alternative on a memory-tight machine is width 1, i.e. no
        # parallelism at all. For the opt-in temporal engines, whose warm-ups are
        # 15 and 44 frames, the last step means a block that discards as many
        # frames as it produces -- 100% redundant full-pipeline work. Measured on
        # the locked fixture, that made the occlusion engine SLOWER in parallel
        # (3.75 fps) than pinned to one worker (5.18), while identity still won
        # (5.89 vs 4.34). So those runs set a floor instead, and fall back to
        # sequential when the budget cannot fund it.
        #
        # A multiple of 1 is a no-op: every expression below is already >= wu.
        _floor = max(1, int(getattr(self, '_stab_min_block_multiple', 1) or 1)) * wu
        # A block is `mult` x the warm-up it discards, so redundant priming is
        # 1/mult of its work: 25% at the default 4x, 12.5% at 8x. A bigger block
        # needs more RAM per chunk, and the shrink steps below already back off
        # to 2x/1x whenever too few blocks fit, so a larger value can only ever
        # take effect on a machine that can hold it. Default 4 = unchanged.
        _explicit_mult = (os.environ.get('ROOP_STAB_BLOCK_MULT', '') or '').strip()
        try:
            _mult = int(_explicit_mult) if _explicit_mult else 4
        except ValueError:
            _mult, _explicit_mult = 4, ''
        _mult = max(2, min(16, _mult))
        block = max(_floor,
                    max(2 * wu, 16) if self._runtime_stab_small else max(_mult * wu, 24))
        # A resumed render keeps the block size of the parts it already has: free RAM then only sets how many
        # blocks run at once, never the picture.
        _frozen = getattr(self, '_stab_frozen_block', None)
        if _frozen:
            block = int(_frozen)
        budget_mb = self._default_stab_chunk_mb()
        _budget_source = 'derived from free RAM'
        _env_budget = (os.environ.get('ROOP_STAB_CHUNK_MB', '') or '').strip()
        if _env_budget:
            # Explicit means explicit, the same rule the pool knobs settled on:
            # a control that silently runs a different number than the one it was
            # given is a control that lies. The RAM-derived default applies only
            # when nothing was asked for.
            try:
                budget_mb = float(_env_budget)
                _budget_source = 'ROOP_STAB_CHUNK_MB'
            except ValueError:
                pass
        frame_mb = max(0.1, (self._stab_frame_bytes or (1920 * 1080 * 3)) / (1024.0 ** 2))
        # AUTOMATIC larger block, only when it costs nothing: with no explicit
        # ROOP_STAB_BLOCK_MULT, an 8x block halves the redundant priming (25% ->
        # 12.5% of a block's work) but only if the RAM budget still holds TWO
        # WHOLE ROUNDS of them (2 x threads blocks). Otherwise the shrink steps
        # below would cut blocks to 2x warm-up -- smaller than today's -- and
        # 1080p frames would get worse, so those keep the 4x block.
        # Measured 2026-10-02 (D:\k1.mp4, 480x854, 4600 frames, A B C C B A,
        # identity unchanged): default 18.77 fps, 8x 20.58 fps (+9.6%); the two
        # default runs differed by 0.4%.
        if (not _frozen and not _explicit_mult and not self._runtime_stab_small and wu > 0
                and threads >= 2):
            _big = max(8 * wu, 24)
            if _big > block and int((budget_mb / frame_mb) // _big) >= 2 * threads:
                block = _big
        fits = max(1, int((budget_mb / frame_mb) // block))
        if not _frozen and fits < threads and threads >= 2 and wu > 0:
            adaptive_block = max(_floor, max(2 * wu, 16))
            adaptive_fits = max(1, int((budget_mb / frame_mb) // adaptive_block))
            if adaptive_fits > fits:
                block = adaptive_block
                fits = adaptive_fits
            if fits < threads and wu > 0:
                adaptive_block2 = max(_floor, max(wu, 12))
                adaptive_fits2 = max(1, int((budget_mb / frame_mb) // adaptive_block2))
                if adaptive_fits2 > fits:
                    block = adaptive_block2
                    fits = adaptive_fits2
        width = max(1, min(threads, fits))

        # BLOCKS PER CHUNK is a separate question from WORKERS, and conflating
        # them cost ~19% of a real render.
        #
        # The chunk used to be sized `width * block` — exactly one block per
        # worker. The dispatch below hands blocks out through a shared queue so
        # an idle worker can take the next one, but with one block each there is
        # never a next one, and the chunk's wall time is gated by its unluckiest
        # block. Per-frame cost is not uniform (face count and size, masking,
        # close-up rescue), so that gate is expensive: measured over 96 chunks of
        # a live 50,646-frame render, the fastest worker sat idle for a median
        # 18.2% of every chunk and up to 54%, totalling 8.0 of 42.5 minutes.
        #
        # The fix is to let a chunk hold every block the SAME memory budget
        # already allows, so there is slack for the queue to redistribute. At
        # 720p that is 14 blocks against 10 workers where it used to be 10.
        #
        # This does NOT make blocks smaller, which is the other way to create
        # slack and the wrong one: a block is 4x the warm-up it discards, so
        # halving it takes redundant priming from 25% to 50% — more than the
        # imbalance it recovers. Block size, warm-up length and therefore the
        # block grid over the video are all unchanged; only how many of them are
        # decoded and dispatched together changes.
        # IT MUST BE A WHOLE MULTIPLE OF `width`, and this is the entire subtlety.
        #
        # A shared queue schedules greedily, so k blocks over n workers take
        # ceil(k/n) rounds and the last round is as long as a full one however
        # few blocks are in it. A PARTIAL extra round is therefore the worst
        # case, not an improvement: simulated with the per-block spread measured
        # in the live log (fast/slow ~0.70 over 10 blocks), against 10 workers —
        #
        #     blocks   10     11     12     14     16     18     20     30    40
        #     eff.   84.7%  60.9%  62.6%  69.0%  75.9%  82.8%  88.6%  90.4% 91.6%
        #
        # 14 blocks — "as many as the budget allows" — is 19% SLOWER than 10,
        # because four workers run two blocks while six sit idle after one. Only
        # multiples of the worker count beat one-per-worker, and the gain is
        # +5% at 2 per worker rising to +8% at 4, not the 19% of idle time the
        # imbalance stat reports: most of that idle is the cost of the final
        # round, which more blocks cannot remove, only amortise.
        #
        # So: whole rounds only. The default takes two rounds only when the
        # current memory budget already fits them; otherwise it retains the
        # one-round path.  The desktop's larger RAM share above is specifically
        # sized to make two rounds available at its observed 720p workload,
        # while the 16 GB laptop keeps its one-round, low-RSS behaviour.
        #
        # A/B on an 8748-frame 720p clip, all arms in one process, then repeated
        # with the order reversed to counterbalance position:
        #
        #     config          forward   reversed   mean
        #     1 round         15.32     15.01      15.17 fps
        #     2 rounds        15.17     -          15.17
        #     4 rounds        16.89     14.99      15.94
        #
        # The SAME configuration measured 14.99 and 16.89 depending only on
        # whether it ran first or last, and inside the reversed pass two
        # adjacent arms gave 14.99 (4 rounds) and 15.01 (1 round). Position
        # moves the number more than the knob does; the apparent +10% in the
        # first, un-counterbalanced pass was ordering.
        #
        # The reason is visible in the same logs: idle was 1.9-3.6% on every arm
        # of that clip. There was no imbalance to recover, so redistributing it
        # could not help. The automatic second round is therefore conditional on
        # already having the host-memory headroom; the knob remains available
        # for explicitly asking for more than two rounds.
        #
        # ROOP_STAB_BLOCKS_PER_WORKER or ROOP_STAB_BLOCKS_PER_THREAD=2 (or more)
        # opts in, and is worth trying on footage whose [STAB CHUNK] lines report
        # a large `imbalance`. Whatever it is set to, the count stays a WHOLE
        # multiple of `width`: a partial round is 19% slower than none (see the
        # table in tests/test_stab_block_dispatch.py).
        try:
            env_want = os.environ.get('ROOP_STAB_BLOCKS_PER_WORKER') or os.environ.get('ROOP_STAB_BLOCKS_PER_THREAD')
            want = int(float(env_want)) if env_want else 0
        except ValueError:
            want = 0
        if want > 0:
            rounds = max(1, min(max(1, fits // width), want))
        else:
            # Auto: on machines with enough RAM budget (fits // width >= 2), enable 2 rounds
            # so work-stealing eliminates worker idle stalls and GPU utilization valleys.
            rounds = 2 if (fits // width) >= 2 else 1
        blocks_per_chunk = width * rounds
        # Measurement only: the geometry's own inputs, read back by
        # _run_stab_parallel -> baseline_probe.log_stab_geometry.
        self._stab_geometry_info = {
            'wu': int(wu), 'block': int(block), 'workers': int(width),
            'threads_requested': int(threads), 'blocks_per_chunk': int(blocks_per_chunk),
            'rounds': int(rounds), 'blocks_that_fit': int(fits),
            'frame_mb': round(frame_mb, 3),
            'effective_chunk_mb': round(float(budget_mb), 1),
            'chunk_mb_source': _budget_source,
            'env_ROOP_STAB_CHUNK_MB': _env_budget or 'unset',
            'block_mult': 'ROOP_STAB_BLOCK_MULT=%s' % _explicit_mult if _explicit_mult else 'auto',
            'runtime_stab_small': bool(self._runtime_stab_small)}
        return wu, block, width, blocks_per_chunk
